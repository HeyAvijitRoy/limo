"""Incremental photo indexing with bounded parallel image analysis."""

import json
import logging
import os

import cv2
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from time import monotonic

from limo_project.engine.vision_core import (
    CategoryClassifier,
    classify_image,
    extract_classification_features,
    extract_faces_and_embeddings,
    generate_thumbnail,
    load_and_downscale_image,
    scan_image_entries,
)

# Change this when persisted image results become incompatible.
ANALYSIS_VERSION = 1
logger = logging.getLogger(__name__)


@dataclass
class ScanSummary:
    updated: int = 0
    unchanged: int = 0
    failed: int = 0
    missing: int = 0
    restored: int = 0
    cancelled: bool = False
    incomplete: bool = False

    @property
    def processed(self):
        return self.updated + self.unchanged + self.failed

    @property
    def changed(self):
        return self.updated + self.missing + self.restored


def configure_worker():
    # Each process does its own analysis. Avoid multiplying OpenCV's thread pool.
    cv2.setNumThreads(1)


def analyze_photo(path):
    image, _, _ = load_and_downscale_image(path)
    if image is None:
        raise ValueError("Cannot decode image.")
    locations, encodings = extract_faces_and_embeddings(image, strict=True)
    features = extract_classification_features(image, len(locations))
    category = classify_image(image, len(locations), features, use_overrides=False)
    thumbnail = generate_thumbnail(image)
    if not thumbnail:
        raise ValueError("Cannot generate thumbnail.")
    return category, thumbnail, features, encodings


def scan_library(directory, db, checkpoint, progress, *, workers=None):
    """Check disk metadata and commit results from a single writer.

    checkpoint waits while paused and returns False when a stop was requested.
    """
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    directory = os.path.abspath(directory)
    root_key = os.path.normcase(directory)
    summary = ScanSummary()
    cached = db.get_scan_entries()
    seen = set()
    batch = []
    last_update = monotonic()
    pool = None

    def traversal_error(exc):
        summary.incomplete = True
        logger.warning("Could not traverse a library directory: %s", exc)

    def report(*, force=False):
        nonlocal last_update
        now = monotonic()
        if force or now - last_update >= 0.25:
            progress(summary.processed, summary.updated, summary.unchanged, summary.failed, summary.changed)
            last_update = now

    def save_batch():
        nonlocal pool
        if pool is None and workers > 1 and len(batch) >= workers * 2:
            pool = ProcessPoolExecutor(max_workers=workers, initializer=configure_worker)
        futures = [pool.submit(analyze_photo, path) for path, _, _ in batch] if pool else ()
        try:
            for index, (path, db_path, stat) in enumerate(batch):
                if not checkpoint():
                    return False
                try:
                    category, thumbnail, features, encodings = (
                        futures[index].result() if futures else analyze_photo(path)
                    )
                    current = os.stat(path)
                    if (stat.st_size, stat.st_mtime_ns) != (current.st_size, current.st_mtime_ns):
                        raise OSError("File changed during indexing and will be retried.")
                except BrokenProcessPool:
                    raise
                except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                    summary.failed += 1
                    logger.warning("Could not analyze %s: %s", path, exc)
                else:
                    category = CategoryClassifier.predict(features, category) or category
                    db.save_indexed_file(
                        db_path, stat, ANALYSIS_VERSION, category, thumbnail, json.dumps(features), encodings
                    )
                    summary.updated += 1
                report(force=summary.updated == 1 and not summary.unchanged)
        finally:
            for future in futures:
                future.cancel()
            batch.clear()
        return True

    try:
        for entry in scan_image_entries(directory, traversal_error):
            if not checkpoint():
                summary.cancelled = True
                return summary
            key = os.path.normcase(os.path.normpath(entry.path))
            if key in seen:
                continue
            seen.add(key)
            previous = cached.get(key)
            try:
                stat = entry.stat()
            except OSError as exc:
                summary.failed += 1
                logger.warning("Could not read file metadata: %s", exc)
                report()
                continue
            if previous and (
                previous["size_bytes"], previous["mtime_ns"], previous["analysis_version"]
            ) == (stat.st_size, stat.st_mtime_ns, ANALYSIS_VERSION):
                if not previous["available"]:
                    db.set_media_availability([previous["absolute_path"]], True)
                    summary.restored += 1
                summary.unchanged += 1
                report()
                continue
            batch.append((entry.path, previous["absolute_path"] if previous else entry.path, stat))
            if len(batch) == max(1, workers * 2) and not save_batch():
                summary.cancelled = True
                return summary

        if not save_batch() or not checkpoint():
            summary.cancelled = True
            return summary

        if not summary.incomplete and os.path.isdir(directory):
            prefix = root_key.rstrip(os.sep) + os.sep
            missing = []
            for key, item in cached.items():
                if key in seen or not key.startswith(prefix) or not item["available"]:
                    continue
                if not checkpoint():
                    summary.cancelled = True
                    return summary
                try:
                    os.stat(item["absolute_path"])
                except FileNotFoundError:
                    missing.append(item["absolute_path"])
                except OSError:
                    summary.incomplete = True
                    break
            if missing and not summary.incomplete and os.path.isdir(directory) and checkpoint():
                db.set_media_availability(missing, False)
                summary.missing = len(missing)
        return summary
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        report(force=True)
