"""Incremental indexing and per-library scan diagnostics."""

import json
import logging
import multiprocessing as mp
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass
from queue import Empty
from time import monotonic

import cv2

from limo_project.engine.vision_core import (
    CategoryClassifier,
    classify_image,
    extract_classification_features,
    extract_faces_and_embeddings,
    generate_thumbnail,
    load_and_downscale_image,
    scan_image_entries,
)

# Change this only when completed image results become incompatible.
ANALYSIS_VERSION = 1
logger = logging.getLogger(__name__)
_worker_previews = None


def path_key(path):
    return os.path.normcase(os.path.abspath(path))


@dataclass
class ScanSummary:
    updated: int = 0
    unchanged: int = 0
    failed: int = 0
    missing: int = 0
    restored: int = 0
    previews: int = 0
    discovered: int = 0
    cancelled: bool = False
    incomplete: bool = False
    seconds: float = 0.0

    @property
    def processed(self):
        return self.updated + self.unchanged + self.failed

    @property
    def changed(self):
        return self.updated + self.missing + self.restored + self.previews


class PhotoIssue(Exception):
    def __init__(self, stage, reason):
        super().__init__(stage, reason)
        self.stage = stage
        self.reason = reason


def configure_worker(previews):
    global _worker_previews
    _worker_previews = previews
    previews.cancel_join_thread()
    cv2.setNumThreads(1)


def analyze_photo(path, on_preview=None):
    try:
        image, _, _ = load_and_downscale_image(path, strict=True)
    except (OSError, ValueError, cv2.error) as exc:
        raise PhotoIssue("Read image", str(exc)) from exc
    try:
        thumbnail = generate_thumbnail(image)
        if not thumbnail:
            raise ValueError("The thumbnail could not be encoded.")
    except (OSError, ValueError, cv2.error) as exc:
        raise PhotoIssue("Create thumbnail", str(exc)) from exc

    if on_preview is not None:
        on_preview(path, thumbnail)
    elif _worker_previews is not None:
        _worker_previews.put((path, thumbnail))

    try:
        locations, encodings = extract_faces_and_embeddings(image, strict=True)
        features = extract_classification_features(image, len(locations))
        category = classify_image(image, len(locations), features, use_overrides=False)
    except (OSError, ValueError, RuntimeError, cv2.error) as exc:
        raise PhotoIssue("Analyze faces and category", str(exc)) from exc
    # face boxes as fractions of the analysed image, which is also what the thumbnail shows
    height, width = image.shape[:2]
    boxes = [(top / height, right / width, bottom / height, left / width) for top, right, bottom, left in locations]
    return category, thumbnail, features, encodings, boxes


def scan_library(directory, db, checkpoint, progress, *, workers=None, retry_issues=False):
    """Walk a folder or retry its known issues and commit from one writer."""
    if workers is None:
        workers = min(4, os.cpu_count() or 1)
    directory = os.path.abspath(directory)
    root = path_key(directory)
    summary = ScanSummary()
    cached = db.get_scan_entries()
    prior = {issue["path_key"]: issue for issue in db.get_scan_issues(root)}
    active_issues = set(prior)
    failed_keys = set()
    resolved = set()
    seen = set()
    batch = []
    started = last_update = monotonic()
    pool = None
    previews = None
    outcome = "Complete"
    total = -1

    def record(path, kind, stage, reason):
        key = path_key(path)
        if key not in failed_keys and kind == "File":
            summary.failed += 1
        failed_keys.add(key)
        active_issues.add(key)
        resolved.discard(key)
        db.record_scan_issue(root, key, path, kind, stage, reason)
        logger.warning("%s: %s: %s", stage, path, reason)

    def traversal_error(exc):
        summary.incomplete = True
        record(exc.filename or directory, "Folder", "Open folder", str(exc))

    def resolve(key):
        if key in active_issues and key not in failed_keys:
            resolved.add(key)

    def report(*, force=False):
        nonlocal last_update
        now = monotonic()
        if force or now - last_update >= 0.25:
            progress(summary.processed, summary.updated, summary.unchanged,
                     summary.failed, summary.changed, summary.previews, summary.discovered, total)
            last_update = now

    def same_file(path, stat):
        current = os.stat(path)
        return (current.st_size, current.st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)

    def save_batch():
        nonlocal pool, previews
        if not batch:
            return True
        # Analyse in worker processes even for a few photos: dlib holds Python's global lock while it
        # finds faces, so analysis in this process makes the window stutter. Workers start on demand.
        if pool is None and workers > 1:
            context = mp.get_context("spawn")
            previews = context.Queue()
            pool = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                                       initializer=configure_worker, initargs=(previews,))
        active = {path: (target, stat, has_preview) for path, target, stat, has_preview in batch}

        def publish_preview(path, thumbnail):
            entry = active.get(path)
            if entry is None:
                return
            target, stat, has_preview = entry
            if has_preview:
                return
            try:
                if not same_file(path, stat):
                    return
            except OSError:
                return
            db.save_preview(target, stat, thumbnail)
            summary.previews += 1
            report(force=summary.previews == 1)

        def commit_result(path, result):
            target, stat, _ = active[path]
            try:
                category, thumbnail, features, encodings, boxes = result()
                if not same_file(path, stat):
                    raise OSError("The file changed during indexing. Retry after it stops changing.")
            except PhotoIssue as exc:
                record(path, "File", exc.stage, exc.reason)
            except OSError as exc:
                record(path, "File", "Check file version", str(exc))
            else:
                category = CategoryClassifier.predict(features, category) or category
                db.save_indexed_file(
                    target, stat, ANALYSIS_VERSION, category, thumbnail, json.dumps(features), encodings, boxes
                )
                resolve(path_key(path))
                summary.updated += 1
            active.pop(path)
            report()

        pending = {}
        try:
            if pool is None:
                for path in list(active):
                    if not checkpoint():
                        return False
                    commit_result(path, lambda: analyze_photo(path, publish_preview))
                return True

            pending = {pool.submit(analyze_photo, path): path for path in active}
            while pending:
                if not checkpoint():
                    return False
                done, _ = wait(pending, timeout=0.10, return_when=FIRST_COMPLETED)
                while True:
                    try:
                        path, thumbnail = previews.get_nowait()
                    except Empty:
                        break
                    publish_preview(path, thumbnail)
                for future in done:
                    commit_result(pending.pop(future), future.result)
            return True
        finally:
            for future in pending:
                future.cancel()
            batch.clear()

    def source_entries():
        if not retry_issues:
            for entry in scan_image_entries(directory, traversal_error, lambda path: resolve(path_key(path))):
                yield entry.path, entry.stat
            return
        for issue in prior.values():
            path = issue["path"]
            if issue["kind"] == "File":
                yield path, lambda path=path: os.stat(path)
            elif issue["kind"] == "Folder":
                for entry in scan_image_entries(path, traversal_error, lambda folder: resolve(path_key(folder))):
                    yield entry.path, entry.stat

    try:
        discovered = {}
        for path, read_stat in source_entries():
            if not checkpoint():
                summary.cancelled = True
                return summary
            key = path_key(path)
            if key not in discovered:
                discovered[key] = (path, read_stat)
                summary.discovered += 1
                report()
        total = len(discovered)
        report(force=True)
        for path, read_stat in discovered.values():
            if not checkpoint():
                summary.cancelled = True
                return summary
            key = path_key(path)
            if key in seen:
                continue
            seen.add(key)
            previous = cached.get(key)
            try:
                stat = read_stat()
            except OSError as exc:
                record(path, "File", "Read file information", str(exc))
                report()
                continue
            same_signature = previous and (previous["size_bytes"], previous["mtime_ns"]) == (
                stat.st_size, stat.st_mtime_ns
            )
            if same_signature and previous["analysis_version"] == ANALYSIS_VERSION:
                if not previous["available"]:
                    db.set_media_availability([previous["absolute_path"]], True)
                    summary.restored += 1
                resolve(key)
                summary.unchanged += 1
                report()
                continue
            target = previous["absolute_path"] if previous else path
            has_preview = bool(same_signature and previous["face_pending"] and previous["available"])
            batch.append((path, target, stat, has_preview))
            if len(batch) >= workers * 2 and not save_batch():
                summary.cancelled = True
                return summary

        if not save_batch() or not checkpoint():
            summary.cancelled = True
            return summary

        if not retry_issues and not summary.incomplete:
            prefix = root.rstrip(os.sep) + os.sep
            missing = []
            candidates = {key: item["absolute_path"] for key, item in cached.items() if item["available"]}
            candidates.update({key: issue["path"] for key, issue in prior.items() if key not in candidates})
            for key, path in candidates.items():
                if key in seen or not key.startswith(prefix):
                    continue
                if not checkpoint():
                    summary.cancelled = True
                    return summary
                try:
                    os.stat(path)
                except FileNotFoundError:
                    if key in cached and cached[key]["available"]:
                        missing.append(path)
                    resolve(key)
                except OSError as exc:
                    summary.incomplete = True
                    record(path, prior.get(key, {}).get("kind", "File"), "Reconcile missing item", str(exc))
                    break
            if not os.path.isdir(directory):
                summary.incomplete = True
                record(directory, "Folder", "Open folder", "The library folder is no longer available.")
            if missing and not summary.incomplete and checkpoint():
                db.set_media_availability(missing, False)
                summary.missing = len(missing)
        return summary
    except Exception as exc:
        outcome = "Error"
        record(directory, "Scan", "Run scan", str(exc))
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
            previews.close()
        db.resolve_scan_issues(root, resolved - failed_keys)
        summary.seconds = monotonic() - started
        if outcome == "Complete":
            if summary.cancelled:
                outcome = "Stopped"
            elif summary.incomplete:
                outcome = "Some folders unavailable"
            elif summary.failed:
                outcome = "Complete with issues"
        db.save_scan_report(root, outcome, asdict(summary))
        report(force=True)
