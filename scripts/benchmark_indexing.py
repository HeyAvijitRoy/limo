import argparse
import ctypes
import csv
import json
import os
import platform
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from collect_system_metadata import collect_metadata, write_metadata
from limo_project.engine.database import DatabaseManager
from limo_project.engine.vision_core import (
    classify_image,
    extract_classification_features,
    extract_faces_and_embeddings,
    generate_thumbnail,
    load_and_downscale_image,
    scan_directory_generator,
)


INDEXING_FIELDS = [
    "run_id",
    "trial_id",
    "image_count",
    "fresh_db",
    "total_time_s",
    "photos_per_sec",
    "peak_rss_mb",
    "mean_rss_mb",
    "mean_cpu_percent",
    "peak_cpu_percent",
    "db_size_mb",
    "bytes_per_image",
    "added_count",
    "skipped_count",
    "error_count",
]

STAGE_FIELDS = [
    "run_id",
    "trial_id",
    "image_count",
    "scan_total_ms",
    "load_downscale_total_ms",
    "face_total_ms",
    "feature_total_ms",
    "classify_total_ms",
    "thumbnail_total_ms",
    "db_write_total_ms",
    "scan_ms_per_image",
    "load_downscale_ms_per_image",
    "face_ms_per_image",
    "feature_ms_per_image",
    "classify_ms_per_image",
    "thumbnail_ms_per_image",
    "db_write_ms_per_image",
]

PER_IMAGE_FIELDS = [
    "run_id",
    "trial_id",
    "absolute_path",
    "file_name",
    "status",
    "category",
    "face_count",
    "load_downscale_ms",
    "face_ms",
    "feature_ms",
    "classify_ms",
    "thumbnail_ms",
    "db_write_ms",
    "error",
]


class ResourceMonitor:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.available = False
        self.mode = "none"
        self._process = None
        self._last_wall = None
        self._last_cpu = None
        self.psutil_available = False

        try:
            import psutil

            self._psutil = psutil
            self._process = psutil.Process(os.getpid())
            self.available = True
            self.mode = "psutil"
            self.psutil_available = True
        except Exception:
            self._psutil = None
            self.available = True
            self.mode = "stdlib"

    def start(self) -> None:
        if not self.available:
            return
        if self.mode == "psutil":
            self._process.cpu_percent(interval=None)
        else:
            self._last_wall = time.perf_counter()
            self._last_cpu = time.process_time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.available:
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_s * 2))
        self._sample()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._sample()

    def _sample(self) -> None:
        try:
            memory_mb = self._current_memory_mb()
            cpu_percent = self._current_cpu_percent()
            self.samples.append((memory_mb, cpu_percent))
        except Exception:
            pass

    def _current_memory_mb(self) -> float | None:
        if self.mode == "psutil":
            return self._process.memory_info().rss / (1024**2)
        if platform.system().lower() == "windows":
            return self._windows_working_set_mb()
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            value = float(usage.ru_maxrss)
            if sys.platform == "darwin":
                return value / (1024**2)
            return value / 1024
        except Exception:
            return None

    def _current_cpu_percent(self) -> float | None:
        if self.mode == "psutil":
            return self._process.cpu_percent(interval=None)
        now_wall = time.perf_counter()
        now_cpu = time.process_time()
        if self._last_wall is None or self._last_cpu is None:
            self._last_wall = now_wall
            self._last_cpu = now_cpu
            return None
        wall_delta = now_wall - self._last_wall
        cpu_delta = now_cpu - self._last_cpu
        self._last_wall = now_wall
        self._last_cpu = now_cpu
        if wall_delta <= 0:
            return None
        return max(0.0, (cpu_delta / wall_delta) * 100.0)

    def _windows_working_set_mb(self) -> float | None:
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        try:
            get_memory_info = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        except AttributeError:
            get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ProcessMemoryCounters),
            ctypes.c_ulong,
        ]
        get_memory_info.restype = ctypes.c_int
        ok = get_memory_info(handle, ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return counters.WorkingSetSize / (1024**2)

    def summary(self) -> dict:
        if not self.samples:
            return {
                "peak_rss_mb": None,
                "mean_rss_mb": None,
                "mean_cpu_percent": None,
                "peak_cpu_percent": None,
            }
        memory_values = [sample[0] for sample in self.samples if sample[0] is not None]
        cpu_values = [sample[1] for sample in self.samples if sample[1] is not None]
        return {
            "peak_rss_mb": round(max(memory_values), 3) if memory_values else None,
            "mean_rss_mb": round(sum(memory_values) / len(memory_values), 3) if memory_values else None,
            "mean_cpu_percent": round(sum(cpu_values) / len(cpu_values), 3) if cpu_values else None,
            "peak_cpu_percent": round(max(cpu_values), 3) if cpu_values else None,
        }


def parse_thumbnail_size(value: str) -> tuple[int, int]:
    if "x" in value.lower():
        width, height = value.lower().split("x", 1)
        return int(width), int(height)
    if "," in value:
        width, height = value.split(",", 1)
        return int(width), int(height)
    size = int(value)
    return size, size


def append_csv_row(path: Path, fieldnames: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({field: row.get(field) for field in fieldnames})


def sqlite_size_bytes(db_path: Path) -> int:
    total = 0
    for suffix in ["", "-journal", "-wal", "-shm"]:
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            total += candidate.stat().st_size
    return total


def remove_existing_db(db_path: Path) -> None:
    for suffix in ["", "-journal", "-wal", "-shm"]:
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            candidate.unlink()


def selected_image_paths(input_dir: Path, limit: int | None) -> tuple[list[str], float]:
    start = time.perf_counter()
    paths = sorted(scan_directory_generator(str(input_dir)), key=lambda value: value.lower())
    if limit is not None:
        paths = paths[:limit]
    scan_seconds = time.perf_counter() - start
    return paths, scan_seconds


def process_images(
    *,
    paths: list[str],
    db: DatabaseManager,
    max_edge: int,
    thumbnail_size: tuple[int, int],
    run_id: str,
    trial_id: str,
) -> tuple[dict, list[dict]]:
    stage_seconds = {
        "load_downscale": 0.0,
        "face": 0.0,
        "feature": 0.0,
        "classify": 0.0,
        "thumbnail": 0.0,
        "db_write": 0.0,
    }
    counts = {"added": 0, "skipped": 0, "errors": 0}
    per_image_rows = []

    for file_path in paths:
        file_name = os.path.basename(file_path)
        row = {
            "run_id": run_id,
            "trial_id": trial_id,
            "absolute_path": file_path,
            "file_name": file_name,
            "status": None,
            "category": None,
            "face_count": None,
            "load_downscale_ms": 0.0,
            "face_ms": 0.0,
            "feature_ms": 0.0,
            "classify_ms": 0.0,
            "thumbnail_ms": 0.0,
            "db_write_ms": 0.0,
            "error": None,
        }

        try:
            mtime = os.path.getmtime(file_path)
            cached = db.get_media_file_by_path(file_path)
            if cached and cached["date_modified"] == mtime:
                counts["skipped"] += 1
                row["status"] = "cached_skip"
                per_image_rows.append(row)
                continue

            start = time.perf_counter()
            img_bgr, _, _ = load_and_downscale_image(file_path, max_edge=max_edge)
            elapsed = time.perf_counter() - start
            stage_seconds["load_downscale"] += elapsed
            row["load_downscale_ms"] = round(elapsed * 1000, 3)

            if img_bgr is None:
                counts["skipped"] += 1
                row["status"] = "unreadable_skip"
                per_image_rows.append(row)
                continue

            start = time.perf_counter()
            face_locations, face_encodings = extract_faces_and_embeddings(img_bgr)
            elapsed = time.perf_counter() - start
            stage_seconds["face"] += elapsed
            row["face_ms"] = round(elapsed * 1000, 3)
            row["face_count"] = len(face_locations)

            start = time.perf_counter()
            features_vec = extract_classification_features(img_bgr, len(face_locations))
            elapsed = time.perf_counter() - start
            stage_seconds["feature"] += elapsed
            row["feature_ms"] = round(elapsed * 1000, 3)

            start = time.perf_counter()
            category = classify_image(img_bgr, len(face_locations), features_list=features_vec)
            elapsed = time.perf_counter() - start
            stage_seconds["classify"] += elapsed
            row["classify_ms"] = round(elapsed * 1000, 3)
            row["category"] = category

            start = time.perf_counter()
            thumbnail_blob = generate_thumbnail(img_bgr, size=thumbnail_size)
            elapsed = time.perf_counter() - start
            stage_seconds["thumbnail"] += elapsed
            row["thumbnail_ms"] = round(elapsed * 1000, 3)

            start = time.perf_counter()
            file_id = db.add_media_file(
                absolute_path=file_path,
                file_name=file_name,
                date_modified=mtime,
                category_label=category,
                thumbnail_blob=thumbnail_blob,
                features=json.dumps(features_vec),
                is_manual_category=0,
            )
            db.remove_embeddings_for_file(file_id)
            for encoding in face_encodings:
                db.add_face_embedding(file_id, encoding)
            elapsed = time.perf_counter() - start
            stage_seconds["db_write"] += elapsed
            row["db_write_ms"] = round(elapsed * 1000, 3)

            counts["added"] += 1
            row["status"] = "added_or_updated"
        except Exception as exc:
            counts["errors"] += 1
            row["status"] = "error"
            row["error"] = repr(exc)

        per_image_rows.append(row)

    return {"stage_seconds": stage_seconds, "counts": counts}, per_image_rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark LIMO indexing without launching the GUI.")
    parser.add_argument("--input", required=True, help="Input image directory.")
    parser.add_argument("--db", required=True, help="SQLite database path for this run.")
    parser.add_argument("--limit", type=int, help="Maximum number of images to process.")
    parser.add_argument("--out", required=True, help="Output directory for CSV and JSON results.")
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--thumbnail-size", default="200x200")
    parser.add_argument("--fresh-db", action="store_true")
    parser.add_argument("--trial-id", default="trial-1")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--manifest-path", default=None)
    parser.add_argument("--contains-private-images", action="store_true")
    parser.add_argument("--resource-sample-interval", type=float, default=0.5)
    parser.add_argument("--per-image-csv", action="store_true")
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    db_path = Path(args.db).resolve()
    out_dir = Path(args.out).resolve()
    thumbnail_size = parse_thumbnail_size(args.thumbnail_size)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if args.fresh_db:
        remove_existing_db(db_path)

    monitor = ResourceMonitor(interval_s=args.resource_sample_interval)
    monitor.start()
    total_start = time.perf_counter()

    paths, scan_seconds = selected_image_paths(input_dir, args.limit)
    db = DatabaseManager(str(db_path))
    processing_result, per_image_rows = process_images(
        paths=paths,
        db=db,
        max_edge=args.max_edge,
        thumbnail_size=thumbnail_size,
        run_id=args.run_id,
        trial_id=args.trial_id,
    )

    total_seconds = time.perf_counter() - total_start
    monitor.stop()

    image_count = len(paths)
    resource_summary = monitor.summary()
    db_size_bytes = sqlite_size_bytes(db_path)
    db_size_mb = db_size_bytes / (1024**2)
    photos_per_sec = image_count / total_seconds if total_seconds > 0 else None
    bytes_per_image = db_size_bytes / image_count if image_count else None
    counts = processing_result["counts"]
    stage_seconds = processing_result["stage_seconds"]

    indexing_row = {
        "run_id": args.run_id,
        "trial_id": args.trial_id,
        "image_count": image_count,
        "fresh_db": str(bool(args.fresh_db)).lower(),
        "total_time_s": round(total_seconds, 3),
        "photos_per_sec": round(photos_per_sec, 6) if photos_per_sec is not None else None,
        "peak_rss_mb": resource_summary["peak_rss_mb"],
        "mean_rss_mb": resource_summary["mean_rss_mb"],
        "mean_cpu_percent": resource_summary["mean_cpu_percent"],
        "peak_cpu_percent": resource_summary["peak_cpu_percent"],
        "db_size_mb": round(db_size_mb, 6),
        "bytes_per_image": round(bytes_per_image, 3) if bytes_per_image is not None else None,
        "added_count": counts["added"],
        "skipped_count": counts["skipped"],
        "error_count": counts["errors"],
    }

    processed_denominator = max(1, counts["added"] + counts["errors"] + counts["skipped"])
    stage_row = {
        "run_id": args.run_id,
        "trial_id": args.trial_id,
        "image_count": image_count,
        "scan_total_ms": round(scan_seconds * 1000, 3),
        "load_downscale_total_ms": round(stage_seconds["load_downscale"] * 1000, 3),
        "face_total_ms": round(stage_seconds["face"] * 1000, 3),
        "feature_total_ms": round(stage_seconds["feature"] * 1000, 3),
        "classify_total_ms": round(stage_seconds["classify"] * 1000, 3),
        "thumbnail_total_ms": round(stage_seconds["thumbnail"] * 1000, 3),
        "db_write_total_ms": round(stage_seconds["db_write"] * 1000, 3),
        "scan_ms_per_image": round((scan_seconds * 1000) / max(1, image_count), 6),
        "load_downscale_ms_per_image": round((stage_seconds["load_downscale"] * 1000) / processed_denominator, 6),
        "face_ms_per_image": round((stage_seconds["face"] * 1000) / processed_denominator, 6),
        "feature_ms_per_image": round((stage_seconds["feature"] * 1000) / processed_denominator, 6),
        "classify_ms_per_image": round((stage_seconds["classify"] * 1000) / processed_denominator, 6),
        "thumbnail_ms_per_image": round((stage_seconds["thumbnail"] * 1000) / processed_denominator, 6),
        "db_write_ms_per_image": round((stage_seconds["db_write"] * 1000) / processed_denominator, 6),
    }

    append_csv_row(out_dir / "indexing_scaling.csv", INDEXING_FIELDS, indexing_row)
    append_csv_row(out_dir / "stage_timing.csv", STAGE_FIELDS, stage_row)

    if args.per_image_csv:
        per_image_path = out_dir / f"per_image_timing_{args.run_id}_{args.trial_id}.csv"
        with per_image_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=PER_IMAGE_FIELDS)
            writer.writeheader()
            writer.writerows(per_image_rows)

    metadata_obj = collect_metadata(
        benchmark_name="reproducibility-indexing",
        run_id=args.run_id,
        dataset_name=args.dataset_name,
        dataset_path=input_dir,
        image_count=image_count,
        manifest_path=args.manifest_path,
        contains_private_images=args.contains_private_images,
        config={
            "max_edge": args.max_edge,
            "thumbnail_width": thumbnail_size[0],
            "thumbnail_height": thumbnail_size[1],
            "face_detector": "hog",
            "database_engine": "sqlite",
            "trial_id": args.trial_id,
            "fresh_db": bool(args.fresh_db),
            "resource_sample_interval": args.resource_sample_interval,
            "psutil_available": monitor.psutil_available,
            "resource_monitor": monitor.mode,
        },
    )
    write_metadata(metadata_obj, out_dir / "run_metadata.json")
    write_metadata(metadata_obj, out_dir / f"run_metadata_{args.run_id}.json")

    print(json.dumps({"indexing": indexing_row, "stage_timing": stage_row}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
