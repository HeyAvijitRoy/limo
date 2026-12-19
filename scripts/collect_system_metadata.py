import argparse
import ctypes
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path


DEPENDENCY_DISTS = {
    "numpy": "numpy",
    "opencv-python-headless": "opencv-python-headless",
    "face_recognition_models": "face_recognition_models",
    "dlib": "dlib",
    "PyQt6": "PyQt6",
    "Pillow": "Pillow",
    "psutil": "psutil",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def dependency_versions() -> dict:
    versions = {}
    for label, dist_name in DEPENDENCY_DISTS.items():
        try:
            versions[label] = metadata.version(dist_name)
        except metadata.PackageNotFoundError:
            versions[label] = None
    return versions


def git_commit_hash(root: Path | None = None) -> str | None:
    root = root or repo_root()
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except Exception:
        return None


def physical_ram_gb() -> float | None:
    try:
        import psutil

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except Exception:
        pass

    if platform.system().lower() == "windows":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / (1024**3), 2)

    return None


def cpu_model() -> str | None:
    value = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER")
    return value or None


def storage_description(path: str | Path | None) -> str | None:
    if not path:
        return None
    try:
        resolved = Path(path).resolve()
        return resolved.anchor or str(resolved.drive)
    except Exception:
        return None


def collect_metadata(
    *,
    benchmark_name: str,
    run_id: str,
    dataset_name: str | None = None,
    dataset_path: str | Path | None = None,
    image_count: int | None = None,
    manifest_path: str | Path | None = None,
    contains_private_images: bool = False,
    config: dict | None = None,
) -> dict:
    return {
        "project": "LIMO",
        "benchmark_name": benchmark_name,
        "run_id": run_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "commit_hash": git_commit_hash(),
        "python_version": sys.version.replace("\n", " "),
        "os": platform.platform(),
        "cpu_model": cpu_model(),
        "physical_ram_gb": physical_ram_gb(),
        "storage_description": storage_description(dataset_path),
        "limo_version": None,
        "dependencies": dependency_versions(),
        "config": config or {},
        "dataset": {
            "dataset_name": dataset_name,
            "dataset_path": str(dataset_path) if dataset_path else None,
            "image_count": image_count,
            "manifest_path": str(manifest_path) if manifest_path else None,
            "contains_private_images": contains_private_images,
        },
    }


def write_metadata(metadata_obj: dict, out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metadata_obj, indent=2), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect reproducibility benchmark metadata.")
    parser.add_argument("--out", required=True, help="Path to the output JSON file.")
    parser.add_argument("--benchmark-name", default="reproducibility-indexing")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--dataset-name")
    parser.add_argument("--dataset-path")
    parser.add_argument("--image-count", type=int)
    parser.add_argument("--manifest-path")
    parser.add_argument("--contains-private-images", action="store_true")
    args = parser.parse_args()

    metadata_obj = collect_metadata(
        benchmark_name=args.benchmark_name,
        run_id=args.run_id,
        dataset_name=args.dataset_name,
        dataset_path=args.dataset_path,
        image_count=args.image_count,
        manifest_path=args.manifest_path,
        contains_private_images=args.contains_private_images,
    )
    write_metadata(metadata_obj, args.out)
    print(f"Wrote metadata: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
