import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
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
    search_similar_faces,
)


CHECK_FIELDS = [
    "run_id",
    "query_id",
    "reference_path",
    "expected_identity",
    "indexed_image_count",
    "expected_match_count",
    "returned_count",
    "expected_match_returned",
    "negative_feedback_excluded",
    "notes",
]

EXAMPLE_FIELDS = [
    "run_id",
    "query_id",
    "step",
    "rank",
    "file_name",
    "expected_identity",
    "predicted_match",
    "distance",
    "feedback_label",
    "shown_in_paper",
]


def append_csv_row(path: Path, fieldnames: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({field: row.get(field) for field in fieldnames})


def remove_existing_db(db_path: Path) -> None:
    for suffix in ["", "-journal", "-wal", "-shm"]:
        candidate = Path(str(db_path) + suffix)
        if candidate.exists():
            candidate.unlink()


def parse_thumbnail_size(value: str) -> tuple[int, int]:
    if "x" in value.lower():
        width, height = value.lower().split("x", 1)
        return int(width), int(height)
    if "," in value:
        width, height = value.split(",", 1)
        return int(width), int(height)
    size = int(value)
    return size, size


def load_identity_groups(identity_path: Path) -> dict[str, list[str]]:
    groups = defaultdict(list)
    with identity_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            file_name, identity = parts
            groups[identity].append(file_name)
    return {identity: sorted(files) for identity, files in groups.items()}


def select_eval_files(
    *,
    groups: dict[str, list[str]],
    img_dir: Path,
    identities: int,
    images_per_identity: int,
    target_identity: str | None,
) -> tuple[str, str, list[tuple[str, str]], list[str]]:
    eligible = [
        identity
        for identity, files in sorted(groups.items(), key=lambda item: int(item[0]))
        if len(files) >= images_per_identity + 1
    ]
    if target_identity:
        if target_identity not in groups or len(groups[target_identity]) < images_per_identity + 1:
            raise ValueError(f"Target identity does not have enough images: {target_identity}")
        selected_identities = [target_identity]
    else:
        selected_identities = eligible[:1]

    for identity in eligible:
        if identity not in selected_identities:
            selected_identities.append(identity)
        if len(selected_identities) >= identities:
            break

    if len(selected_identities) < 2:
        raise ValueError("Need at least two CelebA identities for feedback validation.")

    target = selected_identities[0]
    target_files = [name for name in groups[target] if (img_dir / name).exists()]
    if len(target_files) < images_per_identity + 1:
        raise ValueError(f"Target identity has missing image files: {target}")

    reference_file = target_files[0]
    indexed = [(name, target) for name in target_files[1 : images_per_identity + 1]]
    notes = []

    for identity in selected_identities[1:]:
        files = [name for name in groups[identity] if (img_dir / name).exists()]
        if len(files) < images_per_identity:
            notes.append(f"identity {identity} skipped because files were missing")
            continue
        indexed.extend((name, identity) for name in files[:images_per_identity])

    return target, reference_file, indexed, notes


def index_image(
    *,
    db: DatabaseManager,
    image_path: Path,
    identity: str,
    max_edge: int,
    thumbnail_size: tuple[int, int],
) -> list[int]:
    img_bgr, _, _ = load_and_downscale_image(str(image_path), max_edge=max_edge)
    if img_bgr is None:
        return []

    face_locations, face_encodings = extract_faces_and_embeddings(img_bgr)
    features_vec = extract_classification_features(img_bgr, len(face_locations))
    category = classify_image(img_bgr, len(face_locations), features_list=features_vec)
    thumbnail_blob = generate_thumbnail(img_bgr, size=thumbnail_size)
    file_id = db.add_media_file(
        absolute_path=str(image_path),
        file_name=image_path.name,
        date_modified=os.path.getmtime(image_path),
        category_label=category,
        thumbnail_blob=thumbnail_blob,
        features=json.dumps(features_vec),
        is_manual_category=0,
    )
    db.remove_embeddings_for_file(file_id)
    for encoding in face_encodings:
        db.add_face_embedding(file_id, encoding)
    return [file_id] if face_encodings else []


def relative_to_root(path: str | Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except Exception:
        return str(path)


def write_example_rows(
    *,
    out_path: Path,
    run_id: str,
    query_id: str,
    step: str,
    results: list[dict],
    expected_identity: str,
    identity_by_path: dict[str, str],
    positive_embedding_id: int | None,
    negative_embedding_id: int | None,
    shown_limit: int,
) -> None:
    for rank, item in enumerate(results[:shown_limit], start=1):
        path = item.get("absolute_path")
        identity = identity_by_path.get(path)
        embedding_id = item.get("embedding_id")
        if embedding_id == positive_embedding_id:
            feedback_label = "positive"
        elif embedding_id == negative_embedding_id:
            feedback_label = "negative"
        else:
            feedback_label = "none"

        append_csv_row(
            out_path,
            EXAMPLE_FIELDS,
            {
                "run_id": run_id,
                "query_id": query_id,
                "step": step,
                "rank": rank,
                "file_name": item.get("file_name"),
                "expected_identity": expected_identity,
                "predicted_match": str(identity == expected_identity).lower(),
                "distance": round(item.get("distance"), 6) if item.get("distance") is not None else None,
                "feedback_label": feedback_label,
                "shown_in_paper": str(rank <= min(5, shown_limit)).lower(),
            },
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate LIMO face feedback on CelebA.")
    parser.add_argument("--celeba-root", required=True)
    parser.add_argument("--db", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--identities", type=int, default=5)
    parser.add_argument("--images-per-identity", type=int, default=4)
    parser.add_argument("--target-identity")
    parser.add_argument("--tolerance", type=float, default=0.6)
    parser.add_argument("--max-edge", type=int, default=1024)
    parser.add_argument("--thumbnail-size", default="200x200")
    parser.add_argument("--fresh-db", action="store_true")
    parser.add_argument("--trial-id", default="trial-1")
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--shown-limit", type=int, default=10)
    args = parser.parse_args()

    celeba_root = Path(args.celeba_root).resolve()
    identity_path = celeba_root / "Anno" / "identity_CelebA.txt"
    img_dir = celeba_root / "Img" / "img_align_celeba"
    db_path = Path(args.db).resolve()
    out_dir = Path(args.out).resolve()
    thumbnail_size = parse_thumbnail_size(args.thumbnail_size)

    if not identity_path.exists():
        raise FileNotFoundError(f"Missing identity annotations: {identity_path}")
    if not img_dir.exists():
        raise FileNotFoundError(f"Missing aligned image directory: {img_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh_db:
        remove_existing_db(db_path)

    groups = load_identity_groups(identity_path)
    target_identity, reference_file, indexed_files, notes = select_eval_files(
        groups=groups,
        img_dir=img_dir,
        identities=args.identities,
        images_per_identity=args.images_per_identity,
        target_identity=args.target_identity,
    )

    db = DatabaseManager(str(db_path))
    identity_by_path = {}
    query_id = f"celeba-{target_identity}"
    indexed_count = 0
    start = time.perf_counter()

    for file_name, identity in indexed_files:
        image_path = img_dir / file_name
        before_embeddings = len(db.get_all_embeddings())
        file_ids = index_image(
            db=db,
            image_path=image_path,
            identity=identity,
            max_edge=args.max_edge,
            thumbnail_size=thumbnail_size,
        )
        after_embeddings = len(db.get_all_embeddings())
        if file_ids or after_embeddings > before_embeddings:
            indexed_count += 1
            identity_by_path[str(image_path)] = identity

    reference_path = img_dir / reference_file
    ref_img, _, _ = load_and_downscale_image(str(reference_path), max_edge=args.max_edge)
    if ref_img is None:
        raise RuntimeError(f"Could not load reference image: {reference_path}")

    _, ref_encodings = extract_faces_and_embeddings(ref_img)
    if not ref_encodings:
        raise RuntimeError(f"No face encoding found in reference image: {reference_path}")
    ref_embedding = ref_encodings[0]

    db_embeddings = db.get_all_embeddings()
    identity_by_embedding = {
        item["embedding_id"]: identity_by_path.get(item["absolute_path"]) for item in db_embeddings
    }
    expected_embedding_ids = [
        item["embedding_id"]
        for item in db_embeddings
        if identity_by_embedding.get(item["embedding_id"]) == target_identity
    ]
    negative_embedding_ids = [
        item["embedding_id"]
        for item in db_embeddings
        if identity_by_embedding.get(item["embedding_id"]) != target_identity
    ]

    baseline = search_similar_faces(ref_embedding, db_embeddings, feedbacks={}, tolerance=args.tolerance)
    baseline_expected_ids = {
        item["embedding_id"]
        for item in baseline
        if identity_by_embedding.get(item["embedding_id"]) == target_identity
    }
    expected_match_returned = bool(baseline_expected_ids)

    positive_embedding_id = next(iter(baseline_expected_ids), None)
    if positive_embedding_id is None and expected_embedding_ids:
        positive_embedding_id = expected_embedding_ids[0]

    baseline_negative_ids = [
        item["embedding_id"]
        for item in baseline
        if identity_by_embedding.get(item["embedding_id"]) != target_identity
    ]
    negative_embedding_id = baseline_negative_ids[0] if baseline_negative_ids else None
    if negative_embedding_id is None and negative_embedding_ids:
        negative_embedding_id = negative_embedding_ids[0]

    feedbacks = {}
    if positive_embedding_id is not None:
        feedbacks[positive_embedding_id] = 1
    if negative_embedding_id is not None:
        feedbacks[negative_embedding_id] = 0

    after_feedback = search_similar_faces(
        ref_embedding,
        db_embeddings,
        feedbacks=feedbacks,
        tolerance=args.tolerance,
    )
    after_ids = {item["embedding_id"] for item in after_feedback}
    negative_feedback_excluded = (
        negative_embedding_id is None or negative_embedding_id not in after_ids
    )

    check_notes = "; ".join(notes)
    if positive_embedding_id is None:
        check_notes = (check_notes + "; " if check_notes else "") + "no positive embedding available"
    if negative_embedding_id is None:
        check_notes = (check_notes + "; " if check_notes else "") + "no negative embedding available"

    append_csv_row(
        out_dir / "retrieval_functional_checks.csv",
        CHECK_FIELDS,
        {
            "run_id": args.run_id,
            "query_id": query_id,
            "reference_path": relative_to_root(reference_path, celeba_root),
            "expected_identity": target_identity,
            "indexed_image_count": indexed_count,
            "expected_match_count": len(expected_embedding_ids),
            "returned_count": len(after_feedback),
            "expected_match_returned": str(expected_match_returned).lower(),
            "negative_feedback_excluded": str(negative_feedback_excluded).lower(),
            "notes": check_notes,
        },
    )

    example_path = out_dir / "feedback_example.csv"
    write_example_rows(
        out_path=example_path,
        run_id=args.run_id,
        query_id=query_id,
        step="before_feedback",
        results=baseline,
        expected_identity=target_identity,
        identity_by_path=identity_by_path,
        positive_embedding_id=positive_embedding_id,
        negative_embedding_id=negative_embedding_id,
        shown_limit=args.shown_limit,
    )
    write_example_rows(
        out_path=example_path,
        run_id=args.run_id,
        query_id=query_id,
        step="after_feedback",
        results=after_feedback,
        expected_identity=target_identity,
        identity_by_path=identity_by_path,
        positive_embedding_id=positive_embedding_id,
        negative_embedding_id=negative_embedding_id,
        shown_limit=args.shown_limit,
    )

    metadata_obj = collect_metadata(
        benchmark_name="reproducibility-face-feedback",
        run_id=args.run_id,
        dataset_name="CelebA Align&Cropped",
        dataset_path=celeba_root,
        image_count=indexed_count,
        manifest_path=identity_path,
        contains_private_images=False,
        config={
            "trial_id": args.trial_id,
            "target_identity": target_identity,
            "identities": args.identities,
            "images_per_identity": args.images_per_identity,
            "tolerance": args.tolerance,
            "max_edge": args.max_edge,
            "thumbnail_width": thumbnail_size[0],
            "thumbnail_height": thumbnail_size[1],
            "elapsed_seconds": round(time.perf_counter() - start, 3),
        },
    )
    write_metadata(metadata_obj, out_dir / "run_metadata_face_feedback.json")
    write_metadata(metadata_obj, out_dir / f"run_metadata_face_feedback_{args.run_id}.json")

    print(
        json.dumps(
            {
                "query_id": query_id,
                "target_identity": target_identity,
                "indexed_image_count": indexed_count,
                "expected_match_count": len(expected_embedding_ids),
                "baseline_returned": len(baseline),
                "after_feedback_returned": len(after_feedback),
                "expected_match_returned": expected_match_returned,
                "negative_feedback_excluded": negative_feedback_excluded,
                "positive_embedding_id": positive_embedding_id,
                "negative_embedding_id": negative_embedding_id,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
