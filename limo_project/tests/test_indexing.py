import json
import os
import sqlite3
from contextlib import closing

import numpy as np
import pytest

from limo_project.engine.app_storage import prepare_database
from limo_project.engine.database import DatabaseManager
from limo_project.engine import indexing


def test_legacy_index_import_preserves_annotations_and_feedback(tmp_path):
    source = tmp_path / "old" / "face_index.db"
    source.parent.mkdir()
    db = DatabaseManager(source)
    photo = str(tmp_path / "photo.jpg")
    db.set_selected_directory(str(tmp_path))
    file_id = db.add_media_file(photo, "photo.jpg", 1, "Portrait", b"jpeg")
    db.add_face_embedding(file_id, np.zeros(128))
    embedding_id = db.get_all_embeddings()[0]["embedding_id"]
    db.add_face_feedback("reference.jpg", embedding_id, True)
    db.update_media_category(photo, "Couple")

    target = prepare_database(tmp_path / "data", source)
    reopened = DatabaseManager(target)
    assert reopened.get_selected_directory() == str(tmp_path)
    assert reopened.get_media_file_by_path(photo)["category_label"] == "Couple"
    assert reopened.get_feedback_for_reference("reference.jpg") == {embedding_id: 1}
    assert source.is_file()

    reopened.update_media_category(photo, "Group")
    assert prepare_database(tmp_path / "data", source) == target
    assert DatabaseManager(target).get_media_file_by_path(photo)["category_label"] == "Group"


def test_atomic_reindex_rolls_back_signature_and_face_changes(tmp_path):
    db_path = tmp_path / "library.db"
    db = DatabaseManager(db_path)
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"original")
    original_stat = photo.stat()
    path = str(photo)
    features = json.dumps([0.0] * 9)
    first_face = np.zeros(128)
    db.save_indexed_file(path, original_stat, 1, "Portrait", b"old", features, [first_face])
    embedding_id = db.get_all_embeddings()[0]["embedding_id"]
    db.add_face_feedback("reference.jpg", embedding_id, True)
    db.update_media_category(path, "Group")

    photo.write_bytes(b"new image")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute("""
            CREATE TRIGGER fail_insert BEFORE INSERT ON face_embeddings
            BEGIN SELECT RAISE(ABORT, 'write failed'); END
        """)
    with pytest.raises(sqlite3.IntegrityError):
        db.save_indexed_file(path, photo.stat(), 1, "Couple", b"new", features, [np.ones(128)])
    assert db.get_scan_entries()[os.path.normcase(path)]["size_bytes"] == original_stat.st_size
    assert db.get_media_files()[0]["thumbnail_blob"] == b"old"
    assert db.get_feedback_for_reference("reference.jpg") == {embedding_id: 1}

    db.save_indexed_file(path, photo.stat(), 1, "Couple", b"new", features, [first_face])
    assert db.get_media_file_by_path(path)["category_label"] == "Group"
    assert db.get_feedback_for_reference("reference.jpg") == {embedding_id: 1}


def test_scan_resumes_committed_photos_and_reconciles_changes(tmp_path, monkeypatch):
    db = DatabaseManager(tmp_path / "library.db")
    root = tmp_path / "photos"
    root.mkdir()
    for name in ("first.jpg", "second.jpg", "third.jpg"):
        (root / name).write_bytes(b"image")
    analyzed = []

    def fake_analysis(path, on_preview=None):
        analyzed.append(path)
        return "Portrait", b"jpeg", [0.0] * 9, [np.zeros(128)], [(0.1, 0.6, 0.5, 0.2)]

    def run_scan(checkpoint=lambda: True):
        return indexing.scan_library(str(root), db, checkpoint, lambda *_: None, workers=1)

    monkeypatch.setattr(indexing, "analyze_photo", fake_analysis)
    assert run_scan(lambda: not analyzed).cancelled
    assert len(db.get_media_files()) == 1
    assert run_scan().updated == 2
    assert len(analyzed) == 3
    assert run_scan().unchanged == 3
    assert len(analyzed) == 3

    deleted = root / "first.jpg"
    original_stat = deleted.stat()
    deleted.unlink()
    (root / "second.jpg").write_bytes(b"changed image")
    assert run_scan().missing == 1
    visible = {row["file_name"] for row in db.get_media_files()}
    assert visible == {"second.jpg", "third.jpg"}
    assert len(analyzed) == 4

    deleted.write_bytes(b"image")
    os.utime(deleted, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
    assert run_scan().restored == 1
    assert len(analyzed) == 4

    root.rename(tmp_path / "offline")
    assert run_scan().incomplete
    assert len(db.get_media_files()) == 3


def test_gallery_pages_limit_thumbnails_and_keep_folder_filters(tmp_path):
    from limo_project.engine.gallery import PAGE_SIZE, get_gallery_page

    db = DatabaseManager(tmp_path / "library.db")
    first_folder = str(tmp_path / "first")
    second_folder = str(tmp_path / "second")
    for number in range(PAGE_SIZE + 3):
        folder = first_folder if number < PAGE_SIZE else second_folder
        name = f"{number:03d}.jpg"
        db.add_media_file(os.path.join(folder, name), name, number, "Portrait", b"jpeg")

    def gallery(folder_view=False, folder=None, page=0, reference=None):
        return get_gallery_page(db, "All", folder_view, folder, 2, page, reference, None, 0.55)

    first = gallery()
    assert first.total == PAGE_SIZE + 3
    assert len(first.items) == PAGE_SIZE
    assert first.items[0]["file_name"] == "000.jpg"
    assert len(gallery(page=1).items) == 3
    assert gallery(page=5).page == 1
    assert gallery(True).items == [(first_folder, PAGE_SIZE), (second_folder, 3)]
    assert gallery(True, second_folder).total == 3

    db.add_face_embedding(first.items[0]["file_id"], np.zeros(128))
    assert db.get_all_embeddings(include_thumbnails=False)[0]["thumbnail_blob"] is None
    assert gallery(reference=np.zeros(128)).items[0]["thumbnail_blob"] == b"jpeg"


def test_scan_report_survives_restart_and_retry_targets_only_failed_files(tmp_path):
    from PIL import Image

    root = tmp_path / "photos"
    root.mkdir()
    bad = root / "broken.jpg"
    bad.touch()
    good = root / "good.png"
    Image.new("RGB", (24, 24)).save(good)
    db_path = tmp_path / "report.db"
    db = DatabaseManager(db_path)
    progress = []

    def scan(db, **options):
        return indexing.scan_library(str(root), db, lambda: True, lambda *args: progress.append(args),
                                     workers=1, **options)

    first = scan(db)
    assert (first.updated, first.failed, first.discovered, first.previews) == (1, 1, 2, 1)
    assert progress[-1][0] == progress[-1][-1] == 2
    db = DatabaseManager(db_path)
    key = indexing.path_key(root)
    report = db.get_scan_report(key)
    issue, = db.get_scan_issues(key)
    assert report["summary"]["failed"] == 1
    assert issue["path"] == str(bad)
    assert issue["stage"] == "Read image"
    assert "empty" in issue["reason"]

    Image.new("RGB", (24, 24)).save(bad)
    second = scan(db, retry_issues=True)
    assert (second.updated, second.unchanged, second.failed, second.discovered) == (1, 0, 0, 1)
    assert db.get_scan_issues(key) == []


def test_preview_shows_before_face_results_and_does_not_publish_stale_faces(tmp_path, monkeypatch):
    db = DatabaseManager(tmp_path / "preview.db")
    root = tmp_path / "photos"
    root.mkdir()
    path = root / "photo.jpg"
    path.write_bytes(b"old")
    vector = np.zeros(128)
    db.save_indexed_file(str(path), path.stat(), 1, "Portrait", b"old", None, [vector])
    path.write_bytes(b"new photo")

    def analyze(path_name, on_preview):
        on_preview(path_name, b"preview")
        items, _, _ = db.get_gallery_page("All", None, 0, 0, 60)
        assert items[0]["face_pending"] == 1
        assert items[0]["thumbnail_blob"] == b"preview"
        assert not db.get_all_embeddings()
        raise indexing.PhotoIssue("Analyze faces and category", "Model temporarily unavailable.")

    monkeypatch.setattr(indexing, "analyze_photo", analyze)
    incomplete = indexing.scan_library(str(root), db, lambda: True, lambda *_: None, workers=1)
    assert (incomplete.failed, incomplete.previews, incomplete.updated) == (1, 1, 0)
    assert db.get_scan_entries()[indexing.path_key(path)]["analysis_version"] is None

    monkeypatch.setattr(indexing, "analyze_photo",
                        lambda name, callback: ("Portrait", b"finished", [0] * 9, [vector], [(0.1, 0.6, 0.5, 0.2)]))
    resumed = indexing.scan_library(str(root), db, lambda: True, lambda *_: None, workers=1, retry_issues=True)
    assert resumed.updated == 1
    items, _, _ = db.get_gallery_page("All", None, 0, 0, 60)
    assert items[0]["face_pending"] == 0
    assert len(db.get_all_embeddings()) == 1


def test_disk_gallery_shows_unindexed_files_and_filters_names(tmp_path):
    from PIL import Image
    from limo_project.engine.gallery import get_gallery_page, read_disk_thumbnail

    root = tmp_path / "photos"
    root.mkdir()
    (root / "trip").mkdir()
    path = root / "Lake 01.jpg"
    Image.new("RGB", (24, 24)).save(path)
    db = DatabaseManager(tmp_path / "unindexed.db")

    page = get_gallery_page(db, "All", False, None, 2, 0, None, None, 0.55, "lake", str(root))
    assert page.disk_view
    assert [item["file_name"] for item in page.items] == ["trip", "Lake 01.jpg"]
    assert read_disk_thumbnail(path).startswith(b"\xff\xd8")
    assert db.get_media_files() == []
