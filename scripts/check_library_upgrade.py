"""Run each phase in a fresh interpreter against the requested release checkout."""
import sys
from pathlib import Path


def main(phase, checkout, index, version):
    sys.path.insert(0, str(Path(checkout).resolve()))
    from limo_project import __version__
    from limo_project.engine.database import DatabaseManager

    if __version__ != version:
        raise RuntimeError(f"Expected {version}, imported {__version__}")
    photo = str(Path(index).with_name("fixture.jpg"))
    vector = [0.125] * 128
    if phase == "seed" and not Path(index).exists():
        db = DatabaseManager(index)
        db.set_setting("release_upgrade_test", "keep this library")
        key = db.add_media_file(photo, "fixture.jpg", 1234567890, "People", b"preview")
        db.add_face_embedding(key, vector)
    elif phase == "verify" and Path(index).is_file():
        db = DatabaseManager(index)
        face, = db.get_all_embeddings()
        if (db.get_setting("release_upgrade_test") != "keep this library"
                or face["absolute_path"] != photo or face["category_label"] != "People"
                or face["thumbnail_blob"] != b"preview" or face["embedding"].tolist() != vector
                or face["face_box"] is not None):
            raise RuntimeError("Migrated library contents differ")
    else:
        raise RuntimeError("Expected a new database for seed or an existing one for verify")


if __name__ == "__main__":
    main(*sys.argv[1:])
