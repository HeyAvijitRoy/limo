import numpy as np
from PyQt6.QtWidgets import QApplication, QInputDialog

from limo_project.tests.test_gallery_scroll import wait_for
from limo_project.ui import main_window


def test_named_face_from_group_photo_reopens_without_the_original(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    db_path = tmp_path / "people.db"
    reference = tmp_path / "group.jpg"
    reference.touch()
    faces = [np.zeros(128), np.full(128, 0.12)]
    monkeypatch.setattr(main_window, "load_and_downscale_image", lambda *_args, **_opts:
                        (np.zeros((30, 30, 3), dtype=np.uint8), None, None))
    monkeypatch.setattr(main_window, "extract_faces_and_embeddings", lambda _: ([(1, 12, 12, 1), (15, 28, 28, 15)], faces))
    monkeypatch.setattr(main_window, "choose_face", lambda *_: 1)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_args, **_opts: ("  Zoë  ", True))
    window = main_window.MainWindow(db_path)
    window.show()
    try:
        photo = str(tmp_path / "match.jpg")
        file_id = window.db.add_media_file(photo, "match.jpg", 0, "Portrait", None)
        window.db.add_face_embedding(file_id, faces[1])
        window.load_reference_image(str(reference))
        wait_for(app, lambda: window.gallery_thread is None)
        assert np.array_equal(window.ref_embedding, faces[1])
        assert window.gallery_total == 1
        face_id = window.gallery_items[0]["embedding_id"]
        window.on_feedback_received(photo, face_id, True)
        window.save_person()
        person_id = window.active_person_id
        assert window.people_combo.currentText() == "Zoë"
        assert window.db.get_feedback_for_reference(window.ref_file_path) == {face_id: 1}
    finally:
        window.close()
        wait_for(app, lambda: not window.isVisible())

    reference.unlink()
    reopened = main_window.MainWindow(db_path)
    reopened.show()
    try:
        reopened.people_combo.setCurrentIndex(reopened.people_combo.findData(person_id))
        wait_for(app, lambda: reopened.gallery_thread is None)
        assert reopened.gallery_total == 1
        assert np.array_equal(reopened.ref_embedding, faces[1])
        reopened.db.rename_person(person_id, "Zoë R.")
        reopened.refresh_people()
        assert reopened.people_combo.currentText() == "Zoë R."
        reopened.db.delete_person(person_id)
        assert reopened.db.get_feedback_for_reference(reopened.ref_file_path) == {}
    finally:
        reopened.close()
        wait_for(app, lambda: not reopened.isVisible())
