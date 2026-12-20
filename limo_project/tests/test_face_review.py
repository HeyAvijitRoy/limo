import sqlite3
from contextlib import closing

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from limo_project.engine.database import DatabaseManager
from limo_project.engine.face_learning import DEFAULT_TOLERANCE
from limo_project.ui import face_review
from limo_project.ui.face_review import FaceReviewDialog, MatchPreview, locate_face_preview


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])  # keep a reference or Qt tears it down
    return app


def unit(index, length):
    vector = np.zeros(128)
    vector[index] = length
    return vector


def add_faces(db_path, tmp_path, vectors):
    with closing(sqlite3.connect(db_path)) as conn, conn:
        ids = []
        for n, vector in enumerate(vectors):
            file_id = conn.execute(
                "INSERT INTO media_files (absolute_path, file_name, date_modified, category_label) "
                "VALUES (?, ?, ?, 'Portrait')", (str(tmp_path / f"{n}.jpg"), f"{n}.jpg", n)).lastrowid
            ids.append(conn.execute("INSERT INTO face_embeddings (file_id, embedding_vector) VALUES (?, ?)",
                                    (file_id, np.asarray(vector, np.float64).tobytes())).lastrowid)
        return ids


def test_answers_can_be_listed_taken_back_and_forgotten(tmp_path):
    db = DatabaseManager(tmp_path / "library.db")
    first, second = add_faces(db.db_path, tmp_path, [unit(1, 0.3), unit(2, 0.7)])
    db.add_face_feedback("ref", first, 1)
    db.add_face_feedback("ref", second, 0)
    db.add_face_feedback("other", second, 1)

    answered = {item["embedding_id"]: item["embedding"] for item in db.get_answered_faces("ref")}
    assert set(answered) == {first, second}
    assert np.allclose(answered[second], unit(2, 0.7))

    db.remove_face_feedback("ref", first)
    assert db.get_feedback_for_reference("ref") == {second: 0}
    assert db.clear_face_feedback("ref") == 1
    assert db.get_feedback_for_reference("ref") == {}
    assert db.get_feedback_for_reference("other") == {second: 1}


def candidate(embedding_id):
    return {"embedding_id": embedding_id, "embedding": np.zeros(128), "absolute_path": f"C:/p/{embedding_id}.jpg",
            "file_name": f"{embedding_id}.jpg", "distance": 0.5}


def valid_preview():
    jpeg = face_review.photo_with_box(np.zeros((50, 50, 3), dtype=np.uint8), None)
    return MatchPreview(jpeg, jpeg)


def test_replaced_face_cannot_receive_feedback(app, monkeypatch):
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(face_review, "load_and_downscale_image", lambda *a, **kw: (image, 80, 80))
    monkeypatch.setattr(face_review, "extract_faces_and_embeddings",
                        lambda _: ([(10, 50, 50, 10)], [unit(0, 0.7)]))
    preview = locate_face_preview("changed.jpg", np.zeros(128))
    assert preview.face is None and preview.photo == face_review.photo_with_box(image, None)

    answers = []
    dialog = FaceReviewDialog(None, [candidate(1), {**candidate(2), "embedding": unit(0, 0.7)}],
                              lambda *args: answers.append(args), lambda *_: None)
    assert not dialog.yes.isEnabled() and not dialog.no.isEnabled()
    dialog.answer(0)
    dialog.answer(1)
    assert not answers and dialog.index == 0
    dialog.skip.click()
    assert dialog.yes.isEnabled() and dialog.no.isEnabled()
    dialog.undo.click()
    assert not dialog.yes.isEnabled() and not dialog.no.isEnabled()
    dialog.skip.click()
    dialog.no.click()
    assert answers == [(2, 0)]


def test_the_review_records_answers_skips_and_undo(app):
    answers, undone, located = [], [], []
    dialog = FaceReviewDialog(None, [candidate(1), candidate(2), candidate(3)],
                              lambda embedding_id, is_match: answers.append((embedding_id, is_match)),
                              lambda embedding_id, previous: undone.append((embedding_id, previous)),
                              locate=lambda path, embedding: located.append(path) or valid_preview())
    assert located == ["C:/p/1.jpg"]
    assert "1 of 3" in dialog.details.text()

    dialog.yes.click()
    dialog.skip.click()
    dialog.no.click()
    assert answers == [(1, 1), (3, 0)]
    assert dialog.answered == 2
    assert not dialog.yes.isEnabled()
    assert "answered 2" in dialog.details.text()

    dialog.undo.click()
    assert undone == [(3, None)]  # a new answer is removed
    assert "3 of 3" in dialog.details.text()
    dialog.undo.click()  # the skip: nothing to take back in the library
    assert undone == [(3, None)]
    assert "2 of 3" in dialog.details.text()


def test_a_photo_without_faces_gives_no_preview(tmp_path):
    from PIL import Image
    path = tmp_path / "blank.png"
    Image.new("RGB", (120, 80), "gray").save(path)
    blank = locate_face_preview(str(path), np.zeros(128))
    assert blank.face is None and blank.photo  # the photo is still shown, so the user sees why
    assert locate_face_preview(str(tmp_path / "missing.jpg"), np.zeros(128)) == MatchPreview(None, None)


def test_the_preview_is_the_face_nearest_the_stored_encoding(monkeypatch):
    image = np.zeros((100, 100, 3), np.uint8)
    monkeypatch.setattr(face_review, "load_and_downscale_image", lambda path, max_edge: (image, 100, 100))
    monkeypatch.setattr(face_review, "extract_faces_and_embeddings",
                        lambda img: ([(0, 10, 10, 0), (50, 90, 90, 50)], [unit(1, 0.9), unit(2, 0.1)]))
    chosen = []
    monkeypatch.setattr(face_review, "face_previews", lambda img, boxes: chosen.extend(boxes) or [b"jpeg"])
    preview = locate_face_preview("x.jpg", unit(2, 0.12))
    assert preview.face == b"jpeg"
    assert chosen == [(50, 90, 90, 50)]
    from PIL import Image
    from io import BytesIO
    with Image.open(BytesIO(preview.photo)) as photo:  # the whole photo, with a box drawn round that face
        assert photo.size == (100, 100)
        red, green, blue = photo.getpixel((70, 43))[:3]
        assert blue > 200 and red > 120 and green > 120  # the accent box above the face
        assert photo.getpixel((20, 20))[2] < 40  # untouched elsewhere


def test_the_window_tunes_tolerance_from_answers_and_keeps_a_manual_choice(app, tmp_path):
    from limo_project.ui.main_window import MainWindow

    window = MainWindow(tmp_path / "library.db")
    try:
        # this person's photos vary more than usual; a sibling sits further out
        ids = add_faces(window.db.db_path, tmp_path,
                        [unit(1, 0.60), unit(2, 0.62), unit(3, 0.75), unit(4, 0.78)])
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        assert window.slider_tolerance.value() == round(DEFAULT_TOLERANCE * 100)
        assert "Answer a few" in window.lbl_tolerance_hint.text()
        assert window.btn_review_faces.isEnabled()

        for embedding_id, is_match in zip(ids, (1, 1, 0, 0)):
            window.on_feedback_received("", embedding_id, is_match)
        assert window.tolerance_is_learned
        assert 62 < window.slider_tolerance.value() < 70
        assert "4 answers" in window.lbl_tolerance_hint.text()

        assert "relaxed" in window.lbl_tolerance.text().lower()
        assert "0.6" in window.slider_tolerance.toolTip()

        window.slider_tolerance.setValue(50)  # the user overrides it
        assert window.lbl_tolerance.text() == "Matching: Strict"
        window.on_feedback_received("", ids[0], 1)
        assert window.slider_tolerance.value() == 50
        assert "relaxed matching" in window.lbl_tolerance_hint.text()
        assert not window.btn_use_suggested.isHidden()

        window.btn_use_suggested.click()  # one click takes the suggestion
        assert 62 < window.slider_tolerance.value() < 70
        assert window.tolerance_is_learned and window.btn_use_suggested.isHidden()

        window.set_face_reference("reference.jpg", np.zeros(128), b"")  # choosing the person again re-tunes
        assert window.tolerance_is_learned

        window.clear_reference_image()
        assert window.slider_tolerance.value() == round(DEFAULT_TOLERANCE * 100)
        assert not window.btn_review_faces.isEnabled()
        assert window.lbl_tolerance_hint.text() == ""
    finally:
        window.close()


def test_review_asks_about_borderline_faces_and_saves_the_answers(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    shown = {}

    class Review:
        def __init__(self, preview, candidates, on_answer, on_undo, parent):
            shown["ids"] = [item["embedding_id"] for item in candidates]
            shown["undo"] = on_undo
            on_answer(candidates[0]["embedding_id"], 0)
            self.history, self.answered = [(0, candidates[0]["embedding_id"])], 1

        def exec(self):
            return 1

    monkeypatch.setattr(main_window, "FaceReviewDialog", Review)
    messages = []
    monkeypatch.setattr(main_window.QMessageBox, "information", lambda *args: messages.append(args[2]))
    window = main_window.MainWindow(tmp_path / "library.db")
    try:
        sure, borderline, far = add_faces(window.db.db_path, tmp_path, [unit(1, 0.2), unit(2, 0.57), unit(3, 0.95)])
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        window.review_uncertain_matches()
        assert shown["ids"] == [borderline]
        assert window.db.get_feedback_for_reference("reference.jpg") == {borderline: 0}
        assert "Saved 1 answer." in window.status_label.text()

        window.review_uncertain_matches()  # nothing left near the cut-off
        assert messages and "Nothing to ask" in messages[0]
    finally:
        window.close()


def test_matching_is_described_in_words():
    from limo_project.ui.main_window import matching_word

    assert [matching_word(value) for value in (0.35, 0.48, 0.55, 0.64, 0.70)] == [
        "Very strict", "Strict", "Balanced", "Relaxed", "Very relaxed"]



def test_the_review_re_asks_earlier_answers_and_undo_restores_them(app):
    answers, undone = [], []
    recheck = {**candidate(7), "earlier": 1}
    dialog = FaceReviewDialog(None, [recheck, candidate(8)], lambda i, m: answers.append((i, m)),
                              lambda i, previous: undone.append((i, previous)),
                              locate=lambda path, embedding: valid_preview())
    assert dialog.question.text() == "Earlier you said this is the same person. Is that right?"
    dialog.no.click()
    assert answers == [(7, 0)]
    assert dialog.question.text() == "Is this the same person?"
    dialog.undo.click()
    assert undone == [(7, 1)]  # the earlier yes comes back


def test_a_confirmed_face_says_so_and_can_be_corrected(app):
    from limo_project.ui.main_window import ImageTile

    tile = ImageTile("C:/p/a.jpg", "a.jpg", "Couple", None, distance=0.0, embedding_id=5, answer=1)
    assert tile.dist_label.text() == "✓ Confirmed by you"
    events = []
    tile.feedbackClicked.connect(lambda path, embedding_id, is_match: events.append(("answer", embedding_id, is_match)))
    tile.answerCleared.connect(lambda path, embedding_id: events.append(("undo", embedding_id)))
    tile.wrongFace.connect(lambda path, embedding_id: events.append(("wrong face", embedding_id)))
    buttons = {button.text(): button for button in tile.findChildren(__import__("PyQt6.QtWidgets", fromlist=["QPushButton"]).QPushButton)}
    buttons["Wrong face…"].click()
    buttons["Undo"].click()
    assert events == [("wrong face", 5), ("undo", 5)]

    plain = ImageTile("C:/p/b.jpg", "b.jpg", "Couple", None, distance=0.2, embedding_id=6)
    assert plain.dist_label.text() == "Match: 80%"


def test_undo_on_a_tile_forgets_that_answer(app, tmp_path):
    from limo_project.ui.main_window import MainWindow

    window = MainWindow(tmp_path / "library.db")
    try:
        [face] = add_faces(window.db.db_path, tmp_path, [unit(1, 0.7)])
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        window.on_feedback_received("", face, 1)
        assert window.db.get_feedback_for_reference("reference.jpg") == {face: 1}
        window.on_answer_cleared("", face)
        assert window.db.get_feedback_for_reference("reference.jpg") == {}
    finally:
        window.close()


def test_review_asks_about_a_doubtful_earlier_answer_first(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    shown = {}

    class Review:
        def __init__(self, preview, candidates, on_answer, on_undo, parent):
            shown["candidates"] = candidates
            on_answer(candidates[0]["embedding_id"], 0)  # the earlier yes was the wrong face
            on_undo(candidates[0]["embedding_id"], candidates[0]["earlier"])  # and undo puts it back
            self.history, self.answered = [], 0

        def exec(self):
            return 1

    monkeypatch.setattr(main_window, "FaceReviewDialog", Review)
    window = main_window.MainWindow(tmp_path / "library.db")
    try:
        wrong, borderline = add_faces(window.db.db_path, tmp_path, [unit(1, 0.9), unit(2, 0.57)])
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        window.on_feedback_received("", wrong, 1)  # a yes about a face far from the person
        window.review_uncertain_matches()
        first = shown["candidates"][0]
        assert first["embedding_id"] == wrong and first["earlier"] == 1
        assert [item["embedding_id"] for item in shown["candidates"][1:]] == [borderline]
        assert window.db.get_feedback_for_reference("reference.jpg") == {wrong: 1}
    finally:
        window.close()


def test_every_face_search_result_can_be_answered(app):
    from PyQt6.QtWidgets import QPushButton
    from limo_project.ui.main_window import ImageTile

    # a close match can still be the wrong person, such as a parent who looks like their child
    confident = ImageTile("C:/p/a.jpg", "a.jpg", "Couple", None, distance=0.40, embedding_id=3)
    assert confident.has_feedback
    assert {button.text() for button in confident.findChildren(QPushButton)} >= {"👍", "👎", "Wrong face…"}
    library = ImageTile("C:/p/b.jpg", "b.jpg", "Couple", None)  # not a face-search result
    assert not library.has_feedback



def test_a_photo_is_shown_once_with_its_best_face():
    from limo_project.engine.gallery import one_match_per_photo

    son = {"file_id": 1, "embedding_id": 10, "distance": 0.30}
    mother = {"file_id": 1, "embedding_id": 11, "distance": 0.40}
    other = {"file_id": 2, "embedding_id": 12, "distance": 0.35}
    assert [item["embedding_id"] for item in one_match_per_photo([son, mother, other])] == [10, 12]
    confirmed_mother = {**mother, "answer": 1, "distance": 0.0}
    assert [item["embedding_id"] for item in one_match_per_photo([son, confirmed_mother])] == [11]


@pytest.fixture
def photo_with_two_faces(app, tmp_path, monkeypatch):
    from limo_project.ui import main_window

    window = main_window.MainWindow(tmp_path / "library.db")
    mother_id, son_id = add_faces(window.db.db_path, tmp_path, [unit(1, 0.4), unit(2, 0.2)])
    with closing(sqlite3.connect(window.db.db_path)) as conn, conn:  # both faces belong to one photo
        conn.execute("UPDATE face_embeddings SET file_id = (SELECT file_id FROM face_embeddings WHERE embedding_id = ?)",
                     (mother_id,))
    path = window.db.get_all_embeddings()[0]["absolute_path"]
    image = np.zeros((100, 200, 3), np.uint8)
    monkeypatch.setattr(main_window, "load_and_downscale_image", lambda p, max_edge: (image, 200, 100))
    monkeypatch.setattr(main_window, "extract_faces_and_embeddings",
                        lambda img: ([(10, 60, 50, 20), (10, 160, 50, 120)], [unit(1, 0.4), unit(2, 0.2)]))
    monkeypatch.setattr(main_window, "face_previews", lambda img, boxes: [b"a", b"b"])
    window.set_face_reference("reference.jpg", np.zeros(128), b"")
    yield window, path, mother_id, son_id, monkeypatch
    window.close()


def test_wrong_face_confirms_the_chosen_face_and_rejects_the_marked_one(photo_with_two_faces):
    from limo_project.ui import main_window

    window, path, mother_id, son_id, monkeypatch = photo_with_two_faces
    asked = []
    monkeypatch.setattr(main_window, "pick_right_face", lambda parent, previews, marked: asked.append(marked) or 1)
    window.on_wrong_face(path, mother_id)
    assert asked == [0]  # the marked face is labelled in the picker
    assert window.db.get_feedback_for_reference("reference.jpg") == {mother_id: 0, son_id: 1}
    boxes = {item["embedding_id"]: item["face_box"] for item in window.db.get_all_embeddings()}
    assert boxes[son_id] == pytest.approx((0.1, 0.8, 0.5, 0.6))


def test_wrong_face_when_the_person_is_not_in_the_photo(photo_with_two_faces):
    from limo_project.ui import main_window

    window, path, mother_id, son_id, monkeypatch = photo_with_two_faces
    monkeypatch.setattr(main_window, "pick_right_face", lambda parent, previews, marked: main_window.NOT_IN_PHOTO)
    window.on_wrong_face(path, mother_id)
    assert window.db.get_feedback_for_reference("reference.jpg") == {mother_id: 0}


def test_wrong_face_with_no_other_face_offers_to_reject_it(photo_with_two_faces):
    from limo_project.ui import main_window

    window, path, mother_id, son_id, monkeypatch = photo_with_two_faces
    monkeypatch.setattr(main_window, "extract_faces_and_embeddings", lambda img: ([(10, 60, 50, 20)], [unit(1, 0.4)]))
    asked = []
    monkeypatch.setattr(main_window.QMessageBox, "question",
                        lambda *args: asked.append(args[2]) or main_window.QMessageBox.StandardButton.Yes)
    window.on_wrong_face(path, mother_id)
    assert "no other face" in asked[0]
    assert window.db.get_feedback_for_reference("reference.jpg") == {mother_id: 0}


def test_selected_photos_can_be_answered_together(app, tmp_path):
    import time
    from limo_project.ui.main_window import MainWindow

    window = MainWindow(tmp_path / "library.db")
    try:
        ids = add_faces(window.db.db_path, tmp_path, [unit(1, 0.30), unit(2, 0.32), unit(3, 0.34)])
        window.set_face_reference("reference.jpg", np.zeros(128), b"")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (window.gallery_thread is not None or len(window.gallery_items) < 3):
            app.processEvents()
            time.sleep(0.01)
        paths = {item["embedding_id"]: item["absolute_path"] for item in window.gallery_items}
        window.selected_files = {paths[ids[0]], paths[ids[1]]}
        window.on_selection_answered(paths[ids[0]], 1)  # right-click inside the selection: both photos
        assert window.db.get_feedback_for_reference("reference.jpg") == {ids[0]: 1, ids[1]: 1}
        assert "2 photos" in window.status_label.text()
        window.on_selection_answered(paths[ids[2]], 0)  # a photo outside the selection: just that one
        assert window.db.get_feedback_for_reference("reference.jpg")[ids[2]] == 0
        deadline = time.monotonic() + 20  # let background work end before the window goes
        while time.monotonic() < deadline and (window.gallery_thread is not None or window.face_box_thread is not None):
            app.processEvents()
            time.sleep(0.01)
    finally:
        window.close()
