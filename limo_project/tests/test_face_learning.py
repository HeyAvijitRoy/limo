import numpy as np

from limo_project.engine.face_learning import (
    DEFAULT_TOLERANCE,
    doubtful_answers,
    learned_tolerance,
    nearest_distances,
    review_candidates,
    score_faces,
)
from limo_project.engine.vision_core import search_similar_faces


def unit(index):
    vector = np.zeros(128)
    vector[index] = 1.0
    return vector


REFERENCE = np.zeros(128)


def face(embedding_id, vector):
    return {"embedding_id": embedding_id, "file_id": embedding_id, "embedding": vector,
            "absolute_path": f"C:/photos/{embedding_id}.jpg", "file_name": f"{embedding_id}.jpg",
            "category_label": "Portrait", "thumbnail_blob": None}


def lookalike_library():
    """The person near the reference, and a lookalike whose photos sit together 0.5 away."""
    person = [face(i, 0.30 * unit(i)) for i in range(1, 4)]
    lookalike_centre = 0.50 * unit(10)
    lookalike = [face(i, lookalike_centre + 0.05 * unit(i)) for i in range(20, 25)]
    return person, lookalike


def ids(matches):
    return {item["embedding_id"] for item in matches}


def test_nearest_distances_matches_a_direct_calculation():
    rng = np.random.default_rng(1)
    vectors, templates = rng.normal(size=(700, 128)), rng.normal(size=(40, 128))
    direct = np.linalg.norm(vectors[:, None] - templates[None], axis=2).min(axis=1)
    assert np.allclose(nearest_distances(vectors, templates), direct)


def test_one_rejection_hides_the_lookalikes_other_photos():
    person, lookalike = lookalike_library()
    library = person + lookalike
    before = search_similar_faces(REFERENCE, library, {}, tolerance=DEFAULT_TOLERANCE)
    assert ids(lookalike) <= ids(before)

    after = search_similar_faces(REFERENCE, library, {20: 0}, tolerance=DEFAULT_TOLERANCE)
    assert ids(after) == ids(person)


def test_a_confirmed_face_is_never_hidden_by_a_rejected_one():
    person, lookalike = lookalike_library()
    feedback = {20: 0, 21: 1}  # the user says one of the lookalike group really is the person
    matches = search_similar_faces(REFERENCE, person + lookalike, feedback, tolerance=DEFAULT_TOLERANCE)
    assert 21 in ids(matches)
    assert 20 not in ids(matches)


def test_score_faces_measures_against_the_reference_and_confirmed_faces():
    library = [face(1, 0.6 * unit(1)), face(2, 0.6 * unit(1) + 0.1 * unit(2))]
    distance, hidden = score_faces(REFERENCE, library, {1: 1})
    assert np.isclose(distance[1], 0.1)
    assert not hidden.any()


def test_no_tolerance_is_learned_from_too_few_or_one_sided_answers():
    person, lookalike = lookalike_library()
    assert learned_tolerance(REFERENCE, person[:1] + lookalike[:1], {1: 1, 20: 0}) is None
    assert learned_tolerance(REFERENCE, person, {1: 1, 2: 1, 3: 1}) is None


def test_the_learned_tolerance_separates_yes_from_no():
    # this person's photos vary more than usual (0.6 away), and a sibling sits 0.75 away
    labelled = [face(1, 0.60 * unit(1)), face(2, 0.62 * unit(2)),
                face(3, 0.75 * unit(3)), face(4, 0.78 * unit(4))]
    feedback = {1: 1, 2: 1, 3: 0, 4: 0}
    tolerance = learned_tolerance(REFERENCE, labelled, feedback)
    assert tolerance is not None
    assert 0.62 < tolerance < 0.70


def test_the_learned_tolerance_tightens_for_a_close_lookalike():
    labelled = [face(1, 0.25 * unit(1)), face(2, 0.30 * unit(2)), face(3, 0.45 * unit(3))]
    tolerance = learned_tolerance(REFERENCE, labelled, {1: 1, 2: 1, 3: 0})
    assert tolerance is not None
    assert 0.35 <= tolerance < 0.45


def test_the_learned_tolerance_stays_in_a_sane_range():
    labelled = [face(1, 0.05 * unit(1)), face(2, 0.06 * unit(2)), face(3, 0.10 * unit(3))]
    assert learned_tolerance(REFERENCE, labelled, {1: 1, 2: 1, 3: 0}) == 0.35


def test_review_asks_about_the_faces_nearest_the_cut_off():
    library = [face(1, 0.20 * unit(1)), face(2, 0.53 * unit(2)), face(3, 0.58 * unit(3)),
               face(4, 0.61 * unit(4)), face(5, 0.90 * unit(5)), face(6, 0.56 * unit(6))]
    picks = review_candidates(REFERENCE, library, {6: 1}, tolerance=0.55)
    assert [item["embedding_id"] for item in picks] == [2, 3, 4]
    assert "thumbnail_blob" not in picks[0]
    assert picks[0]["distance"] < picks[1]["distance"]



def test_doubtful_answers_find_a_wrong_yes_and_a_wrong_no():
    labelled = [face(1, 0.30 * unit(1)), face(2, 0.32 * unit(2)),  # the person, confirmed
                face(3, 0.90 * unit(3)),  # confirmed, but nothing like the person: probably the wrong face
                face(4, 0.25 * unit(4)),  # rejected, but very like the person: probably the wrong face
                face(5, 0.80 * unit(5))]  # rejected, and rightly so
    feedback = {1: 1, 2: 1, 3: 1, 4: 0, 5: 0}
    doubts = doubtful_answers(REFERENCE, labelled, feedback, DEFAULT_TOLERANCE)
    assert [(item["embedding_id"], item["earlier"]) for item in doubts] == [(3, 1), (4, 0)]
    assert doubtful_answers(REFERENCE, labelled[:2], {1: 1, 2: 1}, DEFAULT_TOLERANCE) == []
