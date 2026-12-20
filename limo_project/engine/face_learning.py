"""Learning from the user's answers about face matches.

Three things, all local and cheap:

1. Rejected faces count. A face that is closer to a face the user rejected
   than to the reference or any confirmed face is hidden, so one "no" on a
   lookalike removes most of that lookalike's photos, not just one.
2. Each person gets their own match tolerance, learned from the answers:
   the cut-off that best separates the confirmed faces from the rejected ones.
3. The faces worth asking about are the ones nearest that cut-off, where the
   answer changes the most.
"""

import numpy as np

DEFAULT_TOLERANCE = 0.55
MIN_ANSWERS = 3  # and at least one yes and one no
TOLERANCE_RANGE = (0.35, 0.70)
REVIEW_BAND = 0.08


def nearest_distances(vectors, templates):
    """Distance from each vector to its nearest template, in bounded memory."""
    vectors = np.asarray(vectors, dtype=np.float64).reshape(-1, 128)
    templates = np.asarray(templates, dtype=np.float64).reshape(-1, 128)
    nearest = np.full(len(vectors), np.inf)
    if not len(vectors) or not len(templates):
        return nearest
    for start in range(0, len(vectors), 512):
        batch = vectors[start:start + 512]
        out = nearest[start:start + 512]
        for offset in range(0, len(templates), 32):
            diff = batch[:, np.newaxis, :] - templates[np.newaxis, offset:offset + 32, :]
            np.minimum(out, np.linalg.norm(diff, axis=2).min(axis=1), out=out)
    return nearest


def answers(embeddings, feedback):
    """The confirmed and rejected encodings among the given faces."""
    confirmed = [item["embedding"] for item in embeddings if feedback.get(item.get("embedding_id")) == 1]
    rejected = [item["embedding"] for item in embeddings if feedback.get(item.get("embedding_id")) == 0]
    return confirmed, rejected


def score_faces(reference, embeddings, feedback):
    """For every face: its distance to the person, and whether a rejected face is closer.

    The person is the reference face plus every face the user confirmed.
    """
    confirmed, rejected = answers(embeddings, feedback)
    vectors = [item["embedding"] for item in embeddings]
    distance = nearest_distances(vectors, [reference, *confirmed])
    rejected_distance = nearest_distances(vectors, rejected)
    return distance, rejected_distance < distance


def learned_tolerance(reference, labelled, feedback):
    """The tolerance that best separates confirmed from rejected faces, or None if there are too few answers.

    labelled: the faces the user answered about, as dicts with embedding_id and embedding.
    Each confirmed face is measured against the reference and the other confirmed faces,
    which is how far it was from what LIMO knew before the answer.
    """
    confirmed = [item for item in labelled if feedback.get(item.get("embedding_id")) == 1]
    rejected = [item for item in labelled if feedback.get(item.get("embedding_id")) == 0]
    if len(confirmed) + len(rejected) < MIN_ANSWERS or not confirmed or not rejected:
        return None

    yes = []
    for index, item in enumerate(confirmed):
        others = [reference] + [other["embedding"] for i, other in enumerate(confirmed) if i != index]
        yes.append(float(nearest_distances([item["embedding"]], others)[0]))
    no = [float(d) for d in nearest_distances([item["embedding"] for item in rejected],
                                              [reference] + [item["embedding"] for item in confirmed])]

    values = sorted(set(yes + no))
    cuts = [values[0] - 0.01] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 0.01]

    def errors(cut):
        return sum(d > cut for d in yes) + sum(d <= cut for d in no)

    best = min(cuts, key=lambda cut: (errors(cut), abs(cut - DEFAULT_TOLERANCE)))
    low, high = TOLERANCE_RANGE
    return round(min(high, max(low, best)), 2)


def review_candidates(reference, embeddings, feedback, tolerance, limit=20):
    """Unanswered faces nearest the cut-off, most uncertain first."""
    if not embeddings:
        return []
    distance, hidden = score_faces(reference, embeddings, feedback)
    picks = []
    for index, item in enumerate(embeddings):
        if item.get("embedding_id") in feedback or hidden[index]:
            continue
        gap = abs(distance[index] - tolerance)
        if gap <= REVIEW_BAND:
            picks.append((gap, index))
    picks.sort()
    result = []
    for _, index in picks[:limit]:
        item = {key: value for key, value in embeddings[index].items() if key != "thumbnail_blob"}
        item["distance"] = float(distance[index])
        result.append(item)
    return result


# dlib puts photos of the same person about 0.3-0.45 apart; a rejected face this close is probably them
REJECTED_BUT_CLOSE = 0.42


def doubtful_answers(reference, labelled, feedback, tolerance):
    """Earlier answers that look like mistakes, most doubtful first, to ask about again.

    A confirmed face far from the reference and every other confirmed face, or a rejected face
    very close to them, usually means the answer was about a different face than the user thought,
    as happens with group photos. Returns copies of the labelled items with "earlier" (the answer
    given) and "distance" added.
    """
    confirmed = [item for item in labelled if feedback.get(item["embedding_id"]) == 1]
    rejected = [item for item in labelled if feedback.get(item["embedding_id"]) == 0]
    doubts = []
    trusted = [reference]
    for index, item in enumerate(confirmed):
        others = [reference] + [other["embedding"] for i, other in enumerate(confirmed) if i != index]
        distance = float(nearest_distances([item["embedding"]], others)[0])
        if distance > tolerance:
            doubts.append((distance - tolerance, item, 1, distance))
        else:
            trusted.append(item["embedding"])
    limit = min(REJECTED_BUT_CLOSE, tolerance - REVIEW_BAND)
    for item, distance in zip(rejected, nearest_distances([item["embedding"] for item in rejected], trusted)):
        if distance < limit:
            doubts.append((limit - float(distance), item, 0, float(distance)))
    doubts.sort(key=lambda doubt: -doubt[0])
    return [{**item, "earlier": earlier, "distance": distance} for _, item, earlier, distance in doubts]
