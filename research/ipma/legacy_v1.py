"""LIMO v1.0.0 face search, vendored verbatim for the RQ2 ablation (model M1).

Source: tag v1.0.0, limo_project/engine/vision_core.py, function search_similar_faces.
Confirmed faces join the reference as templates; a rejected face is excluded itself, nothing more.
Only this docstring and the import were added; the function body is unchanged.
"""

import numpy as np


def search_similar_faces(ref_embedding, db_embeddings, feedbacks=None, tolerance=0.55):
    """
    Performs vectorized similarity search using Euclidean Distance with online feedback learning.
    ref_embedding: numpy array of shape (128,)
    db_embeddings: list of dicts with keys: 'embedding_id', 'file_id', 'embedding', 'absolute_path', 'file_name', 'category_label', 'thumbnail_blob'
    feedbacks: dict mapping target_embedding_id (int) -> is_match (1 for 👍, 0 for 👎)
    tolerance: maximum distance threshold
    
    Returns: list of matched dict records sorted by confidence (closest distance first).
    """
    if not db_embeddings or ref_embedding is None:
        return []
        
    if feedbacks is None:
        feedbacks = {}

    # Multi-Reference Template Expansion:
    # Include the original reference + any verified positive face embeddings
    templates = [ref_embedding]
    for item in db_embeddings:
        emb_id = item.get("embedding_id")
        if emb_id in feedbacks and feedbacks[emb_id] == 1:
            templates.append(item["embedding"])

    # Stack templates into (M, 128)
    templates_matrix = np.vstack(templates)
    
    # Stack stored embeddings into (N, 128)
    embeddings_matrix = np.vstack([item["embedding"] for item in db_embeddings])
    
    # Compute Euclidean distance using broadcasting:
    # (N, 1, 128) - (1, M, 128) -> (N, M, 128) -> norm on axis 2 -> (N, M) -> min on axis 1 -> (N,)
    diff = embeddings_matrix[:, np.newaxis, :] - templates_matrix[np.newaxis, :, :]
    distances = np.linalg.norm(diff, axis=2)
    min_distances = np.min(distances, axis=1)
    
    matches = []
    for i, distance in enumerate(min_distances):
        item = db_embeddings[i].copy()
        emb_id = item.get("embedding_id")
        
        # Blacklist exclusion: If user marked as not-a-match (👎), omit entirely
        if emb_id in feedbacks and feedbacks[emb_id] == 0:
            continue
            
        is_explicit_positive = (emb_id in feedbacks and feedbacks[emb_id] == 1)
        
        if distance <= tolerance or is_explicit_positive:
            item["distance"] = float(distance)
            item["confidence"] = float(max(0.0, 1.0 - distance))
            item.pop("embedding", None)
            matches.append(item)
            
    matches.sort(key=lambda x: x["distance"])
    return matches
