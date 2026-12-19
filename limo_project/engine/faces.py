"""Face detection and 128-d face encodings, calling dlib directly.

This does what face_recognition.face_locations(model="hog") and
face_recognition.face_encodings(model="small") do, but loads only the models
LIMO uses. Importing face_recognition also loads its 68-point landmark model
and CNN detector, which cost about 72 MB of memory in every process that
indexes photos, for nothing.
"""

import importlib.util
import threading
from pathlib import Path

import dlib
import numpy as np

from limo_project.resources import get_resource_path

DETECTOR_UPSAMPLE = 1  # face_recognition's default: finds faces down to about 40 px
SHAPE_MODEL = "shape_predictor_5_face_landmarks.dat"
ENCODER_MODEL = "dlib_face_recognition_resnet_model_v1.dat"

_models = None
_lock = threading.Lock()


def model_path(name):
    """The packaged app carries the models in models/; from source they come from face_recognition_models."""
    bundled = Path(get_resource_path("models", name))
    if bundled.is_file():
        return str(bundled)
    spec = importlib.util.find_spec("face_recognition_models")
    if spec is None or not spec.submodule_search_locations:
        raise FileNotFoundError(f"Face model {name} is missing; install face_recognition_models")
    return str(Path(spec.submodule_search_locations[0]) / "models" / name)


def _load():
    global _models
    with _lock:
        if _models is None:
            _models = (
                dlib.get_frontal_face_detector(),
                dlib.shape_predictor(model_path(SHAPE_MODEL)),
                dlib.face_recognition_model_v1(model_path(ENCODER_MODEL)),
            )
    return _models


def face_locations(img_rgb):
    """Face boxes as (top, right, bottom, left), clipped to the image."""
    detector, _, _ = _load()
    height, width = img_rgb.shape[:2]
    return [
        (max(rect.top(), 0), min(rect.right(), width), min(rect.bottom(), height), max(rect.left(), 0))
        for rect in detector(img_rgb, DETECTOR_UPSAMPLE)
    ]


def face_encodings(img_rgb, locations):
    """One 128-d encoding per face box, in the same order."""
    _, shape_predictor, encoder = _load()
    encodings = []
    for top, right, bottom, left in locations:
        shape = shape_predictor(img_rgb, dlib.rectangle(left, top, right, bottom))
        encodings.append(np.array(encoder.compute_face_descriptor(img_rgb, shape, 1)))
    return encodings
