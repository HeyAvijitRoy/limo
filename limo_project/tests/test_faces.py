import subprocess
import sys
from pathlib import Path

import numpy as np

from limo_project.engine import faces

ENGINE = Path(__file__).resolve().parents[1]


def test_the_models_limo_uses_are_found():
    for name in (faces.SHAPE_MODEL, faces.ENCODER_MODEL):
        assert Path(faces.model_path(name)).is_file()


def test_a_blank_image_has_no_faces():
    blank = np.full((200, 300, 3), 128, dtype=np.uint8)
    assert faces.face_locations(blank) == []
    assert faces.face_encodings(blank, []) == []


def test_indexing_does_not_load_face_recognition():
    # face_recognition loads a 100 MB landmark model LIMO never uses, in every worker process
    code = ("import sys, numpy as np; from limo_project.engine import vision_core; "
            "vision_core.extract_faces_and_embeddings(np.zeros((64, 64, 3), np.uint8), strict=True); "
            "print('face_recognition' in sys.modules)")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=ENGINE.parent, check=True)
    assert result.stdout.strip() == "False"


def test_no_module_imports_face_recognition():
    offenders = [str(path) for path in ENGINE.rglob("*.py")
                 if "tests" not in path.parts
                 and any(line.strip().startswith(("import face_recognition", "from face_recognition "))
                         for line in path.read_text(encoding="utf-8").splitlines())]
    assert offenders == []
