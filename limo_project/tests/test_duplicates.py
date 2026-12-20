from shutil import copyfile

from PIL import Image
from PyQt6.QtCore import QItemSelectionModel
from PyQt6.QtWidgets import QApplication

from limo_project.engine.duplicates import find_duplicates
from limo_project.tests.test_gallery_scroll import wait_for
from limo_project.ui.duplicate_review import DuplicateReview


def test_exact_and_visual_duplicate_groups_and_cancellation(tmp_path):
    image = Image.new("RGB", (64, 64))
    image.putdata([(x * 3, y * 3, (x + y) * 2) for y in range(64) for x in range(64)])
    original = tmp_path / "original.png"
    copy = tmp_path / "copy.png"
    reduced = tmp_path / "reduced.jpg"
    image.save(original)
    copyfile(original, copy)
    image.resize((32, 32)).save(reduced, quality=96)
    different = tmp_path / "different.png"
    Image.new("RGB", (64, 64), "navy").save(different)
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"this is not a photo")
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    exact = find_duplicates(str(tmp_path), False, lambda: False, lambda *_: None)
    assert [{photo.path for photo in group} for group in exact.groups] == [{str(original), str(copy)}]
    similar = find_duplicates(str(tmp_path), True, lambda: False, lambda *_: None)
    assert [{photo.path for photo in group} for group in similar.groups] == [{str(original), str(copy), str(reduced)}]
    assert similar.skipped == 1
    assert find_duplicates(str(tmp_path), False, lambda: True, lambda *_: None) is None
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_duplicate_review_opens_a_selected_pair(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    source, copy = (tmp_path / name for name in ("a.jpg", "b.jpg"))
    Image.new("RGB", (30, 30), "purple").save(source)
    copyfile(source, copy)
    opened = []

    class Compare:
        def __init__(self, parent, paths):
            opened.extend(paths)

        def exec(self):
            pass

    monkeypatch.setattr("limo_project.ui.duplicate_review.PhotoCompare", Compare)
    dialog = DuplicateReview(None, str(tmp_path))
    dialog.show()
    try:
        dialog.scan.click()
        wait_for(app, lambda: dialog.worker is None)
        assert dialog.groups.count() == 1
        selection = dialog.table.selectionModel()
        for row in range(2):
            selection.select(dialog.table.model().index(row, 0),
                             QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows)
        assert dialog.compare.isEnabled()
        dialog.compare.click()
        assert opened == [str(source), str(copy)]
    finally:
        dialog.close()
        wait_for(app, lambda: not dialog.isVisible())


def _old_signature(path):
    """visual_signature as it was before formats without draft() were shrunk first."""
    import numpy as np
    from PIL import ImageOps
    with Image.open(path) as original:
        original.draft("RGB", (192, 192))
        image = ImageOps.exif_transpose(original).convert("RGB")
    square = image.resize((9, 9), Image.Resampling.LANCZOS)
    gray = np.asarray(square.convert("L"), dtype=np.int16)
    gradients = np.concatenate(((gray[:8, 1:] - gray[:8, :-1]).ravel(), (gray[1:, :8] - gray[:-1, :8]).ravel()))
    bits = int.from_bytes(np.packbits(gradients > 0).tobytes(), "big")
    color = np.asarray(square.resize((4, 4), Image.Resampling.BOX), dtype=np.float32)
    return bits, color, image.width / image.height


def _scene(width, height):
    import numpy as np
    y, x = np.mgrid[0:height, 0:width]
    pixels = np.dstack([(x * 255 // width), (y * 255 // height), ((x * y) % 251)]).astype("uint8")
    return Image.fromarray(pixels)


def test_jpeg_signatures_are_unchanged_by_the_shrink_first_path(tmp_path):
    import numpy as np
    from limo_project.engine.duplicates import visual_signature

    path = tmp_path / "large.jpg"
    _scene(4000, 3000).save(path, quality=92)

    with path.open("rb") as source:
        bits, color, ratio = visual_signature(source)
    old_bits, old_color, old_ratio = _old_signature(path)

    assert bits == old_bits and ratio == old_ratio
    assert np.array_equal(color, old_color)


def test_large_photos_without_draft_are_shrunk_and_keep_their_signature(tmp_path):
    import numpy as np
    from limo_project.engine.duplicates import visual_signature

    path = tmp_path / "large.png"
    _scene(3000, 2000).save(path)

    with path.open("rb") as source:
        bits, color, ratio = visual_signature(source)
    old_bits, old_color, old_ratio = _old_signature(path)

    assert bin(bits ^ old_bits).count("1") <= 4, "at most 4 of 128 gradient bits may differ"
    assert np.abs(color - old_color).max() < 3
    assert ratio == old_ratio
