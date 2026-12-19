"""Find candidate duplicate photos without modifying the library or its files."""

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from limo_project.engine.image_io import WIDE_GRAYSCALE_MODES, is_raw_name, open_image, to_rgb
from limo_project.engine.vision_core import scan_image_entries


@dataclass(frozen=True)
class PhotoFile:
    path: str
    size: int
    modified: int


@dataclass
class DuplicateReport:
    groups: list
    checked: int = 0
    skipped: int = 0
    first_issue: str = ""

    def record_issue(self, path, error):
        self.skipped += 1
        if not self.first_issue:
            self.first_issue = f"{path}\n{error}"


def find_duplicates(directory, similar, cancelled, progress):
    report = DuplicateReport([])
    photos = []
    for entry in scan_image_entries(directory, on_error=lambda exc: report.record_issue(exc.filename, exc.strerror)):
        if cancelled():
            return None
        try:
            if entry.is_symlink():
                continue
            stat = entry.stat(follow_symlinks=False)
            if stat.st_size:
                photos.append(PhotoFile(entry.path, stat.st_size, stat.st_mtime_ns))
        except OSError as exc:
            report.record_issue(entry.path, exc)
    photos.sort(key=lambda photo: (photo.path.casefold(), photo.path))
    if similar:
        report.groups = similar_groups(photos, report, cancelled, progress)
    else:
        report.groups = exact_groups(photos, report, cancelled, progress)
    return None if cancelled() else report


def inspect_file(photo, fingerprint):
    with Path(photo.path).open("rb") as source:
        before = os.fstat(source.fileno())
        if (before.st_size, before.st_mtime_ns) != (photo.size, photo.modified):
            raise OSError("The photo changed while it was being scanned.")
        value = fingerprint(source)
        after = os.stat(photo.path)
        if ((before.st_dev, before.st_ino, photo.size, photo.modified)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)):
            raise OSError("The photo changed while it was being scanned.")
    return value


def exact_groups(photos, report, cancelled, progress):
    sizes = defaultdict(list)
    for photo in photos:
        sizes[photo.size].append(photo)
    candidates = [photo for group in sizes.values() if len(group) > 1 for photo in group]

    def digest(source):
        result = hashlib.sha256()
        while not cancelled():
            chunk = source.read(1024 * 1024)
            if not chunk:
                return result.digest()
            result.update(chunk)
        return None

    groups = defaultdict(list)
    report.checked = len(photos) - len(candidates)
    progress(report.checked, len(photos))
    for photo in candidates:
        if cancelled():
            break
        try:
            key = inspect_file(photo, digest)
            if key is not None:
                groups[(photo.size, key)].append(photo)
        except OSError as exc:
            report.record_issue(photo.path, exc)
        report.checked += 1
        if report.checked % 25 == 0 or report.checked == len(photos):
            progress(report.checked, len(photos))
    return sorted((group for group in groups.values() if len(group) > 1), key=lambda group: group[0].path.casefold())


_SIGNATURE_SOURCE_EDGE = 768


def visual_signature(source):
    with open_image(source) as original:
        # JPEG decodes at reduced size through draft(). Formats without it, such as HEIC and PNG,
        # are shrunk first, so a full-size copy is never made just for a 9 x 9 signature.
        if original.draft("RGB", (192, 192)) is None and max(original.size) > _SIGNATURE_SOURCE_EDGE:
            if original.mode in WIDE_GRAYSCALE_MODES:
                original = to_rgb(original)  # 16-bit scans: Pillow cannot BOX-shrink them, so scale to 8 bits first
            original.thumbnail((_SIGNATURE_SOURCE_EDGE, _SIGNATURE_SOURCE_EDGE), Image.Resampling.BOX)
        image = to_rgb(original)
    square = image.resize((9, 9), Image.Resampling.LANCZOS)
    gray = np.asarray(square.convert("L"), dtype=np.int16)
    gradients = np.concatenate(((gray[:8, 1:] - gray[:8, :-1]).ravel(),
                                (gray[1:, :8] - gray[:-1, :8]).ravel()))
    bits = int.from_bytes(np.packbits(gradients > 0).tobytes(), "big")
    color = np.asarray(square.resize((4, 4), Image.Resampling.BOX), dtype=np.float32)
    return bits, color, image.width / image.height


def similar_groups(photos, report, cancelled, progress):
    buckets = defaultdict(list)
    signatures = []
    groups = []
    for index, photo in enumerate(photos, 1):
        if cancelled():
            break
        try:
            signature = inspect_file(photo, visual_signature)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            report.record_issue(photo.path, exc)
        else:
            bits, color, ratio = signature
            # With at most seven differing bits, one of the eight 16-bit blocks must match.
            blocks = [(part, (bits >> (part * 16)) & 0xffff) for part in range(8)]
            candidates = sorted({other for block in blocks for other in buckets[block]})
            match = next((other for other in candidates if matches_signature(bits, color, ratio, signatures[other])), None)
            if match is None:
                for block in blocks:
                    buckets[block].append(len(groups))
                signatures.append(signature)
                groups.append([photo])
            else:
                groups[match].append(photo)
        report.checked = index
        if index % 25 == 0 or index == len(photos):
            progress(index, len(photos))
    return [group for group in groups if len(group) > 1 and not is_raw_pair(group)]


def is_raw_pair(group):
    """A camera's RAW+JPEG of one shot: same folder and name, one of them RAW. Not a duplicate."""
    shots = {os.path.splitext(os.path.normcase(photo.path))[0] for photo in group}
    return len(shots) == 1 and any(is_raw_name(photo.path) for photo in group)


def matches_signature(bits, color, ratio, reference):
    other_bits, other_color, other_ratio = reference
    return (abs(ratio / other_ratio - 1) <= .06 and (bits ^ other_bits).bit_count() <= 7
            and np.abs(color - other_color).mean() <= 12)
