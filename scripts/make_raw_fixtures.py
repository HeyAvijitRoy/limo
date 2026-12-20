"""Write the tiny RAW test file in limo_project/tests/fixtures/raw/.

Real RAW samples are 13-30 MB, so the tests use a 64 x 48 linear DNG that LibRaw reads and
develops: the left half red, the right half blue, stored with orientation 6 (turn 90 degrees
clockwise), and no embedded preview. Run with the project's Python; it needs Pillow and rawpy.
"""

import struct
from pathlib import Path

import numpy as np
from PIL import Image, TiffImagePlugin

OUT = Path(__file__).resolve().parents[1] / "limo_project" / "tests" / "fixtures" / "raw"
LINEAR_RAW = 34892  # TIFF PhotometricInterpretation for demosaiced DNG data


def write_linear_dng(path):
    pixels = np.zeros((48, 64, 3), np.uint8)
    pixels[:, :32] = (200, 40, 40)
    pixels[:, 32:] = (40, 40, 200)
    tags = TiffImagePlugin.ImageFileDirectory_v2()
    tags[50706] = b"\x01\x04\x00\x00"  # DNGVersion 1.4
    tags.tagtype[50706] = 1
    tags[50707] = b"\x01\x01\x00\x00"  # DNGBackwardVersion 1.1
    tags.tagtype[50707] = 1
    tags[50708] = "LIMO test camera"  # UniqueCameraModel
    tags[271] = "LIMO"
    tags[272] = "Test camera"
    tags[274] = 6
    tags[50721] = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)  # ColorMatrix1
    tags.tagtype[50721] = 10
    tags[50717] = 255  # WhiteLevel
    Image.fromarray(pixels).save(path, format="TIFF", tiffinfo=tags)

    # Pillow writes RGB photometric; a DNG with demosaiced data says LinearRaw
    data = bytearray(path.read_bytes())
    order = "<" if data[:2] == b"II" else ">"
    ifd = struct.unpack(order + "I", data[4:8])[0]
    for index in range(struct.unpack(order + "H", data[ifd:ifd + 2])[0]):
        entry = ifd + 2 + 12 * index
        if struct.unpack(order + "H", data[entry:entry + 2])[0] == 262:
            data[entry + 8:entry + 10] = struct.pack(order + "H", LINEAR_RAW)
    path.write_bytes(bytes(data))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    write_linear_dng(OUT / "linear_rotated.dng")
    print("wrote", OUT / "linear_rotated.dng")
