from threading import Event
from time import monotonic, sleep

from PIL import Image, TiffImagePlugin
from PIL.ExifTags import Base, GPS, IFD
from PyQt6.QtWidgets import QApplication

from limo_project.engine import photo_metadata
from limo_project.ui import photo_info_panel
from limo_project.ui.photo_viewer import PhotoViewer


def make_tagged_photo(path):
    rational = TiffImagePlugin.IFDRational
    exif = Image.Exif()
    exif[Base.Make] = "Example Camera"
    exif[Base.Model] = "Example Camera 24"
    exif[IFD.Exif] = {
        Base.DateTimeOriginal: "2026:11:18 14:35:20",
        Base.OffsetTimeOriginal: "-05:00",
        Base.LensModel: "Example 50mm",
        Base.ExposureTime: rational(1, 125),
        Base.FNumber: rational(28, 10),
        Base.ISOSpeedRatings: 400,
        Base.FocalLength: rational(50),
    }
    exif[IFD.GPSInfo] = {
        GPS.GPSLatitudeRef: "N",
        GPS.GPSLatitude: (rational(40), rational(30), rational(0)),
        GPS.GPSLongitudeRef: "W",
        GPS.GPSLongitude: (rational(73), rational(45), rational(0)),
    }
    Image.new("RGB", (320, 240)).save(path, exif=exif)


def wait_for(app, condition):
    deadline = monotonic() + 10
    while monotonic() < deadline:
        app.processEvents()
        if condition():
            return
        sleep(.01)
    raise AssertionError("Photo information did not reach the expected state")


def test_photo_info_reads_camera_exif_without_opening_the_gps_directory(tmp_path, monkeypatch):
    path = tmp_path / "tagged.jpg"
    make_tagged_photo(path)
    original = path.read_bytes()
    opened = []
    get_ifd = Image.Exif.get_ifd

    def record_ifd(exif, tag):
        opened.append(tag)
        return get_ifd(exif, tag)

    monkeypatch.setattr(Image.Exif, "get_ifd", record_ifd)
    info = photo_metadata.read_photo_info(path)
    assert IFD.GPSInfo not in opened
    assert info.has_location
    assert dict(info.fields) == {
        "File type": "JPEG",
        "Dimensions": "320 x 240 px",
        "Date taken": "2026-11-18 14:35:20 -05:00",
        "Camera": "Example Camera 24",
        "Lens": "Example 50mm",
        "Shutter speed": "1/125 s",
        "Aperture": "f/2.8",
        "ISO": "400",
        "Focal length": "50 mm",
    }
    assert photo_metadata.read_photo_location(path) == "40.500000, -73.750000"
    assert IFD.GPSInfo in opened
    assert path.read_bytes() == original


def test_missing_and_unreadable_metadata_have_safe_fallbacks(tmp_path):
    path = tmp_path / "plain.png"
    Image.new("RGB", (64, 40)).save(path)
    info = photo_metadata.read_photo_info(path)
    assert dict(info.fields) == {"File type": "PNG", "Dimensions": "64 x 40 px"}
    assert not info.has_location
    assert photo_metadata.read_photo_location(path) is None

    path.write_bytes(b"broken image")
    assert not photo_metadata.read_photo_info(path).fields
    assert photo_metadata.read_photo_location(path) is None


def test_viewer_keeps_location_private_and_discards_stale_results(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    tagged = tmp_path / "tagged.jpg"
    plain = tmp_path / "plain.png"
    make_tagged_photo(tagged)
    Image.new("RGB", (64, 40)).save(plain)

    started = Event()
    release = Event()
    open_location = photo_metadata.read_photo_location

    def slow_location(path):
        started.set()
        release.wait(timeout=10)
        return open_location(path)

    monkeypatch.setattr(photo_info_panel, "read_photo_location", slow_location)
    viewer = PhotoViewer(None, [str(tagged), str(plain)], str(tagged))
    viewer.show()
    try:
        panel = viewer.photo_info
        assert not panel.isVisible()
        assert panel.worker is None
        viewer.info_button.click()
        wait_for(app, lambda: panel.location_button.isVisible())
        assert not started.is_set()
        assert panel.coordinates.text() == ""

        panel.location_button.click()
        wait_for(app, started.is_set)
        viewer.move(1)
        release.set()
        wait_for(app, lambda: panel.worker is None and panel.fields.rowCount() == 2)
        assert panel.location_button.isHidden()
        assert panel.coordinates.text() == ""

        viewer.move(-1)
        wait_for(app, lambda: panel.location_button.isVisible())
        panel.location_button.click()
        wait_for(app, lambda: panel.coordinates.text() == "40.500000, -73.750000")
        viewer.info_button.click()
        assert panel.coordinates.text() == ""
        assert panel.isHidden()
    finally:
        release.set()
        viewer.close()
        app.processEvents()
