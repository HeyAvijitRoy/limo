"""Query gallery results and read thumbnails on demand."""

import os
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

from PIL import Image
from io import BytesIO
from collections import Counter

from limo_project.engine.image_io import has_extension, is_image_name, open_image, to_rgb
from limo_project.engine.indexing import path_key
from limo_project.engine.vision_core import search_similar_faces

PAGE_SIZE = 60


@dataclass
class GalleryPage:
    items: list
    total: int
    page: int
    folder_view: bool = False
    disk_view: bool = False
    month_view: bool = False


@dataclass(frozen=True)
class LibraryFilters:
    favorites: bool = False
    by_month: bool = False
    month: str | None = None


def one_match_per_photo(matches):
    """Keep each photo once, with its best face: a face the user confirmed, otherwise the closest.

    Results are per face, so a photo with two faces like the person (a mother and her son) showed
    twice, each tile marking a different face.
    """
    best = {}
    for item in matches:
        key = item.get("file_id", item.get("absolute_path"))
        rank = (item.get("answer") != 1, item["distance"])
        if key not in best or rank < best[key][0]:
            best[key] = (rank, item)
    return sorted((item for _, item in best.values()), key=lambda item: (item.get("answer") != 1, item["distance"]))


def get_gallery_page(db, category, folder_view, folder, order, page, reference, reference_path, tolerance,
                     filename="", disk_directory=None, filters=LibraryFilters(), file_types=(), *,
                     cancelled=lambda: False, month_progress=lambda *_: None):
    """file_types: extensions to show, such as (".jpg", ".jpeg"); empty shows every type."""
    metadata_only = page is None
    if disk_directory is not None:
        return get_disk_page(disk_directory, filename, order, page, file_types)
    custom_filter = filters.favorites or filters.by_month
    if reference is None and not custom_filter and not (folder_view and folder is None):
        items, total, page = db.get_gallery_page(category, folder, order, page, PAGE_SIZE, filename, file_types)
        return GalleryPage(items, total, page)

    if reference is None and not custom_filter:
        folders = db.get_gallery_folders(category, filename, file_types)
    else:
        if reference is None:
            matches, _, _ = db.get_gallery_page(category, folder, order, None, PAGE_SIZE, filename, file_types)
        else:
            embeddings = db.get_all_embeddings(include_thumbnails=False)
            feedback = db.get_feedback_for_reference(reference_path)
            matches = search_similar_faces(reference, embeddings, feedback, tolerance)
            matches = one_match_per_photo(matches)
            if filename:
                matches = [item for item in matches if filename.casefold() in item["file_name"].casefold()]
            matches = [item for item in matches if has_extension(item["file_name"], file_types)]
            if category.lower() != "all":
                matches = [item for item in matches if item["category_label"] == category]
            if folder is not None:
                matches = [item for item in matches if os.path.dirname(item["absolute_path"]) == folder]
            if order in (2, 3):
                matches.sort(key=lambda item: item["file_name"].lower(), reverse=order == 3)
        if filters.favorites:
            favorites = db.get_favorites()
            matches = [item for item in matches if item["absolute_path"] in favorites]
        if filters.by_month:
            months = db.get_capture_months((item["absolute_path"] for item in matches), cancelled, month_progress)
            if filters.month is None:
                grouped = Counter(months.get(item["absolute_path"], "") for item in matches)
                items, total, page = slice_page(sorted(grouped.items(), reverse=True), page)
                return GalleryPage(items, total, page, month_view=True)
            matches = [item for item in matches if months.get(item["absolute_path"], "") == filters.month]
        if filters.by_month or not folder_view or folder is not None:
            items, total, page = slice_page(matches, page)
            if not metadata_only:
                thumbnails = db.get_thumbnails(item["file_id"] for item in items)
                for item in items:
                    item["thumbnail_blob"] = thumbnails.get(item["file_id"])
            return GalleryPage(items, total, page)

        folders = {}
        for item in matches:
            parent = os.path.dirname(item["absolute_path"])
            folders[parent] = folders.get(parent, 0) + 1

    folders = sorted(
        folders.items(),
        key=lambda entry: (os.path.basename(entry[0]).lower(), entry[0]),
        reverse=order in (0, 3),
    )
    items, total, page = slice_page(folders, page)
    return GalleryPage(items, total, page, folder_view=True)


def slice_page(items, page):
    total = len(items)
    if page is None:
        return items, total, 0
    page = min(page, max(0, (total - 1) // PAGE_SIZE))
    start = page * PAGE_SIZE
    return items[start:start + PAGE_SIZE], total, page


def get_disk_page(directory, filename, order, page, file_types=()):
    entries = []
    needle = filename.casefold()
    with os.scandir(directory) as listing:
        for entry in listing:
            try:
                folder = entry.is_dir(follow_symlinks=False) and not os.path.isjunction(entry.path)
                image = is_image_name(entry.name) and has_extension(entry.name, file_types) and entry.is_file()
                if folder or (image and needle in entry.name.casefold()):
                    entries.append({
                        "absolute_path": entry.path, "file_name": entry.name, "is_folder": folder,
                        "date_modified": entry.stat().st_mtime, "category_label": "On disk",
                    })
            except OSError:
                continue
    order_key = "date_modified" if order in (0, 1) else "file_name"
    if order_key == "file_name":
        entries.sort(key=lambda item: item["file_name"].casefold(), reverse=order == 3)
    else:
        entries.sort(key=lambda item: (item["date_modified"], item["file_name"].casefold()), reverse=order == 0)
    entries.sort(key=lambda item: not item["is_folder"])
    items, total, page = slice_page(entries, page)
    return GalleryPage(items, total, page, disk_view=True)


class ThumbnailCache:
    """Browse Disk thumbnails made this session, kept in memory up to a byte budget.

    Entries are keyed by path, size and modification time, so an edited photo is decoded
    again. The least recently used thumbnails are dropped first.
    """

    def __init__(self, budget_bytes):
        self.budget = budget_bytes
        self.used = 0
        self._items = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            data = self._items.get(key)
            if data is not None:
                self._items.move_to_end(key)
            return data

    def put(self, key, data):
        if len(data) > self.budget:
            return
        with self._lock:
            old = self._items.pop(key, None)
            self.used -= len(old) if old else 0
            self._items[key] = data
            self.used += len(data)
            while self.used > self.budget:
                _, dropped = self._items.popitem(last=False)
                self.used -= len(dropped)


# about 2,000 thumbnails; each is a small JPEG of roughly 10-20 KB
session_thumbnails = ThumbnailCache(32 * 1024 * 1024)


def disk_thumbnail(path, indexed=None, cache=session_thumbnails):
    """A Browse Disk thumbnail, made as cheaply as possible.

    1. The thumbnail stored by indexing, when the photo has not changed since (no decoding).
    2. A thumbnail made earlier this session.
    3. Otherwise the photo is decoded, and the result is kept for this session.

    ``indexed`` is ``DatabaseManager.get_indexed_thumbnails`` for the requested paths.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = path_key(path)
    stored = (indexed or {}).get(key)
    if stored and stored[0] == stat.st_size and stored[1] == stat.st_mtime_ns and stored[2]:
        return stored[2]
    revision = (key, stat.st_size, stat.st_mtime_ns)
    cached = cache.get(revision)
    if cached is not None:
        return cached
    thumbnail = read_disk_thumbnail(path)
    if thumbnail:
        cache.put(revision, thumbnail)
    return thumbnail


def read_disk_thumbnail(path):
    try:
        with open_image(path) as image, BytesIO() as buffer:
            image.draft("RGB", (256, 256))
            image.thumbnail((200, 200))
            to_rgb(image).save(buffer, "JPEG", quality=80)
            return buffer.getvalue()
    except (OSError, ValueError, Image.DecompressionBombError):
        return None
