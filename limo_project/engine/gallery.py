"""Read one gallery page without loading the entire thumbnail collection."""

import os
from dataclasses import dataclass

from limo_project.engine.vision_core import search_similar_faces

PAGE_SIZE = 60


@dataclass
class GalleryPage:
    items: list
    total: int
    page: int
    folder_view: bool = False


def get_gallery_page(db, category, folder_view, folder, order, page, reference, reference_path, tolerance):
    if reference is None and not (folder_view and folder is None):
        items, total, page = db.get_gallery_page(category, folder, order, page, PAGE_SIZE)
        return GalleryPage(items, total, page)

    if reference is None:
        folders = db.get_gallery_folders(category)
    else:
        embeddings = db.get_all_embeddings(include_thumbnails=False)
        feedback = db.get_feedback_for_reference(reference_path)
        matches = search_similar_faces(reference, embeddings, feedback, tolerance)
        if category.lower() != "all":
            matches = [item for item in matches if item["category_label"] == category]
        if not folder_view or folder is not None:
            if folder is not None:
                matches = [item for item in matches if os.path.dirname(item["absolute_path"]) == folder]
            if order in (2, 3):
                matches.sort(key=lambda item: item["file_name"].lower(), reverse=order == 3)
            items, total, page = slice_page(matches, page)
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
    page = min(page, max(0, (total - 1) // PAGE_SIZE))
    start = page * PAGE_SIZE
    return items[start:start + PAGE_SIZE], total, page
