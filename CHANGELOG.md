# Changelog

Notable changes to LIMO are recorded here. Version dates follow the Git tags.

## [Unreleased]

## [1.7.0] - 2026-12-19

There is no 1.6.0: its HEIC and TIFF work ships here together with RAW.

### Added

- Index and view camera RAW files: DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF and SRW. LIMO reads the JPEG preview the camera embeds in each RAW file, so a RAW photo indexes as fast as a JPEG; RAW files whose preview is too small to find faces in are developed at half size instead. Photo Info shows the RAW format, its full dimensions and the camera details.
- Index and view iPhone HEIC and HEIF photos, Canon HIF photos, and TIFF scans, including 16-bit grayscale scans, which no longer show as plain white.
- HEIC, TIFF and RAW photos work everywhere JPEGs do: the viewer, Compare, Photo Info, Browse Disk, duplicate review, and as the reference photo in Face search.
- Face search learns from your answers. A rejected face also hides other photos that look more like it than like the person. After a few answers, yes and no, LIMO tunes matching for that person itself; a setting you choose is kept, and **Use it** applies the suggested one.
- Face-search results mark the matched face with a box, so in a group photo it is clear which person a result, and your 👍 or 👎, is about. Libraries indexed with earlier versions get their boxes in the background as you browse results.
- Every face-search result has 👍 and 👎, and **Wrong face…**: when the person is in a photo but LIMO marked someone else, pick the right face and LIMO learns both at once.
- Each photo appears once in face-search results, marking its best-matching face.
- A face you confirmed reads **Confirmed by you** instead of a 100% match, with **Wrong face…** and **Undo** to fix a wrong answer.
- **Review matches** first asks again about earlier answers that look like mistakes, such as a 👍 given to the wrong face in a group photo, then about the faces LIMO is least sure of, one at a time, showing each face close up and boxed in its photo, with undo. **Forget match answers** in the person menu clears them.
- **Help → About → Third-party licenses** lists the open-source components in LIMO, with their license texts.

### Changed

- **Match tolerance** is now **Matching**, described in words from Very strict to Very relaxed, with the number in its tooltip.
- About 77 MB less memory in the app and in each indexing process: LIMO now loads only the face models it uses. Face results are unchanged.
- The Windows download is smaller: it no longer carries OpenCV's video library or unused face models.
- Duplicate review uses less memory on large PNG, WebP, TIFF and HEIC photos: they are shrunk before they are compared, as JPEGs already were.
- Browse Disk reuses thumbnails from the library index and keeps recent ones in memory, so returning to a folder is immediate.
- Similar-photo review no longer reports a camera's RAW+JPEG pair as duplicates.
- Smoother scrolling while LIMO scans: the library keeps photos already shown when it refreshes, instead of rebuilding them every second, and face analysis no longer runs in the window's process, even for a few new photos.

## [1.5.0] - 2026-12-14

### Added

- Save a reference face as a named person and reopen it from Face Search. Choose a specific face in group photos, and rename or remove saved people locally.
- Inspect EXIF details alongside the gallery, resize thumbnails, and see how many photos are selected.
- Compare two selected photos side by side with optional synchronized zoom and panning.
- Group indexed photos by capture month, mark favorites, and reopen saved library filters.
- Review byte-identical copies or visually similar candidates in a folder and open a pair in Compare.
- Added **Help → Check for Updates**. Installed copies can upgrade in place after confirmation when a bundled release key verifies the signed metadata and the installer matches the signed SHA-256 hash. The installer reopens LIMO after a successful update.

## [1.4.1] - 2026-12-11

### Fixed

- Fixed clipped checkmarks in the Windows setup wizard by using native checkbox controls for the desktop shortcut and the final **Launch LIMO** option.

### Changed

- The **Launch LIMO** option is checked by default on the final page. Clear it before choosing **Finish** to close setup without opening the app.

## [1.4.0] - 2026-12-11

### Added

- Added a read-only **Info** panel in the photo viewer with image dimensions, file type, and available EXIF camera settings. Details load on demand. **Show location** reveals embedded GPS coordinates for the current photo.

## [1.3.2] - 2026-12-11

### Fixed

- Replaced the misrendered **Launch LIMO** checkbox on the Windows installer’s final screen with a dedicated button. **Launch LIMO** opens the app and completes setup. **Finish** closes setup. Silent installs skip the launch action.

## [1.3.1] - 2026-12-11

### Added

- Added a collapsible Face Search panel and a **Ctrl+F** shortcut for the filename filter.
- LIMO opens maximized on first launch and remembers the window geometry and Face Search panel visibility.

### Changed

- Moved the gallery count, scan counts, progress, and scan controls into a compact bottom status bar.

## [1.3.0] - 2026-12-11

### Changed

- Replaced gallery pagination with continuous scrolling in the library, indexed folders, Browse Disk, and face-search results. Thumbnails load as needed, and only nearby rows are rendered.
- Extended photo-viewer navigation across the full result set.
- Added version numbers to the downloadable Windows installer and standalone executable filenames. The installed executable keeps the name `LIMO.exe` for shortcuts and launch-at-sign-in settings.

### Fixed

- Confirming or rejecting a face match keeps the current scroll position when results refresh.

## [1.2.0] - 2026-12-11

### Added

- Added **Browse Disk** to browse photos and subfolders directly, with a built-in photo viewer and filename filtering.
- Added persistent **Scan Report** details for unresolved issues, including the affected path, stage, and reason. Reports support filtering, copying selected entries, and retrying failed items.
- Added Settings for close-to-tray behavior, automatic scan intervals, and optional Windows sign-in launch.

### Changed

- New or changed photos can appear in the indexed gallery as soon as their previews are ready, with pending face analysis indicated.
- The window closes to the tray by default. **Quit LIMO** exits, and a second launch brings back the existing window.

### Fixed

- The progress bar shows a percentage after file discovery and stops animating while a scan is paused.

## [1.1.0] - 2026-12-11

### Added

- Restored the selected library folder on startup and added import for existing source-run indexes.
- Added bounded parallel analysis for new and changed photos, paged galleries, and background face-search queries.
- Added production indexing benchmarks and reproducibility tools.

### Fixed

- Fixed loss of the index after exiting the packaged Windows app by moving it out of the temporary extraction directory.
- Made each photo’s completed index update atomic so interrupted scans can reuse completed work and retry unfinished photos.
- Kept indexed results when a library folder is unavailable and distinguished scan failures from unchanged photos.

## [1.0.0] - 2026-06-27

### Added

- Initial Windows release of LIMO, an offline photo organizer with recursive indexing, category and folder browsing, reference-photo face search, match feedback, and manual category overrides.
