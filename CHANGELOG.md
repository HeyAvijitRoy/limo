# Changelog

Every notable change to LIMO, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/). Version dates follow the Git tags; downloads for each version are on [GitHub Releases](https://github.com/HeyAvijitRoy/limo/releases).

## [Unreleased]

## [1.7.3](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.3) - 2026-12-20

### Fixed

- **Library → Reset Library Index** now erases face data from the library database file instead of only marking it as deleted. Earlier versions left the face encodings and thumbnails of cleared photos readable in the file until SQLite reused the space. LIMO now overwrites the data it deletes from the index, such as a photo's entry, its faces, or a saved person, and clearing the cache also compacts the database.

## [1.7.2](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.2) - 2026-12-20

### Changed

- Windows Setup now introduces LIMO and shows a license, warranty, and privacy notice. Setup installs the full MIT license alongside the GPLv3 text and third-party notices.
- The privacy notice explains that photo processing stays on your PC and that choosing **Check for Updates** contacts GitHub.

## [1.7.1](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.1) - 2026-12-19

### Fixed

- **Review matches** now disables **Yes** and **No** when LIMO cannot find the indexed face in an edited or replaced photo. This prevents feedback from being saved for the wrong person. Choose **Skip**, then scan the folder again to refresh the index.

## [1.7.0](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.7.0) - 2026-12-19

There is no 1.6.0: its HEIC and TIFF work ships here together with RAW.

### Added

#### Face search that learns from your answers

Face search used to compare every face with the reference photo and a fixed cut-off. Now each answer you give teaches it about that person, on your PC.

- **Rejected faces count.** A face you reject also hides other photos that look more like it than like the person, so one answer about a lookalike, such as a parent or sibling, clears most of their photos.
- **Matching tunes itself.** After a few answers, yes and no, LIMO sets **Matching** for that person. A setting you choose is kept, and **Use it** applies the one your answers suggest.
- **You can see which face a result is about.** Results mark the matched face with a box, so in a group photo it is clear who a 👍 or 👎 refers to. Each photo appears once, marking its best-matching face. Libraries indexed with earlier versions get their boxes in the background as you browse results.
- **Every result can be answered.** 👍 and 👎 appear on every result, not only uncertain ones: a confident match can still be someone who looks alike.
- **Wrong face…** When the person is in a photo but LIMO marked someone else, pick the right face from the faces LIMO found. LIMO confirms it and rejects the other in one step.
- **Review matches** asks about the faces LIMO is least sure of, one at a time, showing each face close up and boxed in its photo, with undo. It first asks again about earlier answers that look like mistakes, such as a 👍 given to the wrong face in a group photo.
- **Answer many photos at once.** Select face-search results, right-click, and choose **Same person** or **Not them**, for example for a run of burst shots.
- **Mistakes can be fixed.** A face you confirmed reads **Confirmed by you** instead of a 100% match, with **Wrong face…** and **Undo**. **Forget match answers** in the person menu starts over.
- **Matching in plain words.** **Match tolerance** is now **Matching**, from Very strict to Very relaxed, with the number in its tooltip.

Under the hood:

- Faces are found and described by dlib, called directly: the HOG detector (upsampled once), the 5-point landmark model, and the ResNet encoder, which gives each face a 128-dimensional descriptor compared by Euclidean distance. face_recognition is no longer a dependency, and its 68-point model and CNN detector are no longer loaded or shipped.
- Learning is relevance feedback on those descriptors, not reinforcement learning or model training. Confirmed faces are extra positive examples. Rejected faces are negative examples: a face nearer a rejected face than to any positive example is hidden. The per-person cut-off is the one that misclassifies the fewest answered faces, measuring confirmed faces leave-one-out, clamped to 0.35-0.70, after at least three answers of both kinds. Review matches picks unanswered faces within 0.08 of the cut-off (uncertainty sampling), and re-asks confirmed faces farther than the cut-off from every other example, and rejected faces closer than 0.42. See `engine/face_learning.py`.
- Face boxes are stored as fractions of the analysed image in a new nullable `face_box` column (database version 3). Faces indexed before 1.7 get theirs in a helper process that re-detects the photo and takes the face whose descriptor is within 0.15 of the stored one.
- Perceptual hashing is not used for faces: it matches copies of a picture, not people. Similar-photo review uses a 128-bit gradient hash (horizontal and vertical, 8 x 8 each) plus a 4 x 4 colour signature.

#### RAW, HEIC and TIFF photos

- Index and view camera RAW files: DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF and SRW. LIMO reads the JPEG preview the camera embeds in each RAW file, so a RAW photo indexes as fast as a JPEG; RAW files whose preview is too small to find faces in are developed at half size instead. Photo Info shows the RAW format, its full dimensions and the camera details.
- Index and view iPhone HEIC and HEIF photos, Canon HIF photos, and TIFF scans, including 16-bit grayscale scans, which no longer show as plain white.
- HEIC, TIFF and RAW photos work everywhere JPEGs do: the viewer, Compare, Photo Info, Browse Disk, duplicate review, and as the reference photo in Face search.

#### Finding photos

- A **file type** list beside the filename filter shows only JPEG, HEIC, RAW, TIFF, PNG, WebP or BMP photos. It applies to the library, folders, capture months, face-search results and Browse Disk, and saved views remember it.

#### Licenses

- **Help → About → Third-party licenses** lists the open-source components in LIMO, with their license texts.

### Changed

- Updated Pillow to 13.0.0 for security fixes and reduced peak memory use when reading large scans and RAW photos.

- **Find Duplicates** is a button beside **Scan Now** instead of an item buried in the Library menu, and **Support LIMO** sits in the menu bar, apart from Help.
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
