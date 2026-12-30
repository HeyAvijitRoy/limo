# LIMO User Guide

LIMO is a free, open-source offline photo organizer and face-search app for 64-bit Windows. The current public version is 1.7.3.

## Install or upgrade

Download the [Windows installer](https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/LIMO_Setup-1.7.3.exe) or [standalone executable](https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/LIMO-1.7.3.exe). [SHA-256 checksums](https://github.com/HeyAvijitRoy/limo/releases/download/v1.7.3/SHA256SUMS.txt) are available for both files. Quit LIMO before upgrading a running copy.

Or install with the Windows Package Manager:

```powershell
winget install AvijitRoy.LIMO
```

To upgrade later, quit LIMO and run `winget upgrade AvijitRoy.LIMO`. You can also use **Help → Check for Updates** in LIMO.

## Browse and index a folder

1. Click **Choose Folder**. **Browse Disk** opens immediately while indexing runs.
2. Use **Library** or **Folders** for indexed photos. Filter by filename, sort, or select a category. Ctrl+F focuses the filename filter.
3. Double-click a photo to open the viewer. Press **I** for Photo Info. When embedded coordinates are available, choose **Show location** to reveal them locally.

Supported photo formats include JPEG, PNG, BMP, WebP, TIFF, HEIC and HEIF (including Canon HIF), and camera RAW: DNG, CR2, CR3, NEF, NRW, ARW, RAF, ORF, RW2, PEF and SRW. LIMO uses the camera’s embedded RAW preview. If it’s missing, unsupported, or too small, LIMO generates a half-size preview. The original file stays unchanged. Thumbnails load as you scroll. The file type list beside the filename filter shows only JPEG, HEIC, RAW, TIFF or another type.

## Search by face

Open **Face Search** and choose a reference image. Move **Matching** toward strict or relaxed, and confirm or reject possible matches. LIMO learns from your answers: a rejected face also hides photos that look more like it than like the person, and after a few answers, yes and no, LIMO tunes matching for that person. **Review matches** asks about the faces LIMO is least sure of. Results depend on the reference and how clearly faces are visible. Face search uses the completed local index.

[Read the face-search guide](https://avijitroy.com/limo/face-search/) for screenshots, matching examples, and troubleshooting.

## Stop or resume a scan

The status bar shows scan counts and progress. Pause holds progress, and Stop keeps completed work. Open **Scan Report** for the affected files and reasons, then use **Retry Failed Items** after correcting file access or reconnecting a drive.

## Upgrade after the LIMO 1.0.0 restart bug

LIMO 1.0.0 could lose the index when the packaged app closed. The fix is available in [LIMO 1.4.1](https://github.com/HeyAvijitRoy/limo/releases/tag/v1.4.1). If an old index was already lost, choose your folder once after upgrading. Current releases save completed indexing work and remember the selected folder.

## Local storage and support

The default database is `%LOCALAPPDATA%\LIMO\Library\face_index.db`. LIMO processes photos and face-search data on your PC. See [privacy and local storage](https://avijitroy.com/limo/privacy/) for details.

Close the window to keep LIMO running in the tray by default, or choose **Quit LIMO** to exit. Close behavior, scan interval, and optional Windows sign-in launch are in Settings.

Use the [GitHub issue tracker](https://github.com/HeyAvijitRoy/limo/issues) to report problems. Include the app version, Windows version, and reproduction steps. Remove private paths from any diagnostic text you share.
