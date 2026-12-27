# Batch Image Resizer (224x224)

A Python 3.10+ terminal UI (TUI) app that batch-resizes images to **exactly 224x224** PNGs using Pillow and Textual.

## Features

- TUI for input/output paths, resize mode, output name pattern, and overwrite toggle
- Recursive scan for: `jpg, jpeg, png, webp, bmp, tif, tiff, gif` (first frame)
- Skips hidden files/folders and skips the output folder (prevents reprocessing loops)
- Per-image pipeline:
  1. Verifies image opens/decodes (corrupt/oversized files are logged and skipped)
  2. Applies EXIF orientation
  3. Converts to RGB and flattens transparency on white
  4. Resizes with LANCZOS to exactly `224x224`
  5. Saves PNG (originals are never modified)
- Resize modes:
  - `pad` (default): preserve aspect ratio, add black borders
  - `crop`: preserve aspect ratio, center-crop to fill
  - `stretch`: stretch to fill
- Output naming (configurable pattern, default: `{slug}_{hash8}_224` -> `.png` added automatically)
  - Tokens: `{slug}`, `{hash8}`, `{stem}`, `{mode}`, `{w}`, `{h}` (also `{width}`/`{height}`)
  - `slug`: lowercase stem, non-alphanumeric -> `_`, max 50 chars, fallback `img`
  - `hash8`: first 8 chars of SHA-1 of the relative source path (stable/collision-resistant)
  - Tip: keep `{hash8}` to avoid name collisions when different files share a name
- Mirrors input subfolders in output (useful for class-labeled datasets)
- Writes `dist/manifest.csv` with: `source, output, original_width, original_height, mode, status, error`
- Reruns skip existing outputs of the same mode unless overwrite is enabled
- Responsive UI: processing runs in a background worker using `ProcessPoolExecutor`

## Requirements

- Python 3.10+
- Windows/macOS/Linux terminal (Textual app)

## Setup

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python -m resizer
```

Then in the TUI:
- Enter an input folder path (required)
- Confirm/adjust output folder (default: `./dist`)
- Choose mode (`pad`, `crop`, `stretch`)
- Set the output name pattern (default: `{slug}_{hash8}_224`; `.png` is added automatically)
- Toggle overwrite if you want to regenerate existing outputs
- Click **Start** (or press Tab/Enter to navigate). Use **Cancel** to stop scheduling new files (in-flight tasks finish).

## Output

- Resized PNGs in the output folder, mirroring input subfolders
- Manifest: `OUTPUT_FOLDER/manifest.csv`

### Manifest columns

- `source`: source path relative to input root
- `output`: output path relative to output root
- `original_width`, `original_height`: original dimensions (blank on skipped/failed before load)
- `mode`: `pad` / `crop` / `stretch`
- `status`: `processed` / `skipped` / `failed`
- `error`: error/skip reason (if any)

## Notes / Behavior

- Hidden files and folders (any path component starting with `.`) are skipped.
- The output folder is skipped during scanning, so setting output inside input is safe.
- Corrupt or oversized images are logged and recorded as failed; the batch continues.
- GIFs are processed using the first frame.
- Output is always PNG (`RGB`).

## Tests

```bash
python -m pytest -q
```

## Project structure

```
resizer/
  __init__.py
  __main__.py      # entry point (python -m resizer)
  app.py           # Textual TUI
  core.py          # pure processing logic (no UI)
tests/
  test_core.py     # core processing tests
requirements.txt
README.md
```
