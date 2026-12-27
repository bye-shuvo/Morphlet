from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal, Optional

from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
TARGET_SIZE = (224, 224)
Mode = Literal["pad", "crop", "stretch"]


@dataclass(slots=True)
class ProcessResult:
    source: str
    output: str
    original_width: Optional[int]
    original_height: Optional[int]
    mode: Mode
    status: str  # processed | skipped | failed
    error: str = ""


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def is_hidden_path(path: Path, root: Path) -> bool:
    """Return True if any path component relative to root is hidden (starts with '.')."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    for part in rel.parts:
        if part.startswith("."):
            return True
    return False


def is_under(path: Path, maybe_parent: Path) -> bool:
    try:
        path.resolve().relative_to(maybe_parent.resolve())
        return True
    except ValueError:
        return False


def slugify_stem(stem: str, max_len: int = 50) -> str:
    slug = stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", slug)
    slug = slug.strip("_")
    if not slug:
        slug = "img"
    return slug[:max_len].rstrip("_") or "img"


def hash8_for_path(relative_path: Path) -> str:
    # Use POSIX-style string for stable hashes across platforms.
    rel_posix = relative_path.as_posix()
    return hashlib.sha1(rel_posix.encode("utf-8")).hexdigest()[:8]


DEFAULT_NAME_PATTERN = "{slug}_{hash8}_224"


def sanitize_filename_stem(name: str, max_len: int = 120) -> str:
    """Sanitize a user-provided filename stem (no extension) for cross-platform safety."""
    # Replace path separators and illegal Windows characters.
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name)
    name = name.strip().strip(". ")
    # Collapse whitespace to underscores for consistency.
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"_+", "_", name)
    if not name:
        name = "img"
    return name[:max_len].rstrip("._ ") or "img"


def render_name_pattern(
    pattern: str,
    *,
    source: Path,
    input_root: Path,
    mode: Mode,
    size: tuple[int, int] = TARGET_SIZE,
) -> str:
    rel = source.relative_to(input_root)
    slug = slugify_stem(source.stem)
    h8 = hash8_for_path(rel)
    values = {
        "slug": slug,
        "hash8": h8,
        "stem": source.stem,
        "mode": mode,
        "w": str(size[0]),
        "h": str(size[1]),
        "width": str(size[0]),
        "height": str(size[1]),
    }
    pattern = (pattern or "").strip() or DEFAULT_NAME_PATTERN
    # If user included extension, strip it because we always save as PNG.
    if pattern.lower().endswith(".png"):
        pattern = pattern[:-4].strip()
    try:
        rendered = pattern.format(**values)
    except Exception:
        # Unknown/malformed placeholders fall back to default pattern.
        rendered = DEFAULT_NAME_PATTERN.format(**values)
    if rendered.lower().endswith(".png"):
        rendered = rendered[:-4]
    return sanitize_filename_stem(rendered)


def make_output_name(
    source: Path,
    input_root: Path,
    mode: Mode = "pad",
    name_pattern: str = DEFAULT_NAME_PATTERN,
    size: tuple[int, int] = TARGET_SIZE,
) -> str:
    stem = render_name_pattern(name_pattern, source=source, input_root=input_root, mode=mode, size=size)
    return f"{stem}.png"


def make_output_path(
    source: Path,
    input_root: Path,
    output_root: Path,
    mode: Mode = "pad",
    name_pattern: str = DEFAULT_NAME_PATTERN,
) -> Path:
    rel = source.relative_to(input_root)
    out_dir = output_root / rel.parent
    return out_dir / make_output_name(source, input_root, mode=mode, name_pattern=name_pattern)


def scan_images(input_root: Path, output_root: Path) -> list[Path]:
    """Recursively scan for supported images, skipping hidden paths and output folder."""
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    results: list[Path] = []
    for path in sorted(input_root.rglob("*")):
        if not path.is_file():
            continue
        if is_hidden_path(path, input_root):
            continue
        if is_under(path, output_root):
            continue
        if is_supported_image(path):
            results.append(path)
    return results


def load_image_safely(path: Path, max_pixels: Optional[int] = Image.MAX_IMAGE_PIXELS) -> Image.Image:
    """Open and verify an image. Raises on corrupt/invalid/oversized files."""
    old_max = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = max_pixels
        with Image.open(path) as img:
            # Verify checks file integrity for many formats.
            img.verify()
        # Re-open after verify (Pillow requirement).
        img = Image.open(path)
        img.load()
        return img
    except Exception:
        # Ensure we don't leak a partially opened image on failure.
        raise
    finally:
        Image.MAX_IMAGE_PIXELS = old_max


def normalize_image(img: Image.Image) -> Image.Image:
    """Apply EXIF orientation, convert to RGB, flatten transparency on white."""
    img = ImageOps.exif_transpose(img)

    # Handle animated images by using first frame.
    try:
        if getattr(img, "is_animated", False):
            img.seek(0)
    except Exception:
        # If seeking fails, proceed with current frame.
        pass

    # Flatten alpha/transparency onto white background, then convert to RGB.
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        img = background.convert("RGB")
    else:
        img = img.convert("RGB")
    return img


def resize_image(img: Image.Image, mode: Mode, size: tuple[int, int] = TARGET_SIZE) -> Image.Image:
    if mode not in ("pad", "crop", "stretch"):
        raise ValueError(f"Unsupported mode: {mode}")

    target_w, target_h = size
    if img.size == (target_w, target_h) and mode == "stretch":
        return img.copy()

    if mode == "stretch":
        return img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    if mode == "crop":
        # Scale so the smaller side fits target, then center crop.
        src_w, src_h = img.size
        scale = max(target_w / src_w, target_h / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return resized.crop((left, top, left + target_w, top + target_h))

    # pad mode: keep aspect ratio, fit inside target, black borders.
    src_w, src_h = img.size
    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    left = (target_w - new_w) // 2
    top = (target_h - new_h) // 2
    canvas.paste(resized, (left, top))
    return canvas


def process_one(
    source: Path,
    input_root: Path,
    output_root: Path,
    mode: Mode = "pad",
    overwrite: bool = False,
    max_pixels: Optional[int] = Image.MAX_IMAGE_PIXELS,
    name_pattern: str = DEFAULT_NAME_PATTERN,
) -> ProcessResult:
    source = Path(source)
    input_root = Path(input_root)
    output_root = Path(output_root)
    output_path = make_output_path(source, input_root, output_root, mode=mode, name_pattern=name_pattern)
    rel_source = str(source.relative_to(input_root).as_posix())

    if output_path.exists() and not overwrite:
        return ProcessResult(
            source=rel_source,
            output=str(output_path.relative_to(output_root).as_posix()),
            original_width=None,
            original_height=None,
            mode=mode,
            status="skipped",
            error="output exists",
        )

    img = None
    try:
        img = load_image_safely(source, max_pixels=max_pixels)
        orig_w, orig_h = img.size
        img = normalize_image(img)
        out_img = resize_image(img, mode=mode, size=TARGET_SIZE)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        # Save as PNG. Use atomic-ish temp file then replace.
        tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
        try:
            out_img.save(tmp_path, format="PNG", optimize=False)
            tmp_path.replace(output_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        return ProcessResult(
            source=rel_source,
            output=str(output_path.relative_to(output_root).as_posix()),
            original_width=orig_w,
            original_height=orig_h,
            mode=mode,
            status="processed",
            error="",
        )
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        return ProcessResult(
            source=rel_source,
            output=str(output_path.relative_to(output_root).as_posix()),
            original_width=None,
            original_height=None,
            mode=mode,
            status="failed",
            error=f"{type(e).__name__}: {e}",
        )
    except Exception as e:  # noqa: BLE001 - we must not crash batch
        return ProcessResult(
            source=rel_source,
            output=str(output_path.relative_to(output_root).as_posix()),
            original_width=None,
            original_height=None,
            mode=mode,
            status="failed",
            error=f"{type(e).__name__}: {e}",
        )
    finally:
        try:
            if img is not None:
                img.close()
        except Exception:
            pass


def _process_one_worker(args: tuple[str, str, str, Mode, bool, Optional[int], str]) -> dict:
    """Top-level worker for ProcessPoolExecutor (must be picklable)."""
    source, input_root, output_root, mode, overwrite, max_pixels, name_pattern = args
    res = process_one(
        Path(source),
        Path(input_root),
        Path(output_root),
        mode=mode,
        overwrite=overwrite,
        max_pixels=max_pixels,
        name_pattern=name_pattern,
    )
    return {
        "source": res.source,
        "output": res.output,
        "original_width": res.original_width,
        "original_height": res.original_height,
        "mode": res.mode,
        "status": res.status,
        "error": res.error,
    }


def ensure_safe_paths(input_root: Path, output_root: Path) -> None:
    input_root = input_root.resolve()
    output_root = output_root.resolve()
    if not input_root.exists() or not input_root.is_dir():
        raise ValueError(f"Input folder does not exist or is not a directory: {input_root}")
    if input_root == output_root:
        raise ValueError("Output folder must not be the same as input folder.")
    # Also reject output inside input or input inside output in a way that causes loops?
    # Output inside input is allowed as long as we skip it during scan (we do).
    # Input inside output is unusual but not inherently unsafe for reading; allow it.


def write_manifest(rows: list[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["source", "output", "original_width", "original_height", "mode", "status", "error"]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
