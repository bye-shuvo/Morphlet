from __future__ import annotations

import csv
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from resizer.core import (
    DEFAULT_NAME_PATTERN,
    TARGET_SIZE,
    hash8_for_path,
    is_hidden_path,
    make_output_name,
    make_output_path,
    process_one,
    render_name_pattern,
    resize_image,
    scan_images,
    slugify_stem,
    write_manifest,
)


def make_image(path: Path, size: tuple[int, int], color=(255, 0, 0), mode: str = "RGB") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new(mode, size, color)
    img.save(path)
    return path


def make_rgba_image(path: Path, size: tuple[int, int], rgba=(255, 0, 0, 128)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", size, rgba)
    img.save(path)
    return path


def test_slugify_stem_basic_and_fallback() -> None:
    assert slugify_stem("My File Name!") == "my_file_name"
    assert slugify_stem("___") == "img"
    assert slugify_stem("") == "img"
    assert slugify_stem("A" * 100).startswith("a" * 50)
    assert len(slugify_stem("A" * 100)) <= 50


def test_hash8_stable_and_path_based(tmp_path: Path) -> None:
    rel = Path("classA/cat.png")
    h1 = hash8_for_path(rel)
    h2 = hash8_for_path(rel)
    assert h1 == h2
    assert len(h1) == 8
    assert h1 != hash8_for_path(Path("classB/cat.png"))


def test_make_output_name_and_mirror(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    src = input_root / "Class A" / "My Cat.JPG"
    make_image(src, (10, 10))

    out = make_output_path(src, input_root, output_root)
    assert out.parent == output_root / "Class A"
    assert out.name.endswith("_224.png")
    assert out.name.startswith("my_cat_")


def test_custom_name_pattern_and_sanitization(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    src = make_image(input_root / "Class A" / "My Cat.JPG", (10, 10), (1, 2, 3))

    # Custom pattern with tokens and illegal filename chars should be sanitized.
    name_pattern = "{slug}-{mode}-{w}x{h} bad:/name"
    out = make_output_path(src, input_root, output_root, mode="crop", name_pattern=name_pattern)
    assert out.parent == output_root / "Class A"
    assert out.suffix == ".png"
    assert "crop" in out.stem
    assert "224x224" in out.stem
    assert "/" not in out.name
    assert ":" not in out.name

    res = process_one(src, input_root, output_root, mode="crop", overwrite=True, name_pattern=name_pattern)
    assert res.status == "processed"
    assert res.output.endswith(out.name)
    assert out.exists()

    # Invalid/unknown tokens fall back to default naming (still produces a valid file name).
    rendered = render_name_pattern("{nope}", source=src, input_root=input_root, mode="pad")
    assert rendered  # non-empty
    assert rendered != "{nope}"
    assert rendered.startswith("my_cat_") or rendered == DEFAULT_NAME_PATTERN.format(
        slug="my_cat", hash8=hash8_for_path(Path("Class A/My Cat.JPG"))
    )


def test_name_collision_different_paths_get_different_hashes(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    a = make_image(input_root / "a" / "same.png", (10, 10), (255, 0, 0))
    b = make_image(input_root / "b" / "same.png", (10, 10), (0, 255, 0))

    out_a = make_output_path(a, input_root, output_root)
    out_b = make_output_path(b, input_root, output_root)
    assert out_a.name != out_b.name  # different relative paths => different hash
    assert out_a.parent != out_b.parent  # mirrored subfolders


def test_resize_pad_odd_size() -> None:
    img = Image.new("RGB", (99, 33), (255, 255, 255))
    out = resize_image(img, "pad", TARGET_SIZE)
    assert out.size == (224, 224)
    # top-left border should be black in pad mode for a wide image
    assert out.getpixel((0, 0)) == (0, 0, 0)
    # center should be white (image content)
    assert out.getpixel((112, 112)) == (255, 255, 255)


def test_resize_crop_odd_size() -> None:
    img = Image.new("RGB", (101, 50), (10, 20, 30))
    out = resize_image(img, "crop", TARGET_SIZE)
    assert out.size == (224, 224)
    # Cropped output should be filled with the image color (no borders)
    assert out.getpixel((0, 0)) == (10, 20, 30)
    assert out.getpixel((223, 223)) == (10, 20, 30)


def test_resize_stretch_odd_size() -> None:
    img = Image.new("RGB", (13, 199), (1, 2, 3))
    out = resize_image(img, "stretch", TARGET_SIZE)
    assert out.size == (224, 224)
    assert out.getpixel((100, 100)) == (1, 2, 3)


def test_exif_orientation_applied(tmp_path: Path) -> None:
    # Create an image that is wider than tall, then tag it as rotated 90 degrees (orientation 6).
    # After EXIF transpose, dimensions should swap.
    src = tmp_path / "input" / "exif.jpg"
    src.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (80, 40), (255, 0, 0))
    exif = Image.Exif()
    exif[274] = 6  # Orientation = Rotate 270 CW / 90 CW depending on convention; Pillow handles it
    img.save(src, format="JPEG", exif=exif.tobytes())

    with Image.open(src) as im:
        transposed = ImageOps.exif_transpose(im)
        assert transposed.size == (40, 80)

    res = process_one(src, tmp_path / "input", tmp_path / "dist", mode="pad", overwrite=True)
    assert res.status == "processed"
    assert res.original_width == 80
    assert res.original_height == 40

    out_path = tmp_path / "dist" / make_output_name(src, tmp_path / "input")
    with Image.open(out_path) as out_img:
        assert out_img.size == (224, 224)
        assert out_img.mode == "RGB"


def test_alpha_flattened_to_white(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    src = make_rgba_image(input_root / "alpha.png", (100, 100), (255, 0, 0, 0))  # fully transparent red

    res = process_one(src, input_root, output_root, mode="pad", overwrite=True)
    assert res.status == "processed"

    out_path = output_root / make_output_name(src, input_root)
    with Image.open(out_path) as out_img:
        assert out_img.mode == "RGB"
        # Fully transparent pixels should become white after flattening.
        # Center is image content area (padded on black canvas), but image itself was transparent->white.
        px = out_img.getpixel((112, 112))
        assert px == (255, 255, 255)


def test_corrupt_file_is_skipped_and_reported(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    bad = input_root / "bad.jpg"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(b"this is not an image")

    res = process_one(bad, input_root, output_root, mode="pad", overwrite=False)
    assert res.status == "failed"
    assert res.error
    assert "bad.jpg" in res.source or res.source.endswith("bad.jpg")
    # No output file should be created
    out_path = output_root / make_output_name(bad, input_root)
    assert not out_path.exists()


def test_scan_skips_hidden_and_output_folder(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = input_root / "dist"  # output inside input (should be skipped)
    visible = make_image(input_root / "good.png", (10, 10))
    hidden_file = make_image(input_root / ".hidden.png", (10, 10))
    hidden_dir_file = make_image(input_root / ".git" / "img.png", (10, 10))
    in_output = make_image(output_root / "already.png", (10, 10))

    found = scan_images(input_root, output_root)
    assert visible in found
    assert hidden_file not in found
    assert hidden_dir_file not in found
    assert in_output not in found


def test_is_hidden_path(tmp_path: Path) -> None:
    root = tmp_path / "in"
    assert is_hidden_path(root / ".foo" / "a.png", root) is True
    assert is_hidden_path(root / "foo" / ".a.png", root) is True
    assert is_hidden_path(root / "foo" / "a.png", root) is False


def test_process_one_skip_existing_when_not_overwrite(tmp_path: Path) -> None:
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    src = make_image(input_root / "img.png", (20, 20), (0, 0, 255))

    res1 = process_one(src, input_root, output_root, mode="pad", overwrite=False)
    assert res1.status == "processed"
    out_path = output_root / make_output_name(src, input_root)
    mtime = out_path.stat().st_mtime_ns

    res2 = process_one(src, input_root, output_root, mode="pad", overwrite=False)
    assert res2.status == "skipped"
    assert out_path.stat().st_mtime_ns == mtime

    res3 = process_one(src, input_root, output_root, mode="pad", overwrite=True)
    assert res3.status == "processed"


def test_manifest_write(tmp_path: Path) -> None:
    manifest = tmp_path / "dist" / "manifest.csv"
    rows = [
        {
            "source": "a/b.png",
            "output": "a/b_12345678_224.png",
            "original_width": 10,
            "original_height": 20,
            "mode": "pad",
            "status": "processed",
            "error": "",
        },
        {
            "source": "bad.jpg",
            "output": "bad_deadbeef_224.png",
            "original_width": None,
            "original_height": None,
            "mode": "pad",
            "status": "failed",
            "error": "UnidentifiedImageError: bad",
        },
    ]
    write_manifest(rows, manifest)
    assert manifest.exists()

    with manifest.open("r", newline="", encoding="utf-8") as f:
        read_rows = list(csv.DictReader(f))
    assert len(read_rows) == 2
    assert read_rows[0]["source"] == "a/b.png"
    assert read_rows[1]["status"] == "failed"
    assert read_rows[0]["original_width"] == "10"


def test_gif_first_frame_processed(tmp_path: Path) -> None:
    # Create a simple GIF (single frame is enough to test the path)
    input_root = tmp_path / "input"
    output_root = tmp_path / "dist"
    src = input_root / "anim.gif"
    src.parent.mkdir(parents=True, exist_ok=True)
    frame1 = Image.new("RGB", (30, 20), (255, 0, 0))
    frame1.save(src, format="GIF")

    res = process_one(src, input_root, output_root, mode="pad", overwrite=True)
    assert res.status == "processed"
    out_path = output_root / make_output_name(src, input_root)
    with Image.open(out_path) as out:
        assert out.size == (224, 224)
        assert out.format == "PNG"
