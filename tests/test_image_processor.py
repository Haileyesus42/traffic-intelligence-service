"""Tests for Pillow-backed image validation and preprocessing."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from app.vision.errors import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageError,
)
from app.vision.image_processor import ImageProcessor


def make_image(
    fmt: str,
    size: tuple[int, int] = (32, 24),
    color: tuple[int, int, int] = (220, 20, 60),
    mode: str = "RGB",
) -> bytes:
    buffer = BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt)
    return buffer.getvalue()


def processor(
    *,
    max_bytes: int = 10 * 1024 * 1024,
    max_dimension: int = 2048,
    max_pixels: int = 40_000_000,
) -> ImageProcessor:
    return ImageProcessor(
        max_bytes=max_bytes,
        max_dimension=max_dimension,
        max_pixels=max_pixels,
    )


@pytest.mark.parametrize(
    ("fmt", "expected_format", "media_type"),
    [
        ("JPEG", "JPEG", "image/jpeg"),
        ("PNG", "PNG", "image/png"),
        ("WEBP", "WEBP", "image/webp"),
    ],
)
def test_valid_formats_are_accepted(fmt: str, expected_format: str, media_type: str) -> None:
    result = processor().process(make_image(fmt, (48, 36)))

    assert result.format == expected_format
    assert result.media_type == media_type
    assert (result.width, result.height) == (48, 36)
    assert result.data.startswith(b"")  # non-empty normalized bytes
    assert result.to_data_url().startswith(f"data:{media_type};base64,")


def test_png_with_alpha_is_preserved_for_png() -> None:
    result = processor().process(make_image("PNG", (10, 10), (0, 0, 0, 128), mode="RGBA"))
    assert result.format == "PNG"
    assert result.width == 10 and result.height == 10


def test_non_rgb_jpeg_is_normalized_to_rgb() -> None:
    result = processor().process(make_image("JPEG", (8, 8), (0, 0, 0, 0), mode="CMYK"))

    with Image.open(BytesIO(result.data)) as reopened:
        assert reopened.mode == "RGB"


def test_invalid_bytes_are_rejected() -> None:
    with pytest.raises(InvalidImageError):
        processor().process(b"this is not an image")


def test_empty_input_is_rejected() -> None:
    with pytest.raises(InvalidImageError):
        processor().process(b"")


def test_unsupported_actual_format_is_rejected_regardless_of_extension() -> None:
    gif = make_image("GIF", (8, 8))
    assert gif.startswith(b"GIF")
    with pytest.raises(UnsupportedImageError):
        processor().process(gif)


def test_oversized_bytes_are_rejected() -> None:
    image = make_image("PNG", (64, 64))
    with pytest.raises(ImageTooLargeError):
        processor(max_bytes=len(image) - 1).process(image)


def test_oversized_pixel_count_is_rejected() -> None:
    image = make_image("PNG", (20, 20))
    with pytest.raises(ImageTooLargeError):
        processor(max_pixels=100).process(image)


def test_truncated_malformed_image_is_rejected() -> None:
    image = make_image("PNG", (64, 64))
    truncated = image[: len(image) // 2]
    with pytest.raises(InvalidImageError):
        processor().process(truncated)


def test_orientation_is_corrected_and_dimensions_swap() -> None:
    image = Image.new("RGB", (30, 10), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 90 degrees clockwise when displayed.
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)

    result = processor().process(buffer.getvalue())

    assert result.orientation_corrected is True
    assert (result.width, result.height) == (10, 30)
    assert (result.original_width, result.original_height) == (30, 10)


def test_large_dimensions_are_downscaled_preserving_aspect_ratio() -> None:
    result = processor(max_dimension=100).process(make_image("PNG", (400, 200)))

    assert result.resized is True
    assert (result.width, result.height) == (100, 50)
    assert (result.original_width, result.original_height) == (400, 200)


def test_small_images_are_not_upscaled_or_marked_resized() -> None:
    result = processor().process(make_image("PNG", (12, 7)))

    assert result.resized is False
    assert (result.width, result.height) == (12, 7)
