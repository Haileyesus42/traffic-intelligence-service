"""Image validation and preprocessing with Pillow.

The processor accepts bytes, never filesystem paths, so web callers cannot
ask the application to read arbitrary files. Images are processed entirely in
memory and normalized before being sent to the model provider.
"""

from __future__ import annotations

import base64
import warnings
from dataclasses import dataclass
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from .errors import (
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageError,
)

ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
MEDIA_TYPES = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}
# EXIF tag 0x0112 = Orientation.
_EXIF_ORIENTATION = 0x0112


@dataclass(frozen=True)
class ProcessedImage:
    """Validated, orientation-corrected and size-bounded image bytes."""

    data: bytes
    format: str
    media_type: str
    width: int
    height: int
    original_format: str
    original_width: int
    original_height: int
    original_size_bytes: int
    resized: bool
    orientation_corrected: bool

    def to_data_url(self) -> str:
        encoded = base64.b64encode(self.data).decode("ascii")
        return f"data:{self.media_type};base64,{encoded}"


class ImageProcessor:
    """Validate and normalize uploads for the vision model."""

    def __init__(
        self,
        *,
        max_bytes: int,
        max_dimension: int,
        max_pixels: int,
    ) -> None:
        if max_bytes <= 0 or max_dimension <= 0 or max_pixels <= 0:
            raise ValueError("Image limits must be positive")
        self.max_bytes = max_bytes
        self.max_dimension = max_dimension
        self.max_pixels = max_pixels

    def process(self, raw: bytes) -> ProcessedImage:
        """Validate ``raw`` and return a safe, normalized image.

        Raises:
            InvalidImageError: empty, malformed or undecodable content.
            UnsupportedImageError: valid but unsupported format.
            ImageTooLargeError: exceeds byte or pixel limits.
        """
        if not isinstance(raw, (bytes, bytearray)) or not raw:
            raise InvalidImageError("The uploaded image is empty.")
        if len(raw) > self.max_bytes:
            raise ImageTooLargeError(
                f"Image exceeds the {self.max_bytes} byte upload limit."
            )

        original_format, original_width, original_height, orientation = self._inspect(raw)

        try:
            with warnings.catch_warnings():
                # A DecompressionBombWarning means the declared pixel count is
                # far beyond the configured safety limit.
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(BytesIO(raw)) as image:
                    image.load()
                    transposed = ImageOps.exif_transpose(image)
                    normalized = self._normalize_mode(transposed, original_format)
                    resized = False
                    if max(normalized.size) > self.max_dimension:
                        normalized.thumbnail(
                            (self.max_dimension, self.max_dimension),
                            Image.Resampling.LANCZOS,
                        )
                        resized = True
                    output = self._encode(normalized, original_format)
        except (UnsupportedImageError, ImageTooLargeError):
            raise
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(
                "Image dimensions exceed the configured safety limit."
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError("The file is not a valid image.") from exc

        width, height = normalized.size
        return ProcessedImage(
            data=output,
            format=original_format,
            media_type=MEDIA_TYPES[original_format],
            width=width,
            height=height,
            original_format=original_format,
            original_width=original_width,
            original_height=original_height,
            original_size_bytes=len(raw),
            resized=resized,
            orientation_corrected=orientation not in (None, 0, 1),
        )

    def _inspect(self, raw: bytes) -> tuple[str, int, int, int | None]:
        """Open and verify the image header without decoding all pixels twice."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                # Pillow requires verify() to be the first operation on the
                # opened file, so verification uses its own handle and metadata
                # is read from a second one.
                with Image.open(BytesIO(raw)) as probe:
                    probe.verify()
                with Image.open(BytesIO(raw)) as metadata:
                    image_format = (metadata.format or "").upper()
                    width, height = metadata.size
                    orientation = metadata.getexif().get(_EXIF_ORIENTATION)
        except (UnsupportedImageError, ImageTooLargeError, InvalidImageError):
            raise
        except Image.DecompressionBombError as exc:
            raise ImageTooLargeError(
                "Image dimensions exceed the configured safety limit."
            ) from exc
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError, RuntimeError) as exc:
            raise InvalidImageError("The file is not a valid image.") from exc

        if image_format not in ALLOWED_FORMATS:
            raise UnsupportedImageError(
                "Unsupported image format. Use JPEG, PNG or WebP."
            )
        if width <= 0 or height <= 0:
            raise InvalidImageError("The image has invalid dimensions.")
        if width * height > self.max_pixels:
            raise ImageTooLargeError(
                "Image dimensions exceed the configured pixel limit."
            )
        return image_format, width, height, orientation

    @staticmethod
    def _normalize_mode(image: Image.Image, image_format: str) -> Image.Image:
        """Produce a mode the output format can encode without data loss surprises."""
        if image_format == "JPEG":
            if image.mode == "RGB":
                return image
            if image.mode in ("RGBA", "LA", "PA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.getchannel("A"))
                return background
            return image.convert("RGB")

        if image.mode in ("RGB", "RGBA"):
            return image
        if image.mode in ("LA", "PA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            return image.convert("RGBA")
        return image.convert("RGB")

    @staticmethod
    def _encode(image: Image.Image, image_format: str) -> bytes:
        buffer = BytesIO()
        try:
            if image_format == "JPEG":
                image.save(buffer, format="JPEG", quality=90, optimize=True)
            elif image_format == "PNG":
                image.save(buffer, format="PNG", optimize=True)
            else:
                image.save(buffer, format="WEBP", quality=90, method=6)
        except OSError as exc:
            raise InvalidImageError("The image could not be processed.") from exc
        return buffer.getvalue()
