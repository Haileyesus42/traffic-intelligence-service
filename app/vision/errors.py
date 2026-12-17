"""Domain errors shared by the vision engine, providers and interfaces.

Provider-specific SDK exceptions are translated into these types so callers
never depend on a particular AI vendor's error classes.
"""

from __future__ import annotations


class VisionError(Exception):
    """Base class for expected, user-safe vision failures."""

    code = "vision_error"


class InvalidQuestionError(VisionError):
    code = "invalid_question"


class InvalidContextError(VisionError):
    code = "invalid_context"


class ImageError(VisionError):
    code = "image_error"


class InvalidImageError(ImageError):
    code = "invalid_image"


class UnsupportedImageError(ImageError):
    code = "unsupported_image"


class ImageTooLargeError(ImageError):
    code = "image_too_large"


class ProviderError(VisionError):
    code = "provider_error"


class ProviderNotConfiguredError(ProviderError):
    code = "provider_not_configured"


class ProviderAuthError(ProviderError):
    code = "provider_auth_error"


class ProviderRateLimitError(ProviderError):
    code = "provider_rate_limit"


class ProviderTimeoutError(ProviderError):
    code = "provider_timeout"


class ProviderUnavailableError(ProviderError):
    code = "provider_unavailable"


class ProviderResponseError(ProviderError):
    code = "provider_bad_response"
