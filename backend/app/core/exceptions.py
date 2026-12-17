"""Domain exceptions shared by services and the HTTP layer."""

from __future__ import annotations


class AppError(Exception):
    """Base class for expected application errors."""

    status_code: int = 500
    code: str = "internal_error"

    def __init__(self, message: str | None = None) -> None:
        super().__init__(message or self.default_message())
        self.message = message or self.default_message()

    @classmethod
    def default_message(cls) -> str:
        return "An application error occurred."


class CameraNotFoundError(AppError):
    status_code = 404
    code = "camera_not_found"

    @classmethod
    def default_message(cls) -> str:
        return "Camera was not found."


class DuplicateCameraError(AppError):
    status_code = 409
    code = "duplicate_camera"

    @classmethod
    def default_message(cls) -> str:
        return "A camera with this name already exists."


class InvalidCameraInputError(AppError):
    status_code = 422
    code = "invalid_camera_data"

    @classmethod
    def default_message(cls) -> str:
        return "The camera data is invalid."


class DatabaseUnavailableError(AppError):
    status_code = 503
    code = "database_unavailable"

    @classmethod
    def default_message(cls) -> str:
        return "The database is unavailable."
