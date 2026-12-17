"""Environment-based configuration for the production camera registry backend."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_ROOT.parent
ENV_FILE = BACKEND_ROOT / ".env"


class Settings(BaseSettings):
    """Runtime settings loaded from ``backend/.env`` and process environment.

    The database URL must use the Psycopg 3 SQLAlchemy dialect. SQLite is
    deliberately rejected because it is not a production target for this
    service.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Bahir Dar Traffic Intelligence & Enforcement API"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    api_v1_prefix: str = "/api/v1"
    host: str = "127.0.0.1"
    port: int = 8010

    database_url: str
    test_database_url: str | None = None
    database_pool_size: int = 10
    database_max_overflow: int = 20
    database_echo: bool = False
    database_connect_timeout_seconds: int = 5
    database_check_on_startup: bool = True

    credential_encryption_key: SecretStr
    cors_origins: str = ""

    @field_validator("database_url", "test_database_url")
    @classmethod
    def validate_postgres_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            url = make_url(value)
        except ArgumentError as exc:
            raise ValueError("must be a valid PostgreSQL connection URL") from exc
        if url.get_backend_name() != "postgresql":
            raise ValueError("must use PostgreSQL; SQLite and other databases are not supported")
        if url.drivername != "postgresql+psycopg":
            raise ValueError(
                "must use the Psycopg 3 dialect: postgresql+psycopg://..."
            )
        if not url.database:
            raise ValueError("must include a database name")
        return value

    @field_validator("credential_encryption_key")
    @classmethod
    def validate_fernet_key(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value()
        try:
            Fernet(raw.encode())
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "must be a valid Fernet key (generate one with "
                "python -c \"import base64, os; print(base64.urlsafe_b64encode(os.urandom(32)).decode())\")"
            ) from exc
        return value

    @field_validator("api_v1_prefix")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        if not value.startswith("/"):
            raise ValueError("must start with '/'")
        if len(value) > 1 and value.endswith("/"):
            raise ValueError("must not end with '/'")
        return value

    @field_validator("port")
    @classmethod
    def validate_port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("must be between 1 and 65535")
        return value

    @field_validator("database_pool_size")
    @classmethod
    def validate_pool_size(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1")
        return value

    @field_validator("database_max_overflow")
    @classmethod
    def validate_max_overflow(cls, value: int) -> int:
        if value < 0:
            raise ValueError("must not be negative")
        return value

    @field_validator("database_connect_timeout_seconds")
    @classmethod
    def validate_connect_timeout(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be at least 1")
        return value

    @property
    def cors_origin_list(self) -> tuple[str, ...]:
        return tuple(
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings.

    Tests can construct ``Settings(...)`` directly to inject a test database
    URL and test encryption key without touching the process environment.
    """
    return Settings()
