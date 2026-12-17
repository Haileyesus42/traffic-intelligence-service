"""Camera registry ORM model."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,
    Date,
    DateTime,
    Float,
    Index,
    Numeric,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.core.database import Base

CAMERA_STATUS_VALUES = ("active", "inactive", "maintenance", "offline", "unknown")


class Camera(Base):
    """Metadata for one CCTV camera and its RTSP stream endpoints."""

    __tablename__ = "cameras"
    __table_args__ = (
        CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance', 'offline', 'unknown')",
            name="ck_cameras_status",
        ),
        CheckConstraint(
            "latitude IS NULL OR (latitude >= -90 AND latitude <= 90)",
            name="ck_cameras_latitude",
        ),
        CheckConstraint(
            "longitude IS NULL OR (longitude >= -180 AND longitude <= 180)",
            name="ck_cameras_longitude",
        ),
        CheckConstraint(
            "frame_rate IS NULL OR (frame_rate > 0 AND frame_rate <= 240)",
            name="ck_cameras_frame_rate",
        ),
        CheckConstraint(
            "char_length(btrim(name)) > 0",
            name="ck_cameras_name_not_empty",
        ),
        CheckConstraint(
            "char_length(btrim(junction)) > 0",
            name="ck_cameras_junction_not_empty",
        ),
        Index("ix_cameras_status", "status"),
        Index("ix_cameras_junction", "junction"),
        Index("ix_cameras_created_at", "created_at"),
        Index("ix_cameras_status_junction", "status", "junction"),
        Index(
            "ix_cameras_name_trgm",
            "name",
            postgresql_using="gin",
            postgresql_ops={"name": "gin_trgm_ops"},
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    junction: Mapped[str] = mapped_column(String(200), nullable=False)

    latitude: Mapped[float | None] = mapped_column(Numeric(9, 6), nullable=True)
    longitude: Mapped[float | None] = mapped_column(Numeric(9, 6), nullable=True)

    # These URLs are validated and sanitized before persistence. Embedded
    # userinfo is removed; credentials live only in the encrypted payload or a
    # future secret-manager reference.
    rtsp_main_url: Mapped[str] = mapped_column(Text, nullable=False)
    rtsp_sub_url: Mapped[str | None] = mapped_column(Text, nullable=True)

    manufacturer: Mapped[str | None] = mapped_column(String(128), nullable=True)
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    resolution: Mapped[str | None] = mapped_column(String(32), nullable=True)
    frame_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    codec: Mapped[str | None] = mapped_column(String(32), nullable=True)
    installation_date: Mapped[date | None] = mapped_column(Date, nullable=True)

    status: Mapped[str] = mapped_column(
        String(16), nullable=False, default="unknown", server_default="unknown"
    )

    encrypted_credentials: Mapped[str | None] = mapped_column(Text, nullable=True)
    credential_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    @property
    def has_rtsp_credentials(self) -> bool:
        """True when credentials (local encrypted or external reference) exist."""
        return bool(self.encrypted_credentials or self.credential_ref)


# Case-insensitive uniqueness avoids two cameras with names differing only by
# capitalization.
Index("uq_cameras_name_lower", func.lower(Camera.name), unique=True)
