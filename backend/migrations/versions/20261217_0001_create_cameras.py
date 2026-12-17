"""Create the camera registry table and indexes.

Revision ID: 20261217_0001
Revises:
Create Date: 2026-12-17
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261217_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

    op.create_table(
        "cameras",
        sa.Column("id", sa.Uuid(as_uuid=True), nullable=False),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("junction", sa.String(length=200), nullable=False),
        sa.Column("latitude", sa.Numeric(precision=9, scale=6), nullable=True),
        sa.Column("longitude", sa.Numeric(precision=9, scale=6), nullable=True),
        sa.Column("rtsp_main_url", sa.Text(), nullable=False),
        sa.Column("rtsp_sub_url", sa.Text(), nullable=True),
        sa.Column("manufacturer", sa.String(length=128), nullable=True),
        sa.Column("model", sa.String(length=128), nullable=True),
        sa.Column("resolution", sa.String(length=32), nullable=True),
        sa.Column("frame_rate", sa.Float(), nullable=True),
        sa.Column("codec", sa.String(length=32), nullable=True),
        sa.Column("installation_date", sa.Date(), nullable=True),
        sa.Column("status", sa.String(length=16), server_default="unknown", nullable=False),
        sa.Column("encrypted_credentials", sa.Text(), nullable=True),
        sa.Column("credential_ref", sa.String(length=255), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "status IN ('active', 'inactive', 'maintenance', 'offline', 'unknown')",
            name="ck_cameras_status",
        ),
        sa.CheckConstraint(
            "latitude IS NULL OR (latitude >= -90 AND latitude <= 90)",
            name="ck_cameras_latitude",
        ),
        sa.CheckConstraint(
            "longitude IS NULL OR (longitude >= -180 AND longitude <= 180)",
            name="ck_cameras_longitude",
        ),
        sa.CheckConstraint(
            "frame_rate IS NULL OR (frame_rate > 0 AND frame_rate <= 240)",
            name="ck_cameras_frame_rate",
        ),
        sa.CheckConstraint(
            "char_length(btrim(name)) > 0",
            name="ck_cameras_name_not_empty",
        ),
        sa.CheckConstraint(
            "char_length(btrim(junction)) > 0",
            name="ck_cameras_junction_not_empty",
        ),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_index("ix_cameras_status", "cameras", ["status"], unique=False)
    op.create_index("ix_cameras_junction", "cameras", ["junction"], unique=False)
    op.create_index("ix_cameras_created_at", "cameras", ["created_at"], unique=False)
    op.create_index(
        "ix_cameras_status_junction",
        "cameras",
        ["status", "junction"],
        unique=False,
    )
    op.create_index(
        "uq_cameras_name_lower",
        "cameras",
        [sa.text("lower(name)")],
        unique=True,
    )
    op.create_index(
        "ix_cameras_name_trgm",
        "cameras",
        ["name"],
        unique=False,
        postgresql_using="gin",
        postgresql_ops={"name": "gin_trgm_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_cameras_name_trgm", table_name="cameras")
    op.drop_index("uq_cameras_name_lower", table_name="cameras")
    op.drop_index("ix_cameras_status_junction", table_name="cameras")
    op.drop_index("ix_cameras_created_at", table_name="cameras")
    op.drop_index("ix_cameras_junction", table_name="cameras")
    op.drop_index("ix_cameras_status", table_name="cameras")
    op.drop_table("cameras")
