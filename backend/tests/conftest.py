"""Isolated PostgreSQL test setup for the camera registry."""

from __future__ import annotations

from pathlib import Path
from typing import AsyncIterator

import pytest
from alembic import command
from alembic.config import Config
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from backend.app.core.config import Settings, get_settings
from backend.app.core.database import Base
from backend.app.main import create_app
from backend.app.models import Camera  # noqa: F401 - registers metadata


BACKEND_ROOT = Path(__file__).resolve().parents[1]
ALEMBIC_INI = BACKEND_ROOT / "alembic.ini"
MIGRATIONS_DIR = BACKEND_ROOT / "migrations"


def _test_database_url() -> tuple[str, Settings]:
    base_settings = get_settings()
    test_url = base_settings.test_database_url
    if not test_url:
        raise RuntimeError(
            "TEST_DATABASE_URL must be configured in backend/.env before running tests."
        )
    test_db = make_url(test_url).database
    production_db = make_url(base_settings.database_url).database
    if not test_db or not test_db.endswith("_test"):
        raise RuntimeError(
            "Refusing to run destructive tests: TEST_DATABASE_URL database name "
            "must end with '_test'."
        )
    if test_db == production_db:
        raise RuntimeError(
            "Refusing to run tests: test and production database names must differ."
        )
    return test_url, base_settings


@pytest.fixture(scope="session", autouse=True)
def prepared_database() -> None:
    """Build the test schema from Alembic migrations once per test session."""
    test_url, _ = _test_database_url()
    sync_engine = create_engine(test_url, pool_pre_ping=True)
    try:
        with sync_engine.begin() as connection:
            Base.metadata.drop_all(bind=connection)
            connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
    finally:
        sync_engine.dispose()

    config = Config(str(ALEMBIC_INI))
    config.set_main_option("script_location", str(MIGRATIONS_DIR))
    config.set_main_option("sqlalchemy.url", test_url)
    command.upgrade(config, "head")


@pytest.fixture
def test_settings(prepared_database: None) -> Settings:
    base = get_settings()
    return base.model_copy(
        update={
            "environment": "test",
            "database_url": base.test_database_url,
            "database_check_on_startup": False,
        }
    )


@pytest.fixture
async def db_engine(test_settings: Settings) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(test_settings.database_url, poolclass=NullPool)
    yield engine
    await engine.dispose()


@pytest.fixture(autouse=True)
async def clean_cameras(db_engine: AsyncEngine) -> AsyncIterator[None]:
    async with db_engine.begin() as connection:
        await connection.execute(text("TRUNCATE TABLE cameras"))
    yield


@pytest.fixture
def app(test_settings: Settings, db_engine: AsyncEngine):
    return create_app(settings=test_settings, engine=db_engine)


@pytest.fixture
async def client(app) -> AsyncIterator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client
