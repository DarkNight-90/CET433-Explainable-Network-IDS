import os

import pytest
from sqlalchemy import text

from cet433_api.config import Settings
from cet433_api.db import Database


@pytest.fixture
def app_settings():
    return Settings(
        environment="test", db_host="db-test", db_name="cet433_test", db_user="cet433_schema",
        db_password="fixture-only-password-value", db_sslmode="disable",
        cors_origins=["http://localhost:5173"], max_body_bytes=4096,
    )


@pytest.fixture(scope="session")
def database():
    settings = Settings()
    assert settings.environment == "test" and settings.db_host == "db-test"
    assert settings.db_name == "cet433_test" and settings.db_user == "cet433_schema"
    database = Database(settings)
    try:
        with database.transaction() as session:
            assert session.scalar(text("SELECT current_database()")) == "cet433_test"
        yield database
    finally:
        database.close()


@pytest.fixture(scope="session")
def runtime_settings(database):
    return Settings(db_user="cet433_runtime", db_password=os.environ["CET433_TEST_RUNTIME_PASSWORD"])


@pytest.fixture
def session(database):
    with database.sessions() as session:
        try:
            yield session
        finally:
            session.rollback()
