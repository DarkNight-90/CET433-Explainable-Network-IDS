"""Database engine and explicit transaction boundary."""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import Settings

SCHEMA_HEAD = "b0809_0003"


class Base(DeclarativeBase):
    pass


class Database:
    def __init__(self, settings: Settings):
        self.engine = create_engine(
            settings.database_url, pool_pre_ping=True, pool_size=5, max_overflow=0, pool_timeout=3,
            hide_parameters=True, connect_args={"connect_timeout": 3, "options": "-c timezone=UTC -c statement_timeout=5000"},
        )
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def transaction(self) -> Iterator[Session]:
        with self.sessions.begin() as session:
            yield session

    def close(self) -> None:
        self.engine.dispose()
