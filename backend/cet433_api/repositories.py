"""Parameterized persistence operations below the service boundary."""

from sqlalchemy import text
from sqlalchemy.orm import Session


class HealthRepository:
    def __init__(self, session: Session):
        self.session = session

    def schema_revisions(self) -> set[str]:
        return set(self.session.scalars(text("SELECT version_num FROM alembic_version")))
