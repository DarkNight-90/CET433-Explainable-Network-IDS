"""Alembic online runner, serialized per PostgreSQL database."""

import logging
from logging.config import fileConfig

from alembic import context
from sqlalchemy import text

from cet433_api import models
from cet433_api.config import Settings
from cet433_api.db import Database

if context.config.config_file_name:
    fileConfig(context.config.config_file_name, disable_existing_loggers=False)

logger = logging.getLogger("alembic")


def run() -> None:
    if context.is_offline_mode():
        context.configure(dialect_name="postgresql", target_metadata=models.Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
        return
    database = Database(Settings())
    try:
        with database.engine.begin() as connection:
            connection.execute(text("SELECT pg_advisory_xact_lock(4330102)"))
            context.configure(connection=connection, target_metadata=models.Base.metadata, compare_type=True)
            context.run_migrations()
            logger.info("Schema command completed in the database transaction.")
    finally:
        database.close()


run()
