"""Seed or verify a synthetic row across an externally orchestrated database restart."""

import argparse
from uuid import UUID

from sqlalchemy import select, text

from cet433_api.config import Settings
from cet433_api.db import Database
from cet433_api.models import IngestionBatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seed", "check"))
    parser.add_argument("marker", type=UUID)
    args = parser.parse_args()
    settings = Settings()
    if (settings.environment, settings.db_host, settings.db_name, settings.db_user) != (
        "test", "db-test", "cet433_test", "cet433_schema",
    ):
        raise RuntimeError("Persistence fixtures require the separate testing service and database.")
    database = Database(settings)
    try:
        with database.transaction() as session:
            if session.scalar(text("SELECT current_database()")) != "cet433_test":
                raise RuntimeError("Unexpected database for the synthetic fixture.")
            key = f"synthetic-restart-{args.marker}"
            if args.mode == "seed":
                session.add(IngestionBatch(id=args.marker, dataset_key=key, source_name="fixture.csv", source_sha256="6" * 64))
            else:
                batch = session.scalar(select(IngestionBatch).where(IngestionBatch.id == args.marker))
                if batch is None or batch.dataset_key != key or batch.source_sha256 != "6" * 64:
                    raise RuntimeError("Synthetic marker did not persist.")
            started = session.scalar(text("SELECT pg_postmaster_start_time()"))
        print(f"{args.mode}: synthetic marker {args.marker}, PostgreSQL started at {started.isoformat()}")
    finally:
        database.close()


if __name__ == "__main__":
    main()
