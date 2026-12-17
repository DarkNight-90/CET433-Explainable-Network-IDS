"""Register verified manifest summaries as historical metadata without loading any model."""

import json
from pathlib import Path

from sqlalchemy import select, text

from .config import Settings
from .db import Database
from .models import EvaluationRun, IngestionBatch, ModelMetric, ModelVersion


def seed(database: Database) -> None:
    catalog = json.loads(Path(__file__).with_name("historical_catalog.json").read_text(encoding="utf-8"))
    with database.transaction() as session:
        session.execute(text("SELECT pg_advisory_xact_lock(4330408)"))
        dataset = session.scalar(select(IngestionBatch).where(
            IngestionBatch.dataset_key == "cet433-historical-validation",
            IngestionBatch.source_sha256 == catalog[0]["dataset_sha256"],
        ))
        if dataset is None:
            dataset = IngestionBatch(dataset_key="cet433-historical-validation",
                                     source_name="UNSW-NB15 internal validation metadata",
                                     source_sha256=catalog[0]["dataset_sha256"], source_kind="historical",
                                     status="complete", row_count=0)
            session.add(dataset)
        for record in catalog:
            if session.scalar(select(EvaluationRun.id).where(EvaluationRun.run_key == record["run_key"])):
                continue
            version = ModelVersion(
                name=record["model"], version=record["experiment"], task="binary",
                artifact_sha256=record["artifact_sha256"], artifact_reference="manifest:" + record["manifest_sha256"],
                training_dataset_sha256=record["dataset_sha256"], training_split_sha256=record["split_sha256"],
                status="registered",
            )
            evaluation = EvaluationRun(
                run_key=record["run_key"], batch=dataset, model=version, status="complete",
                split_sha256=record["split_sha256"], code_sha256=record["code_sha256"],
                environment_sha256=record["environment_sha256"],
                provenance={key: record[key] for key in (
                    "manifest_sha256", "stage", "experiment", "matrix", "operating_point", "support",
                )} | {"source": "historical_manifest", "cutoff": .5},
            )
            evaluation.metrics = [ModelMetric(name=name, value=value, support=record["support"]["rows"])
                                  for name, value in record["metrics"].items()]
            session.add(evaluation)


if __name__ == "__main__":
    settings = Settings()
    if settings.app_mode == "local_demo":
        database = Database(settings)
        try:
            seed(database)
        finally:
            database.close()
