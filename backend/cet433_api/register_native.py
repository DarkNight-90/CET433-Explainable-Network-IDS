"""Register the same reviewed descriptor with the database, without loading a model."""

import argparse
import hashlib
import sys

from sqlalchemy import select, text

from .config import Settings
from .db import Database
from .models import ModelVersion
from .schemas import NativeRegistration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    data = sys.stdin.buffer.read(65537)
    if len(data) > 65536 or hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError("Native registration does not match the approved digest.")
    descriptor = NativeRegistration.model_validate_json(data)
    model = descriptor.model
    database = Database(Settings())
    try:
        with database.transaction() as session:
            session.execute(text("SELECT pg_advisory_xact_lock(4330809)"))
            reference = "native-registration:" + args.sha256
            current = session.scalar(select(ModelVersion).where(
                ModelVersion.name == model.name, ModelVersion.version == model.version, ModelVersion.task == model.task,
            ))
            if current:
                if (current.artifact_sha256 != model.artifact_sha256 or current.artifact_reference != reference
                        or current.status == "retired"):
                    raise ValueError("Conflicting or retired model registration.")
            else:
                session.add(ModelVersion(
                    name=model.name, version=model.version, task=model.task, artifact_sha256=model.artifact_sha256,
                    artifact_reference=reference, training_dataset_sha256=descriptor.dataset_sha256,
                    training_split_sha256=descriptor.split_sha256, status="registered",
                ))
    finally:
        database.close()


if __name__ == "__main__":
    main()
