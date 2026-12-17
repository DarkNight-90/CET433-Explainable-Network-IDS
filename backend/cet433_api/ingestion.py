"""Validate bounded CSV batches before entering a database transaction."""

import csv
import hashlib
import io
import re
from pathlib import PurePosixPath

from pydantic import ValidationError
from sqlalchemy import insert
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from .demo_errors import OperationError
from .features import ATTACK_FAMILIES, FEATURE_COLUMNS, UNSWFeatures
from .models import IngestionBatch, NetworkFlow

MAX_ROWS = 10_000
CATEGORICAL = {"proto", "service", "state"}
FLOATS = {"dur", "rate", "sload", "dload", "sinpkt", "dinpkt", "sjit", "djit", "tcprtt", "synack", "ackdat"}
OPTIONAL = {"id", "label", "attack_cat"}
TEST_DIGEST = "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559"


def invalid(message: str) -> OperationError:
    return OperationError(422, "INVALID_CSV", message)


def validate_upload(filename: str) -> None:
    if not filename.lower().endswith(".csv") or PurePosixPath(filename).name != filename or "\\" in filename:
        raise invalid("Use a CSV file name without path components.")
    normalized = re.sub(r"[^a-z0-9]", "", filename.casefold())
    if "testing" in normalized or "holdout" in normalized or normalized == "unswnb15testsetcsv":
        raise OperationError(422, "HOLDOUT_PROTECTED", "The official test partition is reserved.")


def integer(value: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]{1,19}", value):
        raise ValueError
    result = int(value)
    if not -(2**63) <= result < 2**63:
        raise ValueError
    return result


def parse_csv(filename: str, content: bytes) -> tuple[str, list[dict]]:
    validate_upload(filename)
    digest = hashlib.sha256(content).hexdigest()
    if digest == TEST_DIGEST:
        raise OperationError(422, "HOLDOUT_PROTECTED", "The official test partition is reserved.")
    parsed = []
    try:
        rows = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
        header = next(rows, [])
        columns = set(header)
        if (len(columns) != len(header) or not set(FEATURE_COLUMNS) <= columns
                or columns - set(FEATURE_COLUMNS) - OPTIONAL
                or ("label" in columns) != ("attack_cat" in columns)):
            raise invalid("Require all 42 exact feature names once, with optional id and paired label/attack_cat.")
        for index, cells in enumerate(rows, 1):
            if index > MAX_ROWS:
                raise OperationError(413, "ROW_LIMIT_EXCEEDED", f"Import at most {MAX_ROWS:,} rows per batch.")
            if len(cells) != len(header) or any("\x00" in cell or len(cell) > 1024 for cell in cells):
                raise invalid(f"Invalid fields at data row {index}.")
            row = {key: cell.strip() for key, cell in zip(header, cells, strict=True)}
            try:
                converted = {}
                for key in FEATURE_COLUMNS:
                    value = row[key]
                    if value == "" or value in {"NA", "N/A", "NULL"}:
                        converted[key] = None
                    elif key in CATEGORICAL:
                        converted[key] = value
                    elif key in FLOATS:
                        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value):
                            raise ValueError
                        converted[key] = float(value)
                    else:
                        converted[key] = integer(value)
                features = UNSWFeatures.model_validate(converted)
                label = integer(row["label"]) if row.get("label") else None
                family = row.get("attack_cat") or None
                if (label is None) != (family is None) or (family is not None and (
                    family not in ATTACK_FAMILIES or label != int(family != "Normal")
                )):
                    raise ValueError
                parsed.append(features.model_dump() | {
                    "row_number": index, "source_row_id": integer(row["id"]) if row.get("id") else None,
                    "ground_truth_label": label, "ground_truth_family": family,
                })
            except (ValueError, ValidationError) as exc:
                raise invalid(f"Invalid feature, row ID, or ground-truth pair at data row {index}.") from exc
    except (UnicodeError, csv.Error) as exc:
        raise invalid("Use well-formed UTF-8 CSV.") from exc
    if not parsed:
        raise invalid("The CSV must contain at least one flow.")
    return digest, parsed


def persist_import(session: Session, dataset_key: str, filename: str, digest: str, rows: list[dict]) -> IngestionBatch:
    batch_id = session.scalar(pg_insert(IngestionBatch).values(
        dataset_key=dataset_key, source_sha256=digest, source_name=filename, source_kind="import",
        row_count=len(rows), status="complete",
    ).on_conflict_do_nothing(constraint="uq_import_source").returning(IngestionBatch.id))
    if batch_id is None:
        raise OperationError(409, "DUPLICATE_IMPORT", "This exact CSV is already in the selected dataset.")
    for start in range(0, len(rows), 500):
        session.execute(insert(NetworkFlow), [row | {"batch_id": batch_id} for row in rows[start:start + 500]])
    return session.get(IngestionBatch, batch_id)
