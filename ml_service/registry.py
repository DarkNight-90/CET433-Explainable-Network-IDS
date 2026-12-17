"""Registry metadata is admitted independently from executable model objects."""

import hashlib
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import re
import sys
from uuid import NAMESPACE_URL, uuid5

from backend.cet433_api.schemas import ModelRegistration
from environment_smoke import platform_supported
from phase2.evidence import LOCK_SHA, MANIFESTS

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "backend/cet433_api/historical_catalog.json"


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def runtime_verified() -> bool:
    lock = ROOT / "ml_service/research.lock"
    pins = re.findall(r"^([\w-]+)==([\w.]+) \\$",
                     lock.read_text(encoding="utf-8"), re.MULTILINE)
    try:
        matched = (platform.python_version() == "3.13.18" and platform_supported() and sys.prefix != sys.base_prefix
                   and sha(lock.read_bytes()) == LOCK_SHA and len(pins) == 27
                   and all(version(name) == pin for name, pin in pins))
        if matched:
            for module in ("lightgbm", "shap", "sklearn", "joblib"):
                import_module(module)
        return matched
    except (ImportError, OSError, PackageNotFoundError):
        return False


def catalog() -> list[dict]:
    result = []
    for row in json.loads(CATALOG.read_text(encoding="utf-8")):
        identity = ModelRegistration(
            id=uuid5(NAMESPACE_URL, f"cet433:{row['experiment']}:{row['artifact_sha256']}"),
            name=row["model"], version=row["experiment"], task="binary", artifact_sha256=row["artifact_sha256"],
            decision_threshold=row["operating_point"]["threshold"],
        )
        result.append({
            "model": identity.model_dump(mode="json"), "family": row["run_key"].split("-", 2)[2],
            "source_run": row["experiment"], "manifest_sha256": MANIFESTS[row["stage"]],
            "preprocessing_sha256": row["code_sha256"], "preprocessing": "Reviewed source snapshot and fitted pipeline",
            "class_order": [0, 1], "historical_metrics": row["metrics"], "historical_support": row["support"],
            "runtime": {"python": "3.13.18", "lock_sha256": LOCK_SHA},
            "custody": "pending", "artifact_verified": False, "available": False,
            "threshold_basis": "historical_descriptive_infeasible",
        })
    return result
