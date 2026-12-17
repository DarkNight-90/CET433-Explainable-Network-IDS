"""Verify the independent replay handoff before any historical artifact load."""

import io
import json
from pathlib import Path

from backend.cet433_api.features import FEATURE_COLUMNS
from backend.cet433_api.schemas import ModelRegistration
from environment_smoke import serialization_smoke
from model_artifact import ARTIFACT_VERSION, MODEL_PACKAGES
from phase2.evidence import ARCHIVE_SHA, MANIFESTS, verify_custody

from .engine import ActiveModel
from .registry import ROOT, catalog, runtime_verified, sha

MODELS = {
    "logistic_regression": "LogisticRegression",
    "random_forest": "RandomForestClassifier",
    "lightgbm": "LGBMClassifier",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def bounded_file(root: Path, filename: str, max_size: int = 8 * 1024 * 1024):
    path = root / filename
    require(path.resolve() == path and path.is_file(), f"Missing or noncanonical handoff file: {filename}")
    with path.open("rb") as file:
        blob = file.read(max_size + 1)
    require(0 < len(blob) <= max_size, f"Unexpected handoff size: {filename}")
    return blob


def load(root: Path, row: dict) -> ActiveModel:
    from importlib.metadata import version
    from sklearn.exceptions import InconsistentVersionWarning
    from sklearn.pipeline import Pipeline
    from sklearn.utils.validation import check_is_fitted
    import joblib
    import warnings

    require(runtime_verified(), "The isolated ML runtime did not match the original lock.")
    serialization_smoke()
    registry = catalog()
    digests = {f"{entry['source_run'].split('-')[2].upper()}/{entry['family']}": entry["model"]["artifact_sha256"]
               for entry in registry}
    custody_bytes = bounded_file(root, "custody.json")
    verify_custody(json.loads(custody_bytes), digests)
    index = json.loads(bounded_file(root, "output_manifest.json"))
    identity = index["identity"]
    require(index["status"] == "complete_historical_match" and identity["archive_sha256"] == ARCHIVE_SHA
            and identity["manifest_sha256"] == MANIFESTS and identity["model_sha256"] == digests,
            "A successful independent replay bound to the original evidence is required.")
    documents = {}
    for name in ("artifact_verification.json", "environment_qualification.json", "binary_evaluation.json"):
        blob = bounded_file(root, name, 128 * 1024 * 1024 if name == "binary_evaluation.json" else 8 * 1024 * 1024)
        require(sha(blob) == index["files"][name], f"Replay handoff digest mismatch: {name}")
        documents[name] = json.loads(blob)
    verified = documents["artifact_verification.json"]
    evaluation = documents["binary_evaluation.json"]
    require(verified["custody"]["status"] == "producer_attestation_bound"
            and verified["custody"]["sha256"] == sha(custody_bytes)
            and documents["environment_qualification.json"]["status"] == "qualified"
            and evaluation["status"] == "complete_historical_match" and evaluation["identity"] == identity
            and set(evaluation["models"]) == set(digests)
            and all(record["historical_comparison"]["matches"] for record in evaluation["models"].values()),
            "Replay qualification, custody, or historical comparison is incomplete.")
    name = row["family"]
    stage = row["source_run"].split("-")[2].upper()
    source = verified["stages"][stage]
    require(source["manifest_sha256"] == MANIFESTS[stage]
            and source["snapshot_sha256"] == row["preprocessing_sha256"]
            and source["source_files"]["ids_utils.py"] == sha((ROOT / "ids_utils.py").read_bytes()),
            "The worker's preprocessing code differs from the verified source.")
    registration = ModelRegistration.model_validate(row["model"])
    blob = bounded_file(root, "model.joblib", 256 * 1024 * 1024)
    require(sha(blob) == registration.artifact_sha256, "Model artifact digest mismatch.")
    # The hash covers the exact immutable byte buffer given to the deserializer.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        artifact = joblib.load(io.BytesIO(blob))
    require(artifact["model_name"] == name and artifact["feature_cols"] == list(FEATURE_COLUMNS)
            and artifact["threshold"] == registration.decision_threshold
            and artifact["metadata"] == {"artifact_version": ARTIFACT_VERSION, "python": "3.13.18",
                                         "packages": {package: version(package) for package in MODEL_PACKAGES}},
            "The serialized metadata does not match the registered contract.")
    pipeline = artifact["pipeline"]
    require(type(pipeline) is Pipeline and tuple(pipeline.named_steps) == ("pre", "clf")
            and pipeline.named_steps["clf"].__class__.__name__ == MODELS[name]
            and list(pipeline.feature_names_in_) == list(FEATURE_COLUMNS)
            and list(pipeline.classes_) == row["class_order"], "The fitted pipeline does not match the contract.")
    check_is_fitted(pipeline)
    return ActiveModel(registration, pipeline)
