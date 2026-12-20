"""Admit a separately approved, data-only LightGBM artifact under a fixed preprocessing contract."""

import numpy as np
from lightgbm import Booster, LGBMClassifier
from sklearn.pipeline import Pipeline

from backend.cet433_api.features import ATTACK_FAMILIES, FEATURE_COLUMNS
from backend.cet433_api.schemas import NativeRegistration

from .activation import bounded_file, require
from .engine import ActiveModel
from .registry import catalog, runtime_verified, sha
from .native_preprocessing import NativeCategories


def load_native(root, approval_sha, active_id):
    require(runtime_verified(), "The isolated ML runtime is not qualified.")
    descriptor = bounded_file(root, "registration.json", 65536)
    require(sha(descriptor) == approval_sha, "The native registration digest differs from operator approval.")
    record = NativeRegistration.model_validate_json(descriptor)
    model = record.model
    historical = [item["model"] for item in catalog()]
    require(model.id == active_id and all(model.artifact_sha256 != item["artifact_sha256"]
                                         and str(model.id) != item["id"] for item in historical),
            "A historical artifact must use the producer-custody gate.")
    labels = ("Normal", "Attack") if model.task == "binary" else ATTACK_FAMILIES
    require(list(labels) == record.class_order
            and (model.decision_threshold is not None) == (model.task == "binary")
            and set(record.categories) == {"proto", "service", "state"}
            and all(0 < len(values) <= 512 and len(values) == len(set(values))
                    and all(0 < len(value) <= 32 and value == value.strip() for value in values)
                    for values in record.categories.values()), "Invalid native feature or label contract.")
    blob = bounded_file(root, "native-model.txt", 64 * 1024 * 1024)
    require(sha(blob) == model.artifact_sha256 and blob.startswith(b"tree\nversion=v4\n"),
            "Expected the exact approved native LightGBM text artifact.")
    booster = Booster(model_str=blob.decode("utf-8"))
    description = booster.dump_model()
    objective = description["objective"].split()[0]
    require(tuple(booster.feature_name()) == FEATURE_COLUMNS and booster.num_trees() > 0
            and ((model.task == "binary" and objective == "binary" and booster.num_model_per_iteration() == 1)
                 or (model.task == "multiclass" and objective == "multiclass"
                     and booster.num_model_per_iteration() == len(labels))),
            "Native model objective or feature order differs from registration.")
    booster.params["objective"] = objective
    clf = LGBMClassifier(n_jobs=2, verbose=-1)
    clf._Booster = booster
    clf._classes = np.array([0, 1] if model.task == "binary" else labels)
    clf._n_classes = len(labels)
    clf._n_features = clf._n_features_in = len(FEATURE_COLUMNS)
    clf._objective = objective
    clf.fitted_ = True
    pipeline = Pipeline([("pre", NativeCategories(record.categories, FEATURE_COLUMNS)), ("clf", clf)])
    entry = {
        "model": model.model_dump(mode="json"), "family": "lightgbm", "source_run": model.version,
        "manifest_sha256": approval_sha, "preprocessing_sha256": record.training_code_sha256,
        "preprocessing": record.preprocessing, "class_order": list(labels),
        "historical_metrics": {}, "runtime": {"python": "3.13.18"},
        "custody": "reviewed_native_descriptor", "artifact_verified": True, "available": True,
        "threshold_basis": "reviewed_registered_policy",
    }
    return ActiveModel(model, pipeline, "trusted_model"), entry


def load_research_bundle(root, approval_sha):
    """Verify the whole local research release before admitting either model."""
    import json

    payload = bounded_file(root, "deployment.json", 65536)
    require(sha(payload) == approval_sha, "Research deployment digest differs from approval.")
    release = json.loads(payload)
    models = release["models"]
    require(release["protocol_id"] == "cet433-final-native-v1" and set(models) == {"binary", "multiclass"},
            "Unexpected research release identity.")
    evidence = bounded_file(root, "research_evidence.json", 1024 * 1024)
    require(sha(evidence) == release["research_evidence_sha256"], "Research evidence hash differs.")
    verified_evidence = json.loads(evidence)
    require(verified_evidence["status"] == "complete" and
            verified_evidence["native_validation"]["binary"]["exact_classes"] and
            verified_evidence["native_validation"]["multiclass"]["exact_classes"] and
            verified_evidence["binary_shap"]["validated"], "Research release checks are incomplete.")
    admitted = []
    for task, item in models.items():
        directory = root / task
        registration = bounded_file(directory, "registration.json", 65536)
        require(sha(registration) == item["registration_sha256"], "Registration digest mismatch.")
        record = NativeRegistration.model_validate_json(registration)
        validation = bounded_file(directory, "validation.json", 16 * 1024 * 1024)
        preprocessing = bounded_file(directory, "preprocessing.json", 65536)
        parity = bounded_file(directory, "parity.json", 65536)
        require(sha(validation) == record.validation_sha256 and
                sha(preprocessing) == item["preprocessing_sha256"] and sha(parity) == item["parity_sha256"] and
                record.model.task == task and json.loads(preprocessing)["categories"] == record.categories and
                tuple(json.loads(preprocessing)["feature_order"]) == FEATURE_COLUMNS and
                verified_evidence["native_validation"][task]["artifact_sha256"] == record.model.artifact_sha256 and
                verified_evidence["native_validation"][task]["max_absolute_error"] <= 1e-12 and
                json.loads(parity)["exact_classes"] is True and json.loads(parity)["max_absolute_error"] <= 1e-12,
                "Validation, preprocessing or parity evidence differs.")
        model, entry = load_native(directory, item["registration_sha256"], record.model.id)
        metrics = json.loads(validation)
        entry.update(research_protocol=release["protocol_id"], research_evidence_sha256=release["research_evidence_sha256"],
                     preprocessing_sha256=item["preprocessing_sha256"],
                     validation_sha256=record.validation_sha256, provenance="new_local_controlled_research",
                     validation_result={
                         "f1": (metrics["frozen_operating_point"]["f1"] if task == "binary" else metrics["macro"]["f1"]),
                         "metric": "F1 at frozen OOF threshold" if task == "binary" else "Macro-F1",
                         "jointly_feasible": metrics.get("jointly_feasible"),
                     })
        if task == "binary":
            entry["threshold_basis"] = "fit_only_oof_research_policy"
        admitted.append((model, entry))
    return admitted
