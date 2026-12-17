"""Run the controlled validation-only P2-M01B replay."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import warnings

from colab_acceptance import load_verified_split
from grouped_splits import model_feature_columns
from ids_utils import prepare_features
from m03_validation_audit import file_digest, require
from model_artifact import ARTIFACT_VERSION, MODEL_PACKAGES

from .evidence import (
    ARCHIVE_SHA, ASSIGNMENT, LOCK, MANIFESTS, RECOVERY, ROOT, TRAINING, model_hashes,
    readable, recover, run_path, verify_artifacts, verify_custody,
)
from .metrics import attack_scores, evaluate, historical_comparison
from .outputs import publish
from .runtime import qualify

CODE = (
    "p2_m01b.py", "phase2/__init__.py", "phase2/evidence.py", "phase2/replay.py",
    "phase2/metrics.py", "phase2/outputs.py", "phase2/runtime.py", "colab_acceptance.py", "colab_preflight.py",
    "colab_snapshot.py", "grouped_splits.py", "ids_utils.py", "environment_smoke.py", "model_artifact.py",
    "m03_validation_audit.py", "stage_a.py", "stage_b.py",
)
VALIDATION_ID = "ordered_position_group_label_sha256"
CLASSIFIERS = {
    "logistic_regression": ("sklearn.linear_model._logistic", "LogisticRegression"),
    "random_forest": ("sklearn.ensemble._forest", "RandomForestClassifier"),
    "lightgbm": ("lightgbm.sklearn", "LGBMClassifier"),
}


def frozen_validation(root, manifests):
    dataset = json.loads((ROOT / "data/dataset_manifest.json").read_text(encoding="utf-8"))
    raw, plan, observed = load_verified_split(ROOT, readable(root / TRAINING), readable(root / ASSIGNMENT))
    for manifest in manifests.values():
        for key in ("rows", "groups", "support", "training_sha256", "assignment_sha256",
                    "fit_validation_group_overlap", "cv_group_overlap"):
            require(observed[key] == manifest["split"][key], f"Recovered split differs from run: {key}")
    positions = plan.validation
    validation = raw.iloc[positions]
    features = prepare_features(validation, model_feature_columns(dataset))
    labels = validation.label.to_numpy()
    groups = plan.groups[positions]
    require(len(positions) == 35_068 and int(labels.sum()) == 23_868, "Unexpected validation labels or membership.")
    ordered = hashlib.sha256()
    for position, group, label in zip(positions, groups, labels, strict=True):
        ordered.update(f"{position},{group},{label}\n".encode("ascii"))
    return features, labels, positions, groups, observed | {VALIDATION_ID: ordered.hexdigest()}


def verified_scores(root, stage, name, manifest, features):
    """Called only after this invocation verifies custody and qualifies its own runtime."""
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning
    from sklearn.pipeline import Pipeline
    from sklearn.utils.validation import check_is_fitted

    record = manifest["models"][name]
    blob = readable(run_path(root, stage) / f"{name}.joblib").read_bytes()
    require(hashlib.sha256(blob).hexdigest() == record["artifact"]["sha256"],
            f"Model bytes changed before deserialization: {stage}/{name}")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        artifact = joblib.load(io.BytesIO(blob))
    columns = list(features.columns)
    require(artifact["model_name"] == name and artifact["feature_cols"] == columns
            and artifact["threshold"] == record["validation"]["threshold_selection"]["threshold"]
            and artifact["metadata"] == {
                "artifact_version": ARTIFACT_VERSION, "python": manifest["python"],
                "packages": {key: manifest["package_versions"][key] for key in MODEL_PACKAGES},
            }, f"Artifact metadata differs: {stage}/{name}")
    pipeline = artifact["pipeline"]
    require(type(pipeline) is Pipeline and tuple(pipeline.named_steps) == ("pre", "clf")
            and list(pipeline.feature_names_in_) == columns, f"Pipeline schema differs: {stage}/{name}")
    check_is_fitted(pipeline)
    classifier = pipeline.named_steps["clf"]
    params = manifest["model_parameters"][name] if stage == "A" else record["model_parameters"]
    require((type(classifier).__module__, type(classifier).__name__) == CLASSIFIERS[name]
            and classifier.get_params() == params, f"Classifier or parameters differ: {stage}/{name}")
    return attack_scores(pipeline, features)


def run(archive, output, custody_path=None):
    import pandas as pd
    from threadpoolctl import threadpool_limits

    require(output.resolve() == output and output.is_relative_to(RECOVERY.parent) and not output.exists()
            and not output.is_relative_to(RECOVERY),
            "Choose an unused, canonical output directory under artifacts/generated/p2-m01b.")
    count = recover(archive)
    manifests, stages, pins = verify_artifacts(RECOVERY)
    environment = qualify(RECOVERY / LOCK, pins)
    features, labels, positions, groups, split = frozen_validation(RECOVERY, manifests)
    hashes = model_hashes(manifests)
    identity = {
        "archive_sha256": ARCHIVE_SHA, "manifest_sha256": MANIFESTS, "model_sha256": hashes,
        "snapshot_sha256": {stage: manifest["snapshot_sha256"] for stage, manifest in manifests.items()},
        "training_sha256": split["training_sha256"], "assignment_codes_sha256": split["assignment_sha256"],
        "assignment_file_sha256": manifests["A"]["frozen_assignment_file_sha256"],
        "dataset_manifest_sha256": manifests["A"]["dataset_manifest_sha256"],
        "split_manifest_sha256": manifests["A"]["frozen_split_manifest_sha256"],
        VALIDATION_ID: split[VALIDATION_ID], "ordered_feature_columns": list(features.columns),
        "git_base_head": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "code_files_sha256": {path: file_digest(ROOT / path) for path in CODE},
        "dependency_lock_sha256": environment["lock_sha256"],
    }
    custody = {"status": "original_producer_confirmation_missing"}
    blockers = []
    if custody_path is None:
        blockers.append("Original-producer custody confirmation for the exact five joblib artifacts is missing.")
    else:
        try:
            require(custody_path.suffix.lower() == ".json", "Custody confirmation must be a JSON record.")
            blob = readable(custody_path).read_bytes()
            record = verify_custody(json.loads(blob), hashes)
            custody = {"status": "producer_attestation_bound", "sha256": hashlib.sha256(blob).hexdigest(),
                       "attestation": record}
        except (ValueError, OSError) as exc:
            custody = {"status": "producer_attestation_invalid", "error": str(exc)}
            blockers.append(f"Custody confirmation failed. {exc}")
    if environment["status"] != "qualified":
        failed = [name for name, passed in environment["checks"].items() if not passed]
        blockers.append(f"Local environment qualification failed for {', '.join(failed)}.")

    results, sweeps = {}, []
    scores = pd.DataFrame({"training_position_zero_based": positions, "feature_group": groups, "label": labels})
    if not blockers:
        with threadpool_limits(limits=2):
            for stage, manifest in manifests.items():
                for name, record in manifest["models"].items():
                    key = f"{stage}/{name}"
                    predictions = verified_scores(RECOVERY, stage, name, manifest, features)
                    result, sweep = evaluate(labels, predictions)
                    comparison = historical_comparison(record["validation"], result)
                    results[key] = result | {"historical_comparison": comparison, "model_sha256": hashes[key]}
                    sweeps.append(sweep.assign(model=key, model_sha256=hashes[key]))
                    scores[key] = predictions

    artifacts = {"status": "integrity_verified", "custody": custody, "archive_path": str(archive),
                 "recovered_member_count": count, "official_test": "not opened or extracted",
                 "split": split, "stages": stages, "identity": identity}
    status = "blocked" if blockers else (
        "complete_historical_match" if all(result["historical_comparison"]["matches"] for result in results.values())
        else "complete_historical_differences"
    )
    report = {"status": status, "identity": identity, "blockers": blockers, "models": results}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replay-", dir=output.parent) as temporary:
        staged = Path(temporary) / "results"
        staged.mkdir(mode=0o700)
        publish(staged, report, environment, artifacts, scores, sweeps)
        staged.rename(output)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--custody", type=Path, help="A recorded firsthand attestation from the original producer")
    args = parser.parse_args()
    status = run(args.archive.absolute(), args.output.absolute(), args.custody.absolute() if args.custody else None)
    print(f"{status} | {args.output}")
    return {"complete_historical_match": 0, "blocked": 2, "complete_historical_differences": 3}[status]
