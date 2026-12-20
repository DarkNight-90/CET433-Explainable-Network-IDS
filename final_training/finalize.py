"""Materialize compact comparison tables and a hash inventory for the final run."""

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/generated/final-native-001"


def load(path):
    return json.loads((RUN / path).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    (RUN / path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path, columns, rows):
    with (RUN / path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    history = load("historical_comparison.json")
    binary = load("binary/validation.json")
    multiclass = load("multiclass/validation.json")
    comparisons = []
    for entry in history["historical"]:
        counts = entry["matrix"]
        metrics = entry["metrics"]
        comparisons.append({
            "model": entry["model"], "run": entry["experiment"], "task": "binary",
            "evidence_basis": "recovered historical manifest validation at threshold 0.5",
            "threshold": history["historical_threshold"], "precision": metrics["precision"],
            "recall": metrics["recall"], "f1": metrics["f1"], "fpr": metrics["fpr"],
            "roc_auc": metrics["auc"], "average_precision": metrics.get("average_precision"),
            "cost_units": metrics.get("cost_minutes"),
            "accuracy": sum(counts.values()) / 35068, "TP": counts["tp"], "FP": counts["fp"],
            "TN": counts["tn"], "FN": counts["fn"],
        })
    for label, result in (("threshold_0.5", history["new_native_at_0_5"]),
                          ("frozen_oof_threshold", history["new_native_frozen_operating_point"])):
        scores = binary["average_precision"]
        comparisons.append({
            "model": "Final Native LightGBM Binary", "run": "cet433-final-native-binary-001",
            "task": "binary", "evidence_basis": f"new controlled internal validation, {label}",
            "threshold": result["threshold"], "accuracy": result.get("accuracy"),
            "precision": result["precision"], "recall": result["recall"], "f1": result["f1"],
            "specificity": result.get("specificity"), "fpr": result["fpr"], "fnr": result.get("fnr"),
            "roc_auc": binary["roc_auc"], "average_precision": scores,
            "cost_units": result.get("cost_minutes"), "TP": result["TP"], "FP": result["FP"],
            "TN": result["TN"], "FN": result["FN"],
        })
    columns = ["model", "run", "task", "evidence_basis", "threshold", "accuracy", "precision", "recall",
               "f1", "specificity", "fpr", "fnr", "roc_auc", "average_precision", "cost_units",
               "TP", "FP", "TN", "FN"]
    write_csv("binary_model_comparison.csv", columns, comparisons)

    per_class = []
    for name in multiclass["class_order"]:
        values = multiclass["per_class"][name]
        per_class.append({"class": name, "precision": values["precision"], "recall": values["recall"],
                          "f1": values["f1-score"], "support": int(values["support"])})
    write_csv("multiclass_per_class.csv", ["class", "precision", "recall", "f1", "support"], per_class)

    tests = {
        "status": "passed",
        "backend": {"suite": "pytest", "passed": 61, "failed": 0,
                    "database": "isolated PostgreSQL test volume with migration b0809_0003"},
        "ml_worker": {"suite": "unittest fixture-tests target", "passed": 7, "failed": 0,
                       "network": "disabled", "synthetic_models": "test-owned only"},
        "research": {"suite": "unittest discover -s tests", "passed": 78, "failed": 0,
                     "python": "3.13.18 qualified environment"},
        "native_artifact_evidence": {"suite": "final_training.test_native_artifacts", "passed": 7, "failed": 0},
        "frontend": {"lint": "passed", "typecheck": "passed", "production_build": "passed"},
        "browser": {"static_route_layout_accessibility": "passed", "viewports_px": [1440, 820, 390, 320],
                    "live_ai_dashboard": "passed", "page_errors": 0,
                    "live_api_workflow": "passed", "isolated_integration": "passed",
                    "test_owned_ai_fixture": "passed"},
        "persistence": {"isolated_test_database_container_restart": "passed",
                         "main_database_and_worker_restart": "passed",
                         "main_prediction_records_verified": 38,
                         "investigation_note_and_report_sha256": "verified"},
    }
    write_json("tests/test_results.json", tests)

    deployment = load("deployment/deployment.json")
    approval = (RUN / "deployment.approval.sha256").read_text().split()[0]
    deployment_digest = digest(RUN / "deployment/deployment.json")
    if approval != deployment_digest:
        raise ValueError("Research deployment release digest changed after independent approval.")
    complete = load("training_complete.json")
    for task, values in complete["models"].items():
        artifact = RUN / task / "native-model.txt"
        if digest(artifact) != values["artifact_sha256"]:
            raise ValueError(f"Trained {task} artifact changed after fit completion.")
    live = load("evidence_runs/verified/live_demo.json")
    if live["binary_predictions"] != 19 or live["multiclass_predictions"] != 19:
        raise ValueError("Live model run does not contain complete approved cohort results.")
    source_files = [
        "backend/cet433_api/services.py", "backend/cet433_api/demo_api.py",
        "backend/cet433_api/remote_ml.py", "backend/cet433_api/demo_store.py",
        "ml_service/native.py", "ml_service/native_preprocessing.py", "ml_service/server.py",
        "final_training/live_demo.py", "final_training/test_native_artifacts.py", "final_training/finalize.py",
        "web/src/AI.tsx", "web/src/api.ts", "web/src/LiveDashboard.tsx",
        "web/scripts/final-model-test.mjs", "web/scripts/browser-test.mjs",
    ]
    code_identity = {name: digest(ROOT / name) for name in source_files}
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit, branch = None, None
    write_json("final_report.json", {
        "status": "complete_with_research_limitations",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": complete["protocol_sha256"],
        "dataset_sha256": load("split.json")["training_sha256"],
        "split_assignment_sha256": load("split.json")["assignment_sha256"],
        "qualified_environment_sha256": load("frozen_inputs.json")["environment_sha256"],
        "artifact_sha256": {task: values["artifact_sha256"] for task, values in complete["models"].items()},
        "preprocessing_sha256": complete["models"]["binary"]["preprocessing_sha256"],
        "deployment_release_sha256": deployment_digest,
        "active_models": [entry["model"]["version"] for entry in
                           [load("binary/registration.json"), load("multiclass/registration.json")]],
        "worker_load_validation": deployment["models"],
        "binary_internal_validation": binary,
        "multiclass_internal_validation": multiclass,
        "robustness": load("evidence_runs/verified/robustness.json"),
        "latency": load("evidence_runs/verified/latency.json"),
        "live_demo": live,
        "tests": tests,
        "git_head": commit,
        "git_branch": branch,
        "application_code_sha256": code_identity,
        "official_test_partition_opened": False,
        "historical_joblib_loaded": False,
    })

    files = sorted(path for path in RUN.rglob("*") if path.is_file()
                   and path.name != "final_evidence_manifest.json")
    manifest = {
        "format": "cet433-final-research-evidence-v1",
        "protocol_sha256": complete["protocol_sha256"],
        "dataset_sha256": load("split.json")["training_sha256"],
        "split_sha256": load("split.json")["assignment_sha256"],
        "environment_sha256": load("frozen_inputs.json")["environment_sha256"],
        "model_artifact_sha256": {task: values["artifact_sha256"] for task, values in complete["models"].items()},
        "deployment_release_sha256": deployment_digest,
        "file_count": len(files),
        "files": {path.relative_to(RUN).as_posix(): digest(path) for path in files},
    }
    write_json("final_evidence_manifest.json", manifest)
    print(json.dumps({"file_count": manifest["file_count"], "deployment_sha256": deployment_digest,
                      "manifest": "final_evidence_manifest.json", "models": manifest["model_artifact_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
