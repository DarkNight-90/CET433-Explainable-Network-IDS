"""Export metadata only from the two hash-pinned run manifests."""

import argparse
import hashlib
import json
from pathlib import Path

ANCHORS = {
    "a": "06e2b2b72439dde7d75f54e5e2f2d3a6c88966febbc62002ee8629e68b0a975d",
    "b": "440fe941bec04763b61f9191d4241c22ed4d57bb113f3ced9d467039f31bb345",
}
NAMES = {"logistic_regression": "Logistic Regression", "random_forest": "Random Forest", "lightgbm": "LightGBM"}


def build(runs: Path):
    catalog = []
    for stage, anchor in ANCHORS.items():
        manifest = (runs / f"m03-stage-{stage}-001" / "run_manifest.json").read_bytes()
        if hashlib.sha256(manifest).hexdigest() != anchor:
            raise ValueError(f"Historical Stage {stage.upper()} manifest digest mismatch.")
        run = json.loads(manifest)
        for index, (name, record) in enumerate(run["models"].items(), 1):
            validation = record["validation"]
            point = validation["at_0_5"]
            if validation["support"] != {"rows": 35068, "attack": 23868, "normal": 11200} or run["official_test"] != "not opened":
                raise ValueError("Unexpected research cohort.")
            catalog.append({
                "run_key": f"{stage}-{index}-{name}", "model": ("Tuned " if stage == "b" else "") + NAMES[name],
                "experiment": run["run_id"], "stage": stage.upper(), "manifest_sha256": anchor,
                "artifact_sha256": record["artifact"]["sha256"], "dataset_sha256": run["training_dataset_sha256"],
                "split_sha256": run["frozen_assignment_codes_sha256"], "code_sha256": run["snapshot_sha256"],
                "environment_sha256": run["dependency_lock_sha256"], "support": validation["support"],
                "metrics": {key: point[key] for key in ("precision", "recall", "f1", "fpr", "cost_minutes")}
                | {"auc": validation["roc_auc"]},
                "matrix": {key.lower(): point[key] for key in ("TP", "FP", "TN", "FN")},
                "operating_point": validation["threshold_selection"],
            })
    return catalog


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.runs), indent=2, allow_nan=False))
