"""Build exact-feature novelty reference from the training partition only."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from grouped_splits import feature_groups


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-csv", type=Path,
                        default=ROOT / "data/official/UNSW_NB15_training-set.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "artifacts/generated/final-evaluation/development_groups.json")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text())
    training_meta = manifest["files"]["training"]
    actual_sha = sha(args.training_csv)
    if actual_sha != training_meta["sha256"]:
        raise ValueError("Training partition checksum differs from the checked-in dataset manifest")
    ordered = manifest["schema"]["ordered_columns"]
    features = [name for name in ordered if name not in {"id", "label", "attack_cat"}]
    if len(features) != 42:
        raise ValueError("Dataset manifest does not declare the expected 42 features")
    frame = pd.read_csv(args.training_csv)
    if list(frame.columns) != ordered or len(frame) != training_meta["validation"]["rows"]:
        raise ValueError("Training dataset schema or row count differs from its manifest")
    if not frame["attack_cat"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("Training attack labels contain missing or non-text values")
    groups = feature_groups(frame.loc[:, features], features)
    payload = {
        "format": "cet433-exact-feature-development-groups-v1",
        "grouping_policy": "cet433-exact-groups-v1",
        "dataset_sha256": actual_sha,
        "feature_schema": "unsw-nb15-42-v1",
        "feature_order": features,
        "rows": int(len(frame)),
        "unique_exact_feature_groups": int(pd.Series(groups).nunique()),
        "group_ids": sorted(set(groups.tolist())),
        "scope": "All rows in the existing training partition; includes fit, candidate selection, threshold selection, internal validation, robustness and approved internal demonstration exposure.",
        "official_test_partition_read": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "sha256": sha(args.output),
                      "rows": payload["rows"], "groups": payload["unique_exact_feature_groups"],
                      "official_test_partition_read": False}))


if __name__ == "__main__":
    main()
