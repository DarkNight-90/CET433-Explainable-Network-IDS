"""Materialize only prespecified internal-validation rows for explanations and the demo."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RECOVERED = ROOT / "artifacts/generated/p2-m01b/recovery"


def selected_positions(frame, number):
    return frame.iloc[np.linspace(0, len(frame) - 1, min(number, len(frame)), dtype=int)].source_position.tolist()


def cohort(scores):
    salt = scores.group.str[:8].map(lambda value: int(value, 16))
    # All occurrences in an exact-feature group inherit the same protocol and salt.
    shifted = scores[scores.proto.ne("tcp") | ((salt % 4) == 0)]
    local = {}
    for key, actual, predicted in (("TP", 1, 1), ("TN", 0, 0), ("FP", 0, 1), ("FN", 1, 0)):
        rows = scores[(scores.label == actual) & (scores.binary_class == predicted)]
        local[key] = int(rows.source_position.iloc[0]) if len(rows) else None
    return {"baseline": selected_positions(scores, 32), "shifted": selected_positions(shifted, 32),
            "benchmark": selected_positions(scores, 100), "local": local}, shifted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    work = args.run
    metadata = json.loads((work/"split.json").read_text())
    manifest = json.loads((ROOT/"data/dataset_manifest.json").read_text())
    features = [name for name in manifest["schema"]["ordered_columns"] if name not in {"id","label","attack_cat"}]
    path = RECOVERED/"data/official/UNSW_NB15_training-set.csv"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metadata["training_sha256"]:
            raise ValueError("Training source changed")
    source = pd.read_csv(path)
    scores = pd.read_csv(work/"validation_scores.csv", dtype={"group": str})
    subsets, shifted = cohort(scores)
    positions = sorted(set(subsets["baseline"] + subsets["shifted"] + subsets["benchmark"] +
                           [value for value in subsets["local"].values() if value is not None]))
    chosen = source.iloc[positions]
    selected = scores.set_index("source_position").loc[positions]
    if not np.array_equal(chosen.label, selected.label):
        raise ValueError("Validation positions do not match")
    as_objects = chosen[features].astype(object).where(chosen[features].notna(), None)
    input_data = [{"source_position": index, "features": row} for index, row in
                  zip(positions, as_objects.to_dict(orient="records"), strict=True)]
    (work/"cohort.json").write_text(json.dumps({"samples": input_data, "subsets": subsets,
        "shifted_positions": shifted.source_position.tolist()}, allow_nan=False) + "\n")
    demo_positions = list(dict.fromkeys([value for value in subsets["local"].values() if value is not None] +
                                        subsets["benchmark"][:16]))
    source.iloc[demo_positions][features+["label","attack_cat"]].to_csv(work/"demo_approved_internal_validation.csv",
                                                                     index=False, quoting=csv.QUOTE_MINIMAL)
    (work/"demo_positions.json").write_text(json.dumps(demo_positions) + "\n")


if __name__ == "__main__":
    main()
