"""Frozen fit-only selection, native export, and one internal validation replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score, average_precision_score

from colab_acceptance import load_verified_split
from grouped_splits import model_feature_columns
from ids_utils import CATEGORICAL_COLS, prepare_features
from ml_service.native_preprocessing import NativeCategories
from phase2.metrics import evaluate
from phase2.runtime import qualify


FAMILIES = ("Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms")
RECOVERED = ROOT / "artifacts/generated/p2-m01b/recovery"
HISTORICAL = ROOT / "backend/cet433_api/historical_catalog.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda obj: obj.item()) + "\n")


def journal(folder, **value):
    with (folder / "fit_journal.jsonl").open("a") as out:
        out.write(json.dumps(value, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def vocabulary(frame):
    return {col: sorted(frame[col].dropna().unique().tolist()) for col in CATEGORICAL_COLS}


def params(protocol, candidate, task):
    return protocol["training_controls"] | {k: v for k, v in candidate.items() if k != "name"} | {
        "random_state": protocol["seed"], "n_jobs": protocol["threads"], "class_weight": "balanced",
        "objective": task,
    }


def fit(folder, protocol, task, candidate, partition, x, y):
    start = perf_counter()
    configuration = params(protocol, candidate, task)
    journal(folder, event="fit_started", task=task, candidate=candidate["name"], partition=partition, rows=len(y),
            parameters=configuration)
    try:
        model = lgb.LGBMClassifier(**configuration).fit(x, y, categorical_feature=list(CATEGORICAL_COLS))
    except Exception as exc:
        journal(folder, event="fit_failed", task=task, candidate=candidate["name"], partition=partition,
                error=repr(exc))
        raise
    journal(folder, event="fit_completed", task=task, candidate=candidate["name"], partition=partition,
            seconds=perf_counter() - start, iterations=model.booster_.current_iteration())
    print(f"{task} {candidate['name']} {partition} completed", flush=True)
    return model


def multiclass_metrics(labels, scores):
    predicted = scores.argmax(axis=1)
    indices = np.arange(len(FAMILIES))
    result = {average: dict(zip(("precision", "recall", "f1"), precision_recall_fscore_support(
        labels, predicted, labels=indices, average=average, zero_division=0,
    )[:3], strict=True)) for average in ("macro", "micro", "weighted")}
    report = classification_report(labels, predicted, labels=indices, target_names=FAMILIES,
                                   output_dict=True, zero_division=0)
    return result | {
        "accuracy": accuracy_score(labels, predicted),
        "per_class": {family: report[family] for family in FAMILIES},
        "confusion_matrix": confusion_matrix(labels, predicted, labels=indices).tolist(),
        "class_order": FAMILIES,
    }


def binary_at(labels, score, cutoff):
    predicted = score >= cutoff
    tn, fp, fn, tp = (int(x) for x in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    return {"threshold": cutoff, "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "recall": tp / (tp + fn), "fpr": fp / (fp + tn), "precision": tp / (tp + fp) if tp + fp else 0,
            "f1": 2 * tp / (2 * tp + fp + fn), "cost_minutes": 5 * fp + 120 * fn,
            "jointly_feasible": tp * 100 >= 95 * (tp + fn) and fp * 100 < fp + tn}


def choose(folder, protocol, task, folds, labels):
    results = []
    oof_records = []
    for index, candidate in enumerate(protocol[f"{task}_candidates"]):
        oof = np.full((len(labels), 2 if task == "binary" else len(FAMILIES)), np.nan)
        metrics = []
        for i, (x, x_out, train, test) in enumerate(folds):
            model = fit(folder, protocol, task, candidate, i, x, labels[train])
            expected = np.arange(oof.shape[1])
            if not np.array_equal(model.classes_, expected):
                raise ValueError(f"{task} fold {i} class contract violated")
            scores = model.predict_proba(x_out, validate_features=True)
            oof[test] = scores
            if task == "multiclass":
                row = multiclass_metrics(labels[test], scores)
            else:
                y, p = labels[test], scores[:, 1]
                row = binary_at(y, p, .5) | {"average_precision": average_precision_score(y, p),
                                             "roc_auc": roc_auc_score(y, p)}
            metrics.append({"fold": i, "fit_support": len(train), "held_support": len(test), "metrics": row})
        if not np.isfinite(oof).all() or not np.allclose(oof.sum(axis=1), 1, atol=1e-12, rtol=0):
            raise ValueError("Incomplete or invalid out-of-fold scores")
        if task == "binary":
            summary, _ = evaluate(labels, oof[:, 1])
            operating = summary["selected"]
            rank = (not summary["jointly_feasible"], operating["cost_minutes"], -summary["average_precision"],
                    -operating["f1"], -summary["roc_auc"], index)
            pooled = {k: summary[k] for k in ("selected", "average_precision", "roc_auc",
                                             "best_recall_under_fpr_limit", "lowest_fpr_at_recall_floor")}
        else:
            macro = np.mean([row["metrics"]["macro"]["f1"] for row in metrics])
            rank = (-float(macro), index)
            pooled = multiclass_metrics(labels, oof) | {"mean_fold_macro_f1": macro}
        results.append({"candidate": candidate, "folds": metrics, "oof": pooled, "ranking": rank})
        oof_records.append(oof)
        write(folder / f"{task}_cv_partial.json", results)
    winner = min(range(len(results)), key=lambda index: results[index]["ranking"])
    write(folder / f"{task}_cv.json", {"candidates": results, "selected": results[winner]["candidate"]})
    return results[winner], oof_records[winner]


def export(folder, protocol, task, model, preprocess, original, refit_x, labels, results, source):
    target = folder / task
    target.mkdir()
    artifact = target / "native-model.txt"
    model.booster_.save_model(artifact)
    reloaded = lgb.Booster(model_file=str(artifact))
    native_x = preprocess.transform(original)
    native = reloaded.predict(native_x, num_threads=protocol["threads"], validate_features=True)
    fitted = model.predict_proba(refit_x, validate_features=True)
    if task == "binary":
        native = np.column_stack([1-native, native])
        cutoff = results["frozen_oof_threshold"]
        predicted = native[:, 1] >= cutoff
        fitted_predicted = fitted[:, 1] >= cutoff
    else:
        cutoff = None
        predicted, fitted_predicted = native.argmax(axis=1), fitted.argmax(axis=1)
    tolerance = protocol["parity"]
    if not np.array_equal(native_x.to_numpy(), refit_x.to_numpy(), equal_nan=True):
        raise ValueError("Serialized and training feature transforms differ")
    if not np.allclose(native, fitted, atol=tolerance["probability_atol"], rtol=tolerance["probability_rtol"]):
        raise ValueError("Native booster scores diverge from fit")
    if not np.array_equal(predicted, fitted_predicted):
        raise ValueError("Native booster classes diverge from fit")
    write(target / "preprocessing.json", protocol["preprocessor"] | {"categories": preprocess.vocabulary,
          "feature_order": list(preprocess.get_feature_names_out()), "numeric_transform": {"operation": "identity",
          "dtype": "float64"}, "categorical_missing": "NaN"})
    write(target / "parity.json", tolerance | {"rows": len(labels), "exact_classes": True,
          "max_absolute_error": float(np.max(np.abs(native-fitted)))})
    write(target / "validation.json", results)
    artifact_sha = sha(artifact)
    run_id = protocol[f"{task}_run"]
    registration = {
        "model": {"id": str(uuid5(NAMESPACE_URL, f"cet433:{run_id}:{artifact_sha}")),
                  "name": f"Final Native LightGBM {task.title()}", "version": run_id, "task": task,
                  "artifact_sha256": artifact_sha, "feature_schema": "unsw-nb15-42-v1", "decision_threshold": cutoff},
        "format": "lightgbm-native-v4", "preprocessing": "unsw-ordered-native-categories-v1",
        "categories": preprocess.vocabulary, "class_order": ["Normal", "Attack"] if task == "binary" else FAMILIES,
        "dataset_sha256": source["training_sha256"], "split_sha256": source["assignment_sha256"],
        "validation_sha256": sha(target / "validation.json"), "training_code_sha256": sha(Path(__file__)),
    }
    write(target / "registration.json", registration)
    return native, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    protocol_path = ROOT / "final_training/protocol.json"
    protocol = json.loads(protocol_path.read_text())
    files = [Path(__file__), protocol_path, ROOT / "ml_service/native_preprocessing.py", ROOT / "colab_acceptance.py",
             ROOT / "grouped_splits.py", ROOT / "ids_utils.py", ROOT / "phase2/metrics.py"]
    (folder / "protocol.json").write_bytes(protocol_path.read_bytes())
    lock = RECOVERED / "environment/colab-py313-v1.lock"
    pins = dict(line.split("==") for line in (ROOT / "environment/colab-py313-v1.in").read_text().splitlines()
                if line and not line.startswith("#"))
    env = qualify(lock, pins)
    write(folder / "environment.json", env)
    if env["status"] != "qualified":
        raise RuntimeError("Research environment did not qualify")
    write(folder / "frozen_inputs.json", {
        "protocol_sha256": sha(protocol_path), "code": {str(path.relative_to(ROOT)): sha(path) for path in files},
        "assignment_file_sha256": sha(RECOVERED / "splits/m02.2-split-assignments.json"),
        "runtime_environment": platform.platform(), "environment_sha256": sha(folder / "environment.json"),
    })

    raw, plan, source = load_verified_split(ROOT, RECOVERED / "data/official/UNSW_NB15_training-set.csv",
                                          RECOVERED / "splits/m02.2-split-assignments.json")
    if (len(raw), len(plan.fit), len(plan.validation)) != (175341, protocol["fit_rows"], protocol["validation_rows"]):
        raise ValueError("Frozen split counts differ")
    if set(raw.attack_cat) != set(FAMILIES) or not np.array_equal(raw.attack_cat.ne("Normal").astype(int), raw.label):
        raise ValueError("Dataset labels differ from canonical mapping")
    write(folder / "split.json", source | {"canonical_families": FAMILIES})
    data = json.loads((ROOT / "data/dataset_manifest.json").read_text())
    features = prepare_features(raw, model_feature_columns(data))
    fit_x, val_x = features.iloc[plan.fit], features.iloc[plan.validation]
    fit_y, val_y = raw.label.to_numpy()[plan.fit], raw.label.to_numpy()[plan.validation]
    labels = raw.attack_cat.map({name: i for i, name in enumerate(FAMILIES)}).to_numpy()
    folds = []
    for train, test in plan.cv().split():
        pre = NativeCategories(vocabulary(fit_x.iloc[train]), features.columns)
        folds.append((pre.transform(fit_x.iloc[train]), pre.transform(fit_x.iloc[test]), train, test))
    if len(folds) != 5 or not np.array_equal(np.sort(np.concatenate([fold[3] for fold in folds])), np.arange(len(fit_x))):
        raise ValueError("Frozen OOF coverage invalid")
    # Both searches finish before any validation predictions are made.
    binary_candidate, binary_oof = choose(folder, protocol, "binary", folds, fit_y)
    multi_candidate, multi_oof = choose(folder, protocol, "multiclass", folds, labels[plan.fit])
    cutoff = float(binary_candidate["oof"]["selected"]["threshold"])
    if not 0 <= cutoff <= 1:
        raise ValueError("Selected cutoff is outside the native registration contract")
    pre = NativeCategories(vocabulary(fit_x), features.columns)
    train, valid = pre.transform(fit_x), pre.transform(val_x)
    binary = fit(folder, protocol, "binary", binary_candidate["candidate"], "refit", train, fit_y)
    multi = fit(folder, protocol, "multiclass", multi_candidate["candidate"], "refit", train, labels[plan.fit])
    scores = binary.predict_proba(valid, validate_features=True)[:, 1]
    summary, sweep = evaluate(val_y, scores)
    summary["frozen_oof_threshold"] = cutoff
    summary["frozen_operating_point"] = binary_at(val_y, scores, cutoff)
    summary["diagnostic_thresholds"] = "Internal validation sweep is descriptive and does not change the OOF policy"
    multi_summary = multiclass_metrics(labels[plan.validation], multi.predict_proba(valid, validate_features=True))
    binary_native, predicted = export(folder, protocol, "binary", binary, pre, val_x, valid, val_y, summary, source)
    multi_native, multi_predicted = export(folder, protocol, "multiclass", multi, pre, val_x, valid,
                                         labels[plan.validation], multi_summary, source)
    sweep.to_csv(folder / "binary_threshold_sweep.csv", index=False)
    pd.DataFrame({"source_position": plan.validation, "label": val_y, "attack_cat": raw.attack_cat.iloc[plan.validation].to_numpy(),
                  "group": plan.groups[plan.validation], "proto": val_x.proto.to_numpy(), "attack_score": binary_native[:, 1],
                  "binary_class": predicted.astype(int), "multiclass": np.array(FAMILIES)[multi_predicted]}
                 | {f"score_{family}": multi_native[:, i] for i, family in enumerate(FAMILIES)}).to_csv(
                    folder / "validation_scores.csv", index=False)
    pd.DataFrame({"source_position": plan.fit, "attack_score": binary_oof[:, 1],
                  "multiclass": np.array(FAMILIES)[multi_oof.argmax(axis=1)]}).to_csv(folder / "selected_oof_scores.csv", index=False)
    write(folder / "historical_comparison.json", {"historical_threshold": .5, "comparison": "different preprocessing, candidates and selection policies",
          "historical": json.loads(HISTORICAL.read_text()), "new_native_at_0_5": summary["at_0_5"],
          "new_native_frozen_operating_point": summary["frozen_operating_point"]})
    write(folder / "training_complete.json", {"status": "complete", "protocol_sha256": sha(protocol_path),
          "models": {task: {"registration_sha256": sha(folder/task/"registration.json"),
                           "artifact_sha256": sha(folder/task/"native-model.txt"),
                           "preprocessing_sha256": sha(folder/task/"preprocessing.json"),
                           "parity_sha256": sha(folder/task/"parity.json")} for task in ("binary", "multiclass")}})


if __name__ == "__main__":
    main()
