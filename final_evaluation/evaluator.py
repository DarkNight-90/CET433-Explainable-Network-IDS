"""Inference-only final evaluation. The official CSV is gated by a frozen approval record."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from importlib.metadata import version
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, precision_score,
                             roc_auc_score)

DATASET_MANIFEST = json.loads((ROOT / "data/dataset_manifest.json").read_text())
FEATURE_COLUMNS = tuple(name for name in DATASET_MANIFEST["schema"]["ordered_columns"]
                        if name not in {"id", "label", "attack_cat"})
ATTACK_FAMILIES = ("Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                   "Reconnaissance", "Shellcode", "Worms")
EVALUATION_DEPENDENCIES = frozenset({
    "ids_utils.py", "grouped_splits.py", "colab_preflight.py",
    "ml_service/__init__.py", "ml_service/native_preprocessing.py",
})
APPROVAL_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
UTC_TIMESTAMP_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|\+00:00)$"
PLACEHOLDERS = ("required", "todo", "tbd", "placeholder", "unknown", "none", "null",
                "required-reference-to-actual-review-confirmation",
                "compute-from-final_evaluation/protocol.json")


def sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical_sha(value) -> str:
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False).encode("ascii"))


def validate_approval(record: dict, protocol: dict, protocol_sha: str):
    required = set(protocol["approval_gate"]["required_record_fields"])
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("A complete independent approval record is required before holdout access")
    def real_text(field):
        value = record[field]
        if not isinstance(value, str) or not value.strip():
            return False
        return value.strip().casefold() not in PLACEHOLDERS
    if (record["approved"] is not True or record["project_owner_authorized"] is not True
            or not all(real_text(key) for key in ("reviewer", "project_owner", "reviewer_confirmation_reference"))
            or record["protocol_sha256"] != protocol_sha
            or record["scope"] != protocol["approval_gate"]["required_scope"]):
        raise ValueError("Approval record does not authorize this exact frozen evaluation")
    approval_id = record["approval_id"]
    if not isinstance(approval_id, str) or not re.fullmatch(APPROVAL_ID_PATTERN, approval_id):
        raise ValueError("Approval ID must use canonical lowercase UUID format")
    for field in ("approved_at_utc", "project_owner_authorized_at_utc"):
        timestamp = record[field]
        if not isinstance(timestamp, str) or not re.fullmatch(UTC_TIMESTAMP_PATTERN, timestamp):
            raise ValueError(f"{field} must be an ISO-8601 UTC timestamp")
        try:
            value = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"{field} must be an ISO-8601 UTC timestamp") from exc
        if value.tzinfo is None or value.utcoffset().total_seconds() != 0:
            raise ValueError(f"{field} must carry an explicit UTC offset")


def approved_output_path(requested: Path, record: dict, repository_root: Path = ROOT) -> Path:
    """Bind the one-time approval to one non-reusable evidence directory."""
    expected = (repository_root / "artifacts/generated/final-evaluation/runs" / record["approval_id"]).resolve()
    if requested.resolve() != expected:
        raise ValueError("Output path must be the fixed one-time directory bound to this approval ID")
    if expected.exists():
        raise FileExistsError("This approval ID already has an evaluation directory and cannot be reused")
    return expected


def validate_runtime(protocol: dict):
    environment_path = ROOT / "artifacts/generated/final-native-001/environment.json"
    expected = protocol["training_runtime"]
    environment = json.loads(environment_path.read_text())
    if (sha_file(environment_path) != expected["qualified_environment_sha256"]
            or environment.get("status") != "qualified"
            or platform.python_version() != expected["python"]
            or platform.platform() != expected["platform"]):
        raise ValueError("Final evaluation runtime differs from the qualified, frozen research environment")
    for package, pinned in expected["packages"].items():
        if version(package) != pinned:
            raise ValueError(f"Final evaluation dependency {package} differs from its frozen version")


def validate_evaluation_dependencies(protocol: dict, repository_root: Path = ROOT):
    """Verify local code on the inference/feature path before any holdout I/O."""
    dependencies = protocol["evaluation_dependencies"]
    if set(dependencies) != EVALUATION_DEPENDENCIES:
        raise ValueError("Frozen evaluation dependency inventory differs from the evaluator")
    for relative, expected in dependencies.items():
        path = (repository_root / relative).resolve()
        if repository_root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"Evaluation dependency is missing or outside the repository: {relative}")
        if sha_file(path) != expected:
            raise ValueError(f"Evaluation dependency digest mismatch: {relative}")


def preflight_models(protocol: dict, deployment_path: Path):
    """Validate and load both native models before approval consumption or dataset access."""
    from lightgbm import Booster
    from ml_service.native_preprocessing import NativeCategories

    if (protocol["data"]["canonical_classes"] != list(ATTACK_FAMILIES)
            or protocol["models"]["multiclass"]["decision_policy"] !=
            "argmax class score; exact ties follow canonical class order"):
        raise ValueError("Frozen multiclass class order or decision policy differs")
    loaded, provenance, validation_evidence = {}, {}, {}
    for task in ("binary", "multiclass"):
        frozen = protocol["models"][task]
        model_root = deployment_path / task
        descriptor = model_root / "registration.json"
        artifact_path = model_root / "native-model.txt"
        preprocessing_path = model_root / "preprocessing.json"
        validation_path = model_root / "validation.json"
        descriptor_bytes = descriptor.read_bytes()
        if sha_bytes(descriptor_bytes) != frozen["registration_sha256"]:
            raise ValueError(f"{task} native registration differs from the frozen model identity")
        record = json.loads(descriptor_bytes)
        registration = record["model"]
        blob = artifact_path.read_bytes()
        preprocessing_bytes = preprocessing_path.read_bytes()
        validation_bytes = validation_path.read_bytes()
        expected_order = ["Normal", "Attack"] if task == "binary" else list(ATTACK_FAMILIES)
        if (registration["id"] != frozen["id"] or registration["task"] != task
                or registration["version"] != frozen["run_id"]
                or record.get("training_code_sha256") != protocol["training_runtime"]["training_code_sha256"]
                or registration["artifact_sha256"] != frozen["artifact_sha256"]
                or registration["feature_schema"] != protocol["data"]["feature_schema"]
                or sha_bytes(blob) != frozen["artifact_sha256"]
                or sha_bytes(preprocessing_bytes) != frozen["preprocessing_sha256"]
                or sha_bytes(validation_bytes) != frozen["validation_sha256"]
                or frozen["validation_sha256"] != record["validation_sha256"]
                or record["class_order"] != expected_order):
            raise ValueError(f"{task} model or preprocessing identity differs from frozen protocol")
        preprocessing = json.loads(preprocessing_bytes)
        if (record.get("format") != "lightgbm-native-v4"
                or record.get("preprocessing") != frozen["preprocessing_id"]
                or preprocessing.get("id") != frozen["preprocessing_id"]
                or preprocessing.get("categories") != record.get("categories")
                or preprocessing.get("feature_order") != list(FEATURE_COLUMNS)):
            raise ValueError(f"{task} preprocessing feature ordering differs")
        if task == "binary" and registration.get("decision_threshold") != frozen["threshold"]:
            raise ValueError("Registered binary threshold differs from frozen threshold")
        if not blob.startswith(b"tree\nversion=v4\n"):
            raise ValueError(f"{task} artifact is not expected native LightGBM text")
        booster = Booster(model_str=blob.decode("utf-8"))
        objective = booster.dump_model()["objective"].split()[0]
        expected_objective = "binary" if task == "binary" else "multiclass"
        if (tuple(booster.feature_name()) != tuple(FEATURE_COLUMNS) or objective != expected_objective
                or booster.num_model_per_iteration() != (1 if task == "binary" else len(ATTACK_FAMILIES))):
            raise ValueError(f"{task} native booster objective or feature/class order differs")
        loaded[task] = {"booster": booster,
                        "preprocessor": NativeCategories(record["categories"], FEATURE_COLUMNS),
                        "classes": (0, 1) if task == "binary" else ATTACK_FAMILIES}
        validation_evidence[task] = json.loads(validation_bytes)
        provenance[task] = {"model_id": frozen["id"], "run_id": frozen["run_id"],
                            "artifact_sha256": frozen["artifact_sha256"],
                            "registration_sha256": frozen["registration_sha256"],
                            "preprocessing_sha256": frozen["preprocessing_sha256"],
                            "validation_sha256": frozen["validation_sha256"]}
    if tuple(loaded["binary"]["classes"]) != (0, 1) or tuple(loaded["multiclass"]["classes"]) != tuple(ATTACK_FAMILIES):
        raise ValueError("Model class order differs from frozen class identity")
    return loaded, provenance, validation_evidence


def binary_metrics(y, score, threshold):
    y = np.asarray(y, dtype=np.int8)
    score = np.asarray(score, dtype=np.float64)
    if (y.ndim != 1 or score.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all()
            or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any()):
        raise ValueError("Invalid binary truth labels or scores")
    pred = score >= threshold
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    positive_support, negative_support = tp + fn, tn + fp
    return {
        "rows": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(tp / positive_support) if positive_support else None,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "specificity": float(tn / negative_support) if negative_support else None,
        "false_positive_rate": float(fp / negative_support) if negative_support else None,
        "false_negative_rate": float(fn / positive_support) if positive_support else None,
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, score)) if np.any(y == 1) else None,
        "confusion_matrix": {"labels": ["Normal", "Attack"], "matrix": [[tn, fp], [fn, tp]]},
        "cost_5FP_120FN": int(5 * fp + 120 * fn),
        "cost_per_1000_rows": float(1000 * (5 * fp + 120 * fn) / len(y)),
        "joint_target": {"recall_at_least_0_95": bool(tp / (tp + fn) >= .95) if tp + fn else False,
                         "fpr_strictly_below_0_01": bool(fp / (fp + tn) < .01) if tn + fp else False,
                         "feasible": bool(tp / (tp + fn) >= .95 and fp / (fp + tn) < .01)
                         if tp + fn and tn + fp else False},
    }


def multiclass_metrics(y, scores, classes=ATTACK_FAMILIES):
    y = np.asarray(y, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    k = len(classes)
    if (y.ndim != 1 or scores.shape != (len(y), k) or not len(y)
            or not np.isin(y, np.arange(k)).all() or not np.isfinite(scores).all()
            or ((scores < 0) | (scores > 1)).any()
            or not np.allclose(scores.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
        raise ValueError("Invalid multiclass labels or probability matrix")
    predicted = scores.argmax(axis=1)
    labels = np.arange(k)
    matrix = confusion_matrix(y, predicted, labels=labels)
    p_macro, r_macro, f_macro, _ = _prf(y, predicted, labels, "macro")
    p_micro, r_micro, f_micro, _ = _prf(y, predicted, labels, "micro")
    p_weighted, r_weighted, f_weighted, _ = _prf(y, predicted, labels, "weighted")
    per_class = {}
    p, r, f, support = _prf(y, predicted, labels, None)
    for index, name in enumerate(classes):
        per_class[name] = {"precision": float(p[index]), "recall": float(r[index]),
                           "f1": float(f[index]), "support": int(support[index])}
    return {"rows": int(len(y)), "accuracy": float(accuracy_score(y, predicted)),
            "macro": {"precision": p_macro, "recall": r_macro, "f1": f_macro},
            "micro": {"precision": p_micro, "recall": r_micro, "f1": f_micro},
            "weighted": {"precision": p_weighted, "recall": r_weighted, "f1": f_weighted},
            "per_class": per_class, "confusion_matrix": {"classes": list(classes), "matrix": matrix.tolist()}}


def _prf(y, predicted, labels, average):
    return __import__("sklearn.metrics", fromlist=["precision_recall_fscore_support"]).precision_recall_fscore_support(
        y, predicted, labels=labels, average=average, zero_division=0)


def cluster_bootstrap(y, scores, groups, metric, replicates=2000, seed=43310):
    """Percentile CI by resampling exact-feature groups with replacement."""
    y = np.asarray(y)
    groups = np.asarray(groups)
    scores = np.asarray(scores)
    if len(y) != len(groups) or len(y) != len(scores):
        raise ValueError("Bootstrap vectors differ in length")
    unique = np.unique(groups)
    members = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([members[group] for group in sampled])
        try:
            value = metric(y[indices], scores[indices])
        except ValueError:
            continue
        if value is not None and np.isfinite(value):
            values.append(float(value))
    if len(values) < int(replicates * .95):
        raise ValueError(f"Only {len(values)} valid bootstrap replicates; minimum is {int(replicates*.95)}")
    return {"lower_95": float(np.percentile(values, 2.5)), "upper_95": float(np.percentile(values, 97.5)),
            "valid_replicates": len(values), "requested_replicates": replicates,
            "method": "exact-feature-group percentile bootstrap"}


def _cluster_metric_intervals(y_binary, binary_score, y_multi, multi_score, groups,
                              threshold, replicates=2000, seed=43310):
    """One group-resampling pass for all CIs, using row weights instead of expanded samples."""
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    if not len(unique):
        raise ValueError("Cannot bootstrap an empty exact-feature group stratum")
    n_groups = len(unique)
    y_binary = np.asarray(y_binary, dtype=np.int64)
    binary_score = np.asarray(binary_score, dtype=np.float64)
    y_multi = np.asarray(y_multi, dtype=np.int64)
    multi_score = np.asarray(multi_score, dtype=np.float64)
    binary_pred = binary_score >= threshold
    multi_pred = multi_score.argmax(axis=1)
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in (
        "binary_accuracy", "binary_precision", "binary_recall", "binary_f1",
        "binary_false_positive_rate", "binary_false_negative_rate", "binary_roc_auc",
        "binary_average_precision", "multiclass_accuracy", "multiclass_macro_precision",
        "multiclass_macro_recall", "multiclass_macro_f1", "multiclass_weighted_f1")}
    for _ in range(replicates):
        multiplicities = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups))
        weights = multiplicities[inverse]
        matrix = confusion_matrix(y_binary, binary_pred, labels=[0, 1], sample_weight=weights)
        tn, fp, fn, tp = matrix.ravel()
        positives, negatives = tp + fn, tn + fp
        total = matrix.sum()
        if total:
            samples["binary_accuracy"].append((tp + tn) / total)
            samples["binary_precision"].append(tp / (tp + fp) if tp + fp else 0.0)
            samples["binary_recall"].append(tp / positives if positives else None)
            samples["binary_f1"].append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
            samples["binary_false_positive_rate"].append(fp / negatives if negatives else None)
            samples["binary_false_negative_rate"].append(fn / positives if positives else None)
            if positives and negatives:
                samples["binary_roc_auc"].append(roc_auc_score(y_binary, binary_score, sample_weight=weights))
            if positives:
                samples["binary_average_precision"].append(average_precision_score(
                    y_binary, binary_score, sample_weight=weights))
        if weights.sum():
            p, r, f, _ = precision_recall_fscore_support(
                y_multi, multi_pred, labels=np.arange(10), average=None,
                sample_weight=weights, zero_division=0)
            samples["multiclass_accuracy"].append(accuracy_score(y_multi, multi_pred, sample_weight=weights))
            samples["multiclass_macro_precision"].append(float(np.mean(p)))
            samples["multiclass_macro_recall"].append(float(np.mean(r)))
            samples["multiclass_macro_f1"].append(float(np.mean(f)))
            _, _, weighted_f1, _ = precision_recall_fscore_support(
                y_multi, multi_pred, labels=np.arange(10), average="weighted",
                sample_weight=weights, zero_division=0)
            samples["multiclass_weighted_f1"].append(float(weighted_f1))
    result = {}
    binary_has_both_classes = len(np.unique(y_binary)) == 2
    binary_has_positive = bool(np.any(y_binary == 1))
    binary_has_negative = bool(np.any(y_binary == 0))
    undefined_at_point = set()
    if not binary_has_both_classes:
        undefined_at_point.add("binary_roc_auc")
    if not binary_has_positive:
        undefined_at_point.update(("binary_recall", "binary_false_negative_rate", "binary_average_precision"))
    if not binary_has_negative:
        undefined_at_point.add("binary_false_positive_rate")
    for name, values in samples.items():
        values = np.asarray([value for value in values if value is not None and np.isfinite(value)])
        if name in undefined_at_point:
            result[name] = {"status": "not_estimable_at_point_support", "valid_replicates": len(values),
                            "requested_replicates": replicates}
            continue
        if len(values) < int(replicates * .95):
            raise ValueError(f"Only {len(values)} valid {name} bootstrap replicates")
        result[name] = {"lower_95": float(np.percentile(values, 2.5)),
                        "upper_95": float(np.percentile(values, 97.5)),
                        "valid_replicates": int(len(values)), "requested_replicates": replicates,
                        "method": "exact-feature-group percentile bootstrap"}
    return result


def evaluate_stratum(frame, binary_score, multiclass_score, group_ids, threshold, reps=2000):
    y_binary = frame["label"].to_numpy(dtype=np.int64)
    if not len(frame):
        return {"support": {"rows": 0, "exact_feature_groups": 0,
                            "binary": {"Normal": 0, "Attack": 0},
                            "attack_family": {name: 0 for name in ATTACK_FAMILIES}},
                "binary": None, "binary_group_bootstrap_95ci": None,
                "multiclass": None, "multiclass_group_bootstrap_95ci": None,
                "status": "not_estimable_zero_support"}
    family_to_index = {name: index for index, name in enumerate(ATTACK_FAMILIES)}
    if not frame["attack_cat"].isin(family_to_index).all():
        raise ValueError("Unknown ground-truth attack family")
    y_multi = frame["attack_cat"].map(family_to_index).to_numpy(dtype=np.int64)
    binary = binary_metrics(y_binary, binary_score, threshold)
    multi = multiclass_metrics(y_multi, multiclass_score)
    combined_ci = _cluster_metric_intervals(y_binary, binary_score, y_multi, multiclass_score,
                                            group_ids, threshold, reps)
    ci = {name: combined_ci[f"binary_{name}"] for name in
          ("accuracy", "precision", "recall", "f1", "false_positive_rate", "false_negative_rate",
           "roc_auc", "average_precision")}
    multiclass_ci = {name: combined_ci[f"multiclass_{name}"] for name in
                     ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1")}
    return {"support": {"rows": len(frame), "exact_feature_groups": int(pd.Series(group_ids).nunique()),
                        "binary": {"Normal": int((y_binary == 0).sum()), "Attack": int((y_binary == 1).sum())},
                        "attack_family": {name: int((frame.attack_cat == name).sum()) for name in ATTACK_FAMILIES}},
            "binary": binary, "binary_group_bootstrap_95ci": ci,
            "multiclass": multi, "multiclass_group_bootstrap_95ci": multiclass_ci}


def render_figures(output_path, frame, binary_score, multiclass_score, seen, threshold):
    """Render holdout figures from prediction arrays; safe to fixture-test without model/data access."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    y_binary = frame.label.to_numpy(dtype=np.int8)
    y_multi = frame.attack_cat.map({name: i for i, name in enumerate(ATTACK_FAMILIES)}).to_numpy()
    predictions = {
        "all_official_test_rows": (np.ones(len(frame), dtype=bool), y_binary, binary_score,
                                   y_multi, multiclass_score),
        "exact_feature_unseen": (~np.asarray(seen, dtype=bool), y_binary[~seen], binary_score[~seen],
                                  y_multi[~seen], multiclass_score[~seen]),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight"})
    figure_status = {}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    axes[0].plot([0, 1], [0, 1], "--", color=".6", label="Chance")
    for key, (mask, y, score, _, _) in predictions.items():
        if len(y) and len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, score)
            auc = roc_auc_score(y, score)
            axes[0].plot(fpr, tpr, label=f"{key.replace('_', ' ')} · AUC {auc:.4f}")
            precision, recall, _ = precision_recall_curve(y, score)
            axes[1].plot(recall, precision, label=f"{key.replace('_', ' ')} · AP {average_precision_score(y, score):.4f}")
            figure_status[key] = {"roc": "generated", "precision_recall": "generated", "rows": len(y)}
        else:
            figure_status[key] = {"roc": "unavailable; requires both classes",
                                  "precision_recall": "unavailable; no positive and negative support", "rows": len(y)}
    axes[0].set(xlabel="False positive rate", ylabel="Attack recall", title="ROC")
    axes[1].set(xlabel="Attack recall", ylabel="Precision", title="Precision–recall")
    for axis in axes:
        axis.legend(loc="best", fontsize=8)
    fig.suptitle(f"Frozen binary operating threshold {threshold:.12g} · official test")
    fig.savefig(output_path / "binary_roc_precision_recall.png", dpi=220)
    plt.close(fig)

    for name, (_, y, score, y_mc, score_mc) in predictions.items():
        binary_pred = score >= threshold
        cm_binary = confusion_matrix(y, binary_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(cm_binary, cmap="Blues")
        for row, col in np.ndindex(cm_binary.shape):
            ax.text(col, row, f"{cm_binary[row, col]:,}", ha="center", va="center", color="#122a42")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Attack"],
               yticklabels=["Normal", "Attack"], xlabel="Predicted", ylabel="Actual",
               title=f"Binary confusion matrix · {name.replace('_', ' ')}")
        fig.savefig(output_path / f"binary_confusion_{name}.png", dpi=220)
        plt.close(fig)

        pred_mc = score_mc.argmax(axis=1) if len(score_mc) else np.array([], dtype=int)
        cm_multi = confusion_matrix(y_mc, pred_mc, labels=np.arange(10))
        fig, ax = plt.subplots(figsize=(9, 7))
        ax.imshow(cm_multi, cmap="Blues")
        for row, col in np.ndindex(cm_multi.shape):
            ax.text(col, row, f"{cm_multi[row, col]:,}", ha="center", va="center", fontsize=6,
                    color="#122a42")
        ax.set(xticks=np.arange(10), yticks=np.arange(10), xticklabels=ATTACK_FAMILIES,
               yticklabels=ATTACK_FAMILIES, xlabel="Predicted", ylabel="Actual",
               title=f"Multiclass confusion matrix · {name.replace('_', ' ')}")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.savefig(output_path / f"multiclass_confusion_{name}.png", dpi=220)
        plt.close(fig)
    return figure_status


def _binary_operating_metrics(validation):
    point = validation["frozen_operating_point"]
    total = point["TP"] + point["TN"] + point["FP"] + point["FN"]
    positives, negatives = point["TP"] + point["FN"], point["TN"] + point["FP"]
    cost = 5 * point["FP"] + 120 * point["FN"]
    return {"accuracy": (point["TP"] + point["TN"]) / total if total else None,
            "precision": point["precision"], "recall": point["recall"], "f1": point["f1"],
            "specificity": point["TN"] / negatives if negatives else None,
            "false_positive_rate": point["fpr"],
            "false_negative_rate": point["FN"] / positives if positives else None,
            "roc_auc": validation["roc_auc"], "average_precision": validation["average_precision"],
            "threshold": point["threshold"], "cost_5FP_120FN": cost,
            "cost_per_1000_rows": (1000 * cost / total) if total else None,
            "confusion_matrix": {"TN": point["TN"], "FP": point["FP"], "FN": point["FN"], "TP": point["TP"]}}


def build_internal_comparison(validation, holdout_metrics):
    internal_binary = _binary_operating_metrics(validation["binary"])
    internal_multi = validation["multiclass"]
    binary_fields = ("accuracy", "precision", "recall", "f1", "specificity", "false_positive_rate",
                     "false_negative_rate", "roc_auc", "average_precision", "cost_5FP_120FN",
                     "cost_per_1000_rows")
    holdout_binary = holdout_metrics["all_official_test_rows"]["binary"]
    binary_delta = {field: (holdout_binary[field] - internal_binary[field]
                            if holdout_binary.get(field) is not None and internal_binary.get(field) is not None
                            else None) for field in binary_fields}
    return {
        "interpretation": "Descriptive comparison only; no post-holdout tuning, selection, calibration or threshold changes.",
        "binary": {"internal_validation": internal_binary,
                   "official_test_all": holdout_metrics["all_official_test_rows"]["binary"],
                   "official_test_exact_feature_unseen": holdout_metrics["exact_feature_unseen"]["binary"],
                   "all_minus_internal": binary_delta,
                   "cost_comparison_note": "Absolute cost depends on partition size; cost per 1,000 rows is provided for descriptive scale normalization."},
        "multiclass": {"internal_validation": {"accuracy": internal_multi["accuracy"],
                      "macro": internal_multi["macro"], "micro": internal_multi["micro"],
                      "weighted": internal_multi["weighted"]},
                       "official_test_all": holdout_metrics["all_official_test_rows"]["multiclass"],
                       "official_test_exact_feature_unseen": holdout_metrics["exact_feature_unseen"]["multiclass"],
                       "accuracy_delta_all_minus_internal": (holdout_metrics["all_official_test_rows"]["multiclass"]["accuracy"] - internal_multi["accuracy"]
                           if holdout_metrics["all_official_test_rows"]["multiclass"].get("accuracy") is not None else None),
                       "macro_f1_delta_all_minus_internal": (holdout_metrics["all_official_test_rows"]["multiclass"]["macro"]["f1"] - internal_multi["macro"]["f1"]
                           if holdout_metrics["all_official_test_rows"]["multiclass"].get("macro") else None)},
    }


def _write_per_class_csv(output_path, metrics):
    all_rows = metrics["all_official_test_rows"]["multiclass"]["per_class"]
    unseen_result = metrics["exact_feature_unseen"]["multiclass"]
    unseen_rows = unseen_result["per_class"] if unseen_result is not None else None
    path = output_path / "multiclass_per_class.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["class", "stratum", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for stratum, records in (("all_official_test_rows", all_rows), ("exact_feature_unseen", unseen_rows)):
            for name in ATTACK_FAMILIES:
                if records is None:
                    writer.writerow({"class": name, "stratum": stratum, "precision": "", "recall": "",
                                     "f1": "", "support": 0})
                else:
                    writer.writerow({"class": name, "stratum": stratum, **records[name]})


def _write_holdout_report(path, result):
    all_rows = result["metrics"]["all_official_test_rows"]
    unseen = result["metrics"]["exact_feature_unseen"]
    internal = result["internal_comparison"]
    support = all_rows["support"]
    target = all_rows["binary"]["joint_target"]
    def fmt(value):
        return "not estimable" if value is None else f"{value:.6f}"
    def fmt_delta(value):
        return "not estimable" if value is None else f"{value:+.6f}"
    lines = [
        "# Official Holdout Evaluation Report", "",
        "**Protocol:** `" + result["protocol_sha256"] + "`  ",
        "**Dataset SHA-256:** `" + result["dataset_sha256"] + "`  ",
        "**Status:** one-time frozen evaluation; no post-holdout selection or tuning", "",
        "## Support and novelty", "",
        f"- Rows: {support['rows']:,}; exact-feature groups: {support['exact_feature_groups']:,}.",
        f"- Seen in development: {result['metrics']['exact_feature_seen_support']['rows']:,} rows, "
        f"{result['metrics']['exact_feature_seen_support']['groups']:,} groups.",
        f"- Exact-feature-unseen: {unseen['support']['rows']:,} rows, "
        f"{unseen['support']['exact_feature_groups']:,} groups.", "",
        "## Binary results", "",
        f"- Threshold: `{result['threshold']:.12g}` (frozen).",
        f"- Accuracy {fmt(all_rows['binary']['accuracy'])}; precision {fmt(all_rows['binary']['precision'])}; "
        f"recall {fmt(all_rows['binary']['recall'])}; F1 {fmt(all_rows['binary']['f1'])}.",
        f"- Specificity {fmt(all_rows['binary']['specificity'])}; "
        f"FPR {fmt(all_rows['binary']['false_positive_rate'])}; "
        f"FNR {fmt(all_rows['binary']['false_negative_rate'])}.",
        f"- ROC-AUC {fmt(all_rows['binary']['roc_auc'])}; average precision "
        f"{fmt(all_rows['binary']['average_precision'])}; cost {all_rows['binary']['cost_5FP_120FN']:,} "
        f"({fmt(all_rows['binary']['cost_per_1000_rows'])} per 1,000 rows).",
        f"- Joint recall ≥95% and FPR <1% target at the frozen threshold: "
        f"{'TARGET MET AT FROZEN THRESHOLD' if target['feasible'] else 'TARGET NOT MET AT FROZEN THRESHOLD'}.",
        ("- Exact-feature-unseen binary metrics not estimable: zero support." if unseen["binary"] is None else
         "- Exact-feature-unseen: accuracy " + f"{fmt(unseen['binary']['accuracy'])}; "
         + f"recall {fmt(unseen['binary']['recall'])}; FPR {fmt(unseen['binary']['false_positive_rate'])}; "
         + f"F1 {fmt(unseen['binary']['f1'])}."), "",
        "## Multiclass results", "",
        f"- Accuracy {all_rows['multiclass']['accuracy']:.6f}; macro P/R/F1 "
        f"{all_rows['multiclass']['macro']['precision']:.6f}/"
        f"{all_rows['multiclass']['macro']['recall']:.6f}/"
        f"{all_rows['multiclass']['macro']['f1']:.6f}.",
        ("- Exact-feature-unseen multiclass metrics not estimable: zero support." if unseen["multiclass"] is None else
         f"- Exact-feature-unseen macro P/R/F1 "
         f"{unseen['multiclass']['macro']['precision']:.6f}/"
         f"{unseen['multiclass']['macro']['recall']:.6f}/"
         f"{unseen['multiclass']['macro']['f1']:.6f}."), "",
        "## Internal validation comparison", "",
        f"- Binary recall delta (official all rows minus internal validation): "
        f"{fmt_delta(internal['binary']['all_minus_internal']['recall'])}.",
        f"- Binary FPR delta: {fmt_delta(internal['binary']['all_minus_internal']['false_positive_rate'])}.",
        f"- Cost per 1,000 rows (official/internal): "
        f"{fmt(all_rows['binary']['cost_per_1000_rows'])}/"
        f"{fmt(internal['binary']['internal_validation']['cost_per_1000_rows'])}; normalized delta "
        f"{fmt_delta(internal['binary']['all_minus_internal']['cost_per_1000_rows'])}.",
        f"- Multiclass accuracy delta: {fmt_delta(internal['multiclass']['accuracy_delta_all_minus_internal'])}; "
        f"macro-F1 delta: {fmt_delta(internal['multiclass']['macro_f1_delta_all_minus_internal'])}.", "",
        "## Interpretation limits", "",
        "Exact-feature novelty is not chronological, session-independent or external generalization. "
        "Internal validation and official holdout rows are separate. Scores are not calibrated confidence. "
        "Absolute operating cost depends on partition size; normalized cost per 1,000 rows is included for descriptive comparison. "
        "No model, preprocessing, calibration or threshold changes are made from these holdout results.", "",
        "See `evaluation.json`, `binary_metrics.json`, `multiclass_metrics.json`, `multiclass_per_class.csv`, "
        "the ordered prediction export, and the confidence intervals for complete results.",
    ]
    path.write_text("\n".join(lines) + "\n")


def _write_bundle_manifest(output_path, excluded):
    files = {}
    for path in sorted(output_path.rglob("*")):
        if path.is_file() and path.name != excluded:
            files[str(path.relative_to(output_path))] = sha_file(path)
    (output_path / excluded).write_text(json.dumps({"algorithm": "SHA-256", "files": files},
                                                    indent=2, sort_keys=True) + "\n")


def _binary_fpr(y, pred):
    tn, fp, _, _ = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return fp / (fp + tn) if fp + tn else None


def _binary_fnr(y, pred):
    _, _, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return fn / (fn + tp) if fn + tp else None


def official_evaluation(data_path: Path, approval_path: Path, output_path: Path,
                        protocol_path: Path, deployment_path: Path):
    """Run only after matching independent approval. Gate validation precedes reading official data."""
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    protocol_digest = sha_bytes(protocol_bytes)
    approval_bytes = approval_path.read_bytes()
    approval = json.loads(approval_bytes)
    validate_approval(approval, protocol, protocol_digest)
    validate_runtime(protocol)
    if sha_file(Path(__file__)) != protocol["evaluator"]["sha256"]:
        raise ValueError("Evaluator source differs from the separately reviewed frozen protocol")
    validate_evaluation_dependencies(protocol, ROOT)
    from ids_utils import prepare_features
    from grouped_splits import feature_groups

    dev_path = ROOT / protocol["data"]["development_groups_file"]
    dev = json.loads(dev_path.read_text())
    manifest_path = ROOT / "data/dataset_manifest.json"
    if (sha_file(manifest_path) != protocol["data"]["dataset_manifest_sha256"]
            or dev["dataset_sha256"] != protocol["data"]["development_training_sha256"]
            or dev["feature_schema"] != protocol["data"]["feature_schema"]
            or dev["feature_order"] != protocol["data"]["feature_order"]
            or dev["feature_order"] != list(FEATURE_COLUMNS)
            or sha_file(dev_path) != protocol["data"]["development_groups_sha256"]):
        raise ValueError("Development exact-feature reference does not match the frozen protocol")
    development_groups = set(dev["group_ids"])

    expected_path = (ROOT / protocol["data"]["official_test_relative_path"]).resolve()
    if data_path.resolve() != expected_path:
        raise ValueError("Evaluation input must be the single official dataset frozen in the protocol")
    output_path = approved_output_path(output_path, approval, ROOT)
    # Hashes, schemas, objectives, feature/class order and native loads all pass
    # before the one-time approval directory is created or any dataset bytes read.
    loaded, provenance, validation_evidence = preflight_models(protocol, deployment_path)
    output_path.mkdir(parents=True, exist_ok=False)
    approval_consumed_at = datetime.now(timezone.utc).isoformat()
    (output_path / "approval_record.json").write_bytes(approval_bytes)
    (output_path / "protocol.json").write_bytes(protocol_bytes)
    run_state_path = output_path / "run_state.json"
    run_state_path.write_text(json.dumps({"status": "approval_consumed_dataset_verification_pending",
                                          "approval_id": approval["approval_id"],
                                          "protocol_sha256": protocol_digest,
                                          "created_at_utc": approval_consumed_at},
                                         indent=2) + "\n")
    expected_sha = protocol["data"]["official_test_sha256_expected_from_dataset_manifest"]
    observed_sha = sha_file(data_path)
    if observed_sha != expected_sha:
        run_state_path.write_text(json.dumps({"status": "failed_dataset_identity_mismatch",
                                              "approval_id": approval["approval_id"],
                                              "protocol_sha256": protocol_digest,
                                              "expected_dataset_sha256": expected_sha,
                                              "observed_dataset_sha256": observed_sha,
                                              "failed_at_utc": datetime.now(timezone.utc).isoformat()},
                                             indent=2) + "\n")
        raise ValueError("Official test dataset digest differs from the frozen dataset manifest")
    dataset_size_bytes = data_path.stat().st_size

    # Only after approval and dataset identity checks do holdout records enter memory.
    frame = pd.read_csv(data_path)
    expected_columns = list(json.loads((ROOT / "data/dataset_manifest.json").read_text())
                            ["schema"]["ordered_columns"])
    if (list(frame.columns) != expected_columns or len(FEATURE_COLUMNS) != 42
            or len(frame) != protocol["data"]["official_test_rows_expected_from_dataset_manifest"]
            or frame.id.duplicated().any()):
        run_state_path.write_text(json.dumps({"status": "failed_dataset_schema_or_row_identity",
                                              "approval_id": approval["approval_id"],
                                              "protocol_sha256": protocol_digest,
                                              "expected_rows": protocol["data"]["official_test_rows_expected_from_dataset_manifest"],
                                              "observed_rows": len(frame),
                                              "observed_columns": list(frame.columns),
                                              "failed_at_utc": datetime.now(timezone.utc).isoformat()},
                                             indent=2) + "\n")
        raise ValueError("Official test schema differs from the registered 42-feature contract")
    if frame[["label", "attack_cat"]].isna().any().any() or not frame.label.isin([0, 1]).all():
        raise ValueError("Invalid official ground-truth fields")
    if not frame.attack_cat.isin(ATTACK_FAMILIES).all() or not np.array_equal(
            frame.attack_cat.ne("Normal").to_numpy(dtype=np.int8), frame.label.to_numpy(dtype=np.int8)):
        raise ValueError("Binary and multiclass ground-truth labels disagree")
    features = prepare_features(frame, FEATURE_COLUMNS)
    group_ids = feature_groups(features, list(FEATURE_COLUMNS))
    seen = np.isin(group_ids, list(development_groups))

    binary_input = loaded["binary"]["preprocessor"].transform(features)
    multiclass_input = loaded["multiclass"]["preprocessor"].transform(features)
    binary_score = np.asarray(loaded["binary"]["booster"].predict(binary_input), dtype=np.float64)
    multi_matrix = np.asarray(loaded["multiclass"]["booster"].predict(multiclass_input), dtype=np.float64)
    if multi_matrix.shape != (len(frame), len(ATTACK_FAMILIES)):
        raise ValueError("Multiclass score matrix has an invalid class axis")
    threshold = protocol["models"]["binary"]["threshold"]

    records = pd.DataFrame({
        "source_position": np.arange(len(frame), dtype=np.int64),
        "source_id": frame.id.to_numpy(),
        "exact_feature_group_sha256": group_ids,
        "seen_in_development": seen,
        "binary_ground_truth": frame.label.to_numpy(dtype=np.int8),
        "attack_family_ground_truth": frame.attack_cat.to_numpy(),
        "binary_score": binary_score,
        "binary_decision": np.where(binary_score >= threshold, "Attack", "Normal"),
        "multiclass_decision": np.asarray(ATTACK_FAMILIES)[multi_matrix.argmax(axis=1)],
        "binary_model_id": protocol["models"]["binary"]["id"],
        "binary_artifact_sha256": protocol["models"]["binary"]["artifact_sha256"],
        "binary_threshold": threshold,
        "multiclass_model_id": protocol["models"]["multiclass"]["id"],
        "multiclass_artifact_sha256": protocol["models"]["multiclass"]["artifact_sha256"],
        "protocol_sha256": protocol_digest,
    })
    for index, name in enumerate(ATTACK_FAMILIES):
        records[f"score_{name}"] = multi_matrix[:, index]
    groups = group_ids
    binary_score = np.asarray(binary_score)
    results = {"all_official_test_rows": evaluate_stratum(frame, binary_score, multi_matrix, groups, threshold),
               "exact_feature_unseen": evaluate_stratum(frame.loc[~seen].reset_index(drop=True), binary_score[~seen],
                                                        multi_matrix[~seen], groups[~seen], threshold)}
    results["exact_feature_seen_support"] = {"rows": int(seen.sum()),
                                              "groups": int(pd.Series(group_ids[seen]).nunique())}
    # Confirm the same approved dataset bytes remain in place after all scoring.
    final_dataset_sha = sha_file(data_path)
    if final_dataset_sha != observed_sha:
        raise ValueError("Official test dataset changed during evaluation; no evidence bundle was written")
    score_file = output_path / "ordered_predictions.csv"
    records.to_csv(score_file, index=False)
    dataset_verification = {
        "dataset": "UNSW-NB15 official testing partition",
        "relative_path": protocol["data"]["official_test_relative_path"],
        "expected_sha256": expected_sha, "observed_sha256_before_inference": observed_sha,
        "observed_sha256_after_inference": final_dataset_sha,
        "size_bytes": dataset_size_bytes, "expected_rows": protocol["data"]["official_test_rows_expected_from_dataset_manifest"],
        "observed_rows": len(frame), "expected_columns": expected_columns,
        "observed_columns": list(frame.columns), "source_order_preserved": True,
        "id_unique": bool(not frame.id.duplicated().any()),
        "binary_ground_truth": {"Normal": int((frame.label == 0).sum()), "Attack": int((frame.label == 1).sum())},
        "attack_family_ground_truth": {name: int((frame.attack_cat == name).sum()) for name in ATTACK_FAMILIES},
        "binary_label_matches_attack_family": True,
        "input_file_modified": False,
    }
    (output_path / "dataset_verification.json").write_text(
        json.dumps(dataset_verification, indent=2, allow_nan=False) + "\n")
    identity_record = {"protocol_sha256": protocol_digest, "models": provenance,
                       "binary_threshold": threshold, "binary_class_order": ["Normal", "Attack"],
                       "multiclass_class_order": list(ATTACK_FAMILIES),
                       "feature_schema": protocol["data"]["feature_schema"],
                       "feature_order": list(FEATURE_COLUMNS),
                       "preprocessing_id": protocol["models"]["binary"]["preprocessing_id"]}
    (output_path / "model_identities.json").write_text(
        json.dumps(identity_record, indent=2, allow_nan=False) + "\n")
    binary_evidence = {key: {"metrics": value["binary"],
                             "confidence_intervals": value["binary_group_bootstrap_95ci"]}
                      for key, value in results.items() if key in ("all_official_test_rows", "exact_feature_unseen")}
    multiclass_evidence = {key: {"metrics": value["multiclass"],
                                 "confidence_intervals": value["multiclass_group_bootstrap_95ci"]}
                          for key, value in results.items() if key in ("all_official_test_rows", "exact_feature_unseen")}
    (output_path / "binary_metrics.json").write_text(json.dumps(binary_evidence, indent=2, allow_nan=False) + "\n")
    (output_path / "multiclass_metrics.json").write_text(json.dumps(multiclass_evidence, indent=2, allow_nan=False) + "\n")
    _write_per_class_csv(output_path, results)
    figure_status = render_figures(output_path, frame, binary_score, multi_matrix, seen, threshold)
    internal_comparison = build_internal_comparison(validation_evidence, results)
    (output_path / "internal_comparison.json").write_text(
        json.dumps(internal_comparison, indent=2, allow_nan=False) + "\n")
    runtime = {"python": platform.python_version(), "platform": platform.platform(),
               "lightgbm": version("lightgbm"), "numpy": np.__version__, "pandas": pd.__version__}
    result = {"status": "completed_once_under_approved_frozen_protocol",
              "protocol_sha256": protocol_digest, "approval": approval,
              "dataset_sha256": observed_sha, "dataset_rows": len(frame),
              "dataset_verification": dataset_verification,
              "model_provenance": provenance, "threshold": threshold,
              "class_order": list(ATTACK_FAMILIES), "metrics": results,
              "internal_comparison": internal_comparison,
              "figures": figure_status,
              "ordered_predictions": {"path": score_file.name, "sha256": sha_file(score_file), "rows": len(records)},
              "runtime": runtime,
              "evaluator_sha256": sha_file(Path(__file__)),
              "post_holdout_selection_or_tuning": False}
    report_file = output_path / "evaluation.json"
    report_file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    _write_holdout_report(output_path / "final_holdout_report.md", result)
    run_state_path.write_text(json.dumps({"status": "completed_once_under_approved_frozen_protocol",
                                          "approval_id": approval["approval_id"],
                                          "protocol_sha256": protocol_digest,
                                          "dataset_sha256": observed_sha,
                                          "completed_at_utc": datetime.now(timezone.utc).isoformat()},
                                         indent=2) + "\n")
    (output_path / "execution.log").write_text("\n".join(json.dumps(event, sort_keys=True) for event in (
        {"event": "approval_validated_and_consumed", "at_utc": approval_consumed_at,
         "approval_id": approval["approval_id"], "protocol_sha256": protocol_digest},
        {"event": "dataset_checksum_schema_row_count_and_label_mapping_verified",
         "dataset_sha256": observed_sha, "rows": len(frame), "bytes": dataset_size_bytes},
        {"event": "model_artifact_and_preprocessing_identity_verified", "models": provenance},
        {"event": "fixed_policy_inference_and_metrics_completed", "threshold": threshold,
         "post_holdout_selection_or_tuning": False},
        {"event": "output_bundle_written", "file_manifest": "SHA256SUMS.json"},
    )) + "\n")
    _write_bundle_manifest(output_path, "SHA256SUMS.json")
    generated = {path.relative_to(output_path).as_posix() for path in output_path.rglob("*") if path.is_file()}
    if generated != set(protocol["bundle_outputs"]):
        raise ValueError("Generated output inventory differs from the frozen protocol")
    print(json.dumps({"output": str(output_path), "dataset_rows": len(frame),
                      "protocol_sha256": protocol_digest, "bundle_sha256": sha_file(output_path / "SHA256SUMS.json"),
                      "official_test_partition_accessed": data_path.resolve() ==
                      (ROOT / "data/official/UNSW_NB15_testing-set.csv").resolve()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--approval-record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=ROOT / "final_evaluation/protocol.json")
    parser.add_argument("--deployment", type=Path,
                        default=ROOT / "artifacts/generated/final-native-001/deployment")
    args = parser.parse_args()
    official_evaluation(args.data, args.approval_record, args.output, args.protocol, args.deployment)


if __name__ == "__main__":
    main()
