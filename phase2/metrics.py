"""Independent binary metrics and exhaustive validation score-boundary analysis."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from m03_validation_audit import compare_metrics, require


def attack_scores(model, features):
    classes = np.asarray(model.classes_)
    require(classes.shape == (2,) and classes.dtype.kind in "iu" and set(classes) == {0, 1},
            "Model must identify integer classes 0 (normal) and 1 (attack).")
    probs = np.asarray(model.predict_proba(features))
    require(probs.shape == (len(features), 2) and probs.dtype.kind in "fiu"
            and np.isfinite(probs).all() and ((0 <= probs) & (probs <= 1)).all()
            and np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-12),
            "Invalid binary model probabilities.")
    return probs[:, np.flatnonzero(classes == 1).item()]


def evaluate(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    require(labels.ndim == 1 and scores.shape == labels.shape and set(labels) == {0, 1},
            "Validation requires aligned scores and both binary classes.")
    require(scores.dtype.kind in "fiu" and np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all(),
            "Validation scores must be finite probabilities.")
    labels = labels.astype(bool)
    scores = scores.astype(float)
    positive = int(labels.sum())
    negative = len(labels) - positive

    # Aggregate equal scores before taking suffix sums. Extra thresholds preserve the
    # historical endpoints, include the default cutoff, and represent no alerts.
    boundaries, bins = np.unique(
        np.r_[scores, 0.0, 0.5, 1.0, np.nextafter(1.0, np.inf)], return_inverse=True,
    )
    tp = np.bincount(bins[:-4][labels], minlength=len(boundaries))[::-1].cumsum()[::-1]
    fp = np.bincount(bins[:-4][~labels], minlength=len(boundaries))[::-1].cumsum()[::-1]
    fn, tn = positive - tp, negative - fp
    fpr_ok = fp * 100 < negative
    recall_ok = tp * 100 >= positive * 95
    sweep = pd.DataFrame({
        "threshold": boundaries, "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "accuracy": (tp + tn) / len(labels),
        "precision": np.divide(tp, tp + fp, out=np.zeros(len(tp)), where=(tp + fp) != 0),
        "recall": tp / positive, "f1": 2 * tp / (2 * tp + fp + fn),
        "specificity": tn / negative, "fpr": fp / negative, "fnr": fn / positive,
        "cost_minutes": 5 * fp + 120 * fn, "fpr_limit_met": fpr_ok, "recall_floor_met": recall_ok,
        "jointly_feasible": fpr_ok & recall_ok,
    })
    cost_order = ["cost_minutes", "FP", "threshold"]
    cost_directions = [True, True, False]

    def first(rows, columns, ascending):
        return rows.sort_values(columns, ascending=ascending).iloc[0].to_dict()

    operating = sweep[sweep.threshold.isin(np.r_[scores, 0.0, 1.0, boundaries[-1]])]
    joint = operating[operating.jointly_feasible]
    minimum_cost = first(operating, cost_order, cost_directions)
    selected = first(joint, cost_order, cost_directions) if len(joint) else minimum_cost
    historical = sweep[sweep.threshold.isin(np.r_[scores, 0.0, 1.0])]
    if len(joint):
        historical = historical[historical.jointly_feasible]
    status = "FEASIBLE" if len(joint) else "INFEASIBLE"
    at_default = sweep.loc[sweep.threshold == 0.5].iloc[0].to_dict()
    roc_fpr, roc_tpr, roc_thresholds = roc_curve(labels, scores, drop_intermediate=False)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(labels, scores)
    results = {
        "support": {"rows": len(labels), "attack": positive, "normal": negative},
        "attack_prevalence": positive / len(labels), "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "strict_fp_cap": (negative - 1) // 100, "inclusive_fn_cap": positive * 5 // 100,
        "boundaries_checked": len(sweep), "jointly_feasible": bool(len(joint)),
        "best_recall_under_fpr_limit": first(operating[operating.fpr_limit_met],
                                             ["TP", "FP", "threshold"], [False, True, False]),
        "lowest_fpr_at_recall_floor": first(operating[operating.recall_floor_met],
                                          ["FP", "TP", "threshold"], [True, False, False]),
        "minimum_cost": minimum_cost,
        "at_0_5": at_default,
        "selected": selected | {"status": status, "purpose": "feasible_operating_point" if len(joint) else "descriptive_benchmark"},
        "historical_policy_selected": first(historical, cost_order, cost_directions) | {
            "status": status, "purpose": "feasible_operating_point" if len(joint) else "descriptive_benchmark",
        },
        "confusion_matrices": {
            name: [[point["TN"], point["FP"]], [point["FN"], point["TP"]]]
            for name, point in (("at_0_5", at_default), ("selected", selected))
        },
        "roc_curve": {
            "fpr": roc_fpr.tolist(), "tpr": roc_tpr.tolist(),
            "thresholds": [None, *roc_thresholds[1:].tolist()],
        },
        "precision_recall_curve": {
            "precision": pr_precision.tolist(), "recall": pr_recall.tolist(),
            "thresholds": [*pr_thresholds.tolist(), None],
        },
    }
    return results, sweep


def historical_comparison(saved, observed):
    summary = {key: observed[key] for key in ("support", "attack_prevalence", "roc_auc")}
    mismatches = compare_metrics(saved, summary)
    for key, point in (("at_0_5", observed["at_0_5"]), ("threshold_selection", observed["historical_policy_selected"])):
        mismatches.extend(f"{key}.{field}" for field in compare_metrics(
            saved[key], {field: point[field] for field in saved[key]},
        ))
    return {"matches": not mismatches, "mismatches": mismatches, "recorded": saved, "float_absolute_tolerance": 1e-12}
