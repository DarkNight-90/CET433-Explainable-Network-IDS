"""Run actual native worker parity, SHAP, robustness and benchmarks from the frozen evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
import time
from uuid import NAMESPACE_URL, UUID, uuid5

# When mounted standalone this uses the same modules as the ML service image.
sys.path.insert(0, "/opt/cet433")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backend.cet433_api.features import UNSWFeatures, FEATURE_COLUMNS
from ml_service.contracts import FlowInput
from ml_service.engine import global_importance
from ml_service.native import load_native


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False, default=lambda obj: obj.item()) + "\n")


def reliability(data, cutoff):
    y = data.label.to_numpy(dtype=bool)
    p = data.attack_score.to_numpy()
    decisions = p >= cutoff
    tp, fp = int((decisions & y).sum()), int((decisions & ~y).sum())
    fn, tn = int((~decisions & y).sum()), int((~decisions & ~y).sum())
    buckets = np.minimum((p * 10).astype(int), 9)
    histogram = []
    for i in range(10):
        selected = buckets == i
        if selected.any():
            histogram.append({"bin": i, "count": int(selected.sum()), "mean_score": float(p[selected].mean()),
                              "attack_fraction": float(y[selected].mean())})
    return {"rows": len(y), "attack": int(y.sum()), "normal": int((~y).sum()), "prevalence": float(y.mean()),
            "TP": tp, "TN": tn, "FP": fp, "FN": fn, "recall": tp/(tp+fn), "fpr": fp/(tn+fp),
            "f1": 2*tp/(2*tp+fp+fn), "brier": float(np.mean((p-y)**2)),
            "ece_10_bins": sum(point["count"]*abs(point["mean_score"]-point["attack_fraction"]) for point in histogram)/len(y),
            "reliability_bins": histogram, "per_protocol": data.proto.fillna("missing").value_counts().to_dict()}


def time_call(function, warmup, repetitions, batch):
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(repetitions):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter()-start)*1000)
    return {"batch_rows": batch, "p50_ms": float(np.percentile(samples, 50)),
            "p95_ms": float(np.percentile(samples, 95)), "rows_per_second": batch*1000/np.mean(samples),
            "repetitions": repetitions, "warmup": warmup, "samples_ms": samples}


def full_figures(source, output, ranked, local, study):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 140, "savefig.bbox": "tight"})
    binary = read(source/"binary/validation.json")
    multi = read(source/"multiclass/validation.json")
    for kind, matrix, labels in (
        ("binary", [[binary["frozen_operating_point"][x] for x in ("TN","FP")],
                    [binary["frozen_operating_point"][x] for x in ("FN","TP")]], ["Normal","Attack"]),
        ("multiclass", multi["confusion_matrix"], multi["class_order"]),
    ):
        fig, ax = plt.subplots(figsize=(8 if kind == "multiclass" else 5, 6 if kind == "multiclass" else 4))
        matrix = np.asarray(matrix)
        normalized = matrix / matrix.sum(axis=1, keepdims=True)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i,j]), ha="center", va="center", color="white" if normalized[i,j] > .55 else "#14304a")
        ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)), xticklabels=labels, yticklabels=labels,
               xlabel="Predicted class", ylabel="Actual class", title=f"Native LightGBM {kind} · internal validation")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        fig.colorbar(image, ax=ax, label="Within-class proportion")
        fig.savefig(output/f"{kind}_confusion.png", dpi=220)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    roc, pr = binary["roc_curve"], binary["precision_recall_curve"]
    axes[0].plot(roc["fpr"], roc["tpr"], color="#0b6987", label=f"AUC {binary['roc_auc']:.4f}")
    axes[0].plot([0,1], [0,1], "--", color=".65")
    axes[1].step(pr["recall"], pr["precision"], where="post", color="#197a62", label=f"AP {binary['average_precision']:.4f}")
    axes[1].axhline(binary["attack_prevalence"], color=".65", linestyle="--")
    for ax, title, x, y in ((axes[0],"ROC","False positive rate","Attack recall"),
                             (axes[1],"Precision–recall","Attack recall","Precision")):
        ax.set(title=title, xlabel=x, ylabel=y)
        ax.legend(loc="best")
    fig.suptitle("Native binary model · frozen internal validation")
    fig.savefig(output/"binary_curves.png", dpi=230)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    top = ranked[:14][::-1]
    ax.barh([row["feature"] for row in top],[row["mean_absolute_contribution"] for row in top], color="#116b86")
    ax.set(title="Binary Tree SHAP · internal validation cohort", xlabel="Mean absolute contribution to attack margin")
    fig.savefig(output/"shap_global.png", dpi=240)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, (kind, example) in zip(axes.flat, local.items(), strict=True):
        if not example:
            ax.set_title(f"{kind} · unavailable")
            ax.axis("off")
            continue
        items = sorted(example["attributions"], key=lambda x: abs(x["contribution"]), reverse=True)
        top = items[:7]
        top.append({"feature": "Other features", "contribution": sum(x["contribution"] for x in items[7:])})
        pos = example["base_value"]
        for i, item in enumerate(top):
            delta = item["contribution"]
            ax.barh(i, abs(delta), left=min(pos,pos+delta), color="#b64b62" if delta > 0 else "#146d88")
            pos += delta
        ax.set(yticks=range(len(top)), yticklabels=[x["feature"] for x in top], xlabel="Raw attack margin",
               title=f"{kind} · row {example['source_position']} · base {example['base_value']:.2f} → {example['output_value']:.2f}")
        ax.invert_yaxis()
        ax.axvline(example["base_value"], linestyle=":", color=".45")
    fig.savefig(output/"shap_local_waterfalls.png", dpi=230)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0,1],[0,1],"--",color=".55")
    for key, label in (("baseline","Validation"),("shifted","Reduced TCP cohort")):
        bins = study[key]["reliability_bins"]
        ax.plot([x["mean_score"] for x in bins],[x["attack_fraction"] for x in bins], marker="o",label=label)
    ax.set(xlabel="Mean predicted attack score",ylabel="Observed attack fraction",title="Reliability under protocol composition shift")
    ax.legend()
    fig.savefig(output/"robustness_calibration.png", dpi=230)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(exist_ok=False)
    protocol = read(source/"protocol.json")
    training_manifest = read(source/"training_complete.json")
    samples = read(source/"cohort.json")
    rows = {item["source_position"]: FlowInput(flow_id=uuid5(NAMESPACE_URL, f"cet433:validation:{item['source_position']}"),
             features=UNSWFeatures.model_validate(item["features"])) for item in samples["samples"]}
    choices = samples["subsets"]
    scores = pd.read_csv(source/"validation_scores.csv").set_index("source_position", drop=False)
    active, load_timing, parity = {}, {}, {}
    for task in ("binary", "multiclass"):
        target = source/task
        started = time.perf_counter()
        model, _ = load_native(target, training_manifest["models"][task]["registration_sha256"],
                               UUID(read(target/"registration.json")["model"]["id"]))
        load_timing[task] = (time.perf_counter()-started)*1000
        active[task] = model
        positions = choices["benchmark"]
        actual = model.predict([rows[pos] for pos in positions])
        if task == "binary":
            expected = scores.loc[positions,"attack_score"].to_numpy()
            observed = np.array([row.attack_score for row in actual])
            exact = [row.predicted_class == "Attack" for row in actual] == scores.loc[positions,"binary_class"].astype(bool).tolist()
        else:
            classes = read(target/"registration.json")["class_order"]
            expected = scores.loc[positions, [f"score_{family}" for family in classes]].to_numpy()
            observed = np.array([[row.class_scores[family] for family in classes] for row in actual])
            exact = [row.predicted_class for row in actual] == scores.loc[positions,"multiclass"].tolist()
        error = float(np.max(np.abs(observed-expected)))
        if not exact or error > protocol["parity"]["probability_atol"]:
            raise ValueError(f"Worker native inference parity failed: {task}, {error}")
        parity[task] = {"rows": len(positions), "exact_classes": exact, "max_absolute_error": error,
                        "artifact_sha256": model.registration.artifact_sha256}
    binary = active["binary"]

    def explain(positions):
        return binary.explain([rows[pos] for pos in positions], [rows[pos].flow_id for pos in positions])

    baseline = explain(choices["baseline"])
    shifted = explain(choices["shifted"])
    local = {}
    for kind, position in choices["local"].items():
        local[kind] = explain([position])[0].model_dump(mode="json") | {"source_position": position} if position is not None else None
    base_global, shift_global = global_importance(baseline), global_importance(shifted)
    base_values = {row["feature"]: row["mean_absolute_contribution"] for row in base_global}
    shift_values = {row["feature"]: row["mean_absolute_contribution"] for row in shift_global}
    correlation = float(spearmanr([base_values[key] for key in FEATURE_COLUMNS],
                                  [shift_values[key] for key in FEATURE_COLUMNS]).statistic)
    cutoff = binary.registration.decision_threshold
    study = {"scenario": protocol["robustness"]["shift"], "cutoff": cutoff, "baseline": reliability(scores, cutoff),
             "shifted": reliability(scores.loc[samples["shifted_positions"]], cutoff),
             "global_importance_spearman": correlation if np.isfinite(correlation) else None,
             "top_five_overlap": len({row["feature"] for row in base_global[:5]} & {row["feature"] for row in shift_global[:5]}),
             "shap_samples_per_cohort": len(baseline), "shift_explanations": shift_global}
    write(output/"robustness.json", study)
    all_explanations = baseline + shifted
    maximum = max([item.additivity_error for item in all_explanations] +
                  [item["additivity_error"] for item in local.values() if item is not None])
    write(output/"shap.json", {"global": base_global, "local": local,
                              "baseline": [item.model_dump(mode="json") for item in baseline],
                              "shifted": [item.model_dump(mode="json") for item in shifted],
                              "positions": choices, "maximum_absolute_additivity_error": maximum,
                              "multiclass": "unavailable; native multiclass Tree SHAP class-axis support not validated"})
    benchmark = protocol["benchmark"]
    timing = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
              "constraints": "Linux container constrained to 2 CPUs, 1536 MiB. In-process worker adapter wall time.",
              "model_load_ms": load_timing}
    for task, model in active.items():
        timing[task] = {}
        for size in benchmark["batch_sizes"]:
            inputs = [rows[pos] for pos in choices["benchmark"][:size]]
            timing[task][str(size)] = time_call(lambda: model.predict(inputs), benchmark["warmup"],
                                               benchmark["repetitions"], size)
    timing["shap_single"] = time_call(lambda: explain(choices["benchmark"][:1]), benchmark["warmup"],
                                     benchmark["repetitions_shap"], 1)
    timing["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    write(output/"latency.json", timing)
    full_figures(source, output, base_global, local, study)
    write(output/"research_evidence.json", {"status": "complete", "protocol_sha256": digest(source/"protocol.json"),
        "native_validation": parity, "binary_shap": {"validated": True, "max_additivity_error": maximum},
        "artifacts": {path.name: digest(path) for path in sorted(output.iterdir()) if path.is_file()},
        "study": {key: study[key] for key in ("scenario","global_importance_spearman","top_five_overlap")}})
    print(json.dumps({"native_validation": parity, "maximum_additivity_error": maximum, "fixture": False}))


if __name__ == "__main__":
    main()
