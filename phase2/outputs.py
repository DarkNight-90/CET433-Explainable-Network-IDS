"""Write the validation evidence bundle and its output digest index."""

import json
import pandas as pd

from m03_validation_audit import file_digest


def write_json(path, document):
    with path.open("x", encoding="utf-8") as output:
        json.dump(document, output, indent=2, allow_nan=False)
        output.write("\n")


def figures(output, models):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    roc, roc_ax = plt.subplots(figsize=(8, 6), layout="constrained")
    pr, pr_ax = plt.subplots(figsize=(8, 6), layout="constrained")
    op, op_ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for name, result in models.items():
        curve = result["roc_curve"]
        roc_ax.plot(curve["fpr"], curve["tpr"], label=f"{name} ({result['roc_auc']:.4f})")
        curve = result["precision_recall_curve"]
        pr_ax.step(curve["recall"], curve["precision"], where="post",
                   label=f"{name} ({result['average_precision']:.4f})")
        roc_curve = result["roc_curve"]
        line, = op_ax.plot(roc_curve["fpr"], roc_curve["tpr"], label=name)
        for key, marker in (("best_recall_under_fpr_limit", "o"), ("lowest_fpr_at_recall_floor", "x")):
            point = result[key]
            op_ax.scatter(point["fpr"], point["recall"], marker=marker, color=line.get_color())
        confusion, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, (key, matrix) in zip(axes, result["confusion_matrices"].items(), strict=True):
            ConfusionMatrixDisplay(pd.DataFrame(matrix).to_numpy(), display_labels=["Normal", "Attack"]).plot(
                ax=ax, colorbar=False,
            )
            ax.set_title("Threshold 0.5" if key == "at_0_5" else f"Selected ({result['selected']['status'].lower()})")
        confusion.suptitle(name)
        confusion.savefig(output / f"confusion-{name.replace('/', '-')}.png", dpi=160)
        plt.close(confusion)
    roc_ax.plot([0, 1], [0, 1], color="gray", linestyle=":")
    pr_ax.axhline(next(iter(models.values()))["attack_prevalence"], color="gray", linestyle=":")
    op_ax.axvline(0.01, color="black", linestyle="--", label="Strict FPR boundary")
    op_ax.axhline(0.95, color="gray", linestyle="--", label="Recall floor")
    operating_points = [result[key] for result in models.values()
                        for key in ("best_recall_under_fpr_limit", "lowest_fpr_at_recall_floor")]
    op_ax.set(xlim=(0, min(1.0, max(0.02, 1.05 * max(point["fpr"] for point in operating_points)))),
              ylim=(max(0, min(0.94, min(point["recall"] for point in operating_points) - 0.02)), 1.0))
    for fig, ax, filename, xlabel, ylabel in (
        (roc, roc_ax, "roc_comparison.png", "False positive rate", "Attack recall"),
        (pr, pr_ax, "precision_recall_comparison.png", "Attack recall", "Precision"),
        (op, op_ax, "operating_points.png", "False positive rate", "Attack recall"),
    ):
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize="small")
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)


def publish(output, report, environment, artifacts, scores=None, sweeps=()):
    models = report["models"]
    write_json(output / "artifact_verification.json", artifacts)
    write_json(output / "environment_qualification.json", environment)
    write_json(output / "binary_evaluation.json", report)
    if models:
        rows = []
        for name, result in models.items():
            for point in ("at_0_5", "best_recall_under_fpr_limit", "lowest_fpr_at_recall_floor", "minimum_cost", "selected"):
                rows.append({"model": name, "point": point, "model_sha256": result["model_sha256"],
                             "roc_auc": result["roc_auc"], "average_precision": result["average_precision"],
                             "model_jointly_feasible": result["jointly_feasible"],
                             "historical_match": result["historical_comparison"]["matches"], **result[point]})
        pd.DataFrame(rows).to_csv(output / "binary_model_comparison.csv", index=False)
        pd.concat(sweeps, ignore_index=True).to_csv(output / "threshold_analysis.csv", index=False)
        scores.to_csv(output / "validation_scores.csv", index=False)
        figures(output, models)
    (output / "P2-M01B.md").write_text(technical_report(report, environment, artifacts), encoding="utf-8")
    write_json(output / "output_manifest.json", {
        "status": report["status"], "identity": report["identity"],
        "files": {path.name: file_digest(path) for path in sorted(output.iterdir()) if path.is_file()},
    })


def technical_report(report, environment, artifacts):
    lines = [
        "# P2-M01B Independent Binary Model Evaluation", "",
        f"**Replay status** {report['status']}.", "",
        f"The recovered archive and {artifacts['recovered_member_count']} selected members were verified. "
        f"Frozen validation contains {artifacts['split']['support']['validation']['rows']:,} rows. "
        "The official test member remained unopened and unextracted.", "",
        f"**Runtime** CPython {environment['python']} on {environment['platform']}. "
        f"Qualification status is {environment['status']}.", "",
        f"**Custody** {artifacts['custody']['status']}.", "",
    ]
    lines.extend(f"- {reason}" for reason in report["blockers"])
    lines.extend([
        "", "## Historical manifest results at threshold 0.5", "",
        "| Model | Recall | FPR | F1 | ROC-AUC | Recorded joint feasibility |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for stage, run in artifacts["stages"].items():
        for name, historical in run["models"].items():
            saved = historical["validation"]
            point = saved["at_0_5"]
            lines.append(f"| {stage}/{name} | {point['recall']:.4%} | {point['fpr']:.4%} | {point['f1']:.6f} | "
                         f"{saved['roc_auc']:.6f} | {saved['threshold_selection']['status']} |")
    lines.extend([
        "", "## Operating policy", "",
        "Predict attack when its probability is at least the threshold. Equal scores move together. "
        "Joint feasibility requires recall ≥95% and FPR <1% at the same threshold. "
        "Minimize 5 × FP + 120 × FN within the feasible set when it exists. "
        "Otherwise report the global minimum as a descriptive benchmark. "
        "Cost ties favor fewer false positives, then the higher threshold.", "",
    ])
    if report["models"]:
        lines.extend([
            "| Model | Joint feasibility | Best recall at FPR <1% | Lowest FPR at recall ≥95% | "
            "Global minimum cost | Selected threshold | Historical match |",
            "|---|---|---:|---:|---:|---:|---|",
        ])
        for name, result in report["models"].items():
            lines.append(f"| {name} | {result['selected']['status']} | {result['best_recall_under_fpr_limit']['recall']:.4%} | "
                         f"{result['lowest_fpr_at_recall_floor']['fpr']:.4%} | {result['minimum_cost']['cost_minutes']:,} | "
                         f"{result['selected']['threshold']:.9g} | {result['historical_comparison']['matches']} |")
        lines.append("")
    lines.extend(["The output manifest binds the files to the source snapshots, models, training data, frozen split, "
                  "replay code and environment.", ""])
    return "\n".join(lines)
