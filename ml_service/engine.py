"""Establish input, class, inference, and explanation contracts around fitted pipelines."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from backend.cet433_api.features import ATTACK_FAMILIES, FEATURE_COLUMNS
from backend.cet433_api.schemas import Attribution, BinaryPrediction, ExplanationResult, ModelRegistration, MulticlassPrediction
from ids_utils import prepare_features

from .contracts import FlowInput, MAX_EXPLAIN
from .registry import sha

ATOL = 1e-6
RTOL = 1e-5


class InferenceError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def invalid():
    return InferenceError(502, "MODEL_OUTPUT_INVALID", "Model output did not meet the inference contract.")


@dataclass
class ActiveModel:
    registration: ModelRegistration
    pipeline: object
    provenance: str = "verified_historical"
    explainer: object | None = None

    def classes(self):
        classes = tuple(np.asarray(self.pipeline.classes_).tolist())
        if self.registration.task == "binary":
            if len(classes) != 2 or any(type(value) is not int for value in classes) or set(classes) != {0, 1}:
                raise invalid()
        elif (len(classes) != len(ATTACK_FAMILIES) or set(classes) != set(ATTACK_FAMILIES)
              or any(type(value) is not str for value in classes)):
            raise invalid()
        return classes

    def frame(self, rows: list[FlowInput]):
        return prepare_features(pd.DataFrame([row.features.model_dump() for row in rows], columns=FEATURE_COLUMNS),
                                FEATURE_COLUMNS)

    def probabilities(self, frame, classes):
        try:
            values = np.asarray(self.pipeline.predict_proba(frame), dtype=float)
        except (ValueError, TypeError, RuntimeError) as exc:
            raise invalid() from exc
        if (values.shape != (len(frame), len(classes)) or not np.isfinite(values).all()
                or not ((0 <= values) & (values <= 1)).all()
                or not np.allclose(values.sum(axis=1), 1, atol=ATOL, rtol=0)):
            raise invalid()
        return values

    def explainer_supported(self) -> bool:
        clf = self.pipeline.named_steps["clf"]
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.tree import DecisionTreeClassifier
        from lightgbm import LGBMClassifier
        return isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier)) or (
            self.registration.task == "binary" and isinstance(clf, LGBMClassifier)
        )

    def predict(self, rows: list[FlowInput]):
        if len({row.flow_id for row in rows}) != len(rows):
            raise InferenceError(422, "DUPLICATE_FLOW", "Flow identifiers must be unique within a request.")
        start = perf_counter()
        classes = self.classes()
        probs = self.probabilities(self.frame(rows), classes)
        latency = (perf_counter() - start) * 1000 / len(rows)
        common = dict(model=self.registration, latency_ms=latency, provenance=self.provenance,
                      explanation_available=self.explainer_supported())
        if self.registration.task == "binary":
            cutoff = self.registration.decision_threshold
            if cutoff is None:
                raise invalid()
            return [BinaryPrediction(**common, flow_id=row.flow_id, attack_score=score, decision_threshold=cutoff,
                                     predicted_class="Attack" if score >= cutoff else "Normal")
                    for row, score in zip(rows, probs[:, classes.index(1)], strict=True)]
        results = []
        for row, scores in zip(rows, probs, strict=True):
            by_class = dict(zip(classes, scores.tolist(), strict=True))
            best = classes[int(np.argmax(scores))]
            results.append(MulticlassPrediction(**common, flow_id=row.flow_id, predicted_class=best,
                                                class_scores=by_class, attack_score=1 - by_class["Normal"]))
        return results

    def explain(self, rows: list[FlowInput], prediction_ids):
        if not self.explainer_supported():
            raise InferenceError(422, "EXPLANATION_UNSUPPORTED", "Tree SHAP is unavailable for this model family.")
        if len(rows) > MAX_EXPLAIN:
            raise InferenceError(422, "EXPLANATION_LIMIT", "Too many rows in the explanation cohort.")
        from lightgbm import LGBMClassifier
        import shap

        classes = self.classes()
        frame = self.frame(rows)
        probs = self.probabilities(frame, classes)
        pre = self.pipeline.named_steps["pre"]
        clf = self.pipeline.named_steps["clf"]
        names = tuple(map(str, pre.get_feature_names_out()))
        original = [original_feature(name) for name in names]
        transformed = pre.transform(frame)
        if transformed.shape != (len(rows), len(names)) or len(set(names)) != len(names):
            raise invalid()
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent", model_output="raw")
        values = np.asarray(self.explainer.shap_values(transformed, check_additivity=False), dtype=float)
        bases = np.asarray(self.explainer.expected_value, dtype=float).reshape(-1)
        if isinstance(clf, LGBMClassifier):
            # LightGBM 0.48 SHAP may emit a two-element +/- margin list for binary classifiers.
            if classes != (0, 1):
                raise invalid()
            if values.shape == (len(rows), len(names), 2):
                values = values[:, :, 1]
            elif values.shape == (2, len(rows), len(names)):
                values = values[1]
            if values.shape != (len(rows), len(names)) or bases.size not in (1, 2):
                raise invalid()
            selected = values
            base = np.repeat(bases[-1], len(rows))
            expected = np.asarray(clf.booster_.predict(transformed, raw_score=True), dtype=float)
            if not np.allclose(expit(expected), probs[:, 1], atol=ATOL, rtol=RTOL):
                raise invalid()
            labels, space = ["Attack"] * len(rows), "raw_margin"
        else:
            if values.shape != (len(rows), len(names), len(classes)) or len(bases) != len(classes):
                raise invalid()
            targets = np.repeat(classes.index(1), len(rows)) if self.registration.task == "binary" else probs.argmax(axis=1)
            selected, base = values[np.arange(len(rows)), :, targets], bases[targets]
            expected = probs[np.arange(len(rows)), targets]
            labels = ["Attack" if self.registration.task == "binary" else classes[target] for target in targets]
            space = "probability"
        reconstructed = base + selected.sum(axis=1)
        if (not np.isfinite(selected).all() or not np.isfinite(base).all()
                or not np.allclose(reconstructed, expected, atol=ATOL, rtol=RTOL)):
            raise InferenceError(502, "EXPLANATION_NOT_ADDITIVE", "Attributions failed numerical reconstruction.")
        background = sha(("tree_path_dependent:" + self.registration.artifact_sha256).encode())
        return [
            ExplanationResult(prediction_id=prediction_id, method="Tree SHAP tree_path_dependent", version=shap.__version__,
                              target_class=label, background_sha256=background, output_space=space,
                              base_value=b, output_value=y, additivity_error=abs(y - total),
                              attributions=[Attribution(feature=name, original_feature=source, contribution=value)
                                            for name, source, value in zip(names, original, effects, strict=True)])
            for prediction_id, label, effects, b, y, total in zip(
                prediction_ids, labels, selected, base, expected, reconstructed, strict=True,
            )
        ]


def original_feature(name: str) -> str:
    suffix = name.split("__", 1)[-1]
    if suffix in FEATURE_COLUMNS:
        return suffix
    matches = [key for key in ("proto", "service", "state") if suffix.startswith(key + "_")]
    if len(matches) != 1:
        raise InferenceError(422, "EXPLANATION_UNSUPPORTED", "The fitted transformed feature mapping is unsupported.")
    return matches[0]


def global_importance(explanations):
    if len({(item.output_space, item.target_class) for item in explanations}) != 1:
        raise InferenceError(422, "EXPLANATION_UNSUPPORTED", "A cohort must use one output space and target class.")
    grouped = {}
    for item in explanations:
        signed = {}
        for value in item.attributions:
            key = value.original_feature
            signed[key] = signed.get(key, 0.0) + value.contribution
        for key, value in signed.items():
            grouped.setdefault(key, []).append(abs(value))
    return sorted(
        ({"feature": key, "mean_absolute_contribution": math.fsum(values) / len(explanations)}
         for key, values in grouped.items()),
        key=lambda row: (-row["mean_absolute_contribution"], row["feature"]),
    )
