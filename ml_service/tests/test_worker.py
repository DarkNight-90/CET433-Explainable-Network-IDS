"""Deterministic hand-authored fixture estimators. No fitting or recovered binaries."""

import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, _tree

from backend.cet433_api.features import ATTACK_FAMILIES, FEATURE_COLUMNS, UNSWFeatures
from backend.cet433_api.schemas import ModelRegistration
from ml_service.activation import load
from ml_service.contracts import FlowInput
from ml_service.engine import ActiveModel, InferenceError, global_importance
from ml_service.registry import catalog, runtime_verified
from ml_service.server import Settings, Worker, http_server


class FixturePreprocessor:
    feature_names_in_ = np.array(FEATURE_COLUMNS)

    def transform(self, frame):
        return np.column_stack([frame.dur.fillna(0), frame.proto.eq("tcp")])

    def get_feature_names_out(self):
        return ["num__dur", "cat__proto_tcp"]


def fixture_model(task="binary"):
    classes = (1, 0) if task == "binary" else ATTACK_FAMILIES
    count = len(classes)
    values = np.zeros((3, 1, count))
    values[1, 0, [0, 1]] = [.8, .2]
    values[2, 0, [0, 1]] = [.1, .9]
    values[0] = (values[1] + values[2]) / 2
    nodes = np.array([(1, 2, 0, 1., .5, 20, 20., 0), (-1, -1, -2, -2., .3, 10, 10., 0),
                      (-1, -1, -2, -2., .2, 10, 10., 0)], dtype=_tree.NODE_DTYPE)
    classifier = DecisionTreeClassifier()
    classifier.classes_ = np.array(classes)
    classifier.n_classes_ = count
    classifier.n_outputs_ = 1
    classifier.n_features_in_ = 2
    classifier.tree_ = _tree.Tree(2, np.array([count], dtype=np.intp), 1)
    classifier.tree_.__setstate__({"max_depth": 1, "node_count": 3, "nodes": nodes, "values": values})
    metadata = ModelRegistration(id=uuid4(), name="test-owned synthetic tree", version="fixture-v1", task=task,
                                 artifact_sha256="f" * 64, decision_threshold=.7 if task == "binary" else None)
    return ActiveModel(metadata, Pipeline([("pre", FixturePreprocessor()), ("clf", classifier)]), "test_fixture")


def inputs():
    return [FlowInput(flow_id=uuid4(), features=UNSWFeatures.model_validate(
        dict.fromkeys(FEATURE_COLUMNS) | {"dur": duration, "proto": "tcp"},
    )) for duration in (.25, 2.)]


class TestRegistry(unittest.TestCase):
    def test_runtime_and_registry(self):
        self.assertTrue(runtime_verified())
        entries = catalog()
        self.assertEqual(len(entries), 5)
        self.assertEqual(len({row["model"]["id"] for row in entries}), 5)
        self.assertTrue(all(row["custody"] == "pending" and not row["available"] for row in entries))

    def test_gate_blocks_before_deserialization_and_checks_digest(self):
        import ml_service.activation as activation
        with TemporaryDirectory() as folder, patch.object(activation, "serialization_smoke"), patch("joblib.load") as deserialize:
            root = Path(folder)
            row = catalog()[0]
            with self.assertRaisesRegex(ValueError, "custody.json"):
                load(root, row)
            (root / "custody.json").write_text('{"confirmed_original_producer_custody":true}')
            with self.assertRaisesRegex(ValueError, "custody"):
                load(root, row)
            (root / "model.joblib").write_bytes(b"test-owned mismatch")
            fake_index = {"status": "complete_historical_match", "identity": {
                "archive_sha256": activation.ARCHIVE_SHA, "manifest_sha256": activation.MANIFESTS,
                "model_sha256": {f"{r['source_run'].split('-')[2].upper()}/{r['family']}": r["model"]["artifact_sha256"]
                                 for r in catalog()},
            }, "files": {"artifact_verification.json": "0" * 64}}
            (root / "output_manifest.json").write_text(json.dumps(fake_index))
            (root / "artifact_verification.json").write_text("{}")
            with patch.object(activation, "verify_custody"):
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    load(root, row)
            deserialize.assert_not_called()


class TestPrediction(unittest.TestCase):
    def test_order_threshold_and_non_finite_outputs(self):
        model = fixture_model()
        rows = inputs()
        result = model.predict(rows)
        self.assertEqual([item.flow_id for item in result], [row.flow_id for row in rows])
        self.assertEqual([item.predicted_class for item in result], ["Attack", "Normal"])
        np.testing.assert_allclose([item.attack_score for item in result], [.8, .1])
        with patch.object(model.pipeline, "predict_proba", return_value=np.array([[.4, .6], [np.nan, .8]])):
            with self.assertRaisesRegex(InferenceError, "contract"):
                model.predict(rows)
        model.pipeline.named_steps["clf"].classes_ = np.array([0, 0])
        with self.assertRaises(InferenceError):
            model.predict(rows)

    def test_multiclass_and_exact_labels(self):
        model = fixture_model("multiclass")
        values = model.predict(inputs())
        self.assertEqual(set(values[0].class_scores), set(ATTACK_FAMILIES))
        self.assertEqual([row.predicted_class for row in values], ["Normal", "Analysis"])
        model.pipeline.named_steps["clf"].classes_[-1] = "Unknown"
        with self.assertRaises(InferenceError):
            model.predict(inputs())

    def test_lightgbm_native_fixture_explains_margin(self):
        from lightgbm import Booster, LGBMClassifier
        from scipy.special import expit

        branch = """Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1
threshold=1
decision_type=2
left_child=-1
right_child=-2
leaf_value=1.3862943611198906 -2.1972245773362196
leaf_weight=10 10
leaf_count=10 10
internal_value=0
internal_weight=20
internal_count=20
is_linear=0
shrinkage=1

"""
        header = f"""tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=1
objective=binary sigmoid:1
feature_names=x y
feature_infos=[0:2] [0:1]
tree_sizes={len(branch)}

"""
        classifier = LGBMClassifier(n_jobs=1, verbose=-1)
        classifier._Booster = Booster(model_str=header + branch + "end of trees\n")
        classifier._Booster.params["objective"] = "binary"
        classifier._classes = np.array([0, 1])
        classifier._n_features = classifier._n_features_in = 2
        classifier._n_classes = 2
        classifier._objective = "binary"
        classifier.fitted_ = True
        model = fixture_model()
        model.pipeline = Pipeline([("pre", FixturePreprocessor()), ("clf", classifier)])
        rows = inputs()
        explanations = model.explain(rows, [uuid4(), uuid4()])
        self.assertTrue(all(row.output_space == "raw_margin" for row in explanations))
        np.testing.assert_allclose(expit([row.output_value for row in explanations]), [.8, .1])
        self.assertTrue(all(row.additivity_error < 1e-6 for row in explanations))

        from ml_service.native import load_native
        from ml_service.registry import sha

        native_header = header.replace("max_feature_idx=1", "max_feature_idx=41").replace(
            "feature_names=x y", "feature_names=" + " ".join(FEATURE_COLUMNS),
        ).replace("feature_infos=[0:2] [0:1]", "feature_infos=" + " ".join(["[0:2]"] * 42))
        native_bytes = (native_header + branch + "end of trees\n").encode()
        approved_id = uuid4()
        descriptor = json.dumps({
            "model": {"id": str(approved_id), "name": "test native", "version": "fixture", "task": "binary",
                      "artifact_sha256": sha(native_bytes), "decision_threshold": .7},
            "format": "lightgbm-native-v4", "preprocessing": "unsw-ordered-native-categories-v1",
            "categories": {"proto": ["tcp"], "service": ["http"], "state": ["FIN"]},
            "class_order": ["Normal", "Attack"], "dataset_sha256": "a" * 64, "split_sha256": "b" * 64,
            "validation_sha256": "c" * 64, "training_code_sha256": "d" * 64,
        }).encode()
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "registration.json").write_bytes(descriptor)
            (root / "native-model.txt").write_bytes(native_bytes)
            with self.assertRaisesRegex(ValueError, "operator approval"):
                load_native(root, "0" * 64, approved_id)
            native, _ = load_native(root, sha(descriptor), approved_id)
            np.testing.assert_allclose([row.attack_score for row in native.predict(rows)], [.8, .1])

    def test_validated_explanation_and_latency(self):
        model = fixture_model()
        rows = inputs()
        explanations = model.explain(rows, [uuid4(), uuid4()])
        for item in explanations:
            self.assertEqual(item.target_class, "Attack")
            self.assertEqual(item.output_space, "probability")
            self.assertEqual([value.original_feature for value in item.attributions], ["dur", "proto"])
            self.assertAlmostEqual(item.base_value + sum(value.contribution for value in item.attributions),
                                   item.output_value, places=8)
        self.assertGreater(explanations[0].attributions[0].contribution, 0)
        self.assertLess(explanations[1].attributions[0].contribution, 0)
        self.assertEqual(global_importance(explanations)[0]["feature"], "dur")
        latency = [model.predict(rows)[0].latency_ms for _ in range(20)]
        print(f"test-owned tree fixture median latency: {statistics.median(latency):.4f} ms/row, 20 two-row batches")
        with patch.object(model.explainer, "shap_values", return_value=np.ones((2, 2, 2))):
            with self.assertRaisesRegex(InferenceError, "reconstruction"):
                model.explain(rows, [uuid4(), uuid4()])


class TestHTTP(unittest.TestCase):
    def test_live_ready_predict_explain_and_invalid_requests(self):
        settings = Settings()
        model = fixture_model()
        worker = Worker(settings, model)
        with http_server(settings.model_copy(update={"port": 0}), worker, host="127.0.0.1") as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            address = f"http://127.0.0.1:{server.server_port}"
            rows = [row.model_dump(mode="json") for row in inputs()]

            def fetch(path, payload=None):
                return json.load(urlopen(Request(address + path, data=json.dumps(payload).encode() if payload else None,
                                                 headers={"Content-Type": "application/json"}), timeout=5))

            try:
                self.assertEqual(fetch("/health/live")["status"], "live")
                self.assertEqual(fetch("/health/ready")["status"], "ready")
                self.assertEqual(fetch("/models/active")["items"][0]["id"], str(model.registration.id))
                request = {"model_id": str(model.registration.id), "flows": rows}
                result = fetch("/predict/batch", request)
                self.assertEqual([item["predicted_class"] for item in result["items"]], ["Attack", "Normal"])
                payload = {"model_id": request["model_id"], "flow": rows[0]}
                self.assertEqual(fetch("/predict", payload)["flow_id"], rows[0]["flow_id"])
                self.assertTrue(fetch("/explain", payload | {"prediction_id": str(uuid4())})["attributions"])
                self.assertEqual(fetch("/explain/global", request)["sample_count"], 2)
                invalid = rows[0] | {"features": rows[0]["features"] | {"label": 1}}
                with self.assertRaises(HTTPError) as bad:
                    fetch("/predict", payload | {"flow": invalid})
                self.assertEqual(bad.exception.code, 422)
                worker.active = None
                with self.assertRaises(HTTPError) as off:
                    fetch("/predict", payload)
                self.assertEqual(json.load(off.exception)["error"]["code"], "MODEL_UNAVAILABLE")
            finally:
                server.shutdown()
                thread.join()


if __name__ == "__main__":
    unittest.main()
