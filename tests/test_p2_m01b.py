"""Validation replay tests using test-owned data and archive fixtures."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile, ZipInfo

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from grouped_splits import model_feature_columns
from ids_utils import prepare_features
from phase2 import evidence, replay
from phase2.metrics import attack_scores, evaluate, historical_comparison
from phase2.outputs import publish


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "fixture.zip"
        self.recovery = self.root / "evidence"

    def write_archive(self, name, unsafe=False):
        member = ZipInfo(evidence.PREFIX + name)
        if unsafe:
            member.create_system = 3
            member.external_attr = 0o120777 << 16
        with ZipFile(self.archive, "w") as archive:
            archive.writestr(member, b"fixture bytes")
            archive.writestr(evidence.PREFIX + "data/official/" + evidence.MARKER, b"sealed")
            archive.writestr("../escape", b"ignored")
        return hashlib.sha256(self.archive.read_bytes()).hexdigest()

    def test_archive_hash_before_any_member_access(self):
        self.write_archive(evidence.TRAINING)
        with patch.object(evidence, "ZipFile", side_effect=AssertionError("archive opened")):
            with self.assertRaisesRegex(ValueError, "archive SHA-256"):
                evidence.recover(self.archive, self.recovery, expected_sha="0" * 64)
        self.assertFalse(self.recovery.exists())

    def test_only_training_member_is_opened(self):
        digest = self.write_archive(evidence.TRAINING)
        opened = []
        original = ZipFile.open

        def track(archive, target, *args, **kwargs):
            opened.append(target.filename)
            return original(archive, target, *args, **kwargs)

        with patch.object(evidence, "expected_members", return_value=[evidence.TRAINING]), patch.object(ZipFile, "open", track):
            self.assertEqual(evidence.recover(self.archive, self.recovery, expected_sha=digest), 1)
            self.assertEqual(evidence.recover(self.archive, self.recovery, expected_sha=digest), 1)
        self.assertEqual(opened, [evidence.PREFIX + evidence.TRAINING] * 2)
        self.assertFalse((self.root / "escape").exists())
        self.assertFalse(any(self.recovery.rglob(evidence.MARKER)))

    def test_missing_or_unsafe_artifacts_fail_without_partial_recovery(self):
        with patch.object(evidence, "expected_members", return_value=[evidence.TRAINING]):
            for name, unsafe, error in [("unrelated", False, "Missing required"), (evidence.TRAINING, True, "Unsafe")]:
                with self.subTest(name=name):
                    digest = self.write_archive(name, unsafe)
                    with self.assertRaisesRegex(ValueError, error):
                        evidence.recover(self.archive, self.recovery, expected_sha=digest)
                    self.assertFalse(self.recovery.exists())

    def test_modified_extracted_file_is_rejected(self):
        name = evidence.TRAINING
        digest = self.write_archive(name)
        with patch.object(evidence, "expected_members", return_value=[name]):
            evidence.recover(self.archive, self.recovery, expected_sha=digest)
            (self.recovery / name).chmod(0o600)
            (self.recovery / name).write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "differs from archive"):
                evidence.recover(self.archive, self.recovery, expected_sha=digest)

    def test_custody_requires_firsthand_record_and_exact_model_binding(self):
        hashes = {"A/model": "1" * 64}
        record = {
            "archive_sha256": evidence.ARCHIVE_SHA, "manifest_sha256": evidence.MANIFESTS,
            "model_sha256": hashes, "confirmed_original_producer_custody": True, "producer": "fixture",
            "original_location": "fixture", "transfer_history": "fixture", "confirmation_reference": "fixture",
        }
        self.assertEqual(evidence.verify_custody(record, hashes), record)
        for change in ({"confirmed_original_producer_custody": False}, {"transfer_history": ""},
                       {"model_sha256": {"A/model": "2" * 64}}, {"manifest_sha256": {}}):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "Original-producer"):
                evidence.verify_custody(record | change, hashes)

    def test_model_changed_or_missing_fails_before_joblib_load(self):
        model_dir = evidence.run_path(self.recovery, "A")
        model_dir.mkdir(parents=True)
        name = "lightgbm"
        manifest = {"models": {name: {"artifact": {"sha256": "0" * 64}}}}
        with patch("joblib.load", side_effect=AssertionError("deserialize attempted")):
            with self.assertRaisesRegex(ValueError, "Missing"):
                replay.verified_scores(self.recovery, "A", name, manifest, None)
            (model_dir / f"{name}.joblib").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "bytes changed"):
                replay.verified_scores(self.recovery, "A", name, manifest, None)

    def test_test_owned_pipeline_replays_through_artifact_contract(self):
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        name = "logistic_regression"
        model_dir = evidence.run_path(self.recovery, "A")
        model_dir.mkdir(parents=True)
        pre = StandardScaler(with_mean=False, with_std=False)
        pre.feature_names_in_ = np.array(["x", "y"], dtype=object)
        pre.n_features_in_ = 2
        classifier = LogisticRegression()
        classifier.coef_ = np.array([[1.0, 0.0]])
        classifier.intercept_ = np.array([0.0])
        classifier.classes_ = np.array([0, 1])
        classifier.n_features_in_ = 2
        model = model_dir / f"{name}.joblib"
        packages = dict.fromkeys(replay.MODEL_PACKAGES, "fixture")
        joblib.dump({
            "pipeline": Pipeline([("pre", pre), ("clf", classifier)]),
            "threshold": .5, "feature_cols": ["x", "y"], "model_name": name,
            "metadata": {"artifact_version": replay.ARTIFACT_VERSION, "python": "fixture", "packages": packages},
        }, model)
        manifest = {
            "python": "fixture", "package_versions": packages, "model_parameters": {name: classifier.get_params()},
            "models": {name: {"artifact": {"sha256": hashlib.sha256(model.read_bytes()).hexdigest()},
                              "validation": {"threshold_selection": {"threshold": .5}}}},
        }
        features = pd.DataFrame({"x": [0.0, 1.0], "y": [7.0, 8.0]})
        result = replay.verified_scores(self.recovery, "A", name, manifest, features)
        np.testing.assert_allclose(result, [.5, 1 / (1 + np.exp(-1))])
        with self.assertRaisesRegex(ValueError, "metadata differs"):
            replay.verified_scores(self.recovery, "A", name, manifest, features[["y", "x"]])


class ValidationTests(unittest.TestCase):
    def test_frozen_positions_preserve_raw_order_and_feature_schema(self):
        dataset = json.loads((evidence.ROOT / "data/dataset_manifest.json").read_text())
        columns = model_feature_columns(dataset)
        raw = pd.DataFrame({col: np.arange(35_070) for col in columns + ["label"]})
        for col in ("proto", "service", "state"):
            raw[col] = "fixture"
        raw["label"] = 0
        raw.loc[2:23_869, "label"] = 1
        positions = np.arange(2, 35_070)
        plan = Mock(validation=positions, groups=np.arange(35_070) + 500)
        observed = dict(rows=len(raw), groups=len(raw), support={}, training_sha256="training",
                        assignment_sha256="assignment", fit_validation_group_overlap=0, cv_group_overlap=[0] * 5)
        with patch.object(replay, "readable", side_effect=lambda path: path), patch.object(
            replay, "load_verified_split", return_value=(raw, plan, observed),
        ):
            features, labels, actual, groups, report = replay.frozen_validation(Path("/unused"), {"A": {"split": observed}})
            np.testing.assert_array_equal(actual, positions)
            np.testing.assert_array_equal(groups, positions + 500)
            np.testing.assert_array_equal(labels, raw.label.iloc[positions])
            self.assertEqual(list(features.columns), columns)
            self.assertEqual(list(features.index), positions.tolist())
            self.assertEqual(len(report[replay.VALIDATION_ID]), 64)
            with self.assertRaisesRegex(ValueError, "Recovered split differs"):
                replay.frozen_validation(Path("/unused"), {"A": {"split": observed | {"rows": 0}}})
        with self.assertRaisesRegex(ValueError, "Missing feature"):
            prepare_features(raw.drop(columns=columns[0]), columns)

    def test_attack_probability_by_class_identity(self):
        model = Mock(classes_=np.array([1, 0]))
        model.predict_proba.return_value = [[0.8, 0.2], [0.1, 0.9]]
        np.testing.assert_array_equal(attack_scores(model, [0, 1]), [0.8, 0.1])
        for classes in ([1, 1], [1, 2], ["1", "0"]):
            model.classes_ = classes
            with self.subTest(classes=classes), self.assertRaisesRegex(ValueError, "identify integer classes"):
                attack_scores(model, [0, 1])

    def test_invalid_probability_shape_range_finiteness_or_sum(self):
        model = Mock(classes_=[0, 1])
        for probabilities in ([[1]], [[np.nan, 0.5]], [[np.inf, 0]], [[1.1, -0.1]], [[0.6, 0.6]]):
            model.predict_proba.return_value = probabilities
            with self.subTest(probabilities=probabilities), self.assertRaisesRegex(ValueError, "Invalid binary"):
                attack_scores(model, [0])

    def test_metrics_and_tied_boundaries_match_direct_counting(self):
        labels, scores = np.array([0, 0, 1, 1]), np.array([0.0, 0.5, 0.5, 1.0])
        result, sweep = evaluate(labels, scores)
        self.assertEqual(result["confusion_matrices"]["at_0_5"], [[1, 1], [0, 2]])
        point = result["at_0_5"]
        for metric, value in (("accuracy", .75), ("precision", 2/3), ("recall", 1), ("f1", .8),
                              ("specificity", .5), ("fpr", .5), ("fnr", 0)):
            self.assertAlmostEqual(point[metric], value)
        self.assertAlmostEqual(result["roc_auc"], roc_auc_score(labels, scores))
        self.assertAlmostEqual(result["average_precision"], average_precision_score(labels, scores))
        for boundary in sweep.itertuples():
            flags = scores >= boundary.threshold
            self.assertEqual(boundary.TP, (flags & (labels == 1)).sum())
            self.assertEqual(boundary.FP, (flags & (labels == 0)).sum())
        self.assertEqual(sweep.threshold.tolist(), [0, 0.5, 1, np.nextafter(1., np.inf)])
        self.assertEqual(result["minimum_cost"]["cost_minutes"], 5)
        self.assertFalse(result["jointly_feasible"])

    def test_fpr_is_strict_at_one_percent_and_recall_is_inclusive(self):
        result, _ = evaluate([0] * 100 + [1] * 20, [.9] + [.1] * 99 + [.9] * 19 + [.2])
        self.assertEqual(result["strict_fp_cap"], 0)
        self.assertEqual(result["inclusive_fn_cap"], 1)
        self.assertEqual(result["lowest_fpr_at_recall_floor"]["fpr"], .01)
        self.assertEqual(result["best_recall_under_fpr_limit"]["recall"], 0)
        self.assertFalse(result["jointly_feasible"])
        feasible, _ = evaluate([0] * 101 + [1] * 20, [.9] + [.1] * 100 + [.9] * 19 + [.2])
        self.assertTrue(feasible["jointly_feasible"])
        self.assertTrue(feasible["selected"]["jointly_feasible"])

    def test_historical_comparison_retains_differences(self):
        result, _ = evaluate([0, 1], [.1, .9])
        saved = {key: result[key] for key in ("support", "attack_prevalence", "roc_auc", "at_0_5")}
        saved["threshold_selection"] = result["historical_policy_selected"]
        self.assertTrue(historical_comparison(saved, result)["matches"])
        saved["roc_auc"] = .99
        self.assertEqual(historical_comparison(saved, result)["mismatches"], ["roc_auc"])

    def test_publish_complete_fixture_bundle_and_bind_outputs(self):
        result, sweep = evaluate([0, 0, 1, 1], [.2, .4, .6, .9])
        saved = {key: result[key] for key in ("support", "attack_prevalence", "roc_auc", "at_0_5")}
        saved["threshold_selection"] = result["historical_policy_selected"]
        key = "A/fixture"
        result.update(model_sha256="a" * 64, historical_comparison=historical_comparison(saved, result))
        report = {"status": "complete_fixture", "identity": {"fixture": True}, "blockers": [], "models": {key: result}}
        env = {"python": "fixture", "platform": "fixture", "status": "qualified"}
        artifacts = {"recovered_member_count": 0, "split": {"support": {"validation": {"rows": 4}}},
                     "stages": {"A": {"models": {"fixture": {"validation": saved}}}}, "custody": {"status": "fixture"}}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            publish(output, report, env, artifacts, pd.DataFrame({key: [.2, .4, .6, .9]}), [sweep.assign(model=key)])
            index = json.loads((output / "output_manifest.json").read_text())
            self.assertEqual(index["identity"], report["identity"])
            for filename in ("binary_model_comparison.csv", "threshold_analysis.csv", "validation_scores.csv",
                             "confusion-A-fixture.png", "roc_comparison.png", "precision_recall_comparison.png",
                             "operating_points.png"):
                self.assertEqual(index["files"][filename], hashlib.sha256((output / filename).read_bytes()).hexdigest())
