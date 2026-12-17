"""Full evaluator lifecycle exercised only with test-owned data and LightGBM boosters."""

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import uuid

import lightgbm as lgb
import numpy as np
import pandas as pd

import final_evaluation.evaluator as evaluator
from final_evaluation.evaluator import ATTACK_FAMILIES, EVALUATION_DEPENDENCIES, FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DEPENDENCIES = sorted(EVALUATION_DEPENDENCIES)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class SyntheticEvaluatorIntegrationTests(unittest.TestCase):
    def _fixture_repository(self, root):
        for relative in LOCAL_DEPENDENCIES:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
        (root / "final_evaluation").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "final_evaluation/evaluator.py", root / "final_evaluation/evaluator.py")
        (root / "artifacts/generated/final-native-001").mkdir(parents=True)
        shutil.copyfile(ROOT / "artifacts/generated/final-native-001/environment.json",
                        root / "artifacts/generated/final-native-001/environment.json")

        manifest = json.loads((ROOT / "data/dataset_manifest.json").read_text())
        (root / "data").mkdir()
        (root / "data/dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

        rows = []
        for repeat in range(10):
            for class_index, family in enumerate(ATTACK_FAMILIES):
                row = {feature: float(repeat * 10 + class_index + feature_index / 100)
                       for feature_index, feature in enumerate(FEATURE_COLUMNS)
                       if feature not in {"proto", "service", "state"}}
                row.update({"proto": ("tcp", "udp")[class_index % 2],
                            "service": ("-", "http")[repeat % 2],
                            "state": ("CON", "FIN")[class_index % 2],
                            "id": repeat * 10 + class_index + 1,
                            "attack_cat": family, "label": int(family != "Normal")})
                rows.append(row)
        frame = pd.DataFrame(rows)[manifest["schema"]["ordered_columns"]]
        csv_path = root / "data/official/fixture.csv"
        csv_path.parent.mkdir(parents=True)
        frame.to_csv(csv_path, index=False)

        from ids_utils import prepare_features
        from grouped_splits import feature_groups
        features = prepare_features(frame, FEATURE_COLUMNS)
        group_ids = feature_groups(features, list(FEATURE_COLUMNS))
        dev = {"dataset_sha256": "a" * 64, "feature_schema": "unsw-nb15-42-v1",
               "feature_order": list(FEATURE_COLUMNS), "group_ids": [str(group_ids[0])],
               "rows": 175341, "unique_exact_feature_groups": 101040,
               "official_test_partition_read": False}
        dev_path = root / "artifacts/generated/final-evaluation/development_groups.json"
        dev_path.parent.mkdir(parents=True)
        dev_path.write_text(json.dumps(dev, sort_keys=True) + "\n")

        deployment = root / "artifacts/generated/final-native-001/deployment"
        categories = {name: sorted(frame[name].unique().tolist()) for name in ("proto", "service", "state")}
        from ml_service.native_preprocessing import NativeCategories
        transformed = NativeCategories(categories, FEATURE_COLUMNS).transform(features)
        binary_y = frame.label.to_numpy()
        multi_y = frame.attack_cat.map({name: i for i, name in enumerate(ATTACK_FAMILIES)}).to_numpy()
        model_records = {}
        for task, y in (("binary", binary_y), ("multiclass", multi_y)):
            model_root = deployment / task
            model_root.mkdir(parents=True)
            params = {"objective": task, "verbosity": -1, "num_threads": 1,
                      "min_data_in_leaf": 1, "num_leaves": 7, "seed": 43310}
            if task == "multiclass":
                params["num_class"] = len(ATTACK_FAMILIES)
            booster = lgb.train(params, lgb.Dataset(transformed, label=y,
                                                    feature_name=list(FEATURE_COLUMNS)), num_boost_round=3)
            artifact = model_root / "native-model.txt"
            booster.save_model(str(artifact))
            validation = ({"frozen_operating_point": {"TP": 90, "TN": 10, "FP": 0, "FN": 0,
                                                        "precision": 1.0, "recall": 1.0, "f1": 1.0,
                                                        "fpr": 0.0, "threshold": .035102068592724044},
                           "roc_auc": 1.0, "average_precision": 1.0} if task == "binary" else
                          {"accuracy": .9, "macro": {"precision": .9, "recall": .9, "f1": .9},
                           "micro": {"precision": .9, "recall": .9, "f1": .9},
                           "weighted": {"precision": .9, "recall": .9, "f1": .9}})
            (model_root / "validation.json").write_text(json.dumps(validation, sort_keys=True) + "\n")
            preprocessing = {"id": "fixture-preprocessing-v1", "categories": categories,
                             "feature_order": list(FEATURE_COLUMNS)}
            (model_root / "preprocessing.json").write_text(json.dumps(preprocessing, sort_keys=True) + "\n")
            model_id = f"fixture-{task}-model"
            run_id = f"fixture-{task}-run"
            threshold = .035102068592724044 if task == "binary" else None
            registration = {"model": {"id": model_id, "name": model_id, "version": run_id,
                                       "task": task, "artifact_sha256": _sha(artifact),
                                       "feature_schema": "unsw-nb15-42-v1",
                                       "decision_threshold": threshold},
                            "format": "lightgbm-native-v4", "preprocessing": "fixture-preprocessing-v1",
                            "categories": categories,
                            "class_order": ["Normal", "Attack"] if task == "binary" else list(ATTACK_FAMILIES),
                            "training_code_sha256": "b" * 64,
                            "validation_sha256": _sha(model_root / "validation.json")}
            (model_root / "registration.json").write_text(json.dumps(registration, sort_keys=True) + "\n")
            model_records[task] = {"id": model_id, "run_id": run_id,
                                  "artifact_sha256": _sha(artifact),
                                  "registration_sha256": _sha(model_root / "registration.json"),
                                  "preprocessing_sha256": _sha(model_root / "preprocessing.json"),
                                  "validation_sha256": _sha(model_root / "validation.json"),
                                  "preprocessing_id": "fixture-preprocessing-v1"}
        model_records["binary"]["threshold"] = .035102068592724044
        model_records["multiclass"]["decision_policy"] = "argmax class score; exact ties follow canonical class order"

        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        protocol["models"] = model_records
        protocol["data"].update({"official_test_relative_path": "data/official/fixture.csv",
                                 "official_test_sha256_expected_from_dataset_manifest": _sha(csv_path),
                                 "official_test_rows_expected_from_dataset_manifest": len(frame),
                                 "dataset_manifest_sha256": _sha(root / "data/dataset_manifest.json"),
                                 "development_groups_file": "artifacts/generated/final-evaluation/development_groups.json",
                                 "development_groups_sha256": _sha(dev_path),
                                 "development_training_sha256": dev["dataset_sha256"]})
        protocol["evaluator"]["sha256"] = _sha(ROOT / "final_evaluation/evaluator.py")
        protocol["evaluation_dependencies"] = {relative: _sha(root / relative) for relative in LOCAL_DEPENDENCIES}
        protocol["training_runtime"]["training_code_sha256"] = "b" * 64
        protocol_path = root / "final_evaluation/protocol.json"
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
        protocol_sha = _sha(protocol_path)
        approval_id = str(uuid.uuid4())
        approval = {"approved": True, "approval_id": approval_id, "reviewer": "Synthetic Test Reviewer",
                    "reviewer_confirmation_reference": "test-owned-fixture-only",
                    "approved_at_utc": "2026-12-14T12:00:00Z", "protocol_sha256": protocol_sha,
                    "scope": protocol["approval_gate"]["required_scope"],
                    "project_owner_authorized": True, "project_owner": "Synthetic Test Owner",
                    "project_owner_authorized_at_utc": "2026-12-14T12:01:00Z"}
        approval_path = root / "approval.json"
        approval_path.write_text(json.dumps(approval))
        output_path = root / "artifacts/generated/final-evaluation/runs" / approval_id
        return protocol_path, approval_path, csv_path, deployment, output_path, protocol, approval

    def test_complete_synthetic_preflight_inference_and_evidence_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol_path, approval_path, csv_path, deployment, output_path, protocol, approval = self._fixture_repository(root)
            with patch.object(evaluator, "ROOT", root):
                evaluator.official_evaluation(csv_path, approval_path, output_path,
                                             protocol_path, deployment)
            self.assertTrue(output_path.is_dir())
            expected = set(protocol["bundle_outputs"])
            actual = {p.name for p in output_path.iterdir() if p.is_file()}
            self.assertEqual(actual, expected)
            predictions = pd.read_csv(output_path / "ordered_predictions.csv")
            self.assertEqual(predictions.source_position.tolist(), list(range(len(predictions))))
            self.assertTrue(predictions.binary_score.between(0, 1).all())
            self.assertTrue(all(predictions[f"score_{name}"].between(0, 1).all() for name in ATTACK_FAMILIES))
            evaluation = json.loads((output_path / "evaluation.json").read_text())
            self.assertEqual(evaluation["dataset_rows"], 100)
            dataset_identity = json.loads((output_path / "dataset_verification.json").read_text())
            self.assertEqual(dataset_identity["expected_sha256"], dataset_identity["observed_sha256_before_inference"])
            self.assertEqual(dataset_identity["observed_rows"], 100)
            self.assertTrue(dataset_identity["source_order_preserved"])
            identities = json.loads((output_path / "model_identities.json").read_text())
            self.assertEqual(identities["multiclass_class_order"], list(ATTACK_FAMILIES))
            self.assertGreater(evaluation["metrics"]["exact_feature_unseen"]["support"]["rows"], 0)
            self.assertIn("lower_95", evaluation["metrics"]["all_official_test_rows"]
                          ["binary_group_bootstrap_95ci"]["recall"])
            self.assertTrue((output_path / "execution.log").is_file())
            report = (output_path / "final_holdout_report.md").read_text()
            self.assertIn("TARGET NOT MET AT FROZEN THRESHOLD", report)
            self.assertIn("per 1,000 rows", report)
            self.assertTrue((output_path / "binary_roc_precision_recall.png").is_file())
            hashes = json.loads((output_path / "SHA256SUMS.json").read_text())["files"]
            self.assertEqual(set(hashes), expected - {"SHA256SUMS.json"})
            for name, expected_hash in hashes.items():
                self.assertEqual(_sha(output_path / name), expected_hash, name)
            with self.assertRaises(FileExistsError):
                with patch.object(evaluator, "ROOT", root):
                    evaluator.official_evaluation(csv_path, approval_path, output_path,
                                                 protocol_path, deployment)

    def test_native_preflight_failure_does_not_read_data_or_consume_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol_path, approval_path, csv_path, deployment, output_path, protocol, approval = self._fixture_repository(root)
            (deployment / "binary/registration.json").write_text("tampered")
            original_sha = evaluator.sha_file
            hashed = []
            def tracked(path):
                hashed.append(Path(path).resolve())
                return original_sha(path)
            with (patch.object(evaluator, "ROOT", root),
                  patch.object(evaluator, "sha_file", side_effect=tracked),
                  patch.object(evaluator.pd, "read_csv", side_effect=AssertionError("dataset accessed"))):
                with self.assertRaisesRegex(ValueError, "registration"):
                    evaluator.official_evaluation(csv_path, approval_path, output_path,
                                                 protocol_path, deployment)
            self.assertFalse(output_path.exists())
            self.assertNotIn(csv_path.resolve(), hashed)


if __name__ == "__main__":
    unittest.main()
