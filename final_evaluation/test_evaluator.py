"""Synthetic-only tests for the separately gated final evaluator."""

import json
import hashlib
import re
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from final_evaluation.evaluator import (binary_metrics, cluster_bootstrap, multiclass_metrics,
                                        evaluate_stratum, official_evaluation, validate_approval,
                                        validate_runtime, render_figures, _write_bundle_manifest,
                                        approved_output_path, validate_evaluation_dependencies,
                                        _write_holdout_report, APPROVAL_ID_PATTERN,
                                        UTC_TIMESTAMP_PATTERN, PLACEHOLDERS)


ROOT = Path(__file__).resolve().parents[1]


class FinalEvaluatorTests(unittest.TestCase):
    def test_binary_metrics_and_fixed_operating_cost(self):
        actual = binary_metrics([0, 0, 1, 1], [.1, .7, .8, .2], .5)
        self.assertEqual(actual["confusion_matrix"]["matrix"], [[1, 1], [1, 1]])
        self.assertEqual(actual["cost_5FP_120FN"], 125)
        self.assertFalse(actual["joint_target"]["feasible"])
        self.assertAlmostEqual(actual["roc_auc"], .75)

    def test_multiclass_canonical_order_confusion_and_metrics(self):
        y = np.array([0, 1, 2, 9])
        scores = np.eye(10)[y]
        result = multiclass_metrics(y, scores)
        self.assertEqual(result["confusion_matrix"]["classes"], [
            "Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
            "Reconnaissance", "Shellcode", "Worms"])
        self.assertEqual(np.asarray(result["confusion_matrix"]["matrix"]).shape, (10, 10))
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["per_class"]["DoS"]["support"], 0)

    def test_invalid_nonfinite_or_misaligned_scores_rejected(self):
        with self.assertRaises(ValueError):
            binary_metrics([0, 1], [0.2, np.inf], .5)
        with self.assertRaises(ValueError):
            multiclass_metrics([0], np.ones((1, 9)) / 9)

    def test_binary_metrics_mark_single_class_rates_not_estimable(self):
        actual = binary_metrics([0, 0], [.1, .2], .5)
        self.assertIsNone(actual["recall"])
        self.assertIsNone(actual["false_negative_rate"])
        self.assertIsNone(actual["roc_auc"])
        self.assertEqual(actual["specificity"], 1.0)

    def test_zero_support_unseen_stratum_is_explicit(self):
        frame = pd.DataFrame({"label": pd.Series(dtype="int64"), "attack_cat": pd.Series(dtype="object")})
        result = evaluate_stratum(frame, np.array([]), np.empty((0, 10)), np.array([]), .035102068592724044)
        self.assertEqual(result["status"], "not_estimable_zero_support")
        self.assertIsNone(result["binary"])
        self.assertIsNone(result["multiclass"])

    def test_cluster_bootstrap_is_deterministic(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        score = np.array([.1, .9, .2, .8, .3, .7])
        groups = np.array(["a", "a", "b", "b", "c", "c"])
        metric = lambda a, b: float(np.mean((b >= .5) == a))
        one = cluster_bootstrap(y, score, groups, metric, replicates=100, seed=13)
        two = cluster_bootstrap(y, score, groups, metric, replicates=100, seed=13)
        self.assertEqual(one, two)
        self.assertEqual(one["valid_replicates"], 100)

    def test_full_stratum_metrics_and_group_confidence_intervals(self):
        classes = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                   "Reconnaissance", "Shellcode", "Worms"]
        families = classes * 4
        frame = pd.DataFrame({"label": [int(name != "Normal") for name in families],
                              "attack_cat": families})
        binary_score = np.asarray([.01 if name == "Normal" else .99 for name in families])
        multi_score = np.tile(np.eye(10), (4, 1))
        groups = np.repeat(["g1", "g2", "g3", "g4"], 10)
        report = evaluate_stratum(frame, binary_score, multi_score, groups, .035102068592724044, reps=100)
        self.assertEqual(report["support"]["rows"], 40)
        self.assertEqual(report["binary"]["joint_target"]["feasible"], True)
        self.assertEqual(report["multiclass"]["macro"]["f1"], 1.0)
        self.assertEqual(report["binary_group_bootstrap_95ci"]["recall"]["valid_replicates"], 100)

    def test_synthetic_figures_and_bundle_hash_manifest(self):
        classes = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                   "Reconnaissance", "Shellcode", "Worms"]
        families = classes * 2
        frame = pd.DataFrame({"label": [int(name != "Normal") for name in families], "attack_cat": families})
        binary_score = np.asarray([.01 if name == "Normal" else .99 for name in families])
        multiclass_score = np.tile(np.eye(10), (2, 1))
        seen = np.repeat([False, True], 10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            figures = render_figures(root, frame, binary_score, multiclass_score, seen, .035102068592724044)
            self.assertEqual(figures["all_official_test_rows"]["roc"], "generated")
            self.assertTrue((root / "binary_roc_precision_recall.png").is_file())
            self.assertTrue((root / "multiclass_confusion_exact_feature_unseen.png").is_file())
            (root / "evaluation.json").write_text("{}\n")
            _write_bundle_manifest(root, "SHA256SUMS.json")
            manifest = json.loads((root / "SHA256SUMS.json").read_text())
            self.assertIn("binary_roc_precision_recall.png", manifest["files"])

    def test_missing_or_mismatched_approval_is_refused_before_dataset_access(self):
        protocol_path = ROOT / "final_evaluation/protocol.json"
        protocol = json.loads(protocol_path.read_text())
        with self.assertRaisesRegex(ValueError, "approval record"):
            validate_approval({}, protocol, "not-the-protocol-digest")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            approval = root / "approval.json"
            approval.write_text("{}")
            with self.assertRaisesRegex(ValueError, "approval record"):
                official_evaluation(root / "must-not-be-read.csv", approval, root / "out",
                                    protocol_path, root / "deployment")
            self.assertFalse((root / "out").exists())

    def test_approved_record_must_bind_scope_and_protocol(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        scope = protocol["approval_gate"]["required_scope"]
        record = {"approved": True, "approval_id": "8c397dd6-f3dc-4fac-963f-f10af6f5f00d",
                  "reviewer": "independent reviewer", "reviewer_confirmation_reference": "review record 4",
                  "approved_at_utc": "2026-12-14T12:00:00Z", "protocol_sha256": "f" * 64,
                  "scope": scope, "project_owner_authorized": True, "project_owner": "project owner",
                  "project_owner_authorized_at_utc": "2026-12-14T12:01:00Z"}
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            validate_approval(record, protocol, "e" * 64)

    def test_approval_requires_real_review_and_owner_fields_and_utc_times(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        record = {"approved": True, "approval_id": "8c397dd6-f3dc-4fac-963f-f10af6f5f00d",
                  "reviewer": "Reviewer A", "reviewer_confirmation_reference": "review-note-123",
                  "approved_at_utc": "2026-12-14T12:00:00Z",
                  "protocol_sha256": hashlib.sha256((ROOT / "final_evaluation/protocol.json").read_bytes()).hexdigest(),
                  "scope": protocol["approval_gate"]["required_scope"], "project_owner_authorized": True,
                  "project_owner": "Owner A", "project_owner_authorized_at_utc": "2026-12-14T12:01:00Z"}
        validate_approval(record, protocol, record["protocol_sha256"])
        record["project_owner_authorized"] = False
        with self.assertRaisesRegex(ValueError, "does not authorize"):
            validate_approval(record, protocol, record["protocol_sha256"])
        record["project_owner_authorized"] = True
        record["approved_at_utc"] = "no timestamp"
        with self.assertRaisesRegex(ValueError, "ISO-8601 UTC"):
            validate_approval(record, protocol, record["protocol_sha256"])

    def test_approval_rejects_placeholders_and_unexpected_properties(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        record = {"approved": True, "approval_id": "8c397dd6-f3dc-4fac-963f-f10af6f5f00d",
                  "reviewer": "Reviewer A", "reviewer_confirmation_reference": "review-ref-1",
                  "approved_at_utc": "2026-12-14T12:00:00Z",
                  "protocol_sha256": hashlib.sha256((ROOT / "final_evaluation/protocol.json").read_bytes()).hexdigest(),
                  "scope": protocol["approval_gate"]["required_scope"], "project_owner_authorized": True,
                  "project_owner": "Owner A", "project_owner_authorized_at_utc": "2026-12-14T12:01:00Z"}
        validate_approval(record, protocol, record["protocol_sha256"])
        for field in ("reviewer", "project_owner", "reviewer_confirmation_reference"):
            for placeholder in [None, 7, " ", *PLACEHOLDERS]:
                with self.subTest(field=field, placeholder=placeholder), self.assertRaises(ValueError):
                    validate_approval(dict(record, **{field: placeholder}), protocol, record["protocol_sha256"])
        with self.assertRaisesRegex(ValueError, "complete independent approval"):
            validate_approval(dict(record, unexpected="extra"), protocol, record["protocol_sha256"])
        invalid_uuid = dict(record, approval_id="00000000-0000-0000-0000-000000000000")
        with self.assertRaisesRegex(ValueError, "canonical lowercase UUID"):
            validate_approval(invalid_uuid, protocol, record["protocol_sha256"])

    def test_evaluation_dependency_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
            for relative in protocol["evaluation_dependencies"]:
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes((ROOT / relative).read_bytes())
            validate_evaluation_dependencies(protocol, root)
            for relative in protocol["evaluation_dependencies"]:
                dependency = root / relative
                original = dependency.read_bytes()
                dependency.write_text("tampered\n")
                with self.subTest(dependency=relative), self.assertRaisesRegex(ValueError, "digest mismatch"):
                    validate_evaluation_dependencies(protocol, root)
                dependency.write_bytes(original)
            del protocol["evaluation_dependencies"]["ml_service/__init__.py"]
            with self.assertRaisesRegex(ValueError, "inventory"):
                validate_evaluation_dependencies(protocol, root)

    def test_report_handles_undefined_rates_and_cost_deltas(self):
        metric = {"accuracy": None, "precision": None, "recall": None, "f1": None,
                  "specificity": None, "false_positive_rate": None, "false_negative_rate": None,
                  "roc_auc": None, "average_precision": None, "cost_5FP_120FN": 0,
                  "cost_per_1000_rows": None,
                  "joint_target": {"feasible": False}}
        multi = {"accuracy": 0.0, "macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}
        result = {"protocol_sha256": "p", "dataset_sha256": "d", "threshold": .035102068592724044,
                  "metrics": {"all_official_test_rows": {"support": {"rows": 1, "exact_feature_groups": 1},
                              "binary": metric, "multiclass": multi},
                              "exact_feature_seen_support": {"rows": 1, "groups": 1},
                              "exact_feature_unseen": {"support": {"rows": 0, "exact_feature_groups": 0},
                                  "binary": None, "multiclass": None}},
                  "internal_comparison": {"binary": {"all_minus_internal": {"recall": None,
                      "false_positive_rate": None, "cost_per_1000_rows": None},
                      "internal_validation": {"cost_per_1000_rows": None}},
                      "multiclass": {"accuracy_delta_all_minus_internal": None,
                                     "macro_f1_delta_all_minus_internal": None}}}
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "report.md"
            _write_holdout_report(report, result)
            output = report.read_text()
            self.assertIn("not estimable", output)
            self.assertIn("TARGET NOT MET AT FROZEN THRESHOLD", output)

    def test_approval_output_path_is_bound_and_single_use(self):
        import uuid
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            approval_id = str(uuid.UUID("8c397dd6-f3dc-4fac-963f-f10af6f5f00d"))
            record = {"approval_id": approval_id}
            expected = root / "artifacts/generated/final-evaluation/runs" / approval_id
            self.assertEqual(approved_output_path(expected, record, root), expected)
            with self.assertRaisesRegex(ValueError, "fixed one-time"):
                approved_output_path(root / "other", record, root)
            expected.mkdir(parents=True)
            with self.assertRaisesRegex(FileExistsError, "cannot be reused"):
                approved_output_path(expected, record, root)

    def test_protocol_is_bound_to_active_models_and_unopened_holdout(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        self.assertEqual(protocol["models"]["binary"]["threshold"], .035102068592724044)
        self.assertEqual(protocol["models"]["binary"]["id"], "aee419b1-623e-500d-b214-e6751000f6b2")
        self.assertEqual(protocol["models"]["multiclass"]["id"], "5a880f18-3525-5a24-81f5-216795afb119")
        self.assertEqual(protocol["data"]["official_test_relative_path"],
                         "data/official/UNSW_NB15_testing-set.csv")
        self.assertIn("no model selection", " ".join(protocol["prohibitions"]))
        self.assertIn("project_owner_authorized", protocol["approval_gate"]["required_record_fields"])

    def test_protocol_source_and_training_only_group_inventory_hashes(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        evaluator_sha = hashlib.sha256((ROOT / "final_evaluation/evaluator.py").read_bytes()).hexdigest()
        self.assertEqual(evaluator_sha, protocol["evaluator"]["sha256"])
        for relative, expected in protocol["evaluation_dependencies"].items():
            self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), expected)
        group_path = ROOT / protocol["data"]["development_groups_file"]
        self.assertEqual(hashlib.sha256(group_path.read_bytes()).hexdigest(),
                         protocol["data"]["development_groups_sha256"])
        groups = json.loads(group_path.read_text())
        self.assertEqual(groups["rows"], 175341)
        self.assertEqual(groups["unique_exact_feature_groups"], 101040)
        self.assertFalse(groups["official_test_partition_read"])

    def test_approval_json_schema_matches_runtime_gate(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        schema = json.loads((ROOT / "final_evaluation/approval_record.schema.json").read_text())
        self.assertEqual(schema["required"], protocol["approval_gate"]["required_record_fields"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["protocol_sha256"]["const"],
                         hashlib.sha256((ROOT / "final_evaluation/protocol.json").read_bytes()).hexdigest())
        self.assertEqual(schema["properties"]["scope"]["const"], protocol["approval_gate"]["required_scope"])
        self.assertIn("not cryptographic authentication", schema["description"])
        self.assertEqual(schema["properties"]["approval_id"]["pattern"], APPROVAL_ID_PATTERN)
        self.assertEqual(schema["properties"]["approved_at_utc"]["pattern"], UTC_TIMESTAMP_PATTERN)
        for key in ("reviewer", "project_owner", "reviewer_confirmation_reference"):
            pattern = re.compile(schema["properties"][key]["pattern"])
            self.assertTrue(pattern.search("Actual Reviewer"))
            self.assertFalse(pattern.search("  "))
            self.assertFalse(pattern.search(" REQUIRED "))
            for placeholder in PLACEHOLDERS:
                self.assertFalse(pattern.search(f" {placeholder.upper()} "))
        utc_pattern = re.compile(schema["properties"]["approved_at_utc"]["pattern"])
        self.assertTrue(utc_pattern.search("2026-12-14T12:00:00Z"))
        self.assertFalse(utc_pattern.search("2026-12-14T12:00:00-05:00"))

    def test_qualified_runtime_identity(self):
        protocol = json.loads((ROOT / "final_evaluation/protocol.json").read_text())
        validate_runtime(protocol)


if __name__ == "__main__":
    unittest.main()
