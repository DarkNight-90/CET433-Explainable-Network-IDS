"""Verify completed experiment evidence without loading any model artifact."""

import csv
import hashlib
import json
import unittest
from pathlib import Path


RUN = Path(__file__).resolve().parents[1] / "artifacts/generated/final-native-001"


def read_json(relative):
    return json.loads((RUN / relative).read_text())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class NativeArtifactEvidenceTests(unittest.TestCase):
    def test_completed_model_hashes_and_registration_provenance(self):
        complete = read_json("training_complete.json")
        self.assertEqual(complete["status"], "complete")
        for task in ("binary", "multiclass"):
            registration = read_json(f"{task}/registration.json")
            artifact = RUN / task / "native-model.txt"
            self.assertEqual(sha256(artifact), complete["models"][task]["artifact_sha256"])
            self.assertEqual(registration["model"]["artifact_sha256"], sha256(artifact))
            self.assertEqual(registration["dataset_sha256"], read_json("split.json")["training_sha256"])
            self.assertEqual(registration["split_sha256"], read_json("split.json")["assignment_sha256"])

    def test_frozen_split_membership_and_group_separation(self):
        split = read_json("split.json")
        self.assertEqual(split["rows"], 175341)
        self.assertEqual(split["support"]["fit"]["rows"], 140273)
        self.assertEqual(split["support"]["validation"]["rows"], 35068)
        self.assertEqual(split["fit_validation_group_overlap"], 0)
        self.assertEqual(split["cv_group_overlap"], [0] * 5)

    def test_full_validation_score_export_is_ordered_and_finite(self):
        with (RUN / "validation_scores.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 35068)
        positions = [int(row["source_position"]) for row in rows]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len(set(positions)), len(positions))
        for row in rows:
            self.assertIn(row["label"], {"0", "1"})
            self.assertGreaterEqual(float(row["attack_score"]), 0)
            self.assertLessEqual(float(row["attack_score"]), 1)

    def test_native_pipeline_parity_matches_predeclared_tolerance(self):
        tolerance = read_json("protocol.json")["parity"]["probability_atol"]
        for task in ("binary", "multiclass"):
            parity = read_json(f"{task}/parity.json")
            self.assertTrue(parity["exact_classes"])
            self.assertLessEqual(parity["max_absolute_error"], tolerance)
            self.assertEqual(parity["rows"], 35068)

    def test_binary_operating_target_is_reported_infeasible(self):
        validation = read_json("binary/validation.json")
        self.assertFalse(validation["jointly_feasible"])
        self.assertLess(validation["best_recall_under_fpr_limit"]["fpr"], 0.01)
        self.assertLess(validation["best_recall_under_fpr_limit"]["recall"], 0.95)
        self.assertGreaterEqual(validation["lowest_fpr_at_recall_floor"]["recall"], 0.95)
        self.assertGreaterEqual(validation["lowest_fpr_at_recall_floor"]["fpr"], 0.01)

    def test_binary_shap_strata_mapping_and_additivity(self):
        evidence = read_json("evidence_runs/verified/shap.json")
        self.assertEqual(set(evidence["local"]), {"TP", "TN", "FP", "FN"})
        self.assertTrue(all(entry["prediction_id"] for entry in evidence["local"].values()))
        self.assertLess(evidence["maximum_absolute_additivity_error"], 1e-6)
        for entry in evidence["local"].values():
            self.assertEqual(entry["target_class"], "Attack")
            self.assertTrue(all(item["feature"] == item["original_feature"] for item in entry["attributions"]))

    def test_multiclass_canonical_class_support_and_confusion_matrix(self):
        validation = read_json("multiclass/validation.json")
        expected = ["Normal", "Analysis", "Backdoor", "DoS", "Exploits", "Fuzzers", "Generic",
                    "Reconnaissance", "Shellcode", "Worms"]
        self.assertEqual(validation["class_order"], expected)
        self.assertEqual(list(validation["per_class"]), expected)
        matrix = validation["confusion_matrix"]
        self.assertEqual(len(matrix), 10)
        self.assertTrue(all(len(row) == 10 for row in matrix))
        self.assertEqual(sum(map(sum, matrix)), 35068)


if __name__ == "__main__":
    unittest.main()
