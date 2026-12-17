"""Exercise the real locally activated models through the loopback SOC API."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/generated/final-native-001"
BASE = "http://127.0.0.1:8080/api/v1"
DATASET = "cet433-final-native-demo-001"


def request(path, method="GET", body=None, content_type="application/json"):
    payload = body if isinstance(body, bytes) else json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": content_type} if payload is not None else {}
    try:
        with urlopen(Request(BASE + path, data=payload, headers=headers, method=method), timeout=60) as response:
            raw = response.read()
            return response.status, response.headers, raw
    except HTTPError as error:
        if error.code == 409:
            return error.code, error.headers, error.read()
        detail = error.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"{method} {path} returned {error.code}: {detail}") from error


def json_request(path, method="GET", body=None):
    status, headers, raw = request(path, method, body)
    return status, headers, json.loads(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-persistence", action="store_true")
    parser.add_argument("--evidence", type=Path,
                        help="Write fresh evidence here, or read it when verifying persistence")
    parser.add_argument("--dataset", default=DATASET, help="Dataset key for the approved demonstration batch")
    args = parser.parse_args()
    evidence_path = args.evidence or (RUN / ("evidence_runs/verified/live_demo.json"
                                            if args.verify_persistence else "tests/release_live_demo.json"))
    if args.verify_persistence:
        saved = json.loads(evidence_path.read_text())
        batch = json_request("/batches/" + saved["batch_id"])[2]
        assert batch["source_sha256"] == saved["csv_sha256"]
        for prediction_id in saved["prediction_ids"]:
            _, _, detail = json_request("/predictions/" + prediction_id + "/explanation-view")
            assert detail["prediction"]["id"] == prediction_id
        investigation = json_request("/investigations/" + saved["investigation_id"])[2]
        assert investigation["findings"] == saved["findings"]
        assert any(note["body"] == saved["note"] for note in investigation["notes"])
        report = request("/reports/" + saved["report_id"] + "/export")
        assert report[0] == 200 and hashlib.sha256(report[2]).hexdigest() == saved["report_sha256"]
        print(json.dumps({"persistence": "passed", "batch_id": saved["batch_id"],
                          "predictions": len(saved["prediction_ids"]), "report_sha256": saved["report_sha256"]}))
        return

    inventory = json_request("/model-inventory")[2]
    assert inventory["service"] == "ready"
    models = {entry["model"]["task"]: entry for entry in inventory["items"]
              if entry["model"]["version"].startswith("cet433-final-native-")}
    assert set(models) == {"binary", "multiclass"}
    assert all(entry["available"] and entry["artifact_verified"] for entry in models.values())

    source = (RUN / "demo_approved_internal_validation.csv").read_bytes()
    source_digest = hashlib.sha256(source).hexdigest()
    status, _, batch = request("/flows/import?" + urlencode({
        "filename": "approved-internal-validation-demo.csv", "dataset": args.dataset,
    }), "POST", source, "text/csv")
    if status == 409:
        pages = json_request("/batches?limit=100")[2]["items"]
        batch = next((row for row in pages if row["dataset_key"] == args.dataset and
                      row["source_sha256"] == source_digest), None)
        assert batch is not None, "Duplicate import did not match the approved validation CSV."
    else:
        batch = json.loads(batch)
    assert batch["source_sha256"] == source_digest and batch["row_count"] == 19
    batch_id = batch["id"]
    flows = json_request("/flows?" + urlencode({"batch_id": batch_id, "limit": 100}))[2]["items"]
    assert len(flows) == 19
    ids = [row["id"] for row in sorted(flows, key=lambda row: row["row_number"])]
    labels = {row["id"]: row["ground_truth_label"] for row in flows}

    binary_id = models["binary"]["model"]["id"]
    multiclass_id = models["multiclass"]["model"]["id"]
    single = json_request(f"/models/{binary_id}/predict-batch", "POST", {"flow_ids": ids[:1]})[2]
    selected = json_request(f"/models/{binary_id}/predict-batch", "POST", {"flow_ids": ids[:3]})[2]
    assert len(single["items"]) == 1 and len(selected["items"]) == 3
    assert selected["created"] + selected["reused"] == 3
    binary = json_request(f"/models/{binary_id}/analyze-import/{batch_id}", "POST", {})[2]
    multiclass = json_request(f"/models/{multiclass_id}/analyze-import/{batch_id}", "POST", {})[2]
    assert binary["total"] == multiclass["total"] == 19
    assert len(binary["items"]) == len(multiclass["items"]) == 19
    assert all(row["model_sha256"] == models["binary"]["model"]["artifact_sha256"] for row in binary["items"])
    assert all(row["model_sha256"] == models["multiclass"]["model"]["artifact_sha256"] for row in multiclass["items"])
    assert all(row["task"] == "binary" and row["predicted_class"] in {"Attack", "Normal"} for row in binary["items"])
    assert all(row["task"] == "multiclass" for row in multiclass["items"])

    explains = []
    for label in (1, 0):
        candidate = next(row for row in binary["items"] if labels[row["flow_id"]] == label)
        explanation = json_request(
            f"/models/{binary_id}/predictions/{candidate['id']}/explanation", "POST", {}
        )[2]
        reconstructed = explanation["base_value"] + sum(item["contribution"] for item in explanation["attributions"])
        assert explanation["output_space"] == "raw_margin"
        assert abs(reconstructed - explanation["output_value"]) < 1e-8
        detail = json_request("/predictions/" + candidate["id"] + "/explanation-view")[2]
        assert detail["explanation"]
        explains.append({"prediction_id": candidate["id"], "class": candidate["predicted_class"],
                         "output_space": explanation["output_space"],
                         "additivity_error": explanation["additivity_error"]})
    detail = json_request("/predictions/" + explains[-1]["prediction_id"] + "/explanation-view")[2]
    assert detail["global"]["sample_count"] >= 2

    alert_page = json_request("/alerts?" + urlencode({"q": "Model alert", "limit": 100}))[2]
    alert = next((row for row in alert_page["items"] if row["origin"] == "model_prediction" and
                  row["prediction_id"] in {record["id"] for record in binary["items"]}), None)
    assert alert, "No real attack prediction generated an operational alert."
    alert = json_request("/alerts/" + alert["id"], "PATCH", {"status": "acknowledged", "severity": "high"})[2]
    findings = "Reviewed locally activated LightGBM prediction and its persisted Tree SHAP evidence."
    if alert["investigation_id"]:
        case = json_request("/investigations/" + alert["investigation_id"])[2]
    else:
        case = json_request("/investigations", "POST", {"alert_id": alert["id"]})[2]
    case = json_request("/investigations/" + case["id"], "PATCH",
                        {"status": "in_progress", "findings": findings})[2]
    note = "Internal validation cohort demonstration. Ground truth is retained separately from inference features."
    if not any(item["body"] == note for item in case["notes"]):
        json_request("/investigations/" + case["id"] + "/notes", "POST", {"body": note})
    report = json_request("/reports", "POST", {"investigation_id": case["id"]})[2]
    exported = request("/reports/" + report["id"] + "/export")
    report_digest = hashlib.sha256(exported[2]).hexdigest()
    assert report_digest == exported[1]["X-content-sha256"]
    summary = json_request("/dashboard/summary")[2]
    system = json_request("/dashboard/system")[2]
    assert summary["available_models"] >= 2
    assert system.get("model") in (None, "ready") or system.get("inference") in (None, "ready")

    saved = {
        "dataset": args.dataset, "csv_sha256": source_digest, "batch_id": batch_id,
        "binary_model_id": binary_id, "multiclass_model_id": multiclass_id,
        "prediction_ids": [row["id"] for row in binary["items"] + multiclass["items"]],
        "binary_predictions": len(binary["items"]), "multiclass_predictions": len(multiclass["items"]),
        "single_flow_analysis": 1, "selected_flow_analysis": 3, "alerts": [alert["id"]],
        "investigation_id": case["id"], "findings": findings, "note": note,
        "report_id": report["id"], "report_sha256": report_digest,
        "shap": explains, "dashboard_available_models": summary["available_models"],
        "inference_service": inventory["service"], "system": system,
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(saved, indent=2, sort_keys=True) + "\n")
    print(json.dumps(saved, indent=2))


if __name__ == "__main__":
    main()
