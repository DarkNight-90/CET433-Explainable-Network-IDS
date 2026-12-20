"""Stage native-only bytes for the read-only deployment mount and record its digest."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, required=True)
    args = parser.parse_args()
    complete = json.loads((args.run/"training_complete.json").read_text())
    evidence_path = args.evidence/"research_evidence.json"
    evidence = json.loads(evidence_path.read_text())
    protocol_path = args.run/"protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if (complete["status"] != "complete" or evidence["status"] != "complete"
            or complete["protocol_sha256"] != digest(protocol_path)
            or evidence["protocol_sha256"] != digest(protocol_path)):
        raise ValueError("Training and evidence must bind the same completed protocol")
    for filename, expected in evidence["artifacts"].items():
        if Path(filename).name != filename or digest(args.evidence/filename) != expected:
            raise ValueError("Research evidence file changed")
    for task, files in complete["models"].items():
        if task not in {"binary", "multiclass"}:
            raise ValueError("Unexpected model")
        for label, filename in (("registration_sha256", "registration.json"), ("artifact_sha256", "native-model.txt"),
                                ("preprocessing_sha256", "preprocessing.json"), ("parity_sha256", "parity.json")):
            if digest(args.run/task/filename) != files[label]:
                raise ValueError(f"{task}: {filename} changed")
        measured = evidence["native_validation"][task]
        if (not measured["exact_classes"] or measured["artifact_sha256"] != files["artifact_sha256"]
                or measured["max_absolute_error"] > protocol["parity"]["probability_atol"]):
            raise ValueError(f"{task}: worker parity not verified")
    if not evidence["binary_shap"]["validated"]:
        raise ValueError("Real binary SHAP evidence missing")

    target = args.deployment
    target.mkdir(exist_ok=False)
    for task in complete["models"]:
        (target/task).mkdir()
        for name in ("native-model.txt", "registration.json", "preprocessing.json", "parity.json", "validation.json"):
            destination = target/task/name
            shutil.copyfile(args.run/task/name, destination)
            destination.chmod(0o444)
    shutil.copyfile(evidence_path, target/"research_evidence.json")
    (target/"deployment.json").write_text(json.dumps({"protocol_id": protocol["protocol_id"],
        "models": complete["models"], "research_evidence_sha256": digest(evidence_path)}, indent=2) + "\n")
    approval = digest(target/"deployment.json")
    (args.run/"deployment.approval.sha256").write_text(approval + "  deployment/deployment.json\n")
    print(approval)


if __name__ == "__main__":
    main()
