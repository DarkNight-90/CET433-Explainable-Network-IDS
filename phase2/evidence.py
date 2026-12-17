"""Recover and verify the two original runs without deserializing their models."""

import hashlib
import io
import json
import math
from pathlib import Path
import re
import shutil
import stat
from statistics import mean, pstdev
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from colab_snapshot import FILES
from m03_validation_audit import BASE_REVISION, LOCK_SHA, MODELS, POLICY, file_digest, require, verify_run
from stage_b import MODELS as TREES, THREAD_VARIABLES, configuration

ARCHIVE_SHA = "4f9c26040bb9015b2987dd9bc3598ec30c7396d34d7eb042730b77211f2bf503"
MANIFESTS = {
    "A": "06e2b2b72439dde7d75f54e5e2f2d3a6c88966febbc62002ee8629e68b0a975d",
    "B": "440fe941bec04763b61f9191d4241c22ed4d57bb113f3ced9d467039f31bb345",
}
SNAPSHOTS = {
    "A": ("CET433_colab_m03.1-stage-a.zip", "bb457de2de25d2319b114717cf332f221c03e1881225c060394dfcef19aab342"),
    "B": ("CET433_colab_m03.4-stage-b.zip", "7df7c3d9c077df715cd712159709139711ca23f8c725f7319c829b632c96c239"),
}
TRAINING = "data/official/UNSW_NB15_training-set.csv"
ASSIGNMENT = "splits/m02.2-split-assignments.json"
LOCK = "environment/colab-py313-v1.lock"
PREFIX = "CET433_Explainable_IDS/"
STAGE_MODELS = {"A": MODELS, "B": TREES}
ROOT = Path(__file__).resolve().parent.parent
RECOVERY = ROOT / "artifacts/generated/p2-m01b/recovery"
MARKER = "UNSW_NB15_testing-set.csv"


def run_path(root, stage):
    return root / "runs" / f"m03-stage-{stage.lower()}-001"


def journal_names(prefix, scored=False):
    return [f"{prefix}.{kind}.json" for kind in (
        "fit-started", "fit-result", *(("score",) if scored else ()),
    )]


def expected_members():
    names = [TRAINING, ASSIGNMENT, LOCK]
    for stage, models in STAGE_MODELS.items():
        names.append(f"snapshots/{SNAPSHOTS[stage][0]}")
        records = ["run_manifest.json", "configuration.json", "run_started.json", "split_assignments.json"]
        records.extend(f"{name}.joblib" for name in models)
        if stage == "A":
            for index, name in enumerate(models, 1):
                prefix = f"{index:02d}-{name}"
                records.extend([*journal_names(prefix), f"{prefix}.validation.json"])
        else:
            records.extend(["cv_results.json", "native_threadpools.json"])
            for index in range(1, 51):
                records.extend(journal_names(f"cv-{index:02d}", scored=True))
            for index, name in enumerate(models, 1):
                records.extend([*journal_names(f"refit-{index:02d}"), f"{name}.validation.json"])
        names.extend(str(run_path(Path(), stage) / record) for record in records)
    return names


def recover(archive, root=RECOVERY, *, expected_sha=ARCHIVE_SHA):
    """Read only allowlisted members, with a whole-container digest checked first."""
    require(archive.suffix.lower() == ".zip", "Recovery input must be a ZIP archive.")
    require(root.resolve() == root, "Recovery directory must be canonical.")
    root.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == expected_sha,
                "Recovery archive SHA-256 mismatch.")
        stream.seek(0)
        with ZipFile(stream) as source:
            entries = source.namelist()
            require(len(entries) == len(set(entries)), "Duplicate archive member.")
            members = expected_members()
            require(all(PREFIX + name in entries for name in members), "Missing required archive member.")
            reuse = root.exists()
            with TemporaryDirectory(prefix=".recover-", dir=root.parent) as temporary:
                extracted = Path(temporary) / "evidence"
                extracted.mkdir(mode=0o700)
                for name in members:
                    member = source.getinfo(PREFIX + name)
                    require(not member.is_dir() and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG)
                            and 0 < member.file_size <= 128 * 1024**2, f"Unsafe archive member: {name}")
                    with source.open(member) as original:
                        if reuse:
                            require(readable(root / name) and file_digest(root / name) ==
                                    hashlib.file_digest(original, "sha256").hexdigest(),
                                    f"Recovered member differs from archive: {name}")
                        else:
                            target = extracted / name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with target.open("xb") as output:
                                shutil.copyfileobj(original, output)
                            target.chmod(0o400)
                if not reuse:
                    extracted.rename(root)
    return len(members)


def readable(path):
    """Accept only canonical regular files and reject holdout aliases before reading."""
    require(path.is_file() and path.resolve() == path and MARKER.casefold() not in str(path).casefold(),
            f"Missing, noncanonical, or holdout input: {path}")
    return path


def read_json(path):
    return json.loads(readable(path).read_bytes())


def verify_source(root, stage, manifest):
    name, digest = SNAPSHOTS[stage]
    path = readable(root / "snapshots" / name)
    blob = path.read_bytes()
    require(len(blob) <= 1024**2 and hashlib.sha256(blob).hexdigest() == manifest["snapshot_sha256"] == digest,
            f"Stage {stage} source digest mismatch.")
    expected = set(FILES) - ({"stage_b.py"} if stage == "A" else set())
    with ZipFile(io.BytesIO(blob)) as snapshot:
        require(set(snapshot.namelist()) == expected and len(snapshot.namelist()) == len(expected)
                and sum(member.file_size for member in snapshot.infolist()) <= 1024**2,
                f"Stage {stage} unexpected source members.")
        member_hashes = {member: hashlib.sha256(snapshot.read(member)).hexdigest() for member in sorted(expected)}
    for member, field in (
        ("data/dataset_manifest.json", "dataset_manifest_sha256"),
        ("data/m02.2_split_manifest.json", "frozen_split_manifest_sha256"),
    ):
        require(member_hashes[member] == manifest[field] == file_digest(ROOT / member),
                f"Stage {stage} manifest input differs from the checked-out source: {member}")
    for member in ("ids_utils.py", "grouped_splits.py", "colab_acceptance.py", "colab_preflight.py"):
        require(member_hashes[member] == file_digest(ROOT / member), f"Replay helper differs from Stage {stage}: {member}")
    return member_hashes


def verify_fit(run, prefix, start):
    require(read_json(run / f"{prefix}.fit-started.json") == start, f"Invalid fit start: {prefix}")
    result = read_json(run / f"{prefix}.fit-result.json")
    fit = {key: result[key] for key in ("status", "failure", "seconds", "warnings")}
    require(result == start | fit and fit["status"] == "complete" and fit["failure"] is None
            and math.isfinite(fit["seconds"]) and fit["seconds"] >= 0 and isinstance(fit["warnings"], list),
            f"Invalid fit result: {prefix}")
    return fit


def verify_cv(run, manifest, codes):
    folds = [{"fold": fold, "fit": len(codes) - codes.count("V") - codes.count(str(fold)),
              "held_out": codes.count(str(fold))} for fold in range(5)]
    expected = configuration() | {
        "verified_fold_sizes": folds, "native_thread_environment": dict.fromkeys(THREAD_VARIABLES, "2"),
    }
    require(manifest["stage_b_plan"] == expected and manifest["fit_counts"] == {"cv": 50, "refit": 2}
            and manifest["fit_counts_by_model"] == {name: {"cv": 25, "refit": 1} for name in TREES},
            "Stage B fold plan or fit counts differ.")
    path = readable(run / "cv_results.json")
    require(manifest["cv_results"] == {"filename": path.name, "sha256": file_digest(path)}, "CV digest mismatch.")
    cv = read_json(path)
    require(set(cv) == set(TREES) == set(manifest["base_model_parameters"]), "CV model set differs.")
    pools = read_json(run / "native_threadpools.json")
    require(pools and all(1 <= pool["num_threads"] <= 2 for pool in pools), "Historical thread cap mismatch.")
    attempt = 0
    for refit, name in enumerate(TREES, 1):
        candidates = []
        for index, params in enumerate(expected["candidates"][name], 1):
            records = []
            for fold in folds:
                attempt += 1
                prefix = f"cv-{attempt:02d}"
                fit = verify_fit(run, prefix, dict(model=name, candidate=index, fold=fold["fold"], parameters=params))
                score = read_json(run / f"{prefix}.score.json")
                require(0 <= score["f1"] <= 1 and score == dict(
                    fold=fold["fold"], f1=score["f1"], fit=fit, fit_rows=fold["fit"], held_out_rows=fold["held_out"],
                ), f"Invalid CV score record: {prefix}")
                records.append(score)
            values = [record["f1"] for record in records]
            candidates.append(dict(candidate=index, parameters=params, folds=records,
                                   mean_f1=mean(values), std_f1=pstdev(values)))
        best = max(candidates, key=lambda item: item["mean_f1"])
        selection = dict(best_candidate=best["candidate"], best_parameters=best["parameters"], best_mean_f1=best["mean_f1"])
        report = manifest["models"][name]
        fit = verify_fit(run, f"refit-{refit:02d}",
                         dict(model=name, candidate=best["candidate"], parameters=best["parameters"]))
        require(cv[name] == {"candidates": candidates, **selection} and report["cv_selection"] == selection
                and report["fit"] == fit and read_json(run / f"{name}.validation.json") == report
                and report["model_parameters"] == manifest["base_model_parameters"][name] | best["parameters"],
                f"CV ranking or refit differs: {name}")
    return {name: manifest["models"][name]["cv_selection"] for name in TREES}


def verify_artifacts(root):
    manifests, findings = {}, {}
    lock = readable(root / LOCK)
    require(file_digest(lock) == LOCK_SHA, "Original lock digest mismatch.")
    pins = dict(re.findall(r"^([\w-]+)==([\w.]+) \\$",
                           lock.read_text(encoding="utf-8"), re.MULTILINE))
    assignment = read_json(root / ASSIGNMENT)
    assignment_sha = file_digest(root / ASSIGNMENT)
    codes = assignment["assignments"]
    require(len(codes) == 175_341 and codes.count("V") == 35_068 and set(codes) == set("V01234"),
            "Frozen assignment is incomplete.")
    training_sha = file_digest(readable(root / TRAINING))
    for stage, models in STAGE_MODELS.items():
        run = run_path(root, stage)
        path = readable(run / "run_manifest.json")
        require(file_digest(path) == MANIFESTS[stage] and not (run / "run_failure.json").exists(),
                f"Stage {stage} manifest trust anchor or completion mismatch.")
        manifest = read_json(path)
        expected = dict(run_id=run.name, stage=stage, mode=f"stage_{stage.lower()}", status="complete",
                        planned_fit_count=3 if stage == "A" else 52, source_base_revision=BASE_REVISION,
                        dependency_lock_sha256=LOCK_SHA, training_dataset_sha256=training_sha,
                        frozen_assignment_file_sha256=assignment_sha,
                        frozen_assignment_codes_sha256=hashlib.sha256(codes.encode("ascii")).hexdigest(),
                        package_versions=pins, python="3.13.18", official_test="not opened", execution_enabled=True,
                        dataset_access={"training": "verified", "official_test": "not opened"}, validation_policy=POLICY)
        require(all(manifest.get(key) == value for key, value in expected.items())
                and manifest["actual_fit_count"] == expected["planned_fit_count"]
                and set(manifest["models"]) == set(models)
                and file_digest(readable(run / "split_assignments.json")) == assignment_sha,
                f"Stage {stage} provenance or fit count differs.")
        smoke = manifest["environment_smoke"]
        require(manifest["sys_prefix"] != manifest["sys_base_prefix"] and manifest["matplotlib_backend"] == "Agg"
                and smoke["platform_supported"] and not smoke["diagnostic_only"] and not smoke["pin_mismatches"]
                and not smoke["import_errors"] and smoke["serialization"] == "passed"
                and smoke["python"] == manifest["python"] and smoke["libc"] == manifest["libc"],
                f"Stage {stage} original runtime records disagree.")
        source = verify_source(root, stage, manifest)
        for filename, status in (("run_started.json", "started"), ("configuration.json", "verified_no_fit_preflight")):
            record = read_json(run / filename)
            require(record.pop("status") == status and record and
                    all(manifest.get(key) == value for key, value in record.items()), f"Run record mismatch: {filename}")
        cv = None
        if stage == "A":
            verify_run(run, MANIFESTS[stage])
        else:
            cv = verify_cv(run, manifest, codes)
        for name in models:
            artifact = readable(run / f"{name}.joblib")
            require(manifest["models"][name]["artifact"] == {"filename": artifact.name, "sha256": file_digest(artifact)},
                    f"Model digest mismatch: Stage {stage} {name}")
        manifests[stage] = manifest
        findings[stage] = dict(run_id=run.name, manifest_sha256=MANIFESTS[stage], fit_count=manifest["actual_fit_count"],
                               snapshot_sha256=manifest["snapshot_sha256"], source_files=source,
                               models=manifest["models"], provisional_selection=manifest["selection"], cv_selection=cv)
    return manifests, findings, pins


def model_hashes(manifests):
    return {f"{stage}/{name}": report["artifact"]["sha256"]
            for stage, manifest in manifests.items() for name, report in manifest["models"].items()}


def verify_custody(record, hashes):
    """Validate the binding of an independently obtained firsthand attestation."""
    require(isinstance(record, dict) and record.get("archive_sha256") == ARCHIVE_SHA
            and record.get("manifest_sha256") == MANIFESTS and record.get("model_sha256") == hashes
            and record.get("confirmed_original_producer_custody") is True
            and all(isinstance(record.get(field), str) and record[field].strip()
                    for field in ("producer", "original_location", "transfer_history", "confirmation_reference")),
            "Original-producer custody confirmation is absent or does not bind these exact artifacts.")
    return record
