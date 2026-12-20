# P2-M01B Independent Binary Model Evaluation

## Completion status

The validation replay and its fixture tests are implemented on `feature/phase2-completion`, based on `70c7279b618d5c44370ecb1d3ce3d98df4873ef4`. The original producer's firsthand custody confirmation remains pending. Model inference is blocked until the confirmation can be bound to the archive, the two manifests and all five model hashes.

The frozen validation set contains 35,068 rows from the 175,341-row official training CSV. It contains 23,868 attacks and 11,200 normal observations. Verification reconstructed 101,040 exact-feature groups across the training CSV and observed zero group crossings between fit and validation or at any of the five CV boundaries. The ordered validation identity is `0a7b0490a9f3c95a4fa5550a6cb7033a606f484e450b9e01b2c2def785507fdc`. The official holdout CSV remained unopened and unextracted. Archive hashing reads the container as opaque bytes.

## Recovery and custody

The ZIP in the local Downloads directory matched the supplied archive digest. The recovery command reads 185 allowlisted member streams into the ignored `artifacts/generated/p2-m01b/recovery` directory. It verifies existing copies on subsequent runs. The recovered files include the original training CSV, the three copies of the frozen assignment, the original dependency lock, both stage source snapshots, run and fit records, and five joblib files. Both manifest hashes and five model hashes matched. Stage B's 50 fold scores reconciled with 10 candidate summaries, the two winning configurations and their refit records. Both winners were candidate 5. The Stage A and B snapshots verified independently against their recorded digests. The local dataset and feature helpers match the bytes in both snapshots.

The hashes establish integrity from the supplied evidence anchors. Producer identity, original storage and the export and transfer history need a firsthand attestation. Record those details in a private JSON file only after receiving that confirmation. Use fields `producer`, `original_location`, `transfer_history`, `confirmation_reference`, and the Boolean `confirmed_original_producer_custody`. Copy the exact `archive_sha256`, `manifest_sha256` and `model_sha256` values from the generated verification JSON's `identity` object. The confirmation reference should identify the producer's actual attestation. The replay validates that binding before loading the exact joblib bytes it rehashes.

## Runtime qualification

The isolated project virtual environment uses CPython 3.13.18 on Linux x86-64 with glibc 2.43. uv installed all 27 packages directly from the unchanged recovered lock with wheel-only and hash enforcement. Dependency consistency, package pins, imports including SHAP, the Agg backend, platform checks, and in-memory serialization and inference with test-owned fixtures passed. The package set includes NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, LightGBM 4.6.0, SHAP 0.48.0 and joblib 1.4.2.

uv had no managed CPython 3.13.18 download for this platform. The local build used the python.org source tarball with SHA-256 `abb0102e6d4ae027509bcb82327d9dd85515b44a3ba8ad538cfc5e9847029f68`. The first install attempt encountered an unquoted Makefile path with spaces. Installation succeeded with a space-free prefix under `/tmp`, which the project virtual environment references. Rebuild that interpreter if temporary files are cleared. The source build omitted the optional `_bz2`, `_dbm`, `_gdbm`, `_tkinter` and `readline` modules. No system Python change was required. The initial native fixture assertion expected a raw margin from a probability call. The revised fixture checks the expected 0.5 probability for a zero margin and the qualified run reports the passing result.

## Replay

Run from the repository root using a fresh output directory. Without a custody file the command performs recovery, runtime and split verification, writes the preflight evidence and returns exit code 2. After authenticating producer custody, add `--custody /absolute/path/to/confirmation.json`. Exit code 0 means the comparable historical fields match. Exit code 3 means the replay finished and found historical differences.

```sh
MPLBACKEND=Agg MPLCONFIGDIR=/tmp/cet433-p2-mpl \
  OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2 OPENBLAS_NUM_THREADS=2 \
  artifacts/generated/p2-m01b/venv/bin/python -EsPB p2_m01b.py \
  --archive ~/Downloads/CET433_Explainable_IDS-20261212T162138Z-1-001.zip \
  --output artifacts/generated/p2-m01b/replay-001
```

The selected threshold minimizes 5 × FP + 120 × FN over joint-feasible points when any exist. Otherwise the global minimum is descriptive. The replay also reports the unrestricted minimum, the highest recall with FPR strictly below 1%, the lowest FPR with recall at least 95%, and the results at 0.5. On the frozen validation set, the joint limits are 111 false positives and 1,193 false negatives. Ties on cost favor lower FP and then a higher threshold. Predictions use score ≥ threshold. Equal scores move together. The sweep includes the all-alert and no-alert endpoints, with the latter represented by the smallest float above 1. Historical comparison reproduces the original endpoint and cutoff rules and compares the saved fields with an absolute floating-point tolerance of `1e-12`.

A completed replay writes `binary_model_comparison.csv`, `binary_evaluation.json`, `threshold_analysis.csv`, `validation_scores.csv`, the confusion matrix figures, ROC and precision-recall comparison figures, and an operating-point plot. `output_manifest.json` hashes the generated files and includes the provenance identities. `binary_evaluation.json` contains the full curve coordinates. The row-level score table preserves original training positions. The preflight bundle records custody and qualification status, artifact verification and the historical results.

## Historical results

| Model | Recall at 0.5 | FPR at 0.5 | F1 at 0.5 | ROC-AUC | Recorded joint feasibility |
|---|---:|---:|---:|---:|---|
| Stage A Logistic Regression | 94.10% | 7.90% | 0.951411 | 0.986691 | Infeasible |
| Stage A Random Forest | 94.67% | 4.88% | 0.961305 | 0.992522 | Infeasible |
| Stage A LightGBM | 94.42% | 4.23% | 0.961452 | 0.993041 | Infeasible |
| Stage B tuned Random Forest | 97.13% | 7.40% | 0.968379 | 0.992963 | Infeasible |
| Stage B tuned LightGBM | 95.50% | 4.73% | 0.966011 | 0.993947 | Infeasible |

These values are transcribed from the original manifests. Fresh score boundaries, average precision, and the paired operating extrema require real-model inference. There is no operational acceptance decision from this preflight.

## Verification and proposed P2-M01C

The existing and new tests run using `artifacts/generated/p2-m01b/venv/bin/python -EsB -m unittest discover -s tests -q`. New fixtures cover archive integrity, custody and artifact binding, schema and frozen row order, attack-label selection, probability validation, threshold ties, strict FPR and inclusive recall, holdout protection, historical comparison and output generation.

After completing the custody-gated replay, use P2-M01C to diagnose false positives and false negatives by attack family, protocol, service and exact-feature group. Use validation-only SHAP explanations and group-aware uncertainty intervals at the FPR-constrained and recall-constrained points. Review whether any model merits further development under the existing operating constraints before authorizing a separate holdout protocol.
