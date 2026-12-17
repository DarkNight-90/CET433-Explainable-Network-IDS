# B10 Final System Acceptance and Research Evaluation Preparation

**Branch:** `feature/phase2-completion`
**Repository baseline:** `70c7279b618d5c44370ecb1d3ce3d98df4873ef4`
**Decision:** **READY FOR FINAL EVALUATION**, subject to independent review and the separate holdout approval gate.
**Official holdout status:** not opened during this milestone.

## Acceptance snapshot

The running local stack reports backend live, database ready, ML worker ready and two available models. The frontend is exposed only at `127.0.0.1:8080`. The verified native binary and multiclass model IDs, artifact digests, preprocessing digest and runtime identity match the accepted research release. The five historical models remain registered but unavailable. The real binary threshold remains `0.035102068592724044`; this protocol does not tune it.

The current active models are:

| Task | Model | Model ID | Artifact SHA-256 | Preprocessing SHA-256 |
|---|---|---|---|---|
| Binary | `cet433-final-native-binary-001` | `aee419b1-623e-500d-b214-e6751000f6b2` | `73dfbeb8988bd86f8848d07383be73207241cb14e455b2ac30855ef30e2b8e81` | `f4f095b15475becf8c0b3b07a4ca250466d2c43e34ce0f2607c08990f7ba7d7b` |
| Multiclass | `cet433-final-native-multiclass-001` | `5a880f18-3525-5a24-81f5-216795afb119` | `579f52ebb41f92a305f0126dce5e8efdcce35773b9eaac1cae9d48bb590f1273` | same as binary |

The binary model uses attack score `>= 0.035102068592724044` as Attack. The multiclass model uses argmax in canonical class order `Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms`; exact ties follow that order. Both use schema `unsw-nb15-42-v1`, excluding `id`, `label`, and `attack_cat` from inference.

The original B10.1 review found that final figures/comparison/log/manifest outputs were missing and that one-time scope and project-owner authorization were not enforced by the approval schema. The evaluator and protocol were updated before any holdout access. The new protocol SHA-256 is `1656395d34e8e09142f7fa8e84be516183bb98198c418465098f5d19cf5e66da`; evaluator SHA-256 is `c615a68a67819b3275b4a5c62326319d3aa2d76809c34ac8f6dfb004dc32bcd8`. The new protocol requires actual independent-review reference and explicit owner authorization, and binds the approval UUID to a one-use output directory. The template remains unapproved.

## Development exposure and holdout preparation

Development exposure is recorded as the complete 175,341-row training partition: 140,273 fit rows and the five group-disjoint CV folds used for candidate selection; binary threshold selection used fit-only OOF predictions before internal validation. The 35,068-row internal validation partition was used for selected-model assessment. The robustness cohort and 19-row live demonstration are subsets of internal validation, not additional independent samples. No post-holdout model, threshold, calibration or preprocessing changes are permitted.

The exact-feature reference contains 101,040 unique group fingerprints derived from all training rows using `cet433-exact-groups-v1`; its generated digest is `54c4158ac3e5bdba749b0b49098953b0b543004ad359b9e7baace3d8c7917fc5`. `prepare_development_groups.py` verified the training checksum against the dataset manifest and did not access the official test file. The exact-feature-unseen stratum is defined against all these development groups. It will report seen and unseen row and group counts, and aggregate metrics for all test rows and unseen rows.

The protocol reports binary accuracy, precision, recall, F1, specificity, FPR, FNR, ROC-AUC, average precision, confusion matrix, fixed `5 × FP + 120 × FN` cost and joint target feasibility. It reports multiclass accuracy, macro/micro/weighted precision, recall and F1, each class’s precision/recall/F1/support, and a canonical 10×10 confusion matrix. Confidence intervals use 2,000 exact-feature-group cluster bootstrap replicates, seed 43310, and percentile 95% intervals; each replicate resamples groups and retains all their rows. Undefined replicates are excluded; for point-estimate metrics not estimable at support, the report says so without an interval. It fails if a defined metric has fewer than 95% valid replicates.

Prediction records remain ordered by source row position and include source ID, feature-group digest, seen/unseen flag, ground truth (post-inference only), model scores, decisions, frozen threshold, model IDs/digests and protocol digest. Feature values are not exported.

## Fixture evaluator and final suite results

The synthetic fixture suite now passes **15 evaluator tests** covering binary cost and support handling, ten-class order/confusion matrices, invalid scores, deterministic group bootstrap, full and zero-support strata, test-only figure/manifest generation, frozen identities/runtime, owner/reviewer fields and timestamps, approval UUID output binding, and refusal before data access. The adjacent native-artifact evidence suite passes **7 tests**. No official test rows or model fitting were used. The former protocol/evaluator hashes are invalidated; the new ones must be independently reviewed.

The prior B10 system suites passed: backend **61**, ML worker **7**, research **78**, native-artifact evidence **7**; frontend lint/typecheck/build, Chromium layout, live dashboard, isolated API/browser integration, test-owned AI flow and persistence-after-restart passed. After the B10.1 review fixes, evaluator plus native-artifact suites pass **22 tests**. No application implementation was changed in B10.1. `git diff --check` was rerun. The main four services remain healthy, with PostgreSQL and the dashboard still loopback/private. No database was reset.

## System and research acceptance

Previous accepted model integration testing recorded 61 backend tests, 7 ML-worker tests, 78 research tests and 7 native-artifact evidence tests passing. Browser and API flows validated direct dashboard access, real binary and multiclass inference, persisted predictions, real model-derived alerts, validated binary SHAP, investigations, notes and reports, including restart persistence and desktop/mobile rendering. B10 reruns these suites before release recommendation. Passing internal validation does not establish generalization to the official test partition.

The binary operating goal (recall ≥95% and FPR <1%) was infeasible on internal validation. Multiclass Analysis and Backdoor F1 remained weak. Binary SHAP is validated; multiclass LightGBM SHAP remains unavailable. The robustness study is a predefined development cohort composition shift, not temporal or external validation. Historical model results remain historical manifest results; historical Joblib models remain unavailable because producer custody was not confirmed.

## Academic deliverables and references

| Deliverable | Current location/status |
|---|---|
| Technical/system and experiment report | [Final research integration report](backend/final-research-model-integration.md) and this acceptance report |
| Final methodology | [Final research methodology](B10-final-research-methodology.md) |
| B10.1 review and holdout gate | [Review gate status](B10.1-review-gate-status.md) |
| Frozen final evaluation protocol | [protocol.json](../final_evaluation/protocol.json) |
| Evaluator and synthetic tests | [evaluator.py](../final_evaluation/evaluator.py), [test_evaluator.py](../final_evaluation/test_evaluator.py); current hashes must be re-reviewed |
| Dataset/split methods | [M02.2 split protocol](m02.2-split-protocol.md), [M02.3 environment](m02.3-colab-qualification.md), [M03 experiment reports](m03.1-stage-a.md) |
| System architecture | [Backend architecture](backend/architecture.md), [ML worker architecture](backend/ml-service-architecture.md), [deployment](backend/deployment.md) |
| Database ERD | [Database design](backend/database-design.md) (Mermaid ERD for implemented tables) |
| Binary and multiclass result tables | Generated, hash-manifested outputs under `artifacts/generated/final-native-001/`; ignored by Git and retained as a controlled evidence bundle |
| Confusion matrices, ROC/PR and SHAP figures | `artifacts/generated/final-native-001/evidence_runs/verified/`; generated visual evidence, not source-controlled binaries |
| Robustness and latency | `evidence_runs/verified/robustness.json`, `robustness_calibration.png`, and `latency.json` |
| Live screenshots | `evidence_runs/verified/live-*.png` |
| Demonstration runbook | [Deployment and activation instructions](backend/deployment.md), [live demo replay](../final_training/live_demo.py) |
| Contribution statement | Pending individual-authored evidence or team confirmation; no individual contributions are assigned from inference |

Academic references used for method and dataset context:

1. N. Moustafa and J. Slay, “UNSW-NB15: a comprehensive data set for network intrusion detection systems,” *Military Communications and Information Systems Conference*, 2015. [DOI: 10.1109/MilCIS.2015.7348942](https://doi.org/10.1109/MilCIS.2015.7348942); [UNSW dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
2. G. Ke et al., “LightGBM: A Highly Efficient Gradient Boosting Decision Tree,” *Advances in Neural Information Processing Systems 30*, 2017. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
3. S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” *Advances in Neural Information Processing Systems 30*, 2017. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).

## Release preparation

Source and documentation changes are uncommitted on `feature/phase2-completion`; HEAD remains the accepted baseline commit. There are no staged changes, commits, pushes or merges. The complete `git status` should be reviewed before creating commits.

Recommended logical commits after review:

1. Backend and database foundation, migrations, Compose and security controls.
2. Frontend dashboard/API integration and browser tests.
3. Phase 2 evaluation and research source code/tests.
4. Native model service, registry/activation integration and application changes.
5. Frozen training/evaluation protocol, evaluator, academic documents and runbooks.

Keep `.env`, credentials and runtime secrets out of Git; `.env.example` contains placeholders only. Keep `data/official/`, generated `artifacts/generated/`, model binaries, local database state, screenshots, caches and test runtime files outside commits. Publish the 70-file signed-by-hash research evidence bundle and model artifacts only through the project’s separately controlled storage/release channel. Do not commit the multi-gigabyte recovery archive or official datasets. Review every compose file and lockfile in the staged diff before release.

Do not push or merge. Do not run the official evaluation until an independent reviewer has reviewed the **new** protocol/evaluator hashes, and the project owner has provided explicit authorization in the same approval record. Then follow the one-time invocation in [final-evaluation-protocol.md](B10-final-evaluation-protocol.md).
