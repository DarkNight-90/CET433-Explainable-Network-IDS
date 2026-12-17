# Final research model integration report

**Project:** CET433 Explainable Network IDS
**Branch:** `feature/phase2-completion`
**Base commit:** `70c7279b618d5c44370ecb1d3ce3d98df4873ef4`
**Experiment protocol:** `cet433-final-native-v1`
**Overall verdict:** **PASS WITH LIMITATIONS**

## Resume status

The interrupted session had completed the protocol freeze, all candidate fits, both final refits, internal validation, native parity checks, artifact packaging, offline SHAP and robustness evidence, and fixture benchmarks. The fit journal contains 22 completed fits, covering two binary candidates and two multiclass candidates across five folds plus one final refit for each task. No training process was running at resume. No fit was repeated.

Execution had stopped before model registration and deployment because the Compose research overlay required the approved bundle digest as an environment variable. Registration then succeeded. Live explanation testing exposed two application integration defects. The prediction row lock exceeded the runtime database role's grants, and the explanation view used an ORM field name that did not exist. Explanation creation now uses a transaction-scoped advisory lock, and the view reads the persisted `explainer_version` column. Regression tests cover both the read view and the runtime role's read-only prediction grant.

## Frozen protocol and data custody

| Item | Identity or result |
|---|---|
| Official training CSV SHA-256 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| Frozen assignment file SHA-256 | `9567d718fb7fd70f2216104d77691ad48db9e056fad3028c8babb7f90c12be6f` |
| Semantic positional assignment SHA-256 | `4514dce655a725a2f10f4b65a4cfc8078b0c5156f8e9340f0e000708260cbfe9` |
| Frozen protocol SHA-256 | `ee6c97fa4d2c92d0bd966896152a3424cfb017a4a3c80109028046202188f2e0` |
| Observations | 175,341 training rows, 140,273 fit rows, 35,068 internal validation rows |
| Group separation | Zero fit/validation crossing and zero crossings in each of five folds |
| Feature schema | Original 42 ordered input features. `id`, `label`, and `attack_cat` excluded from inference inputs |
| Seed and execution | Seed 42, deterministic CPU LightGBM, four threads, `max_bin=127` |
| Research environment | Qualified isolated CPython 3.13.18 environment with original lock SHA-256 `6f5c33c4f2f84bdccb6c433aa11e3e73c9f6f3deccbd79339a5ba8f492414c68` |

The frozen assignment records its generation library versions as NumPy 2.4.6, pandas 2.3.3, and scikit-learn 1.9.0. The qualified acceptance environment has NumPy 2.2.6, pandas 2.2.3, and scikit-learn 1.6.1. The frozen assignments were verified and reused without regeneration. No official test partition was opened.

The existing native registration contract uses fold-fitted, lexical categorical vocabularies, LightGBM native categorical support, and IEEE float64 numeric values with native missing-value handling. This is a documented research protocol adjustment from the historical one-hot and numeric scaling pipeline. It does not change any historical artifact or result.

## Training and selection

Binary candidates were the historical-reference configuration with 400 estimators, learning rate 0.05, 63 leaves, and minimum child size 50, plus a smaller 260-estimator configuration. Candidate and threshold selection used fit-only out-of-fold scores. Neither candidate selection nor threshold choice used the internal validation results.

Multiclass candidates used 155 or 225 estimators. The selected expanded candidate uses learning rate 0.07, 47 leaves, and minimum child size 20. Class weights were balanced separately in each training fold and the final fit. Its five-fold mean macro F1 was 0.612899 versus 0.610008 for the compact candidate.

Each task ran two predefined candidates over five folds, then one selected-configuration refit on the complete fit partition. The successful run journal records 22 fits. There were no interrupted candidate fits.

## Binary internal validation

The new binary model is `cet433-final-native-binary-001`, with artifact SHA-256 `73dfbeb8988bd86f8848d07383be73207241cb14e455b2ac30855ef30e2b8e81`. The saved threshold is the fit-only OOF cost-selected threshold `0.035102068592724044`.

| Measure | Internal validation result |
|---|---:|
| Accuracy | 0.937208 |
| Precision | 0.916372 |
| Recall | 0.999916 |
| F1 | 0.956323 |
| Specificity | 0.805536 |
| False positive rate | 0.194464 |
| ROC-AUC | 0.993796 |
| Average precision | 0.997052 |
| Confusion matrix at saved threshold | TN 9,022 · FP 2,178 · FN 2 · TP 23,866 |
| Cost at saved threshold | 11,130 cost units using `5 × FP + 120 × FN` |

The operating target is infeasible. At the best threshold with FPR below 1%, recall is 0.886501 and FPR is 0.009911. At the lowest FPR threshold meeting at least 95% recall, recall is 0.950226 and FPR is 0.042946. The minimum validation cost is 11,010 at threshold `0.022258604384122117`, with TN 8,998, FP 2,202, FN 0, and TP 23,868. The frozen OOF threshold remains the registered research threshold. The dashboard labels it research-only and reports the infeasible target.

At the conventional threshold 0.5, precision is 0.977505, recall 0.953997, F1 0.965608, and FPR 0.046786. Its confusion matrix is TN 10,676, FP 524, FN 1,098, and TP 22,770.

## Multiclass internal validation

The new multiclass model is `cet433-final-native-multiclass-001`, with artifact SHA-256 `579f52ebb41f92a305f0126dce5e8efdcce35773b9eaac1cae9d48bb590f1273`. Its canonical class order is Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, and Worms.

| Measure | Result |
|---|---:|
| Accuracy | 0.780655 |
| Macro precision | 0.622076 |
| Macro recall | 0.695276 |
| Macro F1 | 0.625548 |
| Micro precision / recall / F1 | 0.780655 / 0.780655 / 0.780655 |
| Weighted precision / recall / F1 | 0.864847 / 0.780655 / 0.809284 |

| Family | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.981474 | 0.865625 | 0.919917 | 11,200 |
| Analysis | 0.122047 | 0.310000 | 0.175141 | 400 |
| Backdoor | 0.068072 | 0.564470 | 0.121492 | 349 |
| DoS | 0.384736 | 0.400734 | 0.392572 | 2,453 |
| Exploits | 0.878189 | 0.525756 | 0.657737 | 6,678 |
| Fuzzers | 0.681049 | 0.863624 | 0.761547 | 3,637 |
| Generic | 0.997587 | 0.981875 | 0.989669 | 8,000 |
| Reconnaissance | 0.878998 | 0.785987 | 0.829894 | 2,098 |
| Shellcode | 0.603604 | 0.885463 | 0.717857 | 227 |
| Worms | 0.625000 | 0.769231 | 0.689655 | 26 |

The 10 × 10 matrix is in `multiclass/validation.json` and visualized in `evidence_runs/verified/multiclass_confusion.png`. Analysis and Backdoor have low precision and F1. The multiclass model is an active research model, not an operationally qualified classifier.

## Historical comparison

The historical values below are recovered manifest results on the same internal validation partition. The historical models remain unavailable because producer custody is unresolved. They were not deserialized or used for this training.

| Model | Precision | Recall | F1 | FPR | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.962089 | 0.940967 | 0.951411 | 0.079018 | 0.986691 |
| Random Forest | 0.976406 | 0.946665 | 0.961305 | 0.048750 | 0.992522 |
| LightGBM | 0.979399 | 0.944151 | 0.961452 | 0.042321 | 0.993041 |
| Tuned Random Forest | 0.965476 | 0.971300 | 0.968379 | 0.074018 | 0.992963 |
| Tuned LightGBM | 0.977277 | 0.955003 | 0.966011 | 0.047321 | 0.993947 |
| New native binary at 0.5 | 0.977505 | 0.953997 | 0.965608 | 0.046786 | 0.993796 |

The new run uses native categorical LightGBM preprocessing and a different candidate and threshold selection protocol. These values document the comparison and do not establish a controlled performance improvement over the historical experiments.

## Native export, provenance, and activation

Both models and the shared preprocessing descriptor use the reviewed data-only native format. No Python pickle or historical Joblib model was opened. The fitted training pipeline and native exported preprocessing produced identical class outputs and maximum score error 0.0 across all 35,068 validation rows. The deployed worker independently matched 100 validation rows per model with maximum absolute score error `1.1102230246251565e-16` and exact class outputs.

The deployment release digest is `810f79ca202a4120adedd07c5789a1732673742d671aedb2d2a53150175cae5c`. Model and preprocessing hashes, class order, feature schema, source run IDs, thresholds, dataset, split, environment, code identities, and validation digests are recorded in the registrations and release descriptor. The five historical registry records remain unavailable. Both new native models are active and marked artifact-verified by the worker.

## SHAP and explanation evidence

Binary Tree SHAP uses SHAP 0.48.0 and the raw LightGBM margin output space. The fixed global cohort has 32 validation rows. Local examples were selected from actual validation TP, TN, FP, and FN strata. All four categories were present. Attributions map to the original 42 features. Maximum reconstruction error across these examples was `9.95 × 10⁻¹⁴`. Global leading features were `sttl`, `ct_dst_sport_ltm`, `proto`, `service`, and `ct_srv_dst`.

Multiclass SHAP remains explicitly unavailable because the native class-axis adapter has not been validated. No illustrative values are presented as multiclass explanations.

## Distribution-shift study

The prespecified study retains every non-TCP protocol group and one quarter of TCP exact-feature groups selected by the first eight SHA-256 hex digits modulo four. Exact-feature groups remain intact. This is a protocol-composition perturbation of internal validation, not a chronological evaluation.

| Cohort | Rows | Recall | FPR | F1 | Brier | 10-bin ECE |
|---|---:|---:|---:|---:|---:|---:|
| Full validation | 35,068 | 0.999916 | 0.194464 | 0.956323 | 0.031038 | 0.018646 |
| Shifted protocol cohort | 23,098 | 0.999944 | 0.177598 | 0.974081 | 0.020449 | 0.013234 |

Global SHAP feature-importance rankings had Spearman correlation 0.953647 and four of the top five features in common. The changed attack prevalence and cohort construction limit interpretation. The scores are not calibrated probabilities.

## Measured worker performance

Benchmarks ran in the CPython 3.13.18 worker container, limited to two CPUs and 1,536 MiB. Each inference batch size used five warmups and 30 repetitions. SHAP latency used five warmups and 20 repetitions. Model loading took 663 ms for binary and 1,608 ms for multiclass. The benchmark process peak RSS was 526.3 MiB. A later Docker sample of the live worker reported 198.7 MiB, which is a point-in-time observation.

| Model | Rows per request | p50 | p95 | Throughput |
|---|---:|---:|---:|---:|
| Binary | 1 | 9.71 ms | 13.90 ms | 97.5 rows/s |
| Binary | 32 | 11.26 ms | 17.98 ms | 2,598.8 rows/s |
| Binary | 100 | 12.08 ms | 17.80 ms | 7,568.8 rows/s |
| Multiclass | 1 | 10.65 ms | 16.22 ms | 85.4 rows/s |
| Multiclass | 32 | 14.16 ms | 20.76 ms | 2,097.5 rows/s |
| Multiclass | 100 | 22.26 ms | 30.96 ms | 4,149.6 rows/s |
| Binary Tree SHAP | 1 | 20.52 ms | 31.49 ms | 44.4 rows/s |

## Live dashboard and persistence

The loopback dashboard at [http://127.0.0.1:8080](http://127.0.0.1:8080) shows both available models, scores, model identities, and explanation status. The live demonstration imported a 19-row cohort explicitly sampled from frozen internal validation. It exercised single-flow analysis, selected-flow analysis, full-batch analysis, 19 binary predictions, 19 multiclass predictions, model-derived alert generation, two saved live SHAP explanations, investigation status and findings, an analyst note, and report export. The prediction and report digests are in `evidence_runs/verified/live_demo.json`.

PostgreSQL, ML worker, backend, and frontend containers were restarted without deleting the database volume. After restart, the worker reloaded both model digests, the API returned both available models, all 38 prediction records remained available, and the case, note, report, and report SHA-256 still matched. The isolated browser-test database was also restarted and its imported batch, case, note, and report were verified.

Browser screenshots are stored in `evidence_runs/verified/`:

- `live-dashboard-desktop.png`
- `live-model-registry.png`
- `live-flow-analysis.png`
- `live-explainability-desktop.png`
- `live-explainability-mobile.png`

The browser run reported zero page errors and no horizontal overflow at 390 px and 320 px widths. Existing static route, layout, accessibility, end-to-end, and test-fixture AI browser suites passed.

## Automated tests

| Suite | Result |
|---|---:|
| Backend and PostgreSQL | 61 passed |
| ML worker fixtures | 7 passed |
| Existing research suite | 78 passed |
| Native evidence integrity | 7 passed |
| Frontend lint | Passed |
| Frontend TypeScript check | Passed |
| Frontend production build | Passed |
| Existing browser routing, layout, accessibility, and workflow | Passed |
| Existing dashboard integration | Passed |
| Existing AI interface fixture workflow | Passed |
| Live model browser workflow | Passed |
| Main stack restart and database persistence | Passed |

Exact structured results and output digests are recorded in `artifacts/generated/final-native-001/tests/test_results.json` and `final_evidence_manifest.json`.

## Verdicts and remaining limitations

| Area | Verdict |
|---|---|
| Binary training | **PASS WITH LIMITATIONS**. Trained and validated. Recall/FPR joint operating target is infeasible. |
| Multiclass training | **PASS WITH LIMITATIONS**. All ten classes reported. Analysis and Backdoor remain weak. |
| Native export and parity | **PASS**. Full internal-validation parity and deployed worker checks passed. |
| Model activation | **PASS**. Both locally generated native registrations are active and hash-verified. Historical models remain unavailable. |
| Real inference | **PASS**. Binary and multiclass predictions reached the dashboard and PostgreSQL. |
| Real SHAP | **PASS WITH LIMITATIONS**. Binary Tree SHAP is additive and visible. Multiclass SHAP remains unavailable. |
| Robustness | **PASS WITH LIMITATIONS**. The prescribed composition-shift analysis ran. It is not chronological or external evaluation. |
| End-to-end operation | **PASS**. Import, inference, alerts, explanations, case, note, report, restart, and persistence passed locally. |

The binary target does not qualify for operational acceptance. Multiclass minority-family errors need further research. The robustness study is limited to one protocol-composition perturbation. The locally activated research artifacts reside in the ignored generated evidence directory, and must be preserved alongside the checkout to retain activation. The five historical models still require genuine producer custody before any future execution. Official holdout evaluation remains deferred until a separately frozen final protocol is approved.

The evidence bundle manifest binds every generated model, preprocessing descriptor, metric file, score export, figure, benchmark, robustness record, browser screenshot, live demonstration record, and test fixture file to its SHA-256 digest. See `artifacts/generated/final-native-001/final_evidence_manifest.json`.
