# B10 Frozen Official Holdout Evaluation Protocol

This is a preparation protocol only. No final evaluation approval record has been issued and the official test partition remains unopened. B10.1 was an internal self-review; it was not independent review. The separate review package and corrective actions must be reviewed against the current hashes before owner authorization.

## Frozen identities

The machine-readable authority is [protocol.json](../final_evaluation/protocol.json), SHA-256 `899c064e7ad56e22529bc4d79b49eabe4db8d9a5dbabe5d8ab73ac4e5f97440a`. The evaluator SHA-256 is `b1d4fc2cf59438cc1b44820eda47f3b082b25f3ce397cb7ee2957c7d47c96f4c`. The development exact-feature reference SHA-256 remains `54c4158ac3e5bdba749b0b49098953b0b543004ad359b9e7baace3d8c7917fc5`. Protocol identities for the two native models, preprocessing, schema, class mapping and the binary operating threshold `0.035102068592724044` are unchanged.

The protocol binds SHA-256 digests for `ids_utils.py`, `grouped_splits.py`, `ml_service/native_preprocessing.py`, `colab_preflight.py`, and `ml_service/__init__.py`. No model, preprocessing, split, novelty reference or threshold changes are part of this correction.

## Approval gate and execution order

An independent reviewer must inspect the current protocol, evaluator, dependency hashes, approval schema, synthetic tests, model registrations, and results. The project owner must separately authorize that exact protocol digest and one-time scope. `final_evaluation/approval_record.schema.json` describes the required completed record; `approval_record.template.json` remains explicitly unapproved.

The evaluator validates the completed record, runtime, evaluator digest, local dependency digests and training-only novelty reference before checking the single allowed dataset path. It then verifies both native registrations, preprocessing identities, artifact hashes, objectives, feature/class ordering and loads both native models **before** creating the one-time approval-bound output directory. A preflight failure therefore does not consume the approval or access dataset bytes. Only after preflight does the evaluator create the run directory, verify the official dataset checksum, read rows and perform fixed-policy inference.

The approval record is procedural authorization, not cryptographic authentication of reviewer or owner identity. Their identities and the confirmation reference must be verified through the review process outside this record. Never use placeholder values. Keep a completed approval record outside source control.

## Scientific policy

The binary threshold remains `0.035102068592724044`; the multiclass policy remains canonical-order argmax. Binary threshold selection used fit-only five-fold out-of-fold predictions before internal validation. Internal validation was used for selected-model evaluation. No official test threshold search, model selection, calibration, tuning, retraining, or threshold change is permitted. Cost comparisons report both absolute cost and cost per 1,000 rows because partition sizes differ.

## Synthetic validation

The synthetic integration test exercises the complete evaluator with temporary test-owned CSV data and LightGBM native fixture models. It verifies approval checks, local dependency hashes, runtime gate, dataset digest/schema/row validation, model preflight/loading, inference, exact-feature seen/unseen strata, group bootstrap intervals, figures, ordered scores, reports, logs, exact output inventory and one-time output binding. It does not open or score the official partition.

## Invocation after independent review and separate owner authorization

Use the qualified CPython 3.13.18 research environment and active read-only native deployment bundle. Replace `<APPROVAL_UUID>` with the canonical UUID in the externally completed approval record:

```sh
artifacts/generated/p2-m01b/venv/bin/python -m final_evaluation.evaluator \
  --data data/official/UNSW_NB15_testing-set.csv \
  --approval-record /controlled/evaluation/approval.json \
  --output "artifacts/generated/final-evaluation/runs/<APPROVAL_UUID>" \
  --protocol final_evaluation/protocol.json \
  --deployment artifacts/generated/final-native-001/deployment
```

An existing approval-bound run directory cannot be reused. Dataset identity mismatch consumes the one-time approval and is recorded. Do not retry against the same approval.
