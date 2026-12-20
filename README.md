# Explainable Network IDS

CET433 · Selected Topics in Networks and Security I
Elsewedy University of Technology – Polytechnic

High alert volumes make it difficult for SOC analysts to decide which network flows to investigate. This academic prototype classifies tabular flow records, explains individual binary predictions, and connects those predictions to analyst workflows. Its primary contributions are a reproducible, leakage-aware evaluation, verifiable native inference, and a local dashboard for reviewing alerts and saving investigations.

## Architecture and capabilities

```mermaid
flowchart LR
    Browser["React / TypeScript SOC dashboard"] --> Proxy["Nginx on 127.0.0.1:8080"]
    Proxy --> API["FastAPI / Python 3.12"]
    API --> DB["PostgreSQL / Alembic"]
    API --> ML["Private Python 3.13 worker"]
    ML --> Models["Native LightGBM / Tree SHAP"]
```

- Import UNSW-NB15-compatible flow CSVs. The API validates fields and preserves the distinction between features and optional ground truth.
- Classify flows as Normal or Attack, or use the ten-class model to identify Normal traffic and nine attack families.
- Review model-derived alerts, inspect signed binary Tree SHAP contributions, and record findings, notes, and exportable reports. SHAP explains the model's raw margin with an additivity check.
- Browse historical and current internal-validation results in the Research Lab. Built-in synthetic scenarios are labeled separately from alerts derived from model predictions.

## Run locally

Install Docker Engine 28 or newer with Compose v2 and Python 3 for environment setup. Generate private local credentials once using the [first-start instructions](docs/backend/deployment.md#first-start), then run:

```sh
docker compose up --build --wait
curl --fail http://127.0.0.1:8080/api/v1/health/ready
```

Open **http://127.0.0.1:8080**. From **Network flows**, download and import the synthetic CSV example. Use **Overview** to load synthetic scenarios and exercise triage, investigation, and report export.

The source checkout supports the dashboard and synthetic workflow immediately. For model-backed inference, obtain the approved read-only native bundle from the project maintainer and use the [artifact verification and activation instructions](docs/backend/deployment.md#activate-the-locally-trained-research-models). The dashboard reports an unavailable model when the bundle is absent. See the [API contract](docs/backend/api-contract.md), [database design](docs/backend/database-design.md), and [demo workflow](docs/backend/dashboard-integration.md).

```sh
docker compose stop
```

The dashboard serves one local operator without login. Nginx binds to loopback. PostgreSQL, FastAPI and the ML worker are on private container networks. Keep this setup on a trusted workstation.

## Data and methodology

UNSW-NB15 combines normal flows with cyber-range attack traffic. Of the 175,341 official training rows, 140,273 belonged to the frozen fit partition and 35,068 to internal validation. The input uses 42 ordered features, excluding `id`, `label` and `attack_cat`. Exact feature vectors stay together within the internal split and five cross-validation folds. Candidate selection and binary threshold selection used fit-only out-of-fold predictions. The internal validation subset was used to evaluate the selected models.

The project's earlier Stage A and B experiments used a separate preprocessing pipeline. Those results are preserved as historical evidence. The final native models use fitted categorical vocabularies and verify prediction parity and artifact identities before activation. [Phase 1 evidence](deliverables/phase1/README.md) · [Research methodology](docs/B10-final-research-methodology.md) · [Native model report](docs/backend/final-research-model-integration.md)

### Verified internal-validation results

| Model | Accuracy | F1 | Other measures |
| --- | ---: | ---: | --- |
| Binary LightGBM | 0.9372 | 0.9563 attack F1 | 99.99% attack recall, 19.45% FPR, 0.9938 ROC-AUC |
| Multiclass LightGBM | 0.7807 | 0.6255 macro F1 | 0.8093 weighted F1 |

At the frozen binary threshold of `0.035102068592724044`, 2,178 normal flows were flagged and two attacks were missed. The joint research target was at least 95% recall with FPR below 1%. No internal-validation threshold achieved both. The **official holdout evaluation is pending** independent confirmation of the corrected evaluator and separate project-owner authorization. [Frozen protocol and gate](docs/B10-final-evaluation-protocol.md)

## Limitations and future work

The high binary false-positive rate makes the current operating point unsuitable for deployment. Multiclass results vary by family, with weak Analysis and Backdoor detection and limited evidence for rare classes. Binary SHAP is available. Multiclass SHAP remains unavailable. Model scores have no validated confidence calibration. The robustness study changes development-cohort composition and does not establish temporal, session-independent or external generalization. Authentication is deferred. The system is a local research prototype.

Future work includes independently authorized official evaluation, validation on newer capture-linked traffic, and an authenticated deployment design. Any later model or threshold changes belong to a new experiment.

## Academic credits and reproducibility

Project team: Mohamed Hesham, Radwa Tarek, and Roaa Tarek, as recorded in the Phase 1 deliverables. The [dataset terms and bibliography](deliverables/phase1/dataset-ethics.md) credit the UNSW-NB15 authors, including Moustafa and Slay's 2015 dataset paper. Obtain research data from the [UNSW publisher](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Raw data, local review packages, and trained artifacts are distributed separately under project custody.

- [Release acceptance report](docs/phase2-release-acceptance.md)
- [Changelog and proposed v2.0.0 release notes](CHANGELOG.md)
- [Review corrective actions](docs/B10.2-corrective-action-report.md)
- [Deployment and test runbook](docs/backend/deployment.md)
