# Model activation

Default startup has no model mount and no active executable model. Keep these procedures within the loopback-only single-operator environment. Do not use the official test partition for validation, activation, or explanations.

## Authenticated historical model

1. Obtain genuine firsthand producer confirmation and record the archive, manifest and model digests in the existing custody format. The attestation is supplied by the producer or independently authenticated by the operator. JSON format and hash checks alone cannot authenticate a person.
2. Run the existing independent replay in the already qualified research environment, using the exact archive and an unused output directory:

```sh
MPLBACKEND=Agg artifacts/generated/p2-m01b/venv/bin/python -EsPB p2_m01b.py \
  --archive /absolute/path/CET433_Explainable_IDS-20261212T162138Z-1-001.zip \
  --custody /absolute/path/custody.json \
  --output artifacts/generated/p2-m01b/authenticated-replay
```

3. Require a complete historical match for all five models. If replay differs, resolve the discrepancy before activation. Prepare a new private directory readable by worker UID/GID 10002. Copy the producer record as `custody.json`; copy `output_manifest.json`, `artifact_verification.json`, `environment_qualification.json` and `binary_evaluation.json` from that single replay result. Copy only the approved recovered joblib, without modification, as `model.joblib`. Do not include datasets or other recovered binaries.
4. Obtain the stable UUID from `GET http://127.0.0.1:8080/api/v1/model-inventory`. Set the approved directory and selected UUID and explicitly start the trusted overlay:

```sh
export CET433_ML_TRUSTED_DIR=/absolute/path/to/private-activation-handoff
export CET433_ML_ACTIVE_ID=approved-model-uuid
docker compose -f compose.yaml -f compose.ml-trusted.yaml up --build --wait
curl --fail http://127.0.0.1:8080/api/v1/model-inventory
```

The worker checks custody, replay file hashes and qualification, model and archive identity, matching preprocessing source, and the exact chosen joblib bytes before executing its loader. It checks the fitted pipeline and frozen class order after load. If a check fails, review `docker compose logs ml`; the model stays unavailable. Activation preserves the historically recorded descriptive threshold. It does not confer operational acceptance of that cutoff.

## Newly trained trusted model

A future independently reviewed training experiment can export a **native LightGBM v4 text artifact**. There is no application upload endpoint or generic Python-pickle path for new registrations.

1. Train and validate separately under the project research protocol and approved environment. Export `native-model.txt` with the exact 42 canonical feature names in order. The native adapter uses finite numeric values and ordered category vocabularies for `proto`, `service`, and `state`, represented as zero-based codes. Unknown and missing categories become missing values. Train with this exact encoding, declaring the corresponding LightGBM categorical features. Encode multiclass indices in the project’s canonical family order. Choose a validated binary operating threshold.
2. Review the native text artifact, the training/validation evidence and the preprocessing recipe. Prepare `registration.json` with `model` (UUID, name, version, task, artifact SHA-256, feature schema and threshold for binary), `format: "lightgbm-native-v4"`, `preprocessing: "unsw-ordered-native-categories-v1"`, the three ordered category vocabularies in `categories`, and `class_order`. Binary order is `["Normal","Attack"]`. Include `dataset_sha256`, `split_sha256`, `validation_sha256` and `training_code_sha256`. Pin the SHA-256 of the reviewed descriptor bytes through a separate operator approval.
3. Place both files in the private worker-readable directory. Register only the descriptor with the schema-owner job and start the native overlay:

```sh
export CET433_ML_TRUSTED_DIR=/absolute/path/to/approved-native-bundle
export CET433_ML_ACTIVE_ID=approved-model-uuid
export CET433_ML_NATIVE_MANIFEST_SHA256=independently-approved-registration-digest
docker compose run --rm -T migrate python -m cet433_api.register_native \
  --sha256 "$CET433_ML_NATIVE_MANIFEST_SHA256" < "$CET433_ML_TRUSTED_DIR/registration.json"
docker compose -f compose.yaml -f compose.ml-native.yaml up --build --wait
```

The native worker checks the explicitly approved descriptor digest, artifact digest, objective, feature names and class contract. The native route accepts only LightGBM text and rejects registered historical artifact identities. It never invokes the historical deserializer. Reverting to `docker compose up --build --wait` removes the overlay and returns the worker to unavailable state while retaining database evidence.

## Completed final research bundle

The current local run trained and activated a binary model (`aee419b1-623e-500d-b214-e6751000f6b2`) and multiclass model (`5a880f18-3525-5a24-81f5-216795afb119`). Both are native LightGBM v4 bundles, registered using `compose.ml-research.yaml` and bound to the exact release approval digest. Follow the [completed research bundle deployment instructions](deployment.md#activate-the-locally-trained-research-models). Their fit protocol, results, parity, SHAP, operating limitations, benchmarks, robustness study, and output hashes are recorded in the [final research integration report](final-research-model-integration.md).
