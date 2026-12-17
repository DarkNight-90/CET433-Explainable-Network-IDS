# Model registry and availability

| Run | Registered model | Current custody | Execution |
|---|---|---|---|
| m03-stage-a-001 | Logistic Regression | Pending producer confirmation | Unavailable |
| m03-stage-a-001 | Random Forest | Pending producer confirmation | Unavailable |
| m03-stage-a-001 | LightGBM | Pending producer confirmation | Unavailable |
| m03-stage-b-001 | Tuned Random Forest | Pending producer confirmation | Unavailable |
| m03-stage-b-001 | Tuned LightGBM | Pending producer confirmation | Unavailable |
| cet433-final-native-binary-001 | Final Native LightGBM Binary | Locally trained and hash approved | Active |
| cet433-final-native-multiclass-001 | Final Native LightGBM Multiclass | Locally trained and hash approved | Active |

Stable UUIDs derive from run identifiers and artifact digests. Registry responses carry the artifact SHA-256, original manifest SHA-256, source snapshot digest for preprocessing identity, schema version, class ordering, saved threshold, historical metrics and support, and required runtime lock. The historical binary class ordering is `[0, 1]`, where 1 means Attack. Thresholds are the original saved descriptive cost points. The historical manifests record joint operating infeasibility at recall ≥95% and FPR <1%.

PostgreSQL historical rows remain the immutable research comparison. Runtime readiness derives from the worker's active model state. Startup lists registered historical metadata even while all execution slots are unavailable. The runtime byte-verification flag applies to the worker's approved handoff. Prior offline byte integrity and genuine producer custody are distinct pieces of evidence.

The canonical multiclass names follow the dataset contract: Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, and Worms. The typed scorer maps probabilities by exact class identity.

The two new runs use LightGBM native text model files and a data-only preprocessing contract. Their active status depends on the local release bundle under `artifacts/generated/final-native-001/deployment` and the independent digest in `deployment.approval.sha256`. They were trained from the 140,273-row frozen fit partition and assessed against the 35,068-row internal validation partition. The binary registry threshold is the fit-only out-of-fold threshold `0.035102068592724044`. Its validation FPR is 19.45%, so the joint recall ≥95% and FPR <1% target remains infeasible. The multiclass model is active for research, and its weak Analysis and Backdoor F1 scores remain visible in the internal-validation evidence.

Historical rows remain unavailable while original-producer custody is unresolved. New locally trained models do not change their custody state. The default worker stays unavailable when the local research bundle is absent. See [the final integration report](final-research-model-integration.md) and [the activation runbook](model-activation.md).
