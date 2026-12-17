# Final Research Methodology

## Research question and scope

This project evaluates whether LightGBM models trained on the published UNSW-NB15 training partition can support a local explainable network intrusion detection prototype. The active models are controlled research artifacts. Internal validation is not official test performance, and the SOC prototype is not presented as a calibrated or production-accepted detector.

## Dataset and input contract

The training partition contains 175,341 rows. The model input is the exact ordered 42-feature schema `unsw-nb15-42-v1`; `id`, binary `label` and multiclass `attack_cat` are excluded from inference. The multiclass class order is Normal, Analysis, Backdoor, DoS, Exploits, Fuzzers, Generic, Reconnaissance, Shellcode, Worms. The binary mapping is Normal=0 and Attack=1. Ground-truth columns are retained only for partition assignment and post-inference scoring.

The training CSV checksum is `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa`. The frozen positional split assignment file checksum is `9567d718fb7fd70f2216104d77691ad48db9e056fad3028c8babb7f90c12be6f`, with semantic assignment checksum `4514dce655a725a2f10f4b65a4cfc8078b0c5156f8e9340f0e000708260cbfe9`. It assigns 140,273 rows to fit and 35,068 to internal validation, with five group-disjoint folds. There are no exact-feature group crossings between fit and validation or among the folds.

Groups are based on exact ordered feature values, with numeric values canonicalized as IEEE float64 hexadecimal strings and categorical text preserved. The final evaluation novelty check uses all 101,040 exact-feature groups in the entire training partition, not only fit rows. The robustness cohort and live demo flows were selected from internal validation and are recorded as such.

## Model development

Training used the isolated CPython 3.13.18 scientific environment and original hash-pinned dependency lock. Seed 42 and deterministic CPU LightGBM controls were fixed. The final run executed two binary candidates and two multiclass candidates over each of five folds, followed by one selected-model refit per task: 22 total fits.

The reviewed native preprocessing contract stores exact feature order, fold/refit categorical vocabularies for `proto`, `service`, and `state`, unknown/missing-category handling, and numeric identity transformation with LightGBM missing-value handling. This differs from the historical one-hot and numeric-transformation pipeline and is documented as a separate experimental protocol. Exported native booster results matched the fitted pipeline within the predeclared `1e-12` absolute tolerance, with exact decisions.

Binary candidate/threshold selection used fit-only out-of-fold scores. The frozen threshold policy evaluates distinct score boundaries and endpoints under recall ≥95% and strict FPR <1%; if infeasible, it selects minimum `5 × FP + 120 × FN` cost, then applies the documented tie-breaks. The selected threshold is `0.035102068592724044`. It was fixed before internal validation and is not changed by validation or the final evaluation.

Multiclass candidate selection maximized the unweighted mean five-fold macro-F1 over the ten canonical classes; ties use the first declared configuration. Final class decisions use argmax and canonical class order for ties. Class weighting is balanced per training fold and refit.

## Evaluation and uncertainty

The trained models were measured once on the frozen internal validation partition. The final evaluation protocol also pins a one-time official holdout procedure. It computes binary confusion and ranking metrics, fixed-threshold operating cost and joint target feasibility, and multiclass aggregate/per-class metrics and the 10×10 confusion matrix. It reports all official test rows and the exact-feature-unseen stratum relative to the complete training partition.

For final evaluation, two-sided 95% percentile confidence intervals use 2,000 cluster bootstrap replicates with seed 43310. Each replicate samples unique exact-feature groups with replacement, keeping all observations in each selected group. Undefined replicates are omitted; the evaluation aborts if fewer than 95% are valid. Confidence intervals quantify sampling variability under this grouping rule; they do not compensate for dataset or capture bias.

After final holdout evaluation, thresholds, models, preprocessing, calibration and model selection are frozen. Any additional analysis informed by holdout outcomes requires a newly reviewed confirmatory protocol and must not be described as an independent final test.

## Explanation and robustness

Binary Tree SHAP is computed in raw-margin output space for the Attack class. The selected validation cohort and TP/TN/FP/FN examples are fixed by source position. Contributions map to original input features and are validated by additivity. The multiclass SHAP class axis has not been validated and is unavailable. Global attribution ranks describe the fitted model and cohort; they do not establish causal feature effects.

The robustness experiment is a group-preserving reduction of TCP protocol groups from the internal validation cohort. It measures sensitivity to that cohort-composition change only. It is not chronological validation, external validation, adversarial testing, or evidence of calibration under deployment conditions.

## Limitations

The frozen binary operating target is infeasible on internal validation. The measured selected-threshold FPR is 19.45%; achieving at least 95% recall requires at least 4.29% FPR. Multiclass Analysis and Backdoor family results are weak and rare classes have low support. Scores are not validated calibrated probabilities. Historical producer custody remains unresolved, so the five historical model binaries remain unavailable and were not deserialized. Official holdout evaluation remains pending independent protocol review and separate approval.

## References

- Moustafa, N., and Slay, J. (2015). “UNSW-NB15: a comprehensive data set for network intrusion detection systems.” *Military Communications and Information Systems Conference*. DOI: [10.1109/MilCIS.2015.7348942](https://doi.org/10.1109/MilCIS.2015.7348942). Dataset source: [UNSW Research](https://research.unsw.edu.au/projects/unsw-nb15-dataset).
- Ke, G., et al. (2017). “LightGBM: A Highly Efficient Gradient Boosting Decision Tree.” *Advances in Neural Information Processing Systems 30*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
- Lundberg, S. M., and Lee, S.-I. (2017). “A Unified Approach to Interpreting Model Predictions.” *Advances in Neural Information Processing Systems 30*. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).
