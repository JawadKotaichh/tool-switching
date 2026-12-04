# Model manifest

The final models are seed 42. MLP uses standardized candidate features and a 31→64→32→1 ReLU network with 4,161 trainable parameters. It maximizes preference scores. XGBoost predicts log continuation cost and selects the minimum. Exact score ties favor the published choice if available and then the smallest remaining job ID. [Training code](../PI-B%26B/scripts/run_pi_depth1_students_v1.py) · [Portable loader](../PI-B%26B/src/paper_ssp/students.hpp)

| Artifact | Location |
|---|---|
| MLP weight, scaler, portable export, ordered schema, config, hashes and parity | [Deployment seed 42](../results/deployment_aware_pi_v1/models/deployment_aware/mlp/seed_42) |
| XGBoost JSON, portable export, ordered schema, config, hashes and parity | [Deployment seed 42](../results/deployment_aware_pi_v1/models/deployment_aware/xgboost/seed_42) |
| Seeds 43 and 44 | [MLP](../results/deployment_aware_pi_v1/models/deployment_aware/mlp) · [XGBoost](../results/deployment_aware_pi_v1/models/deployment_aware/xgboost) |
| Expanded standalone controls C1 and C2 | [Historical PI models and config](../PI-B%26B/results/pi_depth1_students_expanded_v1) |
| Primary direct native parity | [35 comparison manifest](../results/deployment_aware_pi_v1/evaluation/native_parity/complete.json) |

Every fit's `complete.json` identifies its immutable attempt directory and output checksums. The artifact verifier checks all six fits and the archived historical exports.
