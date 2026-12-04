# Experiment progress

| Phase | State | Evidence |
| --- | --- | --- |
| 0 | Completed | Audited the canonical sources, original identities, historical models and protected benchmark rosters. |
| 1 | Collection implementation verified | Built the isolated native collector and staged scheduler. Canonical regression checks passed before and after. The subsequent evaluation and reporting checks are recorded below. |
| 2 | Passed | Completed the readiness suite and froze the numerical collection limits. |
| 3 | Completed | The optimized dataset contains 41,000 accepted training vectors and 3,635 accepted validation vectors. The validation target was 4,200. |
| 4 | Completed | MLP and XGBoost trained with seeds 42, 43 and 44. All six passed native export verification and extrapolation checks. |
| 5 | Completed | Matched evaluation finished on all 102 validation originals. The preregistered rule selected threshold 1 for C0, C2, C3 and C4, and Always PI for C1. |
| 6 | Stopped by user | All 170 primary originals, 35 native parity executions, and ten timing corrections are committed. Repeats stopped at 860 of 912. All 52 remaining runs are on the fresh holdout. Seed 43 and 44 solver replays remain pending. |
| 7 | Submission artifacts verified | The [final report](../../paper/main.pdf), figure, corrected comparison tables and [verification record](../../docs/CLEAN_CLONE_VERIFICATION.md) are included. The [checkpoint](REPORT_AT_CONTINUATION_STOP.md) records the remaining 52 fresh repeat arms and deferred seed-43/44 solver replays. |

The current continuation log and its resumable operation state are in `run_ledger.json`. The [timing investigation](verification/continuation-timing/INVESTIGATION.md) documents the correction rules and concurrency qualification. The collection log is recorded as `optimized-collection`. The initial collection log remains in `verification/full-collection.log`. Revised original-level records and raw streams are persisted under `dataset/deployment_aware_optimized/`. The original campaign and its preserved artifacts are under `dataset/deployment_aware/`.

The full training discovery inventory (`verification/full-training-discovery-supply.json`, historical file outside this package) records 232 preprocessing proofs and 436 routable snapshots. Among the routable snapshots, 242 would have taken PE and 194 would have taken PI at threshold 4. The other 132 originals did not yield a routable snapshot, including 36 with no verified preprocessing incumbent and 96 censored in preprocessing. The discovery inventory exceeds the requested counts in every bucket before candidate-level censoring and final selection.

