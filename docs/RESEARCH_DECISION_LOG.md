# Research decision log

1. Depth-1 continuation counts exposed lower-node alternative decisions. Standalone replay showed the gain could survive native scored branching in PI. The 79.68% teacher agreement baseline leaves headroom, while complete solver costs decide whether it matters.
2. Standalone PE experiments found native scoring overhead and no aggregate speedup. The combined study kept published PE and treated the original dual-learned run as historical evidence.
3. Preprocessing removes much of the initial tree and routing bypasses PI for many standalone winners. The project collected post-preprocessing states independently of the published route and then chose the threshold on validation.
4. The joint C3 policy improves the published-threshold E11 baseline. Same-threshold comparison identifies the deciding proof as a routing effect. Fresh holdout, equal-threshold pooled results and repeated E11 timings weaken a broad speed claim.
5. The evidence supports published C-B&B with validation tuning as the general reference. Consider learned PI on similar workloads when the relevant budgets and proof outcomes can be checked. Preserve published PE and report censored outcomes.

Sources are the [historical transfer investigation](../experiments/historical_results/REPORT.md), [original experiment decisions](../results/deployment_aware_pi_v1/DECISIONS.md), and [corrected comparisons](../paper/tables/archived-comparisons.csv).
