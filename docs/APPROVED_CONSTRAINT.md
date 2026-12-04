# Approved computational constraint

**Instructor approval confirmed.** The instructor approved the full set of computational constraints listed below, including the time limits, memory limits, and single-arm execution. Criterion 8 also evaluates how the constraints affect the results and whether the conclusion holds under a meaningful change.

The studied constraint is finite per-instance compute in a single-arm execution regime. Preprocessing has a 60 s watchdog and two 1 ms preliminary stages. Final limits are 60 s up to 15 jobs, 180 s up to 20, 300 s up to 25, and 600 s above 25. The process ceiling is 8 GiB and the memo table cap is 10,000,000 entries. Charged time floors unsuccessful attempts at their applicable limits. [Experiment protocol](EXPERIMENTAL_PROTOCOL.md)

Proofs and routing eligibility measure the resulting service limit. Above 20 jobs, only one of 31 originals reaches final search, five prove during preprocessing and 25 have no routable snapshot. The archived isolation diagnostic observed about 35% per-arm timing differences under a two-worker schedule. This supports timing isolation under the tested environment. The separate historical experiments do not provide a controlled time- or memory-budget dose–response. [Timing investigation](../results/deployment_aware_pi_v1/verification/continuation-timing/INVESTIGATION.md)
