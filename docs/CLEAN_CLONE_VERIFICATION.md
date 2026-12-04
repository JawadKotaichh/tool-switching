# Clean-clone verification

Verified on 2 December 2026 using an independent checkout and fresh native build output.

| Verification | Result |
|---|---|
| Dependencies | Installed the reviewer requirements into a new Python 3.13 environment. `pip check` passed. The host used NumPy 2.5.5, psutil 7.2.2, pytest 9.2.0, and ReportLab 4.5.1. Framework parity used the installed experimental runtime, including PyTorch 2.12.0+cpu and XGBoost 3.4.1. |
| C++17 compilation and CTest | Fresh CMake 4.4.5 / Ninja / GCC 16.2.0 Release build completed all 67 build steps. Six CTest entries passed, covering PI, PE, online teachers, C-B&B stages and HGS. |
| Python tests | Seven continuation tests passed. Targeted data and router suites completed 17 passes, 20 successful subtests, and one skip after exposing fresh native binaries at their test entry points. The skipped test requires a full upstream raw benchmark checkout. The PI CLI smoke test ran because `ssp_solver.exe` was available at its expected path. A run that supplies only the out-of-tree router worker skips that additional test. [Both runs and skip reasons](../tests/TEST_STATUS.md#targeted-python-runs). Normalized benchmark hashes were checked separately. |
| Final model loading and checks | Both seed-42 policies matched independent Python features, scores and actions on four fixed states each. Native synthetic ties passed. Artifacts of all six fits and the historical MLP/XGBoost sets matched their manifests. |
| Data and provenance | Verified distributed source and evidence files, 1,730 normalized benchmarks and 52,307 indexed archive members, including 44,635 complete deployment groups. The materialized array digest matched. |
| Archived results | Reconstructed measured arms, policy routing and corrected charged times. All 55 comparison rows agreed within an absolute tolerance of 0.000001 on reported numeric fields, with exact proof counts and gains/losses. Regenerated the figure. |
| Reviewer cases | datA10 returned the archived verified objective 8 under the three selected policies. datB4 showed the published threshold-4 PE timeout and objective 18 from both PI policies at threshold 1. |
| Manuscript | Tectonic 0.17 compiled the checked-out manuscript. After the manuscript update, all 23 pages of the rebuilt submission PDF were rendered and inspected, including the result tables, effect figure and references. |

The independent clean-checkout verification ran successfully. The recorded checks cover native solver builds, fixtures, model parity, and reconstruction of the 55 comparison rows from archived measurements. The project team reports that it also completed the full reproduction workflow successfully, including a fresh timed E11 rerun. The archived-result reproduction succeeded and was fully verified. All 55 primary comparison rows matched within the stated numerical tolerance, with exact proof counts and proof transitions. A separate checkout of the Yanasse revision also regenerated its subgroup CSV byte for byte. The retained records listed here verify the independent clean-checkout checks and archived reconstruction. The team's fresh timed rerun is recorded as a team report. Model training, data generation, remaining repeat arms and alternate-seed solver evaluations were outside this verification.

Fresh reproduction commands and platform notes are in [README](../README.md) and [Reproducibility](REPRODUCIBILITY.md).
