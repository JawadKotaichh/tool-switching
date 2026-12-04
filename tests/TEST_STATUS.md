# Automated test report

The Windows Release build used MSYS2 UCRT64 GCC 16.2.0, CMake 4.4.5 and Ninja. All six CTest suites passed.

| Suite | Checks |
|---|---|
| ssp_tests | Core solver, KTNS and existing legacy algorithm fixtures |
| ssp_depth1_tests | Teacher decisions, ties, overflow and immutable captured context |
| ssp_pi_depth1_online_tests | Online teacher and solver-state fixtures |
| ssp_pe_tests | Optimized PE solver, bounds and feature semantics |
| ssp_router_stage_tests | Certified preprocessing, exact routes and model ordering |
| ssp_router_hgs_tests | HGS and incumbent contract |

The seven continuation Python tests passed. The final MLP and XGBoost each passed independent Python versus C++ checks on four deterministic states and native synthetic tie checks.

## Targeted Python runs

Both runs cover [normalized data](../PI-B%26B/tests/test_data.py) and the [router](../router/tests/test_router.py).

| Windows setup | Result | Skipped tests |
|---|---|---|
| Out-of-tree router worker supplied via `SSP_ROUTER_TEST_WORKER` | 16 passed, 2 skipped, 20 subtests passed | Full raw benchmark acquisition and the PI CLI smoke test |
| Clean clone with the native binaries available at the test entry points | 17 passed, 1 skipped, 20 subtests passed | Full raw benchmark acquisition |

The PI CLI smoke test detects `PI-B&B/build/ssp_solver.exe` independently of the router worker. That executable was available at the expected path in the clean clone, so the test ran and passed. A targeted rerun with skip reasons enabled reproduced both totals. [Clean-clone report](../docs/CLEAN_CLONE_VERIFICATION.md)

The Windows compiler reports pre-existing vector inlining and initializer warnings in the legacy branch/lookahead sources. The present checks did not establish runtime failures from those warnings. The larger historical suite has distinct known fixture/environment-dependent outcomes and archived sanitizer records. [Historical test report](../docs/solver_remediation/TEST_RESULTS.md) · [Clean clone](../docs/CLEAN_CLONE_VERIFICATION.md)
