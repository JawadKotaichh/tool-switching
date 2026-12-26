# Implementation report: R2, R5 and R8

Base commit: `100d05f599ac542e2ac3f86091a6e3dbcdbed3a4`. Checks finished on 27 December 2026.

## Status

| Area | Status |
|---|---|
| Implementation | Complete for R2, R5 and R8 |
| Software checks | Passed, see below |
| Blocked | Real validation and final runs, see below |
| Experiments | Not authorized and not performed |

This report makes no performance claim. No solver was run on any Hadj Salem instance. No label, model fit, tuning, threshold choice or release was made.

## What changed

- New: `experiments/r2_r5_r8/`, the tooling, native worker and tests
- New: `data/external/hadj_salem_2025_v3/`, the frozen dataset
- New: `results/r2_r5_r8_v1/`, a README and the check record
- Edited: one added line in the root `CMakeLists.txt` for the new build target, and one link in `experiments/README.md`

No old source, configuration, manifest, model, table or result was changed.

## R2: dataset

The official ZIP was downloaded by hand because the site blocks automatic downloads. Its size (990,495 bytes) and SHA-256 (`001afb1eb910cef6ce81c36dfd16c76fb597cd7e33190db8eb0dd86f659f2f25`) match the plan.

| Check | Result |
|---|---:|
| Set-III instances converted | 720 |
| Classical instances audited | 1,730 |
| Overlap by exact hash | 0 |
| Overlap with the same size and C | 0 |
| Overlap of reduced structure, same C | 0 |
| Overlap of reduced structure, any C | 0 |
| Distinct reduced structures | 720 |
| Nontrivial / trivial | 713 / 7 |
| C equals the largest job | 543 |
| All machines fit every job | 218 |
| Several possible values of C | 259 |
| Exact density / rounded density | 680 / 40 |

Every count in Section 2.4 of the plan matched. The converter ran again and gave identical files.

Existing data loaders read only `PI-B&B/data`, so they do not pick up the new folder. `scripts/build_reproducible_source_zip.py` packs all of `data/`, so a new source ZIP would include it.

## Checks

Windows 11 ARM64, GCC 16.2.0, CMake 4.5.1, Ninja 1.13.2, Python 3.13.14. The build was a Release build outside the repository.

| Check | Result |
|---|---|
| New Python tests (`unittest discover`) | 90 passed: 28 R2, 40 R5, 19 R8, 3 native |
| New C++ test, `ssp_r2_r5_r8_native_tests` | Passed, with at least 4 direct and matched comparisons |
| Existing CTest suites | 6 of 6 passed |
| `router/tests/test_router.py`, `test_router_finalization.py` | 16 passed |
| `PI-B&B/tests/test_data.py` | 7 passed, 2 skipped |
| `test_continuation.py` | 7 passed |
| `prepare-external`, `verify-external` | Passed |
| `scripts/verification/verify_artifacts.py` | Passed |

A clean clone was also built and tested on Ubuntu ARM64 with GCC 15.2.0 and Python 3.14.4. All 7 CTest suites passed. Of the 90 new Python tests, 89 passed and 1 was skipped, because it needs the original ZIP. The continuation tests, `verify_artifacts.py` and `rebuild_tables.py` also passed.

The two skips on Windows are the known ones in `tests/TEST_STATUS.md`: the raw benchmark download and the PI command-line test. No regression was found.

Learned final PI ran with the audited seed-42 MLP and XGBoost exports, from a deliberately weak starting solution on a five-job fixture. Both files matched their expected hashes.

## Blocked until later input

1. **Corrected classical roster.** None exists. The old rosters are refused and were not repaired.
2. **Frozen models** for the real comparison. None is chosen by default.
3. **Threshold selection.** It needs an authorized validation run.
4. **Release.** It needs Phases 2 to 4 and a human approval.

## Please review

1. **The 1 ms short stages can end with no solution.** One run of the two-job test, on its first try, was not proved. Six repeats were. A separate check showed that when the short stage expires before the first candidate, the existing router reports `NO_VERIFIED_PREPROCESS_INCUMBENT`. This is the likely cause, but the first run did not record its status. Under the agreed rules such a run is charged at least 120 seconds and is not retried. I kept the agreed values. The native tests use 20 ms.
2. **More than 24 native starts in total.** Each run of the native test starts 15 processes and stops at 24. It ran three times on Windows and once on Linux, and six traces were run by hand. That is 66 starts of the new worker, all on handmade fixtures and each far below 3 seconds.
3. **Two existing suites read catalog files.** `ssp_pe_tests` solves three small catalog instances and `ssp_tests` loads two. The plan names both suites as allowed, so they were run. None of the new checks uses a catalog instance in a solver.

## Known limits

- The solver is this repository's reimplementation. Agreement with the original authors' program has not been established.
- The new worker was tested on ARM64 only, with small memory limits. The full 8 GiB limit was not tested.
- The direct and matched comparison needs a short stage that leaves work for the final search. The test tries many lengths and prints how many comparisons it made. It made at least 4 in all 30 repeats on Windows and Ubuntu, but it could print 0 on another machine.
- Real time and memory limits were tested with mock workers and one sleeping dummy process, not with long searches.
- Any change to the package code or build changes the campaign identity. A stopped campaign then cannot continue.
- Hashes tie an approval to exact inputs. They do not prove who approved.
