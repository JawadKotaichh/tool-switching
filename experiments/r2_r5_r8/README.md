# R2, R5 and R8 tooling

This package prepares the external test set (R2), measures runs with three repetitions (R5) and compares the four fixed configurations (R8). It has not been used for any experiment. See the [implementation report](IMPLEMENTATION_REPORT.md).

## Commands

Run from the repository root with Python 3.11 or newer, `numpy` and `psutil`.

| Command | What it does | Runs a solver |
|---|---|---|
| `prepare-external --archive PATH` | Converts and audits the public dataset | No |
| `verify-external` | Rebuilds and checks the frozen dataset | No |
| `verify-rosters --rosters PATH` | Checks a corrected classical roster | No |
| `plan --mode MODE --rosters PATH --models PATH --output PATH` | Writes a fixed schedule and prints the hashes to approve | No |
| `run-validation --plan PATH --authorization PATH` | Runs a validation plan | Yes, needs approval |
| `select-thresholds --validation-result-index PATH --output PATH` | Chooses thresholds from complete validation results | No |
| `run-final --plan PATH --release PATH` | Runs a final or matched plan | Yes, needs approval |
| `summarize --result-index PATH --output PATH` | Writes means and comparisons | No |

Example:

```powershell
python -m experiments.r2_r5_r8 verify-external
```

Exit codes: 0 is success, 2 is an error and 3 means a required input is missing or not approved.

## How a run is measured

- Settings are in [protocol.json](protocol.json). Its hash is fixed in the code.
- Each direct run is one new process. It does its own preprocessing, routing, model loading and search.
- The clock starts before the instance is loaded. It stops after the process has ended and its result is checked.
- Three qualified repetitions give an arithmetic mean. With fewer there is no mean.
- A limit is a real result and is never retried. Only host faults are retried, up to three attempts in total. All attempts are kept.
- Wrong evidence blocks the whole campaign.
- Matched mode shares one fresh starting point between the final searches of one repetition. It is a diagnostic and is never mixed with direct results.

| Outcome | Charged time (W wall, P preprocessing, F final, O the rest) |
|---|---|
| Proved | W |
| No solution after preprocessing, or a preprocessing limit | O + max(P, 120) |
| Final search limit | O + P + max(F, final cap) |

## The four configurations

| ID | Final PI | Threshold |
|---|---|---|
| `r8:A` | Published | 4 |
| `r8:B/<policy>` | Learned | 4 |
| `r8:C` | Published | Chosen on validation for the published policy |
| `r8:D/<policy>` | Same learned model as B | Chosen on validation for that policy |

PE and all other settings are the same in all four. The solver is this repository's reimplementation. Agreement with the original authors' program has not been established.

## Input files a person must supply

Nothing here creates these files. Hashes tie an approval to exact inputs. They are not a signature.

- **Roster**: `schema_version` 1, `kind` `classical_partition`, `approval` (`approved_by`, `approved_on`, `statement`) and `instances`. Each instance has `instance_id`, `canonical_sha256`, `n_jobs`, `n_tools`, `capacity`, `role`, `group_id` and `cohort`. Roles are `train`, `validation`, `development` and `classical_final_test`. Copy `group_id` from [structure_groups.csv](../../data/external/hadj_salem_2025_v3/structure_groups.csv).
- **Models**: `schema_version` 1, `kind` `frozen_models` and `models`. Each model has `policy`, `method`, `seed`, `path`, `sha256`, `feature_schema_sha256` and `training` (`dataset_sha256`, `roster_sha256`, `provenance`). Final plans also need `threshold_selection` (`path`, `sha256`, `result_index`).
- **Authorization or release**: `kind` `validation_authorization` or `final_release`, `test_only` false, `scope` equal to the plan mode, `approval`, `approval_artifact`, `worker`, `rosters` and `models` (each a `path` and `sha256`), and every hash listed in [release.py](release.py). A release also needs `completed_phases` with a report for Phases 2, 3 and 4.

## Build and test

The build needs CMake, a C++17 compiler and Python 3.11. Use a folder outside the repository.

```powershell
cmake -S . -B ../ssp-build -DCMAKE_BUILD_TYPE=Release
```

```powershell
cmake --build ../ssp-build --config Release --parallel 2
```

```powershell
ctest --test-dir ../ssp-build -C Release --output-on-failure --timeout 30 -R "^ssp_r2_r5_r8_.*tests$"
```

```powershell
python -m unittest discover -s experiments/r2_r5_r8/tests -p "test_*.py" -v
```

The Python tests use mock workers. To add the small native checks, set `SSP_R2_R5_R8_TEST_WORKER` to the built `ssp_r2_r5_r8_cbb` file. They start at most 24 short processes on handmade inputs.
