# Phase 3: training-loss experiment

This package trains the C3 MLP with five losses and times the results in the exact solver. The rules are in [PLAN.md](PLAN.md). [PLAN_ADDENDUM.md](PLAN_ADDENDUM.md) changes the solver memory to 2 GiB and wins where the two differ.

## Requirements

- Python 3.13 in `.venv` with `numpy`, `scipy`, `scikit-learn`, `joblib`, `psutil`, `matplotlib`, `cmake`, `ninja` and the CPU build of `torch`
- A C++17 compiler. On Windows, MSYS2 UCRT64 GCC, with `C:\msys64\ucrt64\bin` first in `PATH` for every command
- 2.5 GiB of free memory while timing and 20 GB of free disk space

The build is in `%USERPROFILE%\ssp-build-phase3`. Set `SSP_PHASE3_BUILD` to use another folder.

```powershell
cmake -S . -B $env:USERPROFILE\ssp-build-phase3 -G Ninja -DCMAKE_BUILD_TYPE=Release
```

```powershell
cmake --build $env:USERPROFILE\ssp-build-phase3 --config Release --parallel 6
```

## Commands

Run from the repository root, in this order. Every command starts with `python -m experiments.phase3_loss_v1 --root results/phase3_loss_v1`.

1. `init`, `draft-roster`, `authorize --item roster`
2. The test suites, then `preflight`
3. `derive-scales`, `plan-fits --stage 1`, `train --stage 1`, `offline --stage 1`, `plan-timing --stage 1`, `authorize --item stage1`
4. `evaluate --stage 1`, `select-coefficients`
5. `plan-fits --stage 2`, `train --stage 2`, `offline --stage 2`, `plan-timing --stage 2`, `authorize --item stage2`, `evaluate --stage 2`
6. `verify`, `report`

Test suites, one command each, with the names in `preflight.py`:

```powershell
python -m experiments.phase3_loss_v1.preflight --suite phase3
```

A finished command only checks its files when it is called again. A stopped `train` or `evaluate` continues where it stopped. Exit codes: 0 is success, 2 is an error, 3 means a missing or unapproved input.

## Engineering choices

None of these changes the method.

- `preflight` itself starts no solver on real instances. It reads the saved results of the test suites and refuses them if the code or the build changed since.
- The 600 seconds of a fit cover its whole process: loading, training, export and export check.
- A fit counts as stopped from outside when its process left no result file.
- The extra values in the epoch log are computed without gradients. A test shows that M0 gives the same weights, bit for bit, as the old trainer.
- `BudgetCampaign` extends R5's campaign class from outside. It adds the 48-hour check, the wait for memory and a progress file. R5's order, limits, retries and checks are used as they are.
- When the next run no longer fits into the 48 hours, the stage stops there. Shorter runs later in the order are not pulled forward.
- A coefficient factor of 1 uses the base coefficient itself.
- Offline tables hold one row per state. Scores and probabilities are in the `-scores.npz` file beside each table, at the row's `offset`.
- Roster cohorts are the instance families.
