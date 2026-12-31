# Phase 4: learned branching on hard literature instances

A fixed test of three branching policies (classical, old MLP, M3) under two route rules on 130 literature instances.
Six configurations, 1200 s in total per instance, one run each, one worker. [SPEC.md](SPEC.md) holds the full protocol and
[protocol.json](protocol.json) the constants. The solver is the unchanged R5 worker. Nothing is trained or tuned here.

| | Classical | Old MLP | M3 |
|---|---|---|---|
| Published route | C1 | C2 | C3 |
| Always PI | C4 | C5 | C6 |

Preprocessing runs once per instance. Its time is charged to all six configurations.

## Commands

Run from the repository root with the project's Python.

```bash
python -m experiments.phase4_hard_literature_v1.run preflight
python -m experiments.phase4_hard_literature_v1.run run
python -m experiments.phase4_hard_literature_v1.run status
python -m experiments.phase4_hard_literature_v1.run stop --mode after-arm
python -m experiments.phase4_hard_literature_v1.run resume
python -m experiments.phase4_hard_literature_v1.run verify
python -m experiments.phase4_hard_literature_v1.run report
```

Stop modes: `after-arm`, `after-instance`, `immediate`. The first Ctrl+C means `after-arm`, the second `immediate`.
Exit codes: 0 done, 2 wrong usage, 3 stopped or partial, 4 blocked.

`SSP_PHASE4_BUILD` names the folder with the built worker. The default is `ssp-build-phase3` in the home folder.

## Results

`results/phase4_hard_literature_v1/`

- `manifest/`: frozen roster, order, models, hashes and environment
- `preflight/`: test output and the launch decision
- `instances/<id>/<preprocess or C1..C6>/`: every attempt, and `complete.json` for the counted one
- `campaign/`: progress, events, lock
- `summary/`: tables and plots, always rebuilt from the instance folders

After a crash or restart, `resume` checks every hash and repeats only the run that was cut off. A search cannot continue from the middle.

## Files

- `manifest.py`: roster, models, earlier contact with the instances, frozen inputs
- `adapter.py`: one timed solver process and the shared 1200 s budget
- `journal.py`: safe writing and checked results
- `run.py`: schedule and commands
- `analyze.py`: tables, plots, checks and report
