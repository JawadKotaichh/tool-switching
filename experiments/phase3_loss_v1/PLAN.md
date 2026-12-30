# Phase 3: training-loss experiment. Full instructions for Claude

Project: Learning to Branch for the Job Sequencing and Tool Switching Problem (SSP)
Repository: https://github.com/JawadKotaichh/tool-switching
Starting commit: `5e678f9443064c067a7072ea87125467d1337cb3`, or a later commit that only adds this file
Plan version: 2.2. It replaces all earlier versions completely.

I am the project owner. You implement and run this plan. You do not redesign it.

---

## 1. How to work

### 1.1 Goal

Find out whether changing only the MLP training loss improves the learned PI branching policy and the exact solver. Data, teacher, model shape and solver stay fixed. This is validation research. It is not a final performance claim.

### 1.2 Phases

Run all phases in this order, from start to finish, without waiting for me. I will be asleep.

| Phase | Work | Done when |
|---|---|---|
| 3A | Check the inputs, make the clean roster | R5's checker accepts the roster |
| 3B | Install tools, write the package, pass all tests and the preflight | All gates in section 9.5 pass |
| 3C | Train 13 models (seed 42), offline metrics, freeze and authorize the Stage 1 timing plan | Section 8 conditions hold |
| 3D | Stage 1 timing, choose the two coefficients | All 4,590 runs are complete and both choices are saved |
| 3E | Train 10 models (seeds 43 and 44), offline metrics, freeze and authorize the Stage 2 plan, Stage 2 timing | All 9,486 runs are complete |
| 3F | Verify everything and write the report | The report exists and every number is checked |

**Do everything.** Do not skip, shorten, sample or simulate any fit, run, test, metric or report section. Do not end with a plan, a skeleton or a summary of work still to do.

**Do not ask me questions and do not wait for a reply.** This plan already holds my decisions. Section 1.5 says what to do when something goes wrong. After each phase, write one short status line and continue at once. When you start a long command in the background, continue as soon as it finishes. If other work is possible meanwhile and is not heavy, do it, but never during timing.

Keep `results/phase3_loss_v1/task_status.json` up to date with, per phase: `PENDING`, `IN_PROGRESS`, `PASSED`, `BLOCKED` or `INCOMPLETE`, UTC time, reason and output paths. If you are a new session, read that file first and continue at the first phase that has not passed.

### 1.3 Rules

- Follow this plan exactly. If something is unclear, use the choice that changes the method least, and list it in the report under "Decisions made without the owner". Never make a new research decision. If one is needed, follow section 1.5.
- Normal engineering choices are yours if they do not change the method or the numbers. Write them in the package README.
- A failed check stops the work that depends on it. Never weaken a check, change a setting or drop data to get past it.
- Never invent a result, an approval or a missing value.
- Keep and report bad results as clearly as good ones.
- Do not edit `experiments/r2_r5_r8`, solver code, old results, old labels, old models or paper files. Write only in `experiments/phase3_loss_v1/`, `results/phase3_loss_v1/`, `.venv/` and a build folder outside the repository.
- Do not commit or push unless I ask. No commit, branch switch or source change while a timing stage is unfinished.
- Do not add any AI name as author or co-author anywhere.
- Run long commands in the background with the tool made for that, so they are not tied to one reply. Keep the PC awake during the whole job if you have a tool for it.

### 1.4 Not allowed

- XGBoost, new features, new model shapes, new labels, new instances, or a new teacher.
- Changes to PE, PI pruning, preprocessing, bounds, tie-breaking, memo or exactness logic.
- Tuning anything except the two coefficients in section 5.
- Any threshold sweep. Only the two fixed routing settings in section 7 are used.
- Any solver run on the Hadj Salem dataset or on the old test cohorts (`frozen_e11`, `cross_size`, `fresh_holdout`, `independent_holdout`).
- Iterative training, releasing a model, or starting another phase.

### 1.5 When something goes wrong

Use these rules in place of asking me. Record every use in the report.

| Problem | What to do |
|---|---|
| A bug in your new code or a failing new test | Fix the code and run the tests again. Never change a test only to make it pass |
| An install or build error | Fix it with the allowed tools in section 9.2. No other sources |
| An existing test fails | Find the cause. If it is a missing tool or setup, fix that. If R5 or solver code is really broken, treat the gate as failed |
| A fit is stopped from outside (sleep, restart, killed process) | Delete nothing. Mark the attempt as interrupted and run the same fit again once, with the same settings |
| A fit fails by itself (`NaN`, exception, 600 s limit, export check) | No retry. Mark it failed and continue with all other models |
| A failed fit is one of the ten coefficient trials | No choice for that family, so its Stage 2 models are not trained. All other families continue in full |
| A failed fit is any other model | Leave that model out of timing. Everything else continues in full |
| Preprocessing fails in a coefficient trial | Use the fixed rule in section 5.3 |
| Timing is interrupted | Continue the same campaign in the same order |
| R5 blocks a timing campaign | Do not start a replacement campaign and do not get around the block. Find the cause, keep all evidence, go to Phase 3F |
| Not enough memory for the 8 GiB worker | Wait and try again every 10 minutes, for up to 2 hours. Close only programs you started |
| A preflight gate still fails after real attempts to fix setup problems | Do not train or time. Go to Phase 3F |
| The 48 hours end | Stop running. Go to Phase 3F |

When models are left out, freeze the timing plan with the models that exist and change the expected counts to match. Show both the planned and actual counts in the report. Phase 3F always runs, whatever happened before.

---

## 2. Decisions I have made

| # | Topic | Decision |
|---|---|---|
| 1 | Model | The existing C3 MLP only |
| 2 | Losses | M0 original, M1 absolute regret, M2 relative regret, M3 = M0 + absolute, M4 = M0 + relative |
| 3 | Overlap | Remove 24 training originals that share a structure with validation. Keep all 102 validation originals |
| 4 | Old test cohorts | Retired. They were already seen. They are never run, used for selection, or called independent. Structure overlap with them is allowed but must be reported |
| 5 | Final test | Hadj Salem stays untouched. It has no structure in common with the train or validation data |
| 6 | Main timing | Routing `always_pi`, so every instance not solved in preprocessing uses the policy being tested |
| 7 | Second timing | Routing threshold 4, the published setting, for the final models only |
| 8 | Coefficients | Chosen at seed 42 only, on main timing only, 5 trials for each combined loss |
| 9 | Seeds | 42, 43, 44 |
| 10 | Budget | At most 23 fits, 600 s per fit, 48 hours of active run time |
| 11 | Clock | Starts at the first real training fit. Coding and tests do not count |
| 12 | Old snapshots | The preprocessing snapshots of the training originals are not in the repository. Use the label archives and the hashed cache instead (section 3.3) |

Why decision 6: in the old validation records, 34 of 102 instances were solved in preprocessing. At threshold 4, 44 went to PE and only 24 reached PI. One instance, `Crama__Tabela1__s2n006`, took about 60 of the 70 seconds of classical PI time in those 24. With `always_pi`, 68 instances reach the policy. A few 15-job instances still take most of the time, so section 7.6 asks for a check on this.

---

## 3. Data

### 3.1 Frozen files

Check these SHA-256 values before anything else. Paths are under `results/deployment_aware_pi_v1/`.

| File | SHA-256 |
|---|---|
| `dataset/deployment_aware_optimized/manifest.json` | `d8474ac2f2b98eb0b38e4c7760d9bcadf81a6692b9bf66a2805cdd42639d2cf9` |
| `manifests/rosters-v1.json` | `0f7894a964e2030251964e14d8eca8beb9cb861f78987ac2745e1464bf396d34` |
| `configs/collection-optimized-frozen.json` | `5236b542b0b632cb7fd8131a06a43179c17cd12e8fe212a14179982b70662980` |
| `manifests/audit-v1.json` | `1c343699c730214b7511d98b28af63f202e902ab304b0d1e8f748aad1941d35a` |
| `dataset/deployment_aware_optimized/verified-training-input/features-and-costs.npz` | the `arrays_sha256` value in `metadata.json` beside it |

Old MLP models, for comparison only, under `models/deployment_aware/mlp/`:

| ID | File | SHA-256 |
|---|---|---|
| `hist42` | `seed_42/attempt-1796069117466358400/models/mlp.sspmodel` | `ca6d1b8c64a323b662585276634c4c144d76854d4d934a59682273df703c549d` |
| `hist43` | `seed_43/attempt-1796069142491333700/models/mlp.sspmodel` | `86b7180e47eb6d8e2a3ab170d0acc2e84b7f212392addfb9ca4a3196edbf5510` |
| `hist44` | `seed_44/attempt-1796069161497171900/models/mlp.sspmodel` | `5a3eb323b66d2dee8848d1a1754f74b97084ca9032817c3b100d4cddac5dd437` |

Also check each model against the `complete.json` in its seed folder. Do not refit, replace or warm-start from these models. They were trained on the full 41,000 states, including the 24 removed originals, so they had an advantage on validation. **M0 is the fair control.** Say this wherever they are compared.

### 3.2 Clean roster

The frozen data has 800 training originals (432 with labels, 41,000 states) and 102 validation originals (68 with labels, 3,635 states). R5 refuses it, because some instances in both roles have the same job-tool structure and differ only in capacity (`group_id` in `data/external/hadj_salem_2025_v3/structure_groups.csv`).

Remove exactly these 24 training originals and nothing else:

```
Catanzaro__Tabela1__datA3
Catanzaro__Tabela2__datA1
Catanzaro__Tabela2__datA2
Catanzaro__Tabela2__datA5
Catanzaro__Tabela2__datA6
Catanzaro__Tabela3__datA2
Catanzaro__Tabela3__datA5
Catanzaro__Tabela3__datB7
Catanzaro__Tabela4__datA5
Crama__Tabela1__s1n009
Crama__Tabela2__s1n003
Crama__Tabela2__s1n009
Crama__Tabela2__s2n006
Crama__Tabela2__s2n010
Crama__Tabela3__s1n006
Crama__Tabela3__s1n007
Crama__Tabela3__s2n006
Crama__Tabela3__s2n009
Crama__Tabela3__s2n010
Crama__Tabela4__s1n003
Crama__Tabela4__s1n007
Crama__Tabela4__s2n006
Crama__Tabela4__s2n009
Crama__Tabela4__s2n010
```

SHA-256 of this list, sorted, joined with `\n`, no final newline: `f41b25759765d7fd784feabfdaaad4295d1b27d3e57e41096523ec533ada80ca`.

Compute the list again from the files. It must be identical. The clean data must have:

| | Train | Validation |
|---|---|---|
| Originals | 776 | 102 |
| Originals with labels | 422 | 68 |
| States | 39,928 | 3,635 |
| Candidate rows | 227,431 | 20,041 |

Training states by remaining jobs:

| 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2,888 | 4,811 | 5,831 | 5,877 | 5,869 | 4,872 | 4,882 | 3,918 | 294 | 392 | 197 | 97 |

Any difference is a blocker. Keep the original manifest order. No other filtering, sampling or weighting.

### 3.3 Label checks

- All 44,635 label files are in `data/archives/deployment-train.zip` and `data/archives/deployment-validation.zip`. Read them from the ZIPs. Do not extract them into the repository.
- Check each label's hash against the frozen manifest.
- Rebuild features and costs from the labels and require exact equality with the cached arrays, for all 44,635 states. Then remove the 24 originals.
- Check that every state has all legal candidates, integer costs of at least 1, finite features, 31 features in the frozen order, and a unique state key.
- Record that snapshot files for the training originals are missing, so their contents could not be checked again.

### 3.4 Roster file

Draft `results/phase3_loss_v1/approvals/roster.json` in the R5 format (`kind` `classical_partition`, `test_only` false; see `experiments/r2_r5_r8/README.md` and `rosters.py`). It has 878 entries, 776 `train` and 102 `validation`. Leave the `approval` fields empty at first. Run R5's own checker in memory with a test-only approval, to show that the content passes. Then follow section 8.

---

## 4. The five losses

For a state `s` with legal candidates `C(s)`:

```
Q(s,a)   = archived teacher node count, a positive integer
q_min(s) = min over a of Q(s,a)
C*(s)    = all candidates with Q(s,a) = q_min(s)
z(s,a)   = MLP score, higher is better
p(s,a)   = softmax of z over legal candidates only
d(s,a)   = Q(s,a) - q_min(s)
r(s,a)   = d(s,a) / q_min(s)

O(s) = -ln( sum over C*(s) of p(s,a) )
A(s) = sum over C(s) of p(s,a) * d(s,a)
R(s) = sum over C(s) of p(s,a) * r(s,a)
```

| Family | Loss per state |
|---|---|
| M0 | `O` |
| M1 | `A` |
| M2 | `R` |
| M3 | `O + lambda_A * A` |
| M4 | `O + lambda_R * R` |

- Compute `O` as the original code does: masked `logsumexp` over all legal candidates minus masked `logsumexp` over the optimal ones. Natural logs, float64.
- Compute `d` in integers, then convert to float64.
- No epsilon, `+1`, log, clipping, normalization or weighting of any kind.
- Every state has equal weight. Batch loss is the mean over states. Epoch loss is the state-weighted mean, including the short last batch.
- All tied optimal candidates count as optimal.
- Padded slots give zero probability, zero regret and zero gradient. Avoid `0 * NaN`.
- A state where all candidates are optimal has zero loss and zero gradient.
- Lambda is a fixed number, never trained.
- Inference does not change: highest score wins, with the existing tie-breaking.

---

## 5. Coefficients

### 5.1 Scales

Compute once, on the 39,928 clean training states only, with `m` = legal candidates and `k` = optimal candidates:

```
O_uniform(s) = ln(m/k)
A_uniform(s) = (1/m) * sum of d(s,a)
R_uniform(s) = A_uniform(s) / q_min(s)

O_bar, A_bar, R_bar = means over the 39,928 states
lambda_A0 = O_bar / A_bar
lambda_R0 = O_bar / R_bar
```

Use manifest order, float64 and `math.fsum`. All values must be positive and finite, or stop. Save full precision.

### 5.2 Trials

| Trial | M3 coefficient | M4 coefficient |
|---|---|---|
| `k0` | `0.01 * lambda_A0` | `0.01 * lambda_R0` |
| `k1` | `0.1 * lambda_A0` | `0.1 * lambda_R0` |
| `k2` | `lambda_A0` | `lambda_R0` |
| `k3` | `10 * lambda_A0` | `10 * lambda_R0` |
| `k4` | `100 * lambda_A0` | `100 * lambda_R0` |

No other values. Train and time all ten, even when one looks poor.

### 5.3 Choice

For M3 and M4 separately, using only complete seed-42 runs with `always_pi` routing:

1. Highest number of verified proofs over 102 instances × 3 repetitions.
2. If tied, lowest sum of the 102 mean charged times, at full precision.
3. If still tied, the smaller coefficient.

Do not use offline metrics, raw time, other seeds, threshold-4 runs or rounding. Every run of all five trials must be complete, or there is no choice for that family. Finish and save the choices before Phase 3E starts. If the winner is `k0` or `k4`, report it. Do not extend the grid.

**Fixed rule for preprocessing failures.** Preprocessing is the same for every model, so a failed preprocessing run says nothing about the loss. Yet it loses a proof and adds a charge of at least 120 s. If a run of any of the ten trials ends as `NO_VERIFIED_PREPROCESS_INCUMBENT`, `PREPROCESS_TIME_LIMIT` or `PREPROCESS_MEMORY_LIMIT`:

1. Leave that instance out of the choice for all ten trials, in all three repetitions. Leave it out of nothing else.
2. Save the winner both with and without the affected instances, and report both.
3. Continue with the winner from step 1.
4. If more than 5 instances are affected, preprocessing is not reliable. Make no choice for M3 and M4. Continue Stage 2 with M0, M1 and M2.

---

## 6. Training

Follow the existing code in `PI-B&B/scripts/run_pi_depth1_students_v1.py` (`train_mlp`, `portable_model`, `compare_native`) and `results/deployment_aware_pi_v1/train.py`. Read them. Do not run the old training driver, because it writes to old folders.

| Setting | Value |
|---|---|
| Network | Linear(31,64), ReLU, Linear(64,32), ReLU, Linear(32,1), default PyTorch initialization |
| Precision | float64, CPU |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001, other defaults unchanged |
| Batch | 128 states, keep the last short batch |
| Epochs | At most 100, patience 10 |
| Checkpoint | Lowest finite validation value of that model's own loss. On an exact tie keep the earliest |
| Scaler | One `StandardScaler`, fitted on the clean training candidate rows only, shared by all 23 fits |
| Seeds | Python, NumPy and PyTorch set to the fit seed. A separate `torch.Generator` with the same seed makes the epoch order |
| Process | New Python process per fit, one at a time, 1 thread, deterministic algorithms on |
| Limit | 600 s per fit. Retry only as section 1.5 allows |

- The same seed must give the same starting weights and the same batch order for every loss.
- Log for every epoch: total loss, `O`, `A`, `R`, mean and maximum gradient norm, and any non-finite value. Logging must not change the training.
- No gradient clipping, no scheduler, no warm start.
- Export with the existing `.sspmodel` format. Check it with the existing native `student_validate` comparison: scores within `1e-9` and the same chosen job. This only scores saved states. It is not a search.
- `NaN`, an exception, a timeout or a failed export check fails that fit. Follow section 1.5. Do not change settings to rescue it.
- Known fact: the old seed-42 model stopped at epoch 1 as its best epoch. Report the best epoch of every fit. Do not change the recipe because of it.

### 6.1 The 23 fits

R5 accepts lower-case names only, so use these IDs everywhere.

| Stage | Order | IDs | Fits |
|---|---|---|---|
| 1 | 1–3 | `m0-s42`, `m1-s42`, `m2-s42` | 3 |
| 1 | 4–8 | `m3-s42-k0` to `m3-s42-k4` | 5 |
| 1 | 9–13 | `m4-s42-k0` to `m4-s42-k4` | 5 |
| 2 | 14–18 | `m0-s43`, `m1-s43`, `m2-s43`, `m3-s43`, `m4-s43` | 5 |
| 2 | 19–23 | `m0-s44`, `m1-s44`, `m2-s44`, `m3-s44`, `m4-s44` | 5 |

Stage 2 uses the coefficients chosen in Stage 1. The winning seed-42 models and their runs are reused, never refitted or run again.

---

## 7. Solver timing

### 7.1 Configurations

Each configuration is a policy plus a routing setting, for example `m0-s42@always_pi` or `classical@4`. The policy `classical` is PI without a model.

- `always_pi`: every instance not solved in preprocessing goes to PI.
- `4`: with gap = UB − (tools − capacity), PE if gap ≤ 4, otherwise PI.

| Stage | Routing | Policies | Configurations | Runs (× 102 × 3) |
|---|---|---|---|---|
| 1 | `always_pi` | `classical`, `hist42`, the 13 Stage 1 models | 15 | 4,590 |
| 2 | `always_pi` | `hist43`, `hist44`, the 10 Stage 2 models | 12 | 3,672 |
| 2 | `4` | `classical`, `hist42`, `hist43`, `hist44`, `m0`/`m1`/`m2` at seed 42, the two chosen seed-42 models, the 10 Stage 2 models | 19 | 5,814 |
| Total | | | 46 | 14,076 |

Both Stage 2 rows are one timing plan with 31 configurations and 9,486 runs. No other timed runs are allowed, except R5's own retries for host faults.

Run every configuration on all 102 validation originals, including those solved in preprocessing.

### 7.2 Use the R5 code

Reuse `experiments/r2_r5_r8` without changing it. Its `run-validation` command always sweeps 11 thresholds, so do not use that command or `plans.build`. Write an adapter in the new package that:

1. loads the approved roster with `rosters.load_classical` and `rosters.check_contents`;
2. loads the model list with `configs.load_models` (each model needs policy, method `mlp`, seed, path, hash, feature schema hash, dataset hash, roster hash and provenance);
3. builds the plan with `schedule.build` in mode `validation` and exactly the configurations above;
4. checks the authorization with `release.check`;
5. rebuilds the whole plan from the approved files and requires an exact match, as `release._start` does;
6. runs `campaign.Campaign` with `campaign.default_meter`, and saves under `results/phase3_loss_v1/timing/stage1/` or `stage2/`.

R5 puts the word `validation` in its order seed. Keep R5's order as it is.

### 7.3 Fixed settings

These come from `experiments/r2_r5_r8/protocol.json` (SHA-256 `e9d970ad970bf8982be3acc1b94c70a38520b9b49ff78eed0bb0e7a4f330b38f`). Check them. Never change them.

| Setting | Value |
|---|---|
| Repetitions | 3, arithmetic mean |
| Process | One new cold process per run, one at a time |
| Preprocessing limit | 120 s |
| Final search limit | 120 s for up to 15 jobs, 360 s for 16–20, 600 s for 21–25, 1,200 s for 26 or more |
| Memory | 8 GiB for the worker, 10,000,000 memo entries |
| Short PE and PI-H stages | 0.001 s each |
| HGS | Seed 42, population 20, offspring 40, elite 10, closest 3, no-improvement 0 |
| Attempts | At most 3 per run, host faults only |
| Schedule seed | 42 |

### 7.4 Charged time

`W` = measured wall time, `P` = preprocessing, `F` = final search, `O` = the rest.

| Result | Proof | Charged time |
|---|---|---|
| Solved, with a verified witness and bound | Yes | `W` |
| No solution after preprocessing, or a preprocessing limit | No | `O + max(P, 120)` |
| Final search time or memory limit | No | `O + P + max(F, final limit)` |

A real time limit is a result and is never retried. An unexplained crash, wrong model, failed proof check or disagreement on the best objective stops the campaign. Follow section 1.5. Never drop or relabel a run. Missing counters are `null`, not zero.

### 7.5 Clock and machine

- The 48 hours count training, offline metrics and timing, from the first real fit. Save start and used time in `campaign_clock.json`. There are no pauses.
- Do not start a run if its full limit does not fit in the time left. Never shorten a limit.
- When the 48 hours end, stop and report what is missing. Do not extend the time.
- Rough estimate from old single runs on a fast PC: timing takes about 9 to 13 hours in total. This computer may be slower. After the first 100 runs, estimate the time again and record it.
- R5 keeps the computer awake only on Windows. On macOS run the job under `caffeinate -i`, on Linux under `systemd-inhibit`.
- I will leave the PC plugged in with heavy programs closed. Before each timing stage, record power state, free memory and the busiest programs. Use the same PC, build and Python environment for all timing. Run nothing else heavy during timing.
- If a stage is interrupted, continue the same campaign in the same order. Never repeat a finished run.

### 7.6 Check on dominant instances

For both coefficient choices and every main comparison, also show the result without the 1 and without the 3 instances that have the largest classical mean charged time with `always_pi`. State whether the winner or the direction changes. This is information only. It never changes the choice in section 5.3.

---

## 8. My approval in advance

R5 needs a recorded human approval for the roster and for each timing stage. I give all three in advance in the first chat message that starts this job, because I will be asleep. The approval is that message, not this file.

You may use it for `roster.json`, the Stage 1 authorization and the Stage 2 authorization, only while all of these are true:

- **Roster:** it contains exactly the 776 training and 102 validation originals from section 3.2, all counts match, and R5's checker accepts it.
- **Stage 1:** the plan contains only the Stage 1 configurations, routing, instances and repetitions in section 7.1. All section 9.5 gates pass. Every model in it passed its export check.
- **Stage 2:** the same, for the Stage 2 configurations. The coefficients come from section 5.3.
- **Both stages:** time is left in the 48 hours, and nothing outside sections 1 to 7 is included.

For each one, a separate check in the code must confirm these conditions first. Then:

1. Fill in every hash that `release.check` compares, taken from the final worker, models, plan and the same Python environment that will run the timing.
2. Save my first message, word for word, with its date, as the approval artifact.
3. Set `approved_by` to the name in my message, `approved_on` to its date, and `statement` to: "Approved in advance by the owner in chat. The conditions in PLAN.md section 8 were checked by software. The owner did not review these hashes."

If a condition is false, do not use the approval. Follow section 1.5. If something changes after an approval is written, check the conditions again and write a new one. This approval never covers the final test set, the old test cohorts, extra runs, more time or a release. If my first message contains no approval, do all work up to the first timing stage, then ask me.

The report must say that the approvals were given in advance.

---

## 9. Code

### 9.1 Files

```
experiments/phase3_loss_v1/
    PLAN.md            this file, do not edit
    README.md          commands, requirements, engineering choices
    __init__.py
    __main__.py        command line only, no work on import
    protocol.py        fixed values, configurations, budget, hashes
    preflight.py       all gates
    data.py            clean data, scaler, read only
    losses.py
    coefficients.py    scales, trials, choice
    trainer.py         one fit
    native_adapter.py  export check and R5 adapter
    campaign.py        fit and timing plans, clock, resume
    metrics.py         offline and timing summaries
    report.py
    tests/             test_*.py
results/phase3_loss_v1/
```

### 9.2 Tools

This job runs on a different computer from the one where the repository was made, from a fresh clone. First record its system, processor type, cores, memory, free disk space and Python version.

It needs:

- Python 3.13, 64-bit, matching the processor type.
- At least 12 GB of free memory while timing. R5 starts a run only when 80% of the free memory covers the full 8 GiB worker, so 10 GiB free is the hard minimum.
- At least 20 GB of free disk space.
- Git and a C++17 compiler.

If Python 3.13 or a compiler is missing, you may install it from its official source: python.org, `uv` or the system's package manager for Python; MSYS2 UCRT64 GCC on Windows, Xcode command line tools on macOS, or the system's GCC on Linux. If that needs an administrator password, do all work that does not need it, then tell me.

In `.venv`, you may install these and only these:

- From PyPI: `numpy==2.5.0`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `psutil`, `matplotlib`, `cmake`, `ninja`, and what they need.
- From `https://download.pytorch.org/whl/cpu`: `torch==2.12.0`, and what it needs. On macOS take the same version from PyPI.

If an exact version does not exist for this computer, use the nearest version in the ranges of `requirements.txt` and `requirements-models.txt`, and record it in the report.

R5 was tested on Windows ARM64 and Linux ARM64 only. On any other system its full Python and CTest suites, the native checks and the export check must pass before training. Never change R5 or solver code to make them pass. Old run times come from another computer, so never compare new times with them.

One R2 test rebuilds the external dataset from the authors' ZIP, which is not in the repository. It skips itself when the file is missing. That is expected. Do not download the file.

Build in Release mode outside the repository, as described in `experiments/r2_r5_r8/README.md`. You need the targets `ssp_paper` and `ssp_r2_r5_r8_cbb`. Use this one environment for all fits and timing.

### 9.3 Commands

Run from the repository root with the `.venv` Python. Every command starts with:

```
python -m experiments.phase3_loss_v1 --root results/phase3_loss_v1
```

| Command | Phase | What it does |
|---|---|---|
| `init` | 3A | Creates the result folder and the fixed `protocol.json` |
| `draft-roster` | 3A | Writes the clean roster without approval |
| `authorize --item roster`, `stage1` or `stage2` | 3A, 3C, 3E | Checks the section 8 conditions and records my advance approval from the saved message. Refuses if the message file is missing |
| `preflight` | 3B | Runs all gates, no solver |
| `derive-scales` | 3C | Section 5.1 and 5.2 |
| `plan-fits --stage 1` or `2` | 3C, 3E | Freezes the list of fits |
| `train --stage 1` or `2` | 3C, 3E | Trains exactly those fits |
| `offline --stage 1` or `2` | 3C, 3E | Offline metrics |
| `plan-timing --stage 1` or `2` | 3C, 3E | Freezes the timing plan and drafts the authorization |
| `evaluate --stage 1` or `2` | 3D, 3E | Runs the authorized timing plan |
| `select-coefficients` | 3D | Section 5.3 |
| `verify` | 3F | Checks all files and recomputes all numbers |
| `report` | 3F | Writes the report, also when work is incomplete |

- No option may change a seed, coefficient, threshold, limit, roster or instance list.
- Each command refuses to run if an earlier step has not passed or a hash changed.
- A finished command checks its output when called again. It does not redo it.
- Exit codes: 0 is success, 2 is an error, 3 means a missing or unapproved input.
- Write files atomically and store the SHA-256 of inputs and outputs.

### 9.4 Tests

Use small handmade fixtures and mock runs. Do not train on real data or run a timed search as a test. At least:

1. **Losses.** M0 equals the old formula. For `q = [100, 110, 1000]` and `p = [0.5, 0.25, 0.25]`: `O = -ln(0.5)`, `A = 227.5`, `R = 2.275`. Moving probability between the two bad jobs changes `A` and `R` but not `O`. Also test ties, padding, a single candidate, all-equal costs, large costs, bad costs, and gradients against finite differences.
2. **Coefficients.** Scales against a separate hand calculation, training data only, five fixed factors, proof-first choice, ties, incomplete or duplicate runs refused, the fixed rule for preprocessing failures, and no Stage 2 fit for a family without a choice.
3. **Training.** Same starting weights and batch order as the old code, training-only scaler, checkpoint and patience rules, ID, seed and 23-fit limits, export check.
4. **Data.** Wrong hash, wrong roster, wrong list of 24, wrong counts, changed order, structure overlap, old test cohorts and Hadj Salem all refused. Old folders are never written.
5. **Timing.** Exact counts 4,590 and 9,486, both routing settings, order the same as R5, one worker, charged time, limits against host faults, resume, refused authorization after any change, every section 8 condition, plans with failed models left out, clock and budget, incomplete triples refused.
6. **Report.** Works with zero, partial and full results. Every planned fit and configuration appears.

New native checks: at most 24 short solver starts in total, each at most 3 s, on fixtures only. Also run the existing R2/R5/R8 Python tests and the existing CTest suites, each with a 30 s limit. If an existing test fails, follow section 1.5.

### 9.5 Preflight gates

All must pass before Phase 3C: file hashes, label check, clean counts, approved roster, R5 checker, old models, tests, Release build, R5 protocol hash, 8 GiB worker memory available, enough disk space, and the environment saved.

---

## 10. Metrics

### 10.1 Offline

Use the archived costs only. For `classical`, the three old models and all 23 new models, on both splits, save one row per state: state ID, original, split, remaining jobs, depth (prefix length − 2), candidate costs or a reference to them, scores, probabilities, chosen job, PI job, their costs, optimal or not, absolute regret, relative regret, `D = Q(chosen) − Q(PI)`, and the probability on optimal jobs. Scores and probabilities are `null` for `classical`.

Report for each model and split:

- Share of optimal choices, and share of agreement with PI.
- Share better (`D < 0`), equal and worse (`D > 0`) than PI.
- Sum and mean absolute regret, mean relative regret, and regret reduction against PI in percent.
- Gross savings, gross losses, net savings, largest loss, mean loss, and the share of losses from the worst 1% of states (rounded up, ties by state key).
- The same for: all states, 2–9 remaining, 10–13 remaining, each remaining count, and each instance family. Always show the number of states and originals.

Training data results are resubstitution. Validation data was used to choose checkpoints. Say so. Teacher trees overlap, so summed regret is not a number of saved solver nodes.

### 10.2 Timing

Report `always_pi` and threshold 4 separately. Never mix them, and never credit a loss for a gain that comes from routing.

For each configuration: proofs out of 306, sum of the 102 mean charged times, the same for raw time, and all statuses. For each instance: three runs, mean, sample standard deviation and proof count.

For a reference `X` and a model `Y` with the same routing:

```
delta_i       = MeanCharged_X(i) - MeanCharged_Y(i)
reduction_pct = 100 * (1 - sum MeanCharged_Y / sum MeanCharged_X)
gross_savings = sum of max(delta_i, 0)
gross_losses  = sum of max(-delta_i, 0)
net_savings   = gross_savings - gross_losses
```

- Compare every model with `classical`, with M0 of the same seed, and with the old model of the same seed. M0 is the main comparison.
- Show median relative reduction, counts of better, equal and worse instances, and instances with more, equal or fewer proofs.
- Count a change as meaningful if the proof count differs, or if the time differs by at least 0.1 s and at least 1% of the reference. This is not a significance test.
- Show the share of gross savings from the top 3 instances, and the checks in section 7.6.
- Show each seed, then the mean and range of the three seeds. Only when all three are complete.
- Show preprocessing time, route, final time, nodes, and feature, inference and model-load time. Compare nodes only on runs solved by both, and give the count.
- Show noise: the spread between repetitions, and the spread between configurations on instances solved in preprocessing, where all models do the same work.
- No p-values. Do not name a best model or seed.

---

## 11. Output files

Under `results/phase3_loss_v1/`: `protocol.json`, `task_status.json`, `campaign_clock.json`, `preflight.json`, `environment.json`, `input_manifest.json`, `approvals/`, `coefficient_scales.json`, `coefficient_trials.json`, `selection.json`, `fits/` (plans), `models/<id>/` (weights, export, scaler, history, checks), `offline/`, `timing/stage1/`, `timing/stage2/`, `summary/` (CSV and JSON), `logs/`, `artifact_manifest.json` and `Phase_3_Experimental_Report.md`.

## 12. The report

Write `results/phase3_loss_v1/Phase_3_Experimental_Report.md` in simple English. It is required even if the work is blocked or incomplete. Every number must come from a saved file.

1. **Summary.** Status (`COMPLETE`, `PARTIAL` or `BLOCKED`), what ran, main findings, time used.
2. **Data and limits.** Hashes, the 24 removed originals and why, final counts, and the missing snapshots. Also give the overlap with the retired test cohorts: 54 of the 776 training originals (16 with labels, 2,454 states) and 12 of the 102 validation originals. Check these numbers.
3. **Method.** The five losses, training settings, scales and all ten coefficients.
4. **Fits.** All 23, with best epoch, time, gradients, warnings and failures.
5. **Stage 1.** All ten trials with proofs, charged and raw time, offline metrics, the choice and how firm it is (section 7.6).
6. **Stage 2.** All five losses at three seeds, against M0, `classical` and the old models, for both routing settings.
7. **Details.** Results per instance, wins and losses, costly states, model overhead, noise, and plots with units.
8. **Conclusions.** For each loss: evidence for and against, including negative and unclear results. Say if offline and timing results disagree.
9. **Limits.** Validation was reused for checkpoints, coefficients and comparison. A few instances carry most of the time. Only one PC was used. The two stages ran at different times. The solver is a reimplementation. The old models saw overlapping data.
10. **Next steps.** Suggestions only.
11. **Decisions made without the owner.** Every use of section 1.5, every advance approval, and every engineering choice that could matter.
12. **Files and commands.** Paths, checksums, commands, tests and anything incomplete.

At the end, tell me the report path, the status, fits done out of 23, runs done out of 14,076, time used and any problems. Only then stop.

---

**Start now:** save my first message for section 8. Read this whole file, then the repository README, `experiments/r2_r5_r8/README.md` and its `IMPLEMENTATION_REPORT.md`. Check `git status` (this file may be uncommitted, which is fine). Then do Phases 3A to 3F without stopping.
