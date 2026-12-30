"""Command line only. See README.md for the order of the commands."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import traceback

os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")

from . import protocol as p  # noqa: E402
from .protocol import Blocked, RESULTS, check_root, finished, freeze, read, require, save, sha, status, step  # noqa: E402

PHASE = {"init": "3A", "draft-roster": "3A", "preflight": "3B", "derive-scales": "3C", "select-coefficients": "3D",
         "verify": "3F", "report": "3F"}


LAST = {("authorize", "roster"), ("preflight", None), ("authorize", "stage1"), ("select-coefficients", None), ("evaluate", 2),
        ("report", None)}
OUTPUTS = {"3A": ["approvals/roster.json"], "3B": ["preflight.json", "environment.json"],
           "3C": ["fits/stage1-results.json", "models", "offline", "approvals/stage1-authorization.json"],
           "3D": ["timing/stage1", "selection.json"], "3E": ["fits/stage2-results.json", "timing/stage2"],
           "3F": ["Phase_3_Experimental_Report.md", "artifact_manifest.json"]}


def passed(root, phase):
    path = root / "task_status.json"
    return path.exists() and read(path)[phase]["status"] == "PASSED"


def phase_of(a):
    if a.command == "authorize":
        return dict(roster="3A", stage1="3C", stage2="3E")[a.item]
    if a.command == "evaluate":
        return "3D" if a.stage == 1 else "3E"
    return PHASE.get(a.command) or ("3C" if a.stage == 1 else "3E")


def init(root):
    from . import data, native_adapter

    def work():
        path = native_adapter.write_protocol(root)
        freeze(root / "input_manifest.json", dict(frozen=data.check_frozen(), historical_models=data.check_historical(),
                                                  archives={s: sha(f) for s, f in data.ARCHIVES.items()}))
        freeze(root / "protocol.json", dict(
            schema_version=1, families=p.FAMILIES, factors=p.FACTORS, seeds=p.SEEDS, training=p.TRAINING, max_fits=p.MAX_FITS,
            fit_seconds=p.FIT_SECONDS, budget_seconds=p.BUDGET_SECONDS, removed=p.REMOVED, removed_sha256=p.REMOVED_SHA256,
            counts=p.COUNTS, routings=["always_pi", 4], stage1_fits=p.fits(1),
            planned_configurations={s: [f"{n}@{t}" for n, t in p.planned_configurations(int(s))] for s in ("1", "2")},
            r5_protocol=dict(file=p.PROTOCOL_FILE, sha256=sha(path), only_change="worker_memory_bytes = 2147483648"),
            plan_sha256=sha(p.PACKAGE / "PLAN.md"), addendum_sha256=sha(p.PACKAGE / "PLAN_ADDENDUM.md")))
        return [path, root / "protocol.json", root / "input_manifest.json"]
    return step(root, "init", {"plan": p.PACKAGE / "PLAN.md", "addendum": p.PACKAGE / "PLAN_ADDENDUM.md"}, work)


def draft_roster(root):
    from experiments.r2_r5_r8 import rosters
    from . import data
    finished(root, "init")

    def work():
        entries = data.roster_entries()
        data.check_roster(entries)
        document = dict(schema_version=1, kind="classical_partition", test_only=False, instances=entries,
                        approval=dict(approved_by="", approved_on="", statement=""))
        guard = rosters.ExternalGuard.frozen()
        trial = dict(document, test_only=True, approval=dict.fromkeys(("approved_by", "approved_on", "statement"), "TEST_ONLY"))
        checked = rosters.validate_classical(trial, rosters.classical_index(), guard, allow_test=True)
        rosters.check_contents(checked, guard, "Phase 3")
        save(root / "approvals/roster-draft.json", document)
        return [root / "approvals/roster-draft.json"]
    return step(root, "draft-roster", {"rosters": p.OLD_ROSTERS}, work)


def authorize_roster(root):
    from experiments.r2_r5_r8 import rosters
    from . import campaign, data
    finished(root, "draft-roster")

    def work():
        artifact = campaign.approval_artifact(root)
        draft = read(root / "approvals/roster-draft.json")
        data.check_roster(draft["instances"])
        data.load_clean()  # recomputes the removal list and every count
        save(root / "approvals/roster.json", dict(draft, approval=dict(p.OWNER, approval_artifact=artifact)))
        rosters.load_classical(root / "approvals/roster.json")
        return [root / "approvals/roster.json"]
    return step(root, "authorize-roster", {"draft": root / "approvals/roster-draft.json",
                                           "messages": root / campaign.APPROVAL}, work)


def derive_scales(root):
    from . import coefficients, data
    import joblib
    finished(root, "authorize-roster", "preflight")
    require(read(root / "preflight.json")["passed"], "Preflight has not passed", Blocked)

    def work():
        splits = data.load_clean()
        value = coefficients.scales([s.q for s in splits["train"]])
        freeze(root / "coefficient_scales.json", value)
        freeze(root / "coefficient_trials.json", coefficients.trials(value))
        scaler = data.fit_scaler(splits)
        joblib.dump(scaler, root / "scaler.joblib")
        freeze(root / "scaler.json", dict(rows=int(scaler.n_samples_seen_), mean=scaler.mean_.tolist(),
                                          scale=scaler.scale_.tolist(), source="clean training candidate rows only"))
        return [root / n for n in ("coefficient_scales.json", "coefficient_trials.json", "scaler.joblib", "scaler.json")]
    return step(root, "derive-scales", {"roster": root / "approvals/roster.json", "cache": p.CACHE / "features-and-costs.npz"},
                work, facts=p.core_sources())


def plan_fits(root, stage):
    from . import campaign
    finished(root, "derive-scales", *(["select-coefficients"] if stage == 2 else []))

    def work():
        freeze(root / f"fits/stage{stage}.json", campaign.plan_fits(root, stage))
        return [root / f"fits/stage{stage}.json"]
    inputs = {"trials": root / "coefficient_trials.json", "scaler": root / "scaler.joblib"}
    if stage == 2:
        inputs["selection"] = root / "selection.json"
    return step(root, f"plan-fits-{stage}", inputs, work, facts=p.core_sources())


def train(root, stage):
    from . import campaign
    finished(root, f"plan-fits-{stage}")
    return step(root, f"train-{stage}", {"plan": root / f"fits/stage{stage}.json"}, lambda: [campaign.train(root, stage)])


def offline(root, stage):
    from . import campaign, metrics
    finished(root, f"train-{stage}")
    p.Clock(root).touch()
    result = step(root, f"offline-{stage}", {"fits": root / f"fits/stage{stage}-results.json"},
                  lambda: metrics.write_offline(root, stage))
    p.Clock(root).touch()
    return result


def plan_timing(root, stage):
    from . import campaign
    finished(root, f"offline-{stage}")
    return step(root, f"plan-timing-{stage}", {"fits": root / f"fits/stage{stage}-results.json",
                                               "roster": root / "approvals/roster.json", "worker": p.WORKER},
                lambda: campaign.plan_timing(root, stage))


def authorize_stage(root, stage):
    from . import campaign
    finished(root, f"plan-timing-{stage}")
    paths = campaign.timing_paths(root, stage)
    return step(root, f"authorize-stage{stage}", {"plan": paths["plan"], "models": paths["models"], "worker": p.WORKER,
                                                  "messages": root / campaign.APPROVAL},
                lambda: [campaign.authorize(root, stage)])


def evaluate(root, stage):
    from . import campaign
    finished(root, f"authorize-stage{stage}")
    paths = campaign.timing_paths(root, stage)

    def work():
        return [campaign.evaluate(root, stage), paths["base"] / "latest.json"]
    return step(root, f"evaluate-{stage}", {"plan": paths["plan"], "authorization": paths["authorization"]}, work)


def select(root):
    from . import campaign
    finished(root, "evaluate-1")

    def work():
        freeze(root / "selection.json", campaign.selection_document(root))
        return [root / "selection.json"]
    return step(root, "select-coefficients", {"latest": root / "timing/stage1/latest.json",
                                              "trials": root / "coefficient_trials.json"}, work)


def run(a, root):
    if a.command == "init":
        return init(root)
    if a.command == "draft-roster":
        return draft_roster(root)
    if a.command == "authorize":
        return authorize_roster(root) if a.item == "roster" else authorize_stage(root, int(a.item[-1]))
    if a.command == "preflight":
        from . import preflight
        finished(root, "authorize-roster")
        return preflight.run(root)
    if a.command == "derive-scales":
        return derive_scales(root)
    if a.command == "select-coefficients":
        return select(root)
    if a.command == "verify":
        from . import report
        return report.verify(root)
    if a.command == "report":
        from . import report
        return report.write(root)
    return {"plan-fits": plan_fits, "train": train, "offline": offline, "plan-timing": plan_timing,
            "evaluate": evaluate}[a.command](root, a.stage)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m experiments.phase3_loss_v1", description=__doc__)
    parser.add_argument("--root", default=str(RESULTS))
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "draft-roster", "preflight", "derive-scales", "select-coefficients", "verify", "report"):
        commands.add_parser(name)
    commands.add_parser("authorize").add_argument("--item", choices=("roster", "stage1", "stage2"), required=True)
    for name in ("plan-fits", "train", "offline", "plan-timing", "evaluate"):
        commands.add_parser(name).add_argument("--stage", type=int, choices=(1, 2), required=True)
    a = parser.parse_args(argv)
    root = phase = None
    try:
        root = check_root(a.root)
        root.mkdir(parents=True, exist_ok=True)
        phase = phase_of(a)
        if not passed(root, phase):
            status(root, phase, "IN_PROGRESS", f"Running {a.command}")
        fresh = run(a, root)
        if (a.command, getattr(a, "item", None) or getattr(a, "stage", None)) in LAST and not passed(root, phase):
            status(root, phase, "PASSED", f"{a.command} finished", OUTPUTS[phase])
        print(f"{a.command}: {'done' if fresh else 'already done, outputs checked'}")
        return 0
    except Blocked as error:
        print(f"blocked: {error}", file=sys.stderr)
        if root and phase and not passed(root, phase):
            status(root, phase, "BLOCKED", str(error))
        return 3
    except Exception as error:
        traceback.print_exc()
        if root and phase and not passed(root, phase):
            status(root, phase, "INCOMPLETE", f"{a.command}: {type(error).__name__}: {error}")
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
