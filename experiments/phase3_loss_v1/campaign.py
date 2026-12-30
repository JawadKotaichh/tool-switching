"""Fit plans, timing plans, the section 8 conditions, the 48-hour clock and resume."""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from experiments.r2_r5_r8 import campaign as r5_campaign
from experiments.r2_r5_r8.worker import Refused

from . import coefficients, native_adapter
from .protocol import (Blocked, COMBINED, Clock, FIT_SECONDS, HISTORICAL, MANIFEST, MAX_FITS, MEMORY_TRIES,
                       MEMORY_WAIT_SECONDS, MODULE, OWNER, PROTOCOL_FILE, ROOT, TIMING_CORE, configurations,
                       core_sources, digest, finished, fits, freeze, planned_configurations, read, require, save, sha, utc)

APPROVAL = "approvals/owner_messages.json"


# --- owner approval -----------------------------------------------------------------------------------------------------

def approval_artifact(root):
    """The saved chat messages. Without them nothing can be approved."""
    path = Path(root) / APPROVAL
    require(path.is_file(), f"The saved owner message is missing: {path}", Blocked)
    text = " ".join(m["message_verbatim"] for m in read(path)["messages"])
    require(OWNER["approved_by"] in text and text.count("I approve in advance the clean roster, the Stage 1 timing and "
                                                        "the Stage 2 timing") == 2 and "I approve this memory change" in text,
            "The saved messages do not hold the advance approval", Blocked)
    shown = path.resolve()
    return dict(path=shown.relative_to(ROOT).as_posix() if ROOT in shown.parents else str(shown), sha256=sha(path))


# --- fits ---------------------------------------------------------------------------------------------------------------

def chosen(root):
    return read(Path(root) / "selection.json")["chosen"]


def plan_fits(root, stage):
    root = Path(root)
    table = read(root / "coefficient_trials.json")
    choice = chosen(root) if stage == 2 else None
    rows = []
    for spec in fits(stage, choice):
        value = table[spec["family"]][spec["trial"]]["coefficient"] if spec["family"] in COMBINED else None
        rows.append(dict(spec, coefficient=value))
    return dict(schema_version=1, kind="fit_plan", stage=stage, fits=rows, scaler_sha256=sha(root / "scaler.joblib"),
                trials_sha256=sha(root / "coefficient_trials.json"), roster_sha256=sha(root / "approvals/roster.json"),
                dataset_sha256=sha(MANIFEST), sources=core_sources())


def check_fit_plan(root, stage):
    plan = read(Path(root) / f"fits/stage{stage}.json")
    require(plan == plan_fits(root, stage), "The fit plan differs from its inputs")
    names = [f["id"] for f in plan["fits"]]
    total = len(names) + (len(read(Path(root) / "fits/stage1.json")["fits"]) if stage == 2 else 0)
    require(len(set(names)) == len(names) and total <= MAX_FITS, "Too many fits")
    return plan


def fit_state(root, name):
    """Last known state of a fit, from its attempt folders."""
    base = Path(root) / "models" / name
    attempts = sorted(base.glob("attempt-*"), key=lambda p: int(p.name.split("-")[1])) if base.exists() else []
    for folder in reversed(attempts):
        if (folder / "result.json").exists():
            result = read(folder / "result.json")
            return dict(result, folder=folder, attempts=len(attempts))
    return dict(id=name, status="INTERRUPTED" if attempts else "NOT_STARTED", folder=attempts[-1] if attempts else None,
                attempts=len(attempts), reason="Stopped from outside" if attempts else None)


def check_fit(root, name):
    """A complete fit whose files have not changed."""
    result = fit_state(root, name)
    require(result["status"] == "COMPLETE", f"Fit is not complete: {name}")
    require(all(sha(result["folder"] / p) == h for p, h in result["outputs"].items()), f"Fit output changed: {name}")
    return result


def launch(root, plan_path, name, folder):
    command = [sys.executable, "-B", "-m", f"{MODULE}.trainer", "--root", str(root), "--plan", str(plan_path), "--id", name,
               "--folder", str(folder)]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               PYTHONHASHSEED="0")
    with (folder / "log.txt").open("wb") as stream:
        return subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                              timeout=FIT_SECONDS + 10).returncode


def train(root, stage, *, start=launch, clock=None):
    """Run the frozen fits one at a time. A finished or failed fit is never repeated."""
    root = Path(root)
    plan, plan_path = check_fit_plan(root, stage), root / f"fits/stage{stage}.json"
    clock = (clock or Clock(root)).start()
    summary = []
    for spec in plan["fits"]:
        state = fit_state(root, spec["id"])
        while state["status"] in ("NOT_STARTED", "INTERRUPTED") and state["attempts"] < 2:
            if not clock.allows(FIT_SECONDS):
                state = dict(state, status="NOT_STARTED", reason="The 48 hours ended")
                break
            folder = root / "models" / spec["id"] / f"attempt-{state['attempts'] + 1}"
            folder.mkdir(parents=True)
            save(folder / "started.json", dict(id=spec["id"], started_utc=utc(), plan_sha256=sha(plan_path)))
            try:
                code = start(root, plan_path, spec["id"], folder)
            except subprocess.TimeoutExpired:
                save(folder / "result.json", dict(id=spec["id"], spec=spec, status="FAILED", reason="TIME_LIMIT", outputs={}))
                code = 2
            state = fit_state(root, spec["id"])
            clock.touch()
            print(f"{utc()} fit {spec['order']}: {spec['id']} {state['status']} (exit {code})", flush=True)
        summary.append({k: state.get(k) for k in ("id", "status", "reason", "attempts", "best_epoch", "epochs",
                                                  "training_seconds")})
    path = root / f"fits/stage{stage}-results.json"
    save(path, dict(stage=stage, fits=summary))
    require(all(s["status"] in ("COMPLETE", "FAILED") for s in summary), "Some fits did not run", Blocked)
    same_start(root)
    return path


def same_start(root):
    """The same seed must give the same first weights and batch order for every loss."""
    seen = {}
    for stage in (1, 2):
        path = Path(root) / f"fits/stage{stage}.json"
        for spec in read(path)["fits"] if path.exists() else ():
            state = fit_state(root, spec["id"])
            if state["status"] == "COMPLETE":
                pair = state["initial_weights_sha256"], state["first_order_sha256"]
                require(seen.setdefault(spec["seed"], pair) == pair, f"Start or batch order differs: {spec['id']}")
    return seen


# --- timing plan and authorization --------------------------------------------------------------------------------------

def complete_models(root, stage):
    names = []
    for number in range(1, stage + 1):
        for spec in read(Path(root) / f"fits/stage{number}.json")["fits"]:
            if fit_state(root, spec["id"])["status"] == "COMPLETE":
                check_fit(root, spec["id"])
                names.append(spec["id"])
    return names


def timing_paths(root, stage):
    base = Path(root) / f"timing/stage{stage}"
    return dict(base=base, plan=base / "plan.json", models=base / "models.json",
                draft=base / "authorization-draft.json", authorization=Path(root) / f"approvals/stage{stage}-authorization.json")


def pairs_for(root, stage):
    available = {*HISTORICAL, *complete_models(root, stage)}
    return configurations(stage, available, chosen(root) if stage == 2 else None)


def model_entries(root, stage):
    used = list(dict.fromkeys(p for p, _ in pairs_for(root, stage) if p != "classical"))
    training = dict(dataset_sha256=sha(MANIFEST), roster_sha256=sha(Path(root) / "approvals/roster.json"),
                    provenance="Phase 3 fit on the clean training roster. See models/<id>/ in results/phase3_loss_v1.")
    result = native_adapter.historical_entries([p for p in used if p in HISTORICAL])
    for name in used:
        if name not in HISTORICAL:
            state = check_fit(root, name)
            result.append(native_adapter.model_entry(name, state["spec"]["seed"], state["folder"] / "models/mlp.sspmodel",
                                                     training))
    return result


def rebuild_plan(root, stage, sources=None):
    paths = timing_paths(root, stage)
    return native_adapter.build_plan(Path(root) / "approvals/roster.json", paths["models"], pairs_for(root, stage),
                                     native_adapter.timing_protocol(root), sources)


def plan_timing(root, stage):
    paths = timing_paths(root, stage)
    freeze(paths["models"], native_adapter.model_manifest(model_entries(root, stage)))
    plan = rebuild_plan(root, stage)
    freeze(paths["plan"], plan)
    planned = planned_configurations(stage)
    summary = paths["base"] / "plan-summary.json"
    freeze(summary, dict(stage=stage, planned_configurations=len(planned), planned_runs=len(planned) * 306,
                         actual_configurations=len(plan["configurations"]), actual_runs=len(plan["items"]),
                         left_out=[f"{p}@{t}" for p, t in planned if (p, t) not in pairs_for(root, stage)] if stage == 1 else
                         sorted({f"{p.split('-k')[0]}@{t}" for p, t in planned}
                                - {f"{p.split('-k')[0]}@{t}" for p, t in pairs_for(root, stage)}),
                         plan_sha256=plan["plan_sha256"], schedule_sha256=plan["schedule_sha256"]))
    protocol = native_adapter.timing_protocol(root)
    draft = native_adapter.authorization(plan, protocol, native_adapter.worker(protocol), Path(root) / "approvals/roster.json",
                                         paths["models"])
    save(paths["draft"], dict(draft, approval=None, phase3_sources=core_sources(TIMING_CORE)))
    return [paths["models"], paths["plan"], summary, paths["draft"]]


def conditions(root, stage, clock=None):
    """Section 8, one named check at a time. Returns {name: True or a reason}."""
    root, paths, result = Path(root), timing_paths(root, stage), {}

    def check(name, test):
        try:
            value = test()
            result[name] = True if value is None or value is True else "not true"
        except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
            result[name] = f"{type(error).__name__}: {error}"

    plan = read(paths["plan"])
    check("owner message is saved", lambda: approval_artifact(root) and None)
    check("all preflight gates passed", lambda: read(root / "preflight.json")["passed"] is True)
    check("the plan holds exactly the agreed configurations",
          lambda: sorted((c["policy"], str(c["threshold"])) for c in plan["configurations"])
          == sorted((p, str(t)) for p, t in pairs_for(root, stage)))
    check("the plan can be rebuilt from the approved files", lambda: rebuild_plan(root, stage) == plan)
    check("102 validation instances and three repetitions", lambda: len(plan["instances"]) == 102
          and all(e["role"] == "validation" for e in plan["instances"])
          and {i["rep"] for i in plan["items"]} == {1, 2, 3}
          and len(plan["items"]) == 306 * len(plan["configurations"]))
    check("nothing but the two fixed routings", lambda: {str(c["threshold"]) for c in plan["configurations"]}
          <= ({"always_pi"} if stage == 1 else {"always_pi", "4"}))
    check("only the memory differs from R5", lambda: native_adapter.timing_protocol(root).sha256 == plan["protocol_sha256"])
    check("every new model passed its export check", lambda: all(
        check_fit(root, c["policy"])["export_check"]["states"] >= 100 for c in plan["configurations"]
        if c["policy"] != "classical" and c["policy"] not in HISTORICAL))
    if stage == 2:
        check("the coefficients come from the fixed rule", lambda: read(root / "selection.json")
              == selection_document(root))
    check("time is left in the 48 hours", lambda: (clock or Clock(root)).left > 0)
    return result


def authorize(root, stage, clock=None):
    """Record the owner's advance approval for one timing stage, after every condition has been checked."""
    root, paths = Path(root), timing_paths(root, stage)
    artifact = approval_artifact(root)
    checks = conditions(root, stage, clock)
    failed = {k: v for k, v in checks.items() if v is not True}
    require(not failed, f"The advance approval cannot be used: {failed}", Blocked)
    protocol, plan = native_adapter.timing_protocol(root), read(paths["plan"])
    live = native_adapter.worker(protocol)
    document = native_adapter.authorization(plan, protocol, live, root / "approvals/roster.json", paths["models"])
    draft = {k: v for k, v in read(paths["draft"]).items() if k not in ("approval", "phase3_sources")}
    require(document == draft, "Something changed after the authorization was drafted")
    document.update(approval=OWNER, approval_artifact=artifact, conditions_checked=checks, recorded_utc=utc(),
                    phase3_sources=core_sources(TIMING_CORE))
    native_adapter.check_authorization(document, plan, protocol, live)
    save(paths["authorization"], document)
    return paths["authorization"]


# --- timing -------------------------------------------------------------------------------------------------------------

class BudgetCampaign(r5_campaign.Campaign):
    """R5's campaign with three outside limits: the 48 hours, a wait for free memory and a progress file.

    It never changes the order, a limit or a result. When a run does not fit into the time left, it stops there.
    """
    clock = None
    sleep = staticmethod(time.sleep)
    stopped = None
    done_before = 0

    def _full_limit(self, item):
        return self.protocol.preprocessing_cap + self.protocol.final_cap(self.entries[item["instance_id"]]["n_jobs"])

    def _wait_for_memory(self):
        for number in range(MEMORY_TRIES):
            try:
                return self.worker.preflight()
            except Refused:
                if number == MEMORY_TRIES - 1:
                    raise
                print(f"{utc()} not enough free memory, trying again in 10 minutes", flush=True)
                self.sleep(MEMORY_WAIT_SECONDS)

    def _advance(self, item, journal, state):
        key = r5_campaign.key_of(item)
        if self.stopped or key in state.qualified or key in state.exhausted:
            return state
        if not self.clock.allows(self._full_limit(item) * 1.0):
            self.stopped = f"The full limit of the next run does not fit into the 48 hours: {key}"
            print(self.stopped, flush=True)
            return state
        self._wait_for_memory()
        before = len(state.qualified)
        if not hasattr(self, "_session"):
            self._session = (time.monotonic(), before)
        state = super()._advance(item, journal, state)
        self._progress(state)
        return state

    def _progress(self, state):
        done, total = len(state.qualified), len(self.plan["items"])
        if done % 100 and done != total:
            return
        began, first = self._session
        wall = [r["wall_seconds"] for r in state.qualified.values()]
        elapsed, count = time.monotonic() - began, done - first
        value = dict(utc=utc(), finished_runs=done, planned_runs=total, sum_wall_seconds=sum(wall),
                     session_seconds=elapsed, estimated_total_hours=(elapsed / count * total / 3600) if count else None,
                     hours_left_in_budget=self.clock.left / 3600,
                     peak_rss_bytes=max((r["resources"]["peak_rss_bytes"] or 0) for r in state.qualified.values()))
        save(self.directory.parent / "progress.json", value)
        if done == 100:
            save(self.directory.parent / "estimate-after-100-runs.json", value)
        self.clock.touch()
        print(f"{value['utc']} {done}/{total} runs, estimate {value['estimated_total_hours'] or 0:.2f} h for the stage",
              flush=True)


def host_state():
    import psutil
    battery, busy = psutil.sensors_battery(), []
    processes = list(psutil.process_iter(["name", "pid"]))
    for p in processes:
        try:
            p.cpu_percent()
        except psutil.Error:
            pass
    time.sleep(2)
    for p in processes:
        try:
            busy.append(dict(name=p.info["name"], cpu_percent=p.cpu_percent(), rss_bytes=p.memory_info().rss))
        except psutil.Error:
            pass
    busy = [b for b in busy if b["name"] != "System Idle Process"]
    return dict(utc=utc(), plugged_in=battery.power_plugged if battery else None, battery_percent=battery and battery.percent,
                free_memory_bytes=psutil.virtual_memory().available, cpu_percent=psutil.cpu_percent(1),
                busiest_cpu=sorted(busy, key=lambda b: -b["cpu_percent"])[:8],
                busiest_memory=sorted(busy, key=lambda b: -b["rss_bytes"])[:8])


def start_campaign(base, plan, protocol, live_worker, models, authorization_path, meter, keep_awake, clock):
    run = BudgetCampaign(base, plan, protocol, live_worker, models, authorization_sha256=sha(authorization_path),
                         meter=meter, keep_awake=keep_awake)
    run.clock = clock
    run.directory = Path(base) / run.campaign_id
    others = [p.name for p in Path(base).iterdir() if p.is_dir() and p.name != run.campaign_id] if Path(base).exists() else []
    require(not others, f"Another campaign already exists for this stage and may not be replaced: {others}")
    freeze(run.directory / "authorization.json", Path(authorization_path).read_bytes())
    return run


def evaluate(root, stage):
    """Start or continue the one authorized campaign of a stage."""
    root, paths = Path(root), timing_paths(root, stage)
    require(paths["authorization"].is_file(), f"No authorization: {paths['authorization']}", Blocked)
    protocol = native_adapter.timing_protocol(root)
    plan = native_adapter.schedule.validate(read(paths["plan"]), protocol)
    document, live = read(paths["authorization"]), native_adapter.worker(protocol)
    native_adapter.check_authorization(document, plan, protocol, live)
    require(document["phase3_sources"] == core_sources(TIMING_CORE), "Phase 3 timing code changed after the authorization")
    require(rebuild_plan(root, stage) == plan, "The plan differs from its approved inputs")
    models = {p: {**m, "file": str(ROOT / m["path"])} for p, m in plan["evidence"]["models"].items()}
    meter, keep_awake = r5_campaign.default_meter(protocol, live)
    save(paths["base"] / f"host-{utc().replace(':', '')}.json", host_state())
    run = start_campaign(paths["base"], plan, protocol, live, models, paths["authorization"], meter, keep_awake,
                         Clock(root).start())
    index = run.run()
    results = r5_campaign.Results(index, protocol)
    save(paths["base"] / "latest.json", dict(index=index.relative_to(root).as_posix(), sha256=sha(index),
                                             complete=results.complete, runs=len(results.state.qualified),
                                             planned=len(plan["items"]), stopped=run.stopped))
    require(results.complete, f"The stage is not complete: {run.stopped or 'a repetition used all its attempts'}", Blocked)
    return index


def results(root, stage):
    """Checked evidence of one stage, or None when it has not produced an index."""
    path = timing_paths(root, stage)["base"] / "latest.json"
    if not path.exists():
        return None
    latest = read(path)
    require(sha(Path(root) / latest["index"]) == latest["sha256"], "The result index changed")
    return r5_campaign.Results(Path(root) / latest["index"], native_adapter.timing_protocol(root))


# --- coefficient choice -------------------------------------------------------------------------------------------------

def triples(evidence):
    names = [e["instance_id"] for e in evidence.plan["instances"]]
    return {(c["config_id"], n): evidence.triple(n, c["config_id"]) for c in evidence.plan["configurations"] for n in names}


def dominant(cells, names):
    """Instances by falling classical mean charged time with always_pi."""
    from experiments.r2_r5_r8.summary import mean
    times = {n: mean(r["charged_seconds"] for r in cells["classical@always_pi", n]) for n in names
             if cells.get(("classical@always_pi", n))}
    return sorted(times, key=lambda n: (-times[n], n))


def selection_document(root):
    root = Path(root)
    evidence = results(root, 1)
    require(evidence is not None and evidence.complete, "Stage 1 is not complete", Blocked)
    cells = triples(evidence)
    names = [e["instance_id"] for e in evidence.plan["instances"]]
    records = {(c.split("@")[0], n): t for (c, n), t in cells.items() if c.endswith("@always_pi")}
    document = coefficients.choose(records, names, read(root / "coefficient_trials.json"), dominant=dominant(cells, names))
    return dict(document, result_index_sha256=evidence.sha256, trials_sha256=sha(root / "coefficient_trials.json"))


# --- environment --------------------------------------------------------------------------------------------------------

def environment():
    import importlib.metadata as metadata
    import psutil
    from experiments.r2_r5_r8 import protocol as r5
    packages = {d.metadata["Name"]: d.version for d in metadata.distributions()}
    return dict(r5_environment=r5_campaign.environment(r5.load()), system=platform.platform(), processor=platform.processor(),
                machine=platform.machine(), physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(),
                memory_bytes=psutil.virtual_memory().total, python=sys.version, executable=sys.executable,
                packages=dict(sorted(packages.items(), key=lambda p: p[0].lower())), commit=r5_campaign.commit())


def free_disk():
    return shutil.disk_usage(ROOT).free
