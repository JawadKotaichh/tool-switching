"""Run a frozen plan, one timed process at a time, and keep every attempt."""
from __future__ import annotations

from datetime import datetime, timezone
from importlib import metadata
from contextlib import nullcontext
import os
from pathlib import Path
import platform
import subprocess
import sys

from . import configs as r8
from . import measure, schedule
from .common import (PACKAGE, ROOT, ProtocolError, digest, freeze, inside, read, read_canonical, require,
                     router, sha)
from .journal import HOST_LOCK, Journal, exclusive
from .protocol import set_threads

CANONICAL_SOURCES = (
    "router/run_cbb.py", "router/native/main.cpp", "router/native/cbb.hpp", "router/native/enriched_hgs.hpp",
    "router/native/learned_order.hpp", "PI-B&B/src/instance.cpp", "PI-B&B/src/instance.hpp",
    "PI-B&B/src/diagnostic_json.hpp", "PI-B&B/src/paper_ssp/core.hpp", "PI-B&B/src/paper_ssp/depth1.hpp",
    "PI-B&B/src/paper_ssp/mlp.hpp", "PI-B&B/src/paper_ssp/students.hpp", "PE-B&B/src/pe_students.hpp",
    "PI-B&B/scripts/campaign_resources.py", "PI-B&B/scripts/run_pi_depth1_targeted_11_13.py",
    "PI-B&B/scripts/run_pi_depth1_balanced_15h_v1.py", "PI-B&B/scripts/run_pi_depth1_dataset_a2_v1.py",
    "PI-B&B/scripts/prepare_benchmarks.py", "results/deployment_aware_pi_v1/timing_safety.py",
    "results/deployment_aware_pi_v1/instrument.py", "CMakeLists.txt")


def source_digests():
    files = [*PACKAGE.glob("*.py"), PACKAGE / "protocol.json", *(PACKAGE / "native").iterdir()]
    files = [p for p in files if p.is_file()] + [ROOT / name for name in CANONICAL_SOURCES]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment(protocol):
    """Facts that must stay the same for the whole campaign."""
    import psutil
    set_threads(protocol)
    return dict(host=digest(platform.node()), os=platform.platform(), machine=platform.machine(),
                cpu=platform.processor(), physical_cores=psutil.cpu_count(logical=False),
                logical_cores=psutil.cpu_count(), ram_bytes=psutil.virtual_memory().total,
                python=sys.version, dependencies={n: _version(n) for n in ("numpy", "psutil")},
                threads={n: os.environ[n] for n in protocol["thread_environment"]}, clock="time.monotonic")


def commit():
    run = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=20)
    return run.stdout.strip() if run.returncode == 0 else None


def identity(plan, protocol, worker, models, authorization_sha256):
    """Everything that must match before a stopped campaign may continue."""
    files = {}
    for policy, model in models.items():
        require(sha(model["file"]) == model["sha256"], f"Model file changed: {policy}")
        files[policy] = model["sha256"]
    return dict(schema_version=1, kind="campaign", test_only=plan["test_only"], mode=plan["mode"],
                plan_sha256=plan["plan_sha256"], schedule_sha256=plan["schedule_sha256"],
                protocol_sha256=protocol.sha256, evidence=plan["evidence"], models=files, worker_sha256=worker.sha256,
                build=worker.build, sources=source_digests(), commit=commit(), environment=environment(protocol),
                worker_memory_bytes=protocol["worker_memory_bytes"], memo_entry_limit=protocol["memo_entry_limit"],
                hgs_seed=protocol["hgs"]["seed"], timed_workers=1, authorization_sha256=authorization_sha256)


def load_instance(entry):
    n, m, c, requirements = read_canonical(inside(ROOT, entry["path"]).read_bytes())
    return router().identity(dict(parent_id=entry["instance_id"], family=entry["cohort"], n=n, m=m, c=c,
                                  requirements=requirements))


def key_of(item):
    return item["instance_id"], item["rep"], item["config_id"]


class State:
    """What the journal already holds, rebuilt and checked on every start."""

    def __init__(self, journal, plan):
        allowed = {key_of(item) for item in plan["items"]}
        self.started, self.closed, self.qualified, self.rejected = {}, {}, {}, {}
        self.exhausted, self.skipped = set(), {}
        for entry in journal.entries:
            kind, data = entry["kind"], entry["data"]
            if kind == "campaign_blocked":
                raise ProtocolError(f"This campaign is blocked and cannot continue: {data['reason']}")
            if "instance_id" not in data:
                continue
            key = key_of(data)
            require(key in allowed, f"Journal holds an unplanned run: {key}")
            if kind == "attempt_started":
                require(data["attempt"] == self.started.get(key, 0) + 1 and key not in self.qualified
                        and self.closed.get(key, 0) == self.started.get(key, 0), f"Attempts out of order: {key}")
                self.started[key] = data["attempt"]
            elif kind in ("attempt_rejected", "attempt_qualified"):
                require(data["attempt"] == self.started.get(key) and self.closed.get(key, 0) == data["attempt"] - 1,
                        f"Attempt outcome recorded twice or without a start: {key}")
                self.closed[key] = data["attempt"]
                if kind == "attempt_qualified":
                    require(data["record_sha256"] == digest(data["record"]), f"Record changed: {key}")
                    self.qualified[key] = data["record"]
                else:
                    self.rejected.setdefault(key, []).append(data)
            elif kind == "repetition_exhausted":
                self.exhausted.add(key)
            elif kind == "arm_skipped":
                self.skipped[key] = data["reason"]
        self.open = [key for key, number in self.started.items() if self.closed.get(key, 0) < number]

    def objectives(self):
        proved = {}
        for (instance_id, _, _), record in self.qualified.items():
            if record["proof"]:
                proved.setdefault(instance_id, set()).add(record["objective"])
        return proved


class Campaign:
    def __init__(self, directory, plan, protocol, worker, models, *, authorization_sha256, meter, keep_awake=nullcontext,
                 now=lambda: datetime.now(timezone.utc).isoformat()):
        schedule.validate(plan, protocol, allow_test=protocol.test_only)
        self.directory, self.plan, self.protocol = Path(directory), plan, protocol
        self.worker, self.models, self.meter, self.keep_awake, self.now = worker, models, meter, keep_awake, now
        self.identity = identity(plan, protocol, worker, models, authorization_sha256)
        self.campaign_id = digest(self.identity)[:16]
        self.entries = {e["instance_id"]: e for e in plan["instances"]}
        self.configurations = {c["config_id"]: c for c in plan["configurations"]}

    def _measure(self, item, state, directory):
        entry = self.entries[item["instance_id"]]
        if item["config_id"] == r8.SNAPSHOT:
            return self.meter.snapshot(entry, directory)
        choice = self.configurations[item["config_id"]]
        model = None if choice["policy"] == r8.CLASSICAL else self.models[choice["policy"]]
        if self.plan["mode"] == "matched":
            shared = state.qualified[(item["instance_id"], item["rep"], r8.SNAPSHOT)]
            return self.meter.arm(entry, choice, model, shared["snapshot"], directory)
        return self.meter.direct(entry, choice, model, directory)

    def _labels(self, item, attempt):
        entry = self.entries[item["instance_id"]]
        choice = self.configurations.get(item["config_id"], {})
        return dict(schema_version=1, campaign_id=self.campaign_id, mode=self.plan["mode"],
                    test_only=self.plan["test_only"], role=entry["role"], cohort=entry["cohort"],
                    group_id=entry["group_id"], instance_id=item["instance_id"],
                    canonical_sha256=entry["canonical_sha256"], n_jobs=entry["n_jobs"], rep=item["rep"],
                    attempt=attempt, config_id=item["config_id"], policy=choice.get("policy"),
                    threshold=choice.get("threshold"), model_sha256=choice.get("model_sha256"),
                    worker_sha256=self.worker.sha256, protocol_sha256=self.protocol.sha256,
                    plan_sha256=self.plan["plan_sha256"], qualification="qualified")

    def _skip_reason(self, item, state):
        """Matched arms run only from a routable snapshot of the same repetition."""
        if self.plan["mode"] != "matched" or item["config_id"] == r8.SNAPSHOT:
            return None
        key = (item["instance_id"], item["rep"], r8.SNAPSHOT)
        if key in state.exhausted:
            return "SNAPSHOT_INCOMPLETE"
        status = state.qualified[key]["status"]
        return None if status == "ROUTE_ELIGIBLE" else status

    def run(self):
        """Run or continue the plan. Returns the result index."""
        with exclusive(HOST_LOCK), exclusive(self.directory / "campaign.lock"), self.keep_awake():
            freeze(self.directory / "campaign.json", self.identity)
            freeze(self.directory / "plan.json", self.plan)
            journal = Journal(self.directory / "journal.jsonl")
            journal.repair()
            state = State(journal, self.plan)
            self._verify_raw(state)
            for instance_id, rep, name in state.open:
                journal.append("attempt_rejected", dict(instance_id=instance_id, rep=rep, config_id=name,
                                                        attempt=state.started[instance_id, rep, name],
                                                        reason="CONTROLLER_INTERRUPTED"))
            journal.append("session_started", dict(at=self.now(), pid=os.getpid()))
            for item in self.plan["items"]:
                state = self._advance(item, journal, State(journal, self.plan) if state.open else state)
            journal.append("session_finished", dict(at=self.now()))
            return self.index(journal, state)

    def _advance(self, item, journal, state):
        key = key_of(item)
        if key in state.qualified or key in state.exhausted or key in state.skipped:
            return state
        reason = self._skip_reason(item, state)
        if reason is not None:
            journal.append("arm_skipped", dict(item, reason=reason))
            state.skipped[key] = reason
            return state
        while state.started.get(key, 0) < self.protocol["attempts_per_repetition"]:
            self.worker.preflight()
            entry = self.entries[item["instance_id"]]
            require(sha(inside(ROOT, entry["path"])) == entry["canonical_sha256"],
                    f"Instance file changed: {item['instance_id']}")
            attempt = state.started.get(key, 0) + 1
            folder = self.directory / "attempts" / digest(list(key))[:20] / str(attempt)
            require(not folder.exists(), f"Attempt folder already exists: {folder}")
            tag = dict(item, attempt=attempt)
            journal.append("attempt_started", dict(tag, at=self.now(), folder=folder.relative_to(self.directory).as_posix()))
            state.started[key] = attempt
            try:
                record = self._measure(item, state, folder)
            except measure.Infrastructure as fault:
                detail = dict(tag, reason=str(fault.args[0]), at=self.now())
                if len(fault.args) == 3:
                    detail.update(timing=fault.args[1], raw_sha256=fault.args[2].raw)
                journal.append("attempt_rejected", detail)
                state.closed[key] = attempt
                continue
            except KeyboardInterrupt:
                journal.append("attempt_rejected", dict(tag, reason="CONTROLLER_INTERRUPTED", at=self.now()))
                raise
            except Exception as error:
                journal.append("campaign_blocked", dict(tag, reason=f"{type(error).__name__}: {error}", at=self.now()))
                raise
            record = {**self._labels(item, attempt), **record,
                      "folder": folder.relative_to(self.directory).as_posix()}
            problem = self._conflict(record, state)
            if problem:
                journal.append("campaign_blocked", dict(tag, reason=problem, record=record, at=self.now()))
                raise ProtocolError(problem)
            journal.append("attempt_qualified", dict(tag, at=self.now(), record=record, record_sha256=digest(record)))
            state.closed[key] = attempt
            state.qualified[key] = record
            return state
        journal.append("repetition_exhausted", dict(item, attempts=state.started[key]))
        state.exhausted.add(key)
        return state

    def _conflict(self, record, state):
        policy = record["policy"]
        if policy not in (None, r8.CLASSICAL) and sha(self.models[policy]["file"]) != record["model_sha256"]:
            return f"Model file changed during the campaign: {policy}"
        known = state.objectives().get(record["instance_id"], set())
        if record["proof"] and known - {record["objective"]}:
            return f"Proved objectives disagree for {record['instance_id']}: {sorted(known | {record['objective']})}"
        return None

    def _verify_raw(self, state):
        for record in state.qualified.values():
            verify_raw(self.directory, record)

    def index(self, journal, state):
        """Write the entry point that later steps use to find and check the evidence."""
        done = state.qualified.keys() | state.skipped.keys()
        value = dict(schema_version=1, kind="result_index", test_only=self.plan["test_only"], mode=self.plan["mode"],
                     campaign_id=self.campaign_id, campaign_sha256=sha(self.directory / "campaign.json"),
                     plan_sha256=self.plan["plan_sha256"], journal_sha256=sha(self.directory / "journal.jsonl"),
                     complete=all(key_of(i) in done for i in self.plan["items"]) and not state.exhausted,
                     exhausted=[list(k) for k in sorted(state.exhausted)])
        path = self.directory / f"result-index-{len(journal.entries)}.json"
        freeze(path, value)
        return path


def verify_raw(directory, record):
    folder = inside(directory, record["folder"])
    for name, expected in record["raw_sha256"].items():
        require((folder / name).is_file() and sha(folder / name) == expected,
                f"Raw attempt file missing or changed: {record['folder']}/{name}")


class Results:
    """Checked evidence behind one result index."""

    def __init__(self, path, protocol, *, allow_test=False):
        path = Path(path)
        self.path, self.sha256, self.directory = path, sha(path), path.parent
        self.index = read(path)
        require(self.index.get("kind") == "result_index", "Not a result index")
        require(self.index["test_only"] is False or allow_test, "Test-only results cannot be used here")
        self.identity = read(self.directory / "campaign.json")
        self.plan = schedule.validate(read(self.directory / "plan.json"), protocol, allow_test=allow_test)
        journal = Journal(self.directory / "journal.jsonl")
        require(not journal.tail and sha(self.directory / "journal.jsonl") == self.index["journal_sha256"]
                and sha(self.directory / "campaign.json") == self.index["campaign_sha256"]
                and self.plan["plan_sha256"] == self.index["plan_sha256"] == self.identity["plan_sha256"]
                and self.identity["test_only"] == self.index["test_only"] == self.plan["test_only"]
                and digest(self.identity)[:16] == self.index["campaign_id"], "Result index does not match its evidence")
        self.state = State(journal, self.plan)
        for key, record in self.state.qualified.items():
            require(record["campaign_id"] == self.index["campaign_id"] and record["plan_sha256"] == self.plan["plan_sha256"]
                    and record["mode"] == self.plan["mode"], f"Record belongs to another campaign: {key}")
            verify_raw(self.directory, record)
        require(all(len(values) == 1 for values in self.state.objectives().values()), "Proved objectives disagree")

    @property
    def complete(self):
        done = self.state.qualified.keys() | self.state.skipped.keys()
        return self.index["complete"] and not self.state.exhausted and all(
            key_of(item) in done for item in self.plan["items"])

    def triple(self, instance_id, config_id):
        """The three qualified repetitions, or None when any is missing."""
        keys = [(instance_id, item, config_id) for item in sorted({i["rep"] for i in self.plan["items"]})]
        records = [self.state.qualified.get(key) for key in keys]
        return records if all(records) else None


def default_meter(protocol, worker):
    import time

    from .protocol import timing_safety
    safety = timing_safety()
    config = router().source_config(protocol["short_stage_seconds"], protocol["hgs"])
    return measure.Meter(protocol, worker, load_instance, config, time.monotonic, safety.awake_seconds,
                         safety.timing_fault), safety.keep_awake
