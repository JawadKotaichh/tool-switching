"""One timed native process at a time: preprocessing or one final search, inside a shared 1200 s allowance.

The solver, its features and its checks are the R5 worker and the R5 verification code, unchanged. This file only
passes one deadline, watches the process and classifies what happened.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import time

from experiments.r2_r5_r8 import measure
from experiments.r2_r5_r8.common import ProtocolError, require, router, sha
from experiments.r2_r5_r8.protocol import timing_safety
from experiments.r2_r5_r8.worker import RESERVE, NativeWorker, Tail

from . import manifest

CONTROLLER_ALLOWANCE = 1024**3
MINIMUM_START = 0.01  # below this no process can be started inside the allowance
STREAMS = {"stdout.jsonl": "stdout.log", "stderr.txt": "stderr.log"}
INVARIANTS = ("lower bound", "incumbent", "witness", "snapshot", "routing gap", "mismatch", "permutation", "objective")


class Interrupted(Exception):
    """The user, the session or the host stopped this run. It is never a result."""


class Transient(Exception):
    """A process or file fault. It gets exactly one fresh retry."""


class Blocker(Exception):
    """An invalid proof, witness or invariant. The campaign must stop."""


def reserve(protocol, remaining):
    rule = protocol["native_reserve"]
    return min(rule["max_seconds"], remaining * rule["fraction"])


def shared_memory(limit):
    """Watch the process tree against the ceiling. Do not demand that much free memory at launch."""
    from campaign_resources import AdmissionError, CampaignMemory

    class Ceiling(CampaignMemory):
        def acquire(self, worker, requested):
            with self.lock:
                if self.active:
                    raise AdmissionError("Only one worker may run")
                self.active[worker] = requested
                return requested

    return Ceiling(limit + CONTROLLER_ALLOWANCE, workers=1)


class child_ignores_ctrl_c:
    """A console Ctrl+C must reach the controller only. The child inherits the ignore flag at creation."""

    def _set(self, value):
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetConsoleCtrlHandler(None, value)

    def __enter__(self):
        self._set(True)

    def __exit__(self, *_):
        self._set(False)


class EventLog:
    """Bounded telemetry of one attempt: begin, stage events, one sample per interval, end."""

    def __init__(self, path, interval, clock=time.monotonic):
        self.stream = Path(path).open("a", encoding="utf-8", newline="\n")
        self.interval, self.clock, self.began, self.next = interval, clock, clock(), 0.

    def write(self, event, **data):
        row = dict(event=event, seconds=round(self.clock() - self.began, 6), utc=utc(), **data)
        self.stream.write(json.dumps(row, sort_keys=True) + "\n")
        self.stream.flush()

    def sample(self, child, bytes_out):
        if self.clock() - self.began < self.next:
            return
        self.next = self.clock() - self.began + max(1., self.interval)
        import psutil
        try:
            process = psutil.Process(child.pid)
            cpu = process.cpu_times()
            self.write("sample", rss=process.memory_info().rss, cpu=cpu.user + cpu.system, stdout_bytes=bytes_out)
        except psutil.Error:
            pass

    def close(self):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Worker(NativeWorker):
    """The R5 worker with a ceiling that is monitored, a stop check and telemetry."""

    def __init__(self, path, protocol):
        super().__init__(path, protocol)
        self.memory = shared_memory(protocol["worker_memory_bytes"])

    def run(self, request, directory, cap, *, stop=lambda: False, log=None):
        targeted = router().targeted
        clock = time.monotonic
        budget = targeted.Budget(clock(), cap + RESERVE)
        budget.campaign_memory = self.memory
        with child_ignores_ctrl_c():
            process = targeted.Process(self.command, Path(directory), dict(request), cap, "STAGE_TIME_LIMIT", budget,
                                       self.protocol["worker_memory_bytes"])
        child, tail, began, checked = process.child, Tail(process.output, clock), clock(), 0.
        try:
            while (outcome := process.poll()) is None:
                tail.poll()
                now = clock()
                if now - checked > .5:
                    checked = now
                    if stop():
                        raise Interrupted("IMMEDIATE_STOP")
                    if log:
                        log.sample(child, tail.offset)
                time.sleep(min(.002 if now - began < 5 else .01, max(0., process.deadline - now)))
        finally:
            process.stop()
        ended = clock()
        tail.poll()
        output = process.output.read_bytes()
        killed = process.exited_before_watchdog is None
        complete = output.count(b"\n") == len(outcome.events) and (killed or output.endswith(b"\n"))
        reason = outcome.reason
        if reason == "STAGE_TIME_LIMIT" and process.exited_before_watchdog not in (None, 0):
            reason = "PROCESS_ERROR"
        from experiments.r2_r5_r8.worker import Run
        return Run(process.begun, ended, outcome.events, tail.arrivals[:len(outcome.events)], reason,
                   child.returncode if killed else process.exited_before_watchdog, process.memory_bytes, complete,
                   process.peak_tree_rss_bytes, process.error.read_text(encoding="utf-8", errors="replace")[:4096],
                   Path(directory))


def native_error(run):
    """The reason text of a native ERROR event, or None."""
    for event in reversed(run.events):
        if event.get("status") == "ERROR":
            stages = event.get("stages") or {}
            return event.get("termination_reason") or next(
                (s.get("termination_reason") for s in stages.values() if s.get("status") == "ERROR"), None) or "UNKNOWN"
    return None


def stopped_by(run, memory):
    """None, TIME_LIMIT or MEMORY_LIMIT. Everything else is a transient fault or a broken invariant."""
    if run.reason in ("MEMORY_LIMIT", "AGGREGATE_MEMORY_LIMIT"):
        return "MEMORY_LIMIT"
    if run.reason == "STAGE_TIME_LIMIT":
        return "TIME_LIMIT"
    error = native_error(run)
    if error == "MEMORY_LIMIT":
        return "MEMORY_LIMIT"
    if error and any(word in error.lower() for word in INVARIANTS):
        raise Blocker(f"Native invariant failed: {error}")
    if error and error != "NO_VERIFIED_PREPROCESS_INCUMBENT":
        raise Transient(f"Native error: {error}")
    if run.reason or run.exit_code != 0 and not error:
        raise Transient(f"Process failed: {run.reason or 'exit'} {run.exit_code} {run.stderr[:500]}".strip())
    if not run.well_formed or not run.events or run.events[-1].get("event") != "result":
        raise Transient("Worker output is damaged or has no final result")
    require(run.memory_bytes == memory, "The worker ran with another memory ceiling", Blocker)
    return None


def cpu_seconds(run):
    samples = [e.get("cpu_seconds") for e in run.events if isinstance(e.get("cpu_seconds"), (int, float))]
    return samples[-1] if samples else None


class Backend:
    """The real measurements. Tests replace this class; nothing else starts a solver."""

    def __init__(self, protocol, models, worker=None, *, clock=time.monotonic, awake=None, stop=lambda: False, load=None):
        self.protocol, self.models, self.clock, self.stop = protocol, models, clock, stop
        self.worker = worker or Worker(manifest.WORKER, protocol)
        self.awake = awake or timing_safety().awake_seconds
        self.config = router().source_config(protocol["short_stage_seconds"], protocol["hgs"])
        self.load = load or manifest.load_instance

    def _request(self, mode, instance, **extra):
        return dict(mode=mode, instance=instance, t_max=self.protocol["short_stage_seconds"], hgs=self.protocol["hgs"],
                    memo_limit=self.protocol["memo_entry_limit"], **extra)

    def _run(self, mode, make, directory, allowance, began, log, judge):
        """Launch, watch and verify. Returns (verdict, elapsed since ``began``, facts of the process)."""
        targeted = router().targeted
        awake, facts = self.awake(), {}
        try:
            instance, request = make()
            left = allowance - (self.clock() - began)
            if left < MINIMUM_START:
                raise targeted.BudgetExpired
            margin = reserve(self.protocol, left)
            request["native_preprocess_seconds" if mode == "preprocess" else "native_final_seconds"] = left - margin
            if mode == "solve":
                request["final_cap"] = left - margin
            log.write("launch", mode=mode, allowance=allowance, native_cap=left - margin, reserve=margin)
            facts = dict(native_cap_seconds=left - margin, reserve_seconds=margin)
            run = self.worker.run(request, directory, left, stop=self.stop, log=log)
        except targeted.BudgetExpired:
            facts.update(started=False)
            return None, self.clock() - began, facts
        except OSError as error:
            raise Transient(f"Could not start or watch the worker: {error}") from error
        except ValueError as error:
            raise Blocker(f"Input or snapshot failed verification: {error}") from error
        stopped = stopped_by(run, self.protocol["worker_memory_bytes"])
        try:
            events = measure.check_events(run, mode)
        except ProtocolError as error:
            raise Transient(str(error)) from error
        try:
            verdict = judge(instance, run, events, stopped)
        except measure.NoBoundary as error:
            if stopped is None:
                raise Transient(str(error)) from error
            verdict = dict(stopped=stopped)
        except ProtocolError as error:
            raise Blocker(f"Evidence failed verification: {error}") from error
        except ValueError as error:
            raise Blocker(f"Snapshot failed verification: {error}") from error
        elapsed = self.clock() - began
        gap = elapsed - (self.awake() - awake)
        if gap > 1.:
            raise Interrupted(f"HOST_SUSPENDED for about {gap:.1f} s")
        for name, (event, at) in events.items():
            log.write("native", name=name, arrival=at - began, status=event.get("status"), UB=event.get("UB"),
                      LB=event.get("valid_LB", event.get("LB")))
        facts.update(started=True, process_wall_seconds=run.wall, exit_code=run.exit_code, watchdog=run.reason,
                     peak_rss_bytes=run.peak_rss_bytes, memory_ceiling_bytes=run.memory_bytes, stopped=stopped,
                     native_total_seconds=(run.events[-1].get("native_elapsed_seconds") if run.events else None))
        return verdict, elapsed, facts

    def preprocess(self, entry, directory, log):
        """Shared classical preprocessing. The clock starts before the instance is read."""
        total = self.protocol["total_seconds"]
        began = self.clock()

        def make():
            instance = self.load(entry)
            return instance, self._request("preprocess", instance)

        def judge(instance, run, events, stopped):
            status, seconds, snapshot, native = measure.preprocess_outcome(run, events, stopped, instance, self.config)
            witness, upper = measure.check_witness(instance, native)
            lower = native.get("LB")
            require(lower is None or upper is None or lower <= upper, "Preprocessing bounds are inconsistent")
            stages = native.get("stages") or {}
            return dict(outcome=status, native_seconds=seconds, snapshot=snapshot, witness=witness, UB=upper, LB=lower,
                        root_L3=native.get("root_L3_empty"), stages=stages, cpu_seconds=cpu_seconds(run),
                        nodes=sum(s.get("nodes") or 0 for s in stages.values()) if stages else None)

        verdict, p, facts = self._run("preprocess", make, directory, total, began, log, judge)
        return classify_preprocess(verdict, p, facts, entry, total)

    def final(self, entry, arm, algorithm, pre, directory, log):
        """One fresh final search with the allowance that preprocessing left."""
        began = self.clock()
        allowance = max(0., self.protocol["total_seconds"] - pre["p"])
        model = self.models[arm["policy"]] if algorithm == "PI" and arm["policy"] != "classical" else None
        method, snapshot = model and model["method"], pre["snapshot"]

        def make():
            instance = self.load(entry)
            router().validate_snapshot(snapshot, instance, self.config)
            extra = {}
            if model:
                path = Path(model["path"])
                path = path if path.is_absolute() else manifest.ROOT / path
                require(sha(path) == model["sha256"], "Model file changed", Blocker)
                extra = dict(branching_policy=method, model_path=str(path), strict_learned=True)
            return instance, self._request("solve", instance, algorithm=algorithm, snapshot=snapshot, **extra)

        def judge(instance, run, events, stopped):
            status, seconds, (witness, upper, lower), counts = measure.final_outcome(
                run, events, stopped, algorithm, snapshot, snapshot["sha256"], method, instance)
            native = events["final_end"][0] if "final_end" in events else {}
            return dict(outcome=status, native_seconds=seconds, witness=witness, UB=upper, LB=lower, counters=counts,
                        native_proven=native.get("status") == "PROVEN", cpu_seconds=cpu_seconds(run),
                        native_reported=bool(native.get("witness")), fallbacks=native.get("learned_fallback_count"),
                        native_search_seconds=native.get("native_search_seconds"))

        verdict, f, facts = self._run("solve", make, directory, allowance, began, log, judge)
        return classify_final(verdict, f, facts, pre, allowance, self.protocol["total_seconds"])


def classify_preprocess(verdict, p, facts, entry, total):
    verdict = verdict or {}
    outcome, stopped, snapshot = verdict.get("outcome"), facts.get("stopped"), verdict.get("snapshot")
    reason = None
    if stopped == "MEMORY_LIMIT" or (outcome or "").endswith("MEMORY_LIMIT"):
        status, reason = "RESOURCE_LIMIT", "Memory ceiling, allocation failure or the 10,000,000-entry memo limit"
    elif outcome == "NO_VERIFIED_PREPROCESS_INCUMBENT":
        raise Transient("NO_VERIFIED_PREPROCESS_INCUMBENT")
    elif outcome == "PREPROCESS_PROVEN" and p <= total:
        status = "PREPROCESS_PROVEN"
    elif snapshot is not None and outcome is None and stopped is None and total - p >= MINIMUM_START:
        status = "ROUTE_ELIGIBLE"
    else:
        status = "TIME_LIMIT_PREPROCESS"
        reason = "Preprocessing used the whole allowance"
        if outcome == "PREPROCESS_TIME_LIMIT" and stopped is None and p < total - 1.:
            raise Transient(f"The worker reported a time limit after only {p:.3f} s")
    if status not in ("PREPROCESS_PROVEN", "ROUTE_ELIGIBLE"):
        snapshot = None
    upper, lower = verdict.get("UB"), verdict.get("LB")
    if status == "TIME_LIMIT_PREPROCESS" and outcome == "PREPROCESS_PROVEN":
        lower = None  # a proof that arrived too late is not evidence inside the budget
    return dict(status=status, reason=reason, p=p, snapshot=snapshot, witness=verdict.get("witness"), UB=upper, LB=lower,
                root_L3=verdict.get("root_L3"), stages=verdict.get("stages") or {}, nodes=verdict.get("nodes"),
                native_seconds=verdict.get("native_seconds"), cpu_seconds=verdict.get("cpu_seconds"),
                route_statistic=None if upper is None else upper - (entry["m"] - entry["C"]), process=facts)


def classify_final(verdict, f, facts, pre, allowance, total):
    verdict = verdict or {}
    outcome, stopped = verdict.get("outcome"), facts.get("stopped")
    reason, late = None, False
    if stopped == "MEMORY_LIMIT" or (outcome or "").endswith("MEMORY_LIMIT"):
        status, reason = "RESOURCE_LIMIT", "Memory ceiling, allocation failure or the 10,000,000-entry memo limit"
    elif outcome == "PROVEN" and pre["p"] + f <= total:
        status = "PROVEN"
    else:
        status, late = "TIME_LIMIT_FINAL", bool(verdict.get("native_proven"))
        reason = "The proof arrived after the allowance" if late else "No proof inside the allowance"
        if outcome == "FINAL_TIME_LIMIT" and stopped is None and facts.get("started") and f < allowance - 1.:
            raise Transient(f"The worker reported a time limit after only {f:.3f} s of {allowance:.3f} s")
    own = bool(verdict.get("native_reported")) and not late
    source = verdict if own else pre
    return dict(status=status, reason=reason, f=f, allowance=allowance, late_response=late, witness=source["witness"],
                UB=source["UB"], LB=source["LB"], evidence="final search" if own else "preprocessing snapshot",
                counters=verdict.get("counters") or {}, fallbacks=verdict.get("fallbacks"),
                native_seconds=verdict.get("native_seconds"), native_search_seconds=verdict.get("native_search_seconds"),
                cpu_seconds=verdict.get("cpu_seconds"), process=facts)


def rename_streams(directory):
    """Use the agreed raw file names and flush them. Runs after the clock has stopped."""
    directory, hashes = Path(directory), {}
    for old, new in STREAMS.items():
        if (directory / old).exists():
            os.replace(directory / old, directory / new)
        elif not (directory / new).exists():
            (directory / new).write_bytes(b"")
    for name in ("request.json", "stdout.log", "stderr.log", "events.jsonl"):
        path = directory / name
        if path.exists():
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
            hashes[name] = sha(path)
    return hashes


# --- signals ----------------------------------------------------------------------------------------------------------

class StopSignals:
    """First Ctrl+C: stop after this arm. Second Ctrl+C, SIGTERM or Ctrl+Break: stop now."""

    def __init__(self):
        self.count, self.now = 0, False

    def interrupt(self, *_):
        self.count += 1
        self.now = self.now or self.count > 1

    def terminate(self, *_):
        self.now = True

    @property
    def mode(self):
        return "immediate" if self.now else "after-arm" if self.count else None

    def install(self):
        signal.signal(signal.SIGINT, self.interrupt)
        for name in ("SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), self.terminate)
