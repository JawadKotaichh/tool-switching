"""R5 measurements: classify one native run, verify its evidence and charge its time."""
from __future__ import annotations

import math

from . import configs as r8
from .common import ProtocolError, require, router
from .worker import Refused

PROVEN = ("PREPROCESS_PROVEN", "PROVEN")
PREPROCESS_FAILED = ("NO_VERIFIED_PREPROCESS_INCUMBENT", "PREPROCESS_TIME_LIMIT", "PREPROCESS_MEMORY_LIMIT")
FINAL_FAILED = ("FINAL_TIME_LIMIT", "FINAL_MEMORY_LIMIT")
STATUSES = PROVEN + PREPROCESS_FAILED + FINAL_FAILED
STAGE_EVENTS = ("PE_short", "PIH_short", "HGS")
PATHS = {
    "direct": (("accepted", "preprocess_begin", "preprocess_end", "route", "final_begin", "final_end", "result"),
               ("accepted", "preprocess_begin", "preprocess_end", "result")),
    "preprocess": (("accepted", "preprocess_begin", "preprocess_end", "result"),),
    "solve": (("accepted", "final_begin", "final_end", "result"),),
}
# Fields the instrumented copy adds to a stage. The canonical snapshot schema has no room for them.
INSTRUMENTED = {"bound_evaluations", "mst_evaluations", "memo_hits", "branching_decisions", "search_setup_seconds",
                "root_bound_seconds", "final_witness_verification_seconds"}
COUNTERS = {"nodes": "nodes", "bound_evaluations": "bound_evaluations", "mst_evaluations": "mst_evaluations",
            "memo_hits": "memo_hits", "branching_decisions": "branching_decisions",
            "native_search_seconds": "native_search_seconds"}
LEARNED = {"scored_decisions": "scored_decisions", "feature_seconds": "feature_seconds",
           "inference_seconds": "inference_seconds", "model_load_seconds": "model_load_setup_seconds"}


class Infrastructure(Exception):
    """A diagnosed host fault. Only this may be retried."""


class NoBoundary(ProtocolError):
    """The run stopped where no stage can be charged reliably."""


def final_result(status, wall, preprocess, final, *, preprocess_cap, final_cap, tolerance):
    """Split measured wall time and apply the timeout-aware charge."""
    require(status in STATUSES, f"Unknown outcome: {status}")
    require(all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in (wall, preprocess, final)),
            "Invalid time component")
    other = wall - preprocess - final
    require(other >= -tolerance, "Stage times exceed the measured wall time")
    other = max(0., other)
    if status in PROVEN:
        charged = wall
    elif status in PREPROCESS_FAILED:
        require(final == 0, "A failed preprocessing run cannot have final search time")
        charged = other + max(preprocess, preprocess_cap)
    else:
        charged = other + preprocess + max(final, final_cap)
    return dict(wall_seconds=wall, preprocess_seconds=preprocess, final_seconds=final, other_seconds=other,
                charged_seconds=charged)


def check_events(run, mode):
    names = [event.get("event") for event in run.events]
    main = [name for name in names if name not in STAGE_EVENTS]
    require(any(tuple(main) == path[:len(main)] for path in PATHS[mode]), "Native events are out of order")
    require(len(run.arrivals) == len(run.events), "An event has no parent timestamp")
    return {name: (event, at) for name, event, at in zip(names, run.events, run.arrivals)}


def stop_reason(run, memory):
    """None for a normal end, otherwise the limit that stopped the process."""
    if run.reason in ("GLOBAL_DEADLINE", "AGGREGATE_MEMORY_LIMIT", "CONTROLLER_INTERRUPTED", "PROCESS_START_ERROR"):
        raise Infrastructure(run.reason)
    require(run.memory_bytes == memory, "The worker ran without the full agreed memory")
    if run.reason == "STAGE_TIME_LIMIT":
        return "TIME_LIMIT"
    if run.reason == "MEMORY_LIMIT":
        return "MEMORY_LIMIT"
    require(run.reason is None, f"Unexplained worker failure: {run.reason} {run.stderr}".strip())
    last = run.events[-1] if run.events else {}
    require(run.well_formed and last.get("event") == "result", "Worker output is damaged or has no final result")
    require(run.exit_code == 0, f"Worker stopped with an error: {last.get('termination_reason')} {run.stderr}".strip())
    return None


def stage(run, events, name):
    """Return (entered, native result or None, exclusive seconds) for one stage."""
    begin, end = events.get(f"{name}_begin"), events.get(f"{name}_end")
    if begin is None:
        return False, None, 0.
    if end is None:
        return True, None, run.ended - begin[1]
    return True, end[0], float(end[0]["stage_seconds"])


def check_witness(instance, value):
    """Verify a reported order and upper bound with the independent KTNS oracle."""
    witness, upper = value.get("witness"), value.get("UB")
    if not witness:
        return None, None
    require(all(type(j) is int for j in witness) and sorted(witness) == list(range(instance["n"]))
            and router().balanced.witness_objective(instance, witness) == upper, "Invalid witness or objective")
    return witness, upper


def snapshot_of(instance, native, seconds, config):
    """Turn native preprocessing output into a validated canonical snapshot."""
    canonical = router()
    state = {key: value for key, value in native.items() if key != "stages"}
    state["stages"] = {name: {k: v for k, v in part.items() if k not in INSTRUMENTED}
                       for name, part in native["stages"].items()}
    state["stages"].setdefault("PIH_short", dict(status="NOT_RUN", wall_seconds=0.))
    state["stages"].setdefault("HGS", dict(status="NOT_REQUIRED", wall_seconds=0.))
    try:
        snapshot = canonical.snapshot_from(instance, state, seconds, config)
        return canonical.validate_snapshot(snapshot, instance, config)
    except (KeyError, TypeError) as error:
        raise ProtocolError(f"Preprocessing evidence is incomplete: {error}") from error


def preprocess_outcome(run, events, stopped, instance, config):
    """Return (status or None to continue, seconds, snapshot, partial evidence)."""
    entered, native, seconds = stage(run, events, "preprocess")
    if not entered:
        raise NoBoundary("The run stopped before preprocessing began")
    if native is None:
        if stopped is None:
            raise ProtocolError("Preprocessing ended without a result")
        partial = next((run.events[i] for i in range(len(run.events) - 1, -1, -1)
                        if run.events[i].get("event") in STAGE_EVENTS), {})
        return f"PREPROCESS_{stopped}", seconds, None, partial
    status = native.get("status")
    if stopped is not None and status == "PREPROCESS_PROVEN":
        return f"PREPROCESS_{stopped}", seconds, None, native  # not verified before the limit, so not a proof
    if status in ("PREPROCESS_PROVEN", "PREPROCESS_COMPLETE"):
        snapshot = snapshot_of(instance, native, seconds, config)
        return ("PREPROCESS_PROVEN" if status == "PREPROCESS_PROVEN" else None), seconds, snapshot, native
    if status == "ERROR" and native.get("termination_reason") == "NO_VERIFIED_PREPROCESS_INCUMBENT":
        return "NO_VERIFIED_PREPROCESS_INCUMBENT", seconds, None, native
    require(status in ("TIME_LIMIT", "MEMORY_LIMIT"), f"Preprocessing failed: {native.get('termination_reason')}")
    return f"PREPROCESS_{status}", seconds, None, native


def verify_final(native, algorithm, snapshot, snapshot_id, method, instance):
    """Check the start state, model use, witness and proof of a final search."""
    if "witness" not in native:
        require(native.get("status") in ("TIME_LIMIT", "MEMORY_LIMIT"), "Final result has no witness")
        return snapshot["witness"], snapshot["UB"], snapshot["LB"]
    for key, expected in (("algorithm", algorithm), ("snapshot_sha256", snapshot_id), ("initial_UB", snapshot["UB"]),
                          ("initial_LB", snapshot["LB"]), ("initial_witness", snapshot["witness"])):
        require(native.get(key) == expected, f"Final search started from a different state: {key}")
    if method is None:
        require("branching_policy" not in native, "A classical arm used a learned model")
    else:
        require(native.get("branching_policy") == method and native.get("learned_fallback_count") == 0
                and native.get("learned_policy_degraded") is False, "The learned model was replaced or degraded")
        require(sum(native[LEARNED[k]] for k in ("feature_seconds", "inference_seconds", "model_load_seconds"))
                <= native["stage_seconds"] + 1e-6, "Model time exceeds the final stage")
    witness, upper = check_witness(instance, native)
    lower = native["valid_LB"]
    require(type(lower) is int and snapshot["LB"] <= lower <= upper <= snapshot["UB"], "Invalid final bounds")
    if native["status"] == "PROVEN":
        require(native["global_optimality_proven"] is True and native["search_scope"] == "global"
                and lower == upper == native["optimal_objective"], "The proof is not verified")
    return witness, upper, lower


def stage_times(native):
    """Status and seconds of each short stage that reported a result."""
    return {name: dict(status=part["status"], wall_seconds=part["wall_seconds"])
            for name, part in sorted((native.get("stages") or {}).items())}


def counters(entered, native, learned):
    """Zero means the work certainly did not happen. None means it was not observed."""
    native = native or {}
    result = {key: native.get(name) if entered else 0 for key, name in COUNTERS.items()}
    result.update({key: native.get(name) if entered and learned else 0 for key, name in LEARNED.items()})
    result["root_lower_bound"] = native.get("root_LB")
    return result


def final_outcome(run, events, stopped, algorithm, snapshot, snapshot_id, method, instance):
    entered, native, seconds = stage(run, events, "final")
    if not entered:
        raise NoBoundary("The run stopped between stages")
    begin = events["final_begin"][0]
    require(begin["algorithm"] == algorithm and begin["learned"] is (method is not None), "Wrong final arm started")
    if native is None:
        require(stopped is not None, "Final search ended without a result")
        status, evidence = f"FINAL_{stopped}", (snapshot["witness"], snapshot["UB"], snapshot["LB"])
    else:
        require(native.get("status") in ("PROVEN", "TIME_LIMIT", "MEMORY_LIMIT"),
                f"Final search failed: {native.get('termination_reason')}")
        evidence = verify_final(native, algorithm, snapshot, snapshot_id, method, instance)
        status = "PROVEN" if native["status"] == "PROVEN" else f"FINAL_{native['status']}"
        if stopped is not None:  # the parent limit fired before the result could be accepted
            status = f"FINAL_{stopped}"
    return status, seconds, evidence, counters(True, native, method is not None)


class Meter:
    """Runs one measured invocation. The clocks and worker are replaceable in tests."""

    def __init__(self, protocol, worker, load, config, clock, awake, timing_fault):
        self.protocol, self.worker, self.load, self.config = protocol, worker, load, config
        self.clock, self.awake, self.timing_fault = clock, awake, timing_fault

    def request(self, mode, instance, **extra):
        return dict(mode=mode, instance=instance, t_max=self.protocol["short_stage_seconds"],
                    hgs=self.protocol["hgs"], memo_limit=self.protocol["memo_entry_limit"], **extra)

    def _timed(self, entry, directory, mode, cap, make_request, judge):
        """Time loading, launch, search, verification and shutdown with one parent clock."""
        awake = self.awake()
        began = self.clock()
        instance = self.load(entry)
        try:
            run = self.worker.run(make_request(instance), directory, cap)
        except Refused as error:
            raise Infrastructure(str(error)) from error
        problem = verdict = None
        try:
            stopped = stop_reason(run, self.protocol["worker_memory_bytes"])
            events = check_events(run, mode)
            if "accepted" in events:
                accepted = events["accepted"][0]
                require(accepted["memory_bytes"] == self.protocol["worker_memory_bytes"]
                        and accepted["memo_limit"] == self.protocol["memo_entry_limit"], "Worker limits differ")
            verdict = judge(run, events, stopped, instance)
        except (NoBoundary, Infrastructure) as error:
            problem = error
        ended = self.clock()
        run.seal()
        wall, awake = ended - began, self.awake() - awake
        times = dict(began_monotonic=began, ended_monotonic=ended, awake_seconds=awake, process_wall_seconds=run.wall,
                     process_cap_seconds=cap)
        fault = (self.timing_fault(dict(wall_seconds=run.wall, process_cap=cap))
                 or self.timing_fault(dict(wall_seconds=wall, process_cap=math.inf, awake_seconds=awake)))
        if fault:
            raise Infrastructure(fault, times, run)
        if isinstance(problem, Infrastructure):
            raise Infrastructure(str(problem), times, run)
        if problem is not None:
            raise problem
        caps = dict(preprocess_cap=self.protocol.preprocessing_cap, final_cap=self.protocol.final_cap(instance["n"]),
                    tolerance=self.protocol["component_tolerance_seconds"])
        resources = dict(memory_bytes=run.memory_bytes, memo_limit=self.protocol["memo_entry_limit"],
                         peak_rss_bytes=run.peak_rss_bytes, exit_code=run.exit_code, stop_reason=run.reason)
        return verdict, wall, caps, dict(timing=times, resources=resources, raw_sha256=run.raw)

    def _full_limit(self, status, stopped, seconds, native_cap):
        """A native time limit is a solver result only if the stage really used its time."""
        require(stopped is not None or not status.endswith("TIME_LIMIT")
                or seconds >= native_cap - self.protocol["component_tolerance_seconds"],
                "The worker reported a time limit before its cap")

    def direct(self, entry, choice, model, directory):
        """Primary measurement: one fresh cold process for the whole solver."""
        prep_cap, final_cap = self.protocol.preprocessing_cap, self.protocol.final_cap(entry["n_jobs"])
        native_prep, native_final = self.protocol.native_cap(prep_cap), self.protocol.native_cap(final_cap)

        def make(instance):
            extra = {} if model is None else dict(branching_policy=model["method"], model_path=model["file"],
                                                  strict_learned=True)
            return self.request("direct", instance, threshold=choice["threshold"], final_cap=final_cap,
                                native_preprocess_seconds=native_prep, native_final_seconds=native_final, **extra)

        def judge(run, events, stopped, instance):
            status, prep_seconds, snapshot, native = preprocess_outcome(run, events, stopped, instance, self.config)
            base = dict(preprocess=prep_seconds, final=0., route=None, routing_seconds=0., gap=None, learned_used=False,
                        stages=stage_times(native))
            if status is not None:
                self._full_limit(status, stopped, prep_seconds, native_prep)
                require("route" not in events, "A finished preprocessing run was still routed")
                proven = status == "PREPROCESS_PROVEN"
                witness, upper = check_witness(instance, native)
                return dict(base, status=status, witness=witness, UB=upper, LB=native.get("LB"),
                            objective=upper if proven else None, metrics=counters(False, None, False))
            if "route" not in events:
                raise NoBoundary("The run stopped before routing")
            expected = r8.route(snapshot["UB"], instance["m"], instance["c"], choice["threshold"])
            require(events["route"][0]["route"] == expected, "Native routing differs from the canonical rule")
            method = model["method"] if model is not None and expected == "PI" else None
            status, seconds, (witness, upper, lower), metrics = final_outcome(
                run, events, stopped, expected, snapshot, "native-direct", method, instance)
            self._full_limit(status, stopped, seconds, native_final)
            return dict(base, status=status, final=seconds, route=expected, gap=snapshot["gap"],
                        routing_seconds=events["route"][0]["routing_seconds"], learned_used=method is not None,
                        witness=witness, UB=upper, LB=lower, objective=upper if status == "PROVEN" else None,
                        metrics=metrics)

        verdict, wall, caps, evidence = self._timed(entry, directory, "direct", prep_cap + final_cap, make, judge)
        times = final_result(verdict["status"], wall, verdict.pop("preprocess"), verdict.pop("final"), **caps)
        evidence["caps"] = dict(preprocess_requested=prep_cap, preprocess_native=native_prep,
                                final_requested=final_cap, final_native=native_final, parent=prep_cap + final_cap)
        return {**verdict, **times, **evidence, "proof": verdict["status"] in PROVEN}

    def snapshot(self, entry, directory):
        """Matched mode: one fresh preprocessing run shared by this repetition's arms."""
        cap = self.protocol.preprocessing_cap
        native_cap = self.protocol.native_cap(cap)

        def judge(run, events, stopped, instance):
            status, seconds, snapshot, native = preprocess_outcome(run, events, stopped, instance, self.config)
            if status is None and stopped is not None:
                status, snapshot = f"PREPROCESS_{stopped}", None
            self._full_limit(status or "", stopped, seconds, native_cap)
            witness, upper = check_witness(instance, native)
            return dict(status=status or "ROUTE_ELIGIBLE", stages=stage_times(native), preprocess_seconds=seconds, snapshot=snapshot,
                        snapshot_id=snapshot and snapshot["sha256"], witness=witness, UB=upper, LB=native.get("LB"),
                        objective=upper if status == "PREPROCESS_PROVEN" else None,
                        proof=status == "PREPROCESS_PROVEN")

        verdict, wall, _, evidence = self._timed(
            entry, directory, "preprocess", cap,
            lambda instance: self.request("preprocess", instance, native_preprocess_seconds=native_cap), judge)
        return {**verdict, "wall_seconds": wall, **evidence,
                "caps": dict(preprocess_requested=cap, preprocess_native=native_cap, parent=cap)}

    def arm(self, entry, arm, model, snapshot, directory):
        """Matched mode: one final-search arm from the shared snapshot."""
        require(snapshot["status"] == "ROUTE_ELIGIBLE", "Only a routable snapshot has final arms")
        cap = self.protocol.final_cap(entry["n_jobs"])
        native_cap = self.protocol.native_cap(cap)
        method = model and model["method"]

        def make(instance):
            router().validate_snapshot(snapshot, instance, self.config)
            extra = {} if model is None else dict(branching_policy=method, model_path=model["file"], strict_learned=True)
            return self.request("solve", instance, algorithm=arm["algorithm"], snapshot=snapshot, final_cap=cap,
                                native_final_seconds=native_cap, **extra)

        def judge(run, events, stopped, instance):
            status, seconds, (witness, upper, lower), metrics = final_outcome(
                run, events, stopped, arm["algorithm"], snapshot, snapshot["sha256"], method, instance)
            self._full_limit(status, stopped, seconds, native_cap)
            return dict(status=status, final=seconds, witness=witness, UB=upper, LB=lower, metrics=metrics,
                        objective=upper if status == "PROVEN" else None, route=arm["algorithm"],
                        learned_used=method is not None, snapshot_id=snapshot["sha256"], gap=snapshot["gap"])

        verdict, wall, caps, evidence = self._timed(entry, directory, "solve", cap, make, judge)
        times = final_result(verdict["status"], wall, 0., verdict.pop("final"), **caps)
        return {**verdict, **times, **evidence, "proof": verdict["status"] == "PROVEN",
                "caps": dict(final_requested=cap, final_native=native_cap, parent=cap)}
