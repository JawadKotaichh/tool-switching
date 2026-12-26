"""Test doubles. Nothing here starts a solver or touches tracked result folders."""
from __future__ import annotations

import itertools
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from experiments.r2_r5_r8 import campaign, configs, external, measure, protocol
from experiments.r2_r5_r8.common import ROOT, digest, dumps, router, sha
from experiments.r2_r5_r8.worker import Run

FIXTURES = ROOT / "PI-B&B/tests/fixtures"
BUILD = dict(build_type="Release", compiler="mock")
APPROVAL = dict(approved_by="TEST_ONLY", approved_on="TEST_ONLY", statement="TEST_ONLY fixture")
JOBS = [[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 0, 1]]  # Section 6.3 counterexample
WEAK = [0, 3, 2, 4, 1]
HARD = [JOBS[j] for j in WEAK]  # the same jobs, numbered so that the input order is poor


def ktns(matrix, capacity, order):
    """Independent oracle: cheapest magazine sequence over every legal magazine state."""
    tools = range(len(matrix[0]))
    states = None
    for job in order:
        need = {t for t in tools if matrix[job][t]}
        spare = [t for t in tools if t not in need]
        current = {}
        for extra in itertools.combinations(spare, min(capacity - len(need), len(spare))):
            magazine = frozenset(need | set(extra))
            current[magazine] = 0 if states is None else min(
                cost + len(magazine - old) for old, cost in states.items())
        states = current
    return min(states.values())


def optimum(matrix, capacity):
    return min(ktns(matrix, capacity, order) for order in itertools.permutations(range(len(matrix))))


def make_instance(matrix, capacity, name="fixture"):
    return router().identity(dict(parent_id=name, family="TEST_ONLY", n=len(matrix), m=len(matrix[0]), c=capacity,
                                  requirements=matrix))


def make_entry(instance, role="validation", cohort="fixture", **extra):
    file = FIXTURES / "repeated_tools.ssp"  # gives the entry a real path and hash; mocks never read it
    return dict(instance_id=instance["instance_id"], canonical_sha256=sha(file), n_jobs=instance["n"],
                n_tools=instance["m"], capacity=instance["c"], role=role, group_id=instance["instance_id"],
                cohort=cohort, path=file.relative_to(ROOT).as_posix(), **extra)


def temporary(case):
    folder = Path(tempfile.mkdtemp(prefix="ssp-r2-r5-r8-test-"))
    case.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


class Clock:
    def __init__(self):
        self.now = self.awake = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds, asleep=False):
        self.now += seconds
        self.awake += 0 if asleep else seconds


def preprocessing(instance, *, proven=False, seconds=20., witness=None):
    """Native preprocessing output in the instrumented format."""
    canonical = router()
    witness = witness or list(range(instance["n"]))
    upper = canonical.balanced.witness_objective(instance, witness)
    first = canonical.balanced.witness_objective(instance, list(range(instance["n"])))
    lower = upper if proven else min(upper - 1, 0)
    assert lower >= 0, "fixture leaves no gap"
    short = dict(status="PROVEN" if proven else "TIME_LIMIT", termination_reason="x", UB=upper, witness=witness, nodes=5,
                 nonexact_prunes=0, root_LB=0, certified_LB=lower, wall_seconds=.001, valid_LB_promoted=proven,
                 proves_optimality=proven, first_candidate=dict(policy="PE_INPUT_ORDER", UB=first, wall_seconds=.0001),
                 cpu_seconds=None, bound_evaluations=7)
    stages = dict(PE_short=short)
    if not proven:
        stages["PIH_short"] = dict(short, status="TREE_COMPLETE", nonexact_prunes=1, certified_LB=None,
                                   first_candidate=None)
    return dict(status="PREPROCESS_PROVEN" if proven else "PREPROCESS_COMPLETE", root_L3_empty=0, UB=upper, LB=lower,
                witness=witness, proving_stage="PE_short" if proven else None, PIH_TIMED_OUT=False,
                PIH_NONEXACT_RULE_USED=not proven, stages=stages, stage_seconds=seconds)


def search(request, snapshot, *, proven=True, seconds=30.):
    """Native final search output for a mock proof or a legitimate time limit."""
    method = request.get("branching_policy") if request["algorithm"] == "PI" else None
    result = dict(status="PROVEN" if proven else "TIME_LIMIT", termination_reason="x", algorithm=request["algorithm"],
                  snapshot_sha256=snapshot["sha256"], initial_UB=snapshot["UB"], initial_LB=snapshot["LB"],
                  initial_witness=snapshot["witness"], witness=snapshot["witness"], UB=snapshot["UB"],
                  valid_LB=snapshot["UB"] if proven else snapshot["LB"], global_optimality_proven=proven,
                  search_scope="global", optimal_objective=snapshot["UB"] if proven else None, nodes=11, root_LB=1,
                  native_search_seconds=seconds, stage_seconds=seconds)
    if method:
        result.update(branching_policy=method, learned_fallback_count=0, learned_policy_degraded=False,
                      feature_seconds=.1, inference_seconds=.2, model_load_setup_seconds=.3, scored_decisions=4)
    return result


class MockWorker:
    """Plays a script against a mock clock. ``plan(request)`` returns behaviour overrides."""

    def __init__(self, clock, behave=lambda request: {}, *, sha256="a" * 64, memory=None):
        self.clock, self.behave, self.sha256, self.build = clock, behave, sha256, BUILD
        self.memory, self.calls, self.active, self.preflights = memory, [], 0, 0

    def preflight(self):
        self.preflights += 1

    def run(self, request, directory, cap):
        assert self.active == 0, "timed workers overlap"
        self.active += 1
        try:
            return self._run(dict(request), Path(directory), cap)
        finally:
            self.active -= 1

    def _run(self, request, directory, cap):
        self.calls.append(request)
        rule = self.behave(request)
        if "raise" in rule:
            raise rule["raise"]
        directory.mkdir(parents=True)
        (directory / "stdout.jsonl").write_text("mock\n", encoding="utf-8")
        for name in ("request.json", "stderr.txt"):
            (directory / name).write_text("", encoding="utf-8")
        began, events, arrivals = self.clock(), [], []

        def emit(name, value=None, after=0.):
            self.clock.advance(after)
            events.append(dict(value or {}, event=name))
            arrivals.append(self.clock())

        emit("accepted", dict(memory_bytes=request.get("memory", self.memory or 8589934592),
                              memo_limit=request["memo_limit"]))
        steps = self._steps(request, rule)
        stop = rule.get("stop_after")
        reason = None
        for name, value, after in steps:
            emit(name, value, after)
            if name == stop:
                self.clock.advance(rule.get("then", 0.))
                reason = rule.get("reason", "STAGE_TIME_LIMIT")
                break
        self.clock.advance(rule.get("sleep", 0.), asleep=True)
        run = Run(began, self.clock(), events, arrivals, rule.get("reason") if reason is None else reason,
                  rule.get("exit_code", 0), rule.get("memory", self.memory or 8589934592),
                  directory=directory)
        rule.get("edit", lambda run: None)(run)
        return run

    def _steps(self, request, rule):
        instance, mode = request["instance"], request["mode"]
        status = None
        if mode != "solve":
            seconds = rule.get("prep", 20.)
            state = rule.get("state") or preprocessing(instance, proven=rule.get("preproven", False), seconds=seconds)
            status = state["status"]
            yield "preprocess_begin", None, .25
            yield "preprocess_end", state, seconds
            if mode == "preprocess" or status != "PREPROCESS_COMPLETE":
                yield "result", dict(status=status), .75
                return
            gap = state["UB"] - (instance["m"] - instance["c"])
            assert isinstance(gap, int)
            request["algorithm"] = configs.route(state["UB"], instance["m"], instance["c"], request["threshold"])
            snapshot = dict(sha256="native-direct", **{k: state[k] for k in ("UB", "LB", "witness")})
            yield "route", dict(route=request["algorithm"], routing_seconds=0.), 0.
        else:
            snapshot = request["snapshot"]
        seconds = rule.get("final", 30.)
        yield "final_begin", dict(algorithm=request["algorithm"],
                                  learned=request["algorithm"] == "PI" and "branching_policy" in request), .0
        final = rule.get("result") or search(request, snapshot, proven=rule.get("proven", True), seconds=seconds)
        final.update(rule.get("change", {}))
        yield "final_end", final, seconds
        yield "result", dict(status=final["status"]), .75


def meter(rules, worker, clock, load):
    config = router().source_config(rules["short_stage_seconds"], rules["hgs"])
    return measure.Meter(rules, worker, load, config, clock, lambda: clock.awake, protocol.timing_safety().timing_fault)


class Fixture(unittest.TestCase):
    """Isolated locks and a small test-only protocol identity with the real numbers."""

    def setUp(self):
        self.folder = temporary(self)
        patcher = patch.object(campaign, "HOST_LOCK", self.folder / "host.lock")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.rules = protocol.for_tests()
        self.clock = Clock()


def model_manifest(folder, *, selection=None, test_only=True, **changes):
    file = Path(folder) / "mock.sspmodel"
    if not file.exists():
        file.write_bytes(b"TEST_ONLY model bytes")
    entry = dict(policy="mock-mlp", method="mlp", seed=42, path="mock.sspmodel", sha256=sha(file),
                 feature_schema_sha256=configs.feature_schema_sha256(),
                 training=dict(dataset_sha256="1" * 64, roster_sha256="2" * 64, provenance="TEST_ONLY"))
    entry.update(changes)
    document = dict(schema_version=1, kind="frozen_models", test_only=test_only, models=[entry])
    if selection:
        document["threshold_selection"] = selection
    path = Path(folder) / f"models-{digest(document)[:8]}.json"
    path.write_bytes(dumps(document))
    return path


def external_fixture():
    result = []
    for name, trivial in (("repeated_tools", False), ("zero_switch", True)):
        path = FIXTURES / f"{name}.ssp"
        n, m, c, _ = external.read_canonical(path.read_bytes())
        result.append(dict(instance_id=f"TEST_EXTERNAL_{name}", canonical_sha256=sha(path), n_jobs=n, n_tools=m,
                           capacity=c, role=external.ROLE, group_id=name, cohort=external.FAMILY,
                           structurally_trivial=trivial, path=path.relative_to(ROOT).as_posix()))
    return result


def roster(entries, *, test_only=True, **changes):
    return {**dict(schema_version=1, kind="classical_partition", test_only=test_only, approval=APPROVAL,
                   instances=entries), **changes}


def catalog_entry(row, role, cohort="fixture"):
    return dict({k: row[k] for k in ("instance_id", "canonical_sha256", "n_jobs", "n_tools", "capacity", "group_id")},
                role=role, cohort=cohort)
