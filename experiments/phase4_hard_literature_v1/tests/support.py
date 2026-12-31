"""Test doubles for Phase 4. Mock clocks and workers; no production instance is ever solved here."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import tempfile

from experiments.phase4_hard_literature_v1 import adapter, analyze, journal, manifest, run
from experiments.r2_r5_r8.common import csv_bytes, dumps
from experiments.r2_r5_r8.tests.support import HARD, Clock, make_instance, optimum, preprocessing, search
from experiments.r2_r5_r8.worker import Run

PROTOCOL = manifest.load_protocol()
MODELS = dict(old=dict(method="mlp", path=str(manifest.PACKAGE / "protocol.json"), sha256=manifest.sha(manifest.PACKAGE / "protocol.json")),
              m3=dict(method="mlp", path=str(manifest.PACKAGE / "SPEC.md"), sha256=manifest.sha(manifest.PACKAGE / "SPEC.md")))
HASHES = dict(protocol="p" * 64, frozen="f" * 64, worker="w" * 64, revision="r" * 40, models={k: v["sha256"] for k, v in MODELS.items()})


def temporary(case):
    folder = Path(tempfile.mkdtemp(prefix="ssp-phase4-test-"))
    case.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    return folder


def entry(index=0, matrix=HARD, capacity=3, cohort="CR30", family="Crama"):
    instance = make_instance(matrix, capacity, f"fixture-{index}")
    return dict(roster_index=index, instance_id=f"fixture-{index}", family=family, cohort=cohort, n=instance["n"], m=instance["m"],
                C=capacity, path="unused", raw_sha256="0" * 64, normalized_sha256="1" * 64, fingerprint=instance["fingerprint"],
                **manifest.structure(matrix, capacity)), instance


def exposure(entries):
    return [dict(roster_index=e["roster_index"], instance_id=e["instance_id"], old="no_known_exposure", m3="no_known_exposure",
                 stratum="neither_seen") for e in entries]


class FakeWorker:
    """Plays native output against a mock clock. ``script(request)`` returns overrides for one call."""

    def __init__(self, clock, script=lambda request: {}):
        self.clock, self.script, self.calls = clock, script, []

    def run(self, request, directory, cap, *, stop=lambda: False, log=None):
        self.calls.append(dict(request, cap=cap))
        rule = self.script(request)
        if "raise" in rule:
            raise rule["raise"]
        directory = Path(directory)
        (directory / "request.json").write_text(json.dumps(dict(mode=request["mode"])), encoding="utf-8")
        began, events, arrivals = self.clock(), [], []

        def emit(name, value=None, after=0.):
            self.clock.advance(after, asleep=rule.get("asleep", False))
            events.append(dict(value or {}, event=name, native_elapsed_seconds=self.clock() - began))
            arrivals.append(self.clock())

        duration = rule.get("seconds", 1.)
        emit("accepted", after=rule.get("launch", .1))
        if request["mode"] == "preprocess":
            emit("preprocess_begin")
            native = preprocessing(request["instance"], proven=rule.get("proven", False), seconds=duration)
            name, status = "preprocess_end", native["status"]
        else:
            emit("final_begin", dict(algorithm=request["algorithm"], learned="model_path" in request))
            native = search(request, request["snapshot"], proven=rule.get("proven", True), seconds=duration)
            native.update(branching_decisions=7, cpu_seconds=duration)
            if rule.get("proven") is False:
                native["valid_LB"] = request["snapshot"]["LB"]
            name, status = "final_end", native["status"]
        native.update(rule.get("native", {}))
        for stage in rule.get("partial", ()):
            emit(stage[0], stage[1])
        reason, code, formed = rule.get("reason"), rule.get("exit_code", 0), rule.get("well_formed", True)
        if rule.get("killed"):
            self.clock.advance(cap)
            reason, formed = reason or "STAGE_TIME_LIMIT", True
        elif rule.get("crash"):
            pass
        else:
            emit(name, dict(native, stage_seconds=duration), after=duration)
            emit("result", dict(status=native["status"]), after=rule.get("shutdown", .01))
        (directory / "stdout.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
        (directory / "stderr.txt").write_text(rule.get("stderr", ""), encoding="utf-8")
        return Run(began, self.clock(), events, arrivals, reason, code, PROTOCOL["worker_memory_bytes"], formed, 20_000_000,
                   rule.get("stderr", ""), directory)


class Study:
    """A small mocked campaign in a temporary folder."""

    def __init__(self, case, count=2, script=lambda request: {}, protocol=PROTOCOL, **options):
        self.root, self.clock, self.protocol = temporary(case), Clock(), protocol
        made = [entry(i, cohort="CR30" if i % 2 == 0 else "CA30", family="Crama" if i % 2 == 0 else "Catanzaro") for i in range(count)]
        self.entries, self.instances = [e for e, _ in made], {e["instance_id"]: i for e, i in made}
        self.worker, self.options = FakeWorker(self.clock, script), options
        plan = manifest.run_plan(self.entries)
        journal.write(self.root / "manifest/run_plan.csv", csv_bytes(list(plan[0]), plan))

    def campaign(self, session="one", signals=None, **options):
        analyze._cache.clear()
        work = run.Campaign(self.root, self.protocol, self.entries, exposure(self.entries), None, hashes=HASHES, session=session,
                            signals=signals, **{**self.options, **options})
        work.backend = adapter.Backend(self.protocol, MODELS, self.worker, clock=self.clock, awake=lambda: self.clock.awake,
                                       stop=work.immediate, load=lambda e: copy.deepcopy(self.instances[e["instance_id"]]))
        return work

    def record(self, index, config):
        return journal.Slot(self.root / "instances" / f"fixture-{index}" / config,
                            dict(campaign=self.protocol["campaign"], instance_id=f"fixture-{index}", repetition=1, config=config)).load()

    def finals(self):
        return [c for c in self.worker.calls if c["mode"] == "solve"]


def script(pre=None, final=None):
    return lambda request: dict((pre if request["mode"] == "preprocess" else final) or {})


def result(index=0, config="C1", proven=True, t=10., cohort="CR30", C=15, UB=20, LB=10, nodes=100, route="PI", f=None, status=None,
           executed=True, **extra):
    """A hand-made record for analysis tests."""
    status = status or ("PROVEN" if proven else "TIME_LIMIT_FINAL")
    charged = t if proven else 1200.
    LB = UB if proven else LB
    gap = None if UB is None or LB is None else UB - LB
    base = dict.fromkeys(analyze.RUN_COLUMNS)
    base.update(instance_id=f"i{index}", roster_index=index, cohort=cohort, family="Crama", C=C, n=30, m=40, config=config, status=status, optimality_proven=proven,
                charged_seconds=charged, par2_seconds=t if proven else 2400., p=1., f=t - 1 if f is None else f, UB=UB, LB=LB, gap_absolute=gap,
                gap_relative=None if gap is None else 100 * gap / max(1, abs(UB)), nodes_final=nodes, route=route, executed_final=executed,
                learned_decisions=0, pi_decisions=5, model_load_seconds=0., feature_seconds=0., inference_seconds=0., effective_policy="classical",
                snapshot_sha256="s", preprocess_attempt="attempt-001", objective=UB if proven else None, observed_seconds=t,
                structure=dict(density=.2, utilization=.5, incompatibility=index / 100, mean_jaccard=.1, capacity_ratio=C / 40),
                exposure=dict(old="no_known_exposure", m3="no_known_exposure", stratum="neither_seen"))
    base.update(extra)
    return base


__all__ = ["dumps", "optimum", "HARD"]
