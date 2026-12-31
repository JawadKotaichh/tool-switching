"""Phase 4 command line and fixed schedule. One worker, one instance at a time, six configurations each."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from experiments.r2_r5_r8.common import ROOT, ProtocolError, digest, dumps, loads, read, require, router, sha
from experiments.r2_r5_r8.journal import HOST_LOCK, exclusive
from experiments.r2_r5_r8.protocol import timing_safety

from . import adapter, journal, manifest
from .adapter import Blocker, Interrupted, Transient
from .journal import Slot

COMPLETE, USAGE, STOPPED, BLOCKED = 0, 2, 3, 4
MODES = ("after-arm", "after-instance", "immediate")
MAX_INTERRUPTIONS = 5  # in a row, for one run key, without the user asking for it


class Stop(Exception):
    """A requested or safety stop between runs."""


def config_of(protocol, name):
    return next(c for c in protocol["configurations"] if c["id"] == name)


def choose_route(config, pre):
    published = "PE" if pre["route_statistic"] <= 4 else "PI"
    return ("PI" if config["routing"] == "always_pi" else published), published


def gaps(upper, lower):
    if upper is None or lower is None:
        return None, None
    return upper - lower, 100. * (upper - lower) / max(1, abs(upper))


def logical(protocol, entry, exposure, config, position, pre, final, hashes, session):
    """The full record of one configuration on one instance (section 9)."""
    total = protocol["total_seconds"]
    ran = final is not None
    source = final if ran else pre
    status = source["status"]
    proven = status in ("PREPROCESS_PROVEN", "PROVEN")
    if pre["route_statistic"] is None or pre["status"] != "ROUTE_ELIGIBLE":
        route, published = None, None
    else:
        route, published = choose_route(config, pre)
    learned = route == "PI" and config["policy"] != "classical"
    f = final["f"] if ran else 0.
    observed = pre["p"] + f
    counts = (final or {}).get("counters") or {}
    unknown = ran and not counts
    absolute, relative = gaps(source["UB"], source["LB"])
    model = hashes["models"].get(config["policy"])
    return dict(
        campaign=protocol["campaign"], hashes={k: v for k, v in hashes.items() if k != "models"}, session=session,
        instance_id=entry["instance_id"], roster_index=entry["roster_index"], family=entry["family"], cohort=entry["cohort"],
        n=entry["n"], m=entry["m"], C=entry["C"], normalized_sha256=entry["normalized_sha256"], raw_sha256=entry["raw_sha256"],
        fingerprint=entry["fingerprint"], structure={k: entry[k] for k in ("density", "utilization", "incompatibility",
                                                                           "mean_jaccard", "capacity_ratio")},
        exposure=dict(old=exposure["old"], m3=exposure["m3"], stratum=exposure["stratum"]),
        repetition=1, hgs_seed=protocol["hgs"]["seed"], order_position=position, config=config["id"],
        intended_policy=config["policy"], routing=config["routing"],
        effective_policy="not_reached" if route is None else config["policy"] if route == "PI" else "classical",
        model_sha256=model if learned else None, published_route=published, route=route,
        route_statistic=pre["route_statistic"], snapshot_sha256=pre["snapshot"]["sha256"] if pre["snapshot"] else None,
        shared_preprocess=True, preprocess_attempt=pre["attempt"], executed_final=ran,
        status=status, reason=source["reason"], optimality_proven=proven,
        proof_stage=("final " + route if ran else (pre["snapshot"] or {}).get("proving_stage")) if proven else None,
        p=pre["p"], hgs_seconds=(pre["stages"].get("HGS") or {}).get("wall_seconds", 0.),
        stage_status={k: v.get("status") for k, v in pre["stages"].items()}, initial_UB=pre["UB"], initial_LB=pre["LB"],
        root_L3=pre["root_L3"], f=f, final_allowance=max(0., total - pre["p"]) if ran else None,
        native_cap_seconds=final["process"].get("native_cap_seconds") if ran else None,
        reserve_seconds=final["process"].get("reserve_seconds") if ran else None,
        observed_seconds=observed, charged_seconds=observed if proven else total,
        par2_seconds=observed if proven else protocol["par_factor"] * total,
        late_response=final["late_response"] if ran else False,
        final_native_seconds=final["native_seconds"] if ran else None,
        final_search_seconds=final["native_search_seconds"] if ran else None,
        final_process_wall_seconds=final["process"].get("process_wall_seconds") if ran else None,
        final_cpu_seconds=final["cpu_seconds"] if ran else None, preprocess_cpu_seconds=pre["cpu_seconds"],
        model_load_seconds=counts.get("model_load_seconds") if unknown or learned else 0.,
        feature_seconds=counts.get("feature_seconds") if unknown or learned else 0.,
        inference_seconds=counts.get("inference_seconds") if unknown or learned else 0.,
        peak_rss_bytes=(final if ran else pre)["process"].get("peak_rss_bytes"),
        UB=source["UB"], LB=source["LB"], witness=source["witness"], valid_witness=source["witness"] is not None,
        bound_evidence=final["evidence"] if ran else "preprocessing",
        objective=source["UB"] if proven else None, gap_absolute=absolute, gap_relative=relative,
        nodes_preprocess=pre["nodes"], nodes_final=counts.get("nodes") if ran else 0,
        bound_evaluations=counts.get("bound_evaluations") if ran else 0,
        pi_decisions=(counts.get("branching_decisions") if route == "PI" else 0) if ran else 0,
        learned_decisions=(counts.get("scored_decisions") if learned else 0) if ran else 0,
        learned_fallbacks=(final["fallbacks"] if learned else 0) if ran else 0,
        score_ties=None, native_status=(final or {}).get("process", {}).get("watchdog") if ran else None)


def check_family(records):
    """All results of one instance must fit together. A conflict means a wrong proof or bound."""
    objectives = {r["objective"] for r in records if r["optimality_proven"]}
    require(len(objectives) <= 1, f"Configurations proved different optima: {sorted(objectives)}", Blocker)
    require(len({(r["p"], r["snapshot_sha256"], r["preprocess_attempt"]) for r in records}) <= 1,
            "Configurations used different preprocessing", Blocker)
    for r in records:
        if r["UB"] is not None and r["LB"] is not None:
            require(r["LB"] <= r["UB"], f"Lower bound above upper bound: {r['config']}", Blocker)
        if r["optimality_proven"]:
            require(r["LB"] == r["UB"] and r["observed_seconds"] <= 1200., f"Unsound proof: {r['config']}", Blocker)
        for best in objectives:
            require((r["UB"] is None or r["UB"] >= best) and (r["LB"] is None or r["LB"] <= best),
                    f"A bound contradicts the proved optimum {best}: {r['config']}", Blocker)


class Campaign:
    def __init__(self, root, protocol, entries, exposed, backend, *, hashes, session="session", signals=None,
                 free_disk=None, refresh=True):
        self.root, self.protocol, self.entries, self.backend = Path(root), protocol, entries, backend
        self.exposed = {r["instance_id"]: r for r in exposed}
        self.hashes, self.session, self.signals = hashes, session, signals
        self.free_disk = free_disk or (lambda: shutil.disk_usage(self.root).free)
        self.refresh_enabled, self.records, self.after_instance = refresh, {}, False
        self.log = self.root / "campaign/events.jsonl"
        self.stop_file = self.root / "campaign/stop.json"

    # --- stops ---
    def requested(self):
        mode = self.signals.mode if self.signals else None
        if mode != "immediate" and self.stop_file.exists():
            try:
                asked = read(self.stop_file)["mode"]
            except (OSError, ProtocolError, KeyError):
                asked = "after-arm"
            mode = asked if mode is None or asked == "immediate" else mode
        return mode

    def immediate(self):
        return self.requested() == "immediate"

    def between_runs(self):
        mode = self.requested()
        if mode in ("after-arm", "immediate"):
            raise Stop(f"Stopped as requested ({mode})")
        if self.free_disk() < self.protocol["stop_free_disk_bytes"]:
            raise Stop("Less than 2 GiB of free disk space")

    # --- keys and folders ---
    def folder(self, entry, name):
        return self.root / "instances" / entry["instance_id"] / name

    def slot(self, entry, name):
        return Slot(self.folder(entry, name), dict(campaign=self.protocol["campaign"], instance_id=entry["instance_id"],
                                                   repetition=1, config=name))

    # --- one physical run with one retry for transient faults ---
    def physical(self, entry, name, measure_run, finish, extra=None):
        slot = self.slot(entry, name)
        done, failures = slot.recover(extra)
        if done:
            return done
        interruptions = 0
        while True:
            self.between_runs()
            folder = slot.new_attempt()
            journal.append(self.log, "RUNNING", instance=entry["instance_id"], config=name, attempt=folder.name, session=self.session)
            log = adapter.EventLog(folder / "events.jsonl", self.protocol["telemetry_seconds"])
            started, began = adapter.utc(), time.monotonic()
            log.write("begin", instance=entry["instance_id"], config=name, session=self.session)
            facts = dict(session=self.session, started_utc=started)
            try:
                try:
                    outcome = measure_run(folder, log)
                    log.write("end", status=outcome["status"])
                finally:
                    log.close()
                    raw = adapter.rename_streams(folder)
                    facts.update(ended_utc=adapter.utc(), attempt_wall_seconds=time.monotonic() - began)
            except (Interrupted, KeyboardInterrupt) as error:
                slot.interrupt(folder, str(error) or "KeyboardInterrupt", **facts)
                journal.append(self.log, "INTERRUPTED", instance=entry["instance_id"], config=name, attempt=folder.name, reason=str(error))
                if self.requested() == "immediate" or isinstance(error, KeyboardInterrupt):
                    raise Stop(f"Interrupted: {error}") from error
                interruptions += 1
                require(interruptions < MAX_INTERRUPTIONS, f"Interrupted {interruptions} times in a row: {error}", Blocker)
                continue
            except Transient as error:
                failures += 1
                final = failures > self.protocol["transient_retries"]
                outcome = dict(status="ERROR", reason=str(error), error=True)
                journal.append(self.log, "ERROR", instance=entry["instance_id"], config=name, attempt=folder.name,
                               reason=str(error), terminal=final)
                result = finish(outcome, folder) if final else outcome
                slot.store(folder, dict(result, **facts, raw_sha256=raw, terminal=final))
                if not final:
                    continue
                return slot.commit(folder, extra(result) if extra else None)
            except Blocker as error:
                journal.write(folder / "blocker.json", dict(reason=str(error), **facts))
                raise
            result = finish(outcome, folder)
            slot.store(folder, dict(result, **facts, raw_sha256=raw, terminal=True))
            return slot.commit(folder, extra(result) if extra else None)

    # --- preprocessing ---
    def preprocess(self, entry):
        path = self.folder(entry, "preprocess") / "snapshot.json"

        def finish(outcome, folder):
            if outcome.get("error"):
                outcome = dict(outcome, p=0., snapshot=None, witness=None, UB=None, LB=None, root_L3=None, stages={}, nodes=None,
                               native_seconds=None, cpu_seconds=None, route_statistic=None, process={})
            result = dict(outcome, attempt=folder.name)
            if result["snapshot"] is not None:
                if path.exists():  # written by a run that never became a result
                    os.replace(path, path.with_name(f"snapshot.quarantined-{sha(path)[:12]}.json"))
                journal.write(path, result["snapshot"])
            return result

        def extra(result):
            if result["snapshot"] is None:
                return {}
            require(path.exists() and loads(path.read_bytes()) == result["snapshot"], "Stored snapshot differs from its result",
                    journal.Corrupt)
            return dict(files={"snapshot.json": sha(path)})

        pre = self.physical(entry, "preprocess", lambda folder, log: self.backend.preprocess(entry, folder, log), finish, extra)
        if pre["snapshot"] is not None:
            require(loads(path.read_bytes()) == pre["snapshot"], "Stored snapshot differs from its result", journal.Corrupt)
        return pre

    # --- one configuration ---
    def arm(self, entry, name, position, pre):
        config = config_of(self.protocol, name)
        slot = self.slot(entry, name)
        make = lambda final: logical(self.protocol, entry, self.exposed[entry["instance_id"]], config, position, pre, final,
                                     self.hashes, self.session)
        if pre["status"] != "ROUTE_ELIGIBLE":
            done, _ = slot.recover()
            if done:
                return done
            folder = slot.new_attempt()
            log = adapter.EventLog(folder / "events.jsonl", self.protocol["telemetry_seconds"])
            log.write("shared", status=pre["status"], preprocess_attempt=pre["attempt"])
            log.close()
            slot.store(folder, dict(make(None), started_utc=adapter.utc(), ended_utc=adapter.utc(), attempt_wall_seconds=0.,
                                    raw_sha256=adapter.rename_streams(folder), terminal=True))
            return slot.commit(folder)

        def finish(outcome, folder):
            if outcome.get("error"):
                outcome = dict(outcome, f=0., allowance=None, late_response=False, witness=pre["witness"], UB=pre["UB"], LB=pre["LB"],
                               evidence="preprocessing snapshot", counters={}, fallbacks=None, native_seconds=None,
                               native_search_seconds=None, cpu_seconds=None, process={})
            result = make(outcome)
            check_family([*self.records.get(entry["instance_id"], {}).values(), result])
            return result

        route = choose_route(config, pre)[0]
        return self.physical(entry, name, lambda folder, log: self.backend.final(entry, config, route, pre, folder, log), finish)

    def instance(self, entry):
        name = entry["instance_id"]
        done = self.records.setdefault(name, {})
        pre = self.preprocess(entry)
        self.refresh(entry, "preprocess")
        for position, config in enumerate(manifest.arm_order(entry["roster_index"]), 1):
            done[config] = self.arm(entry, config, position, pre)
            check_family(list(done.values()))
            self.refresh(entry, config)
        require(len(done) == 6, "An instance ended without six results", Blocker)
        path = self.root / "instances" / name / "instance_complete.json"
        document = dict(schema_version=1, instance_id=name, roster_index=entry["roster_index"],
                        preprocess=sha(self.folder(entry, "preprocess") / "complete.json"), snapshot_sha256=done["C1"]["snapshot_sha256"],
                        results={c: sha(self.folder(entry, c) / "complete.json") for c in sorted(done)},
                        exposure=self.exposed[name],
                        rows={c: {k: r[k] for k in ("status", "route", "optimality_proven", "charged_seconds", "UB", "LB")}
                              for c, r in sorted(done.items())})
        if path.exists():
            require(loads(path.read_bytes()) == loads(dumps(document)), f"instance_complete.json differs: {name}", journal.Corrupt)
        else:
            journal.write(path, document)
        self.refresh(entry, None)

    def refresh(self, entry, config, state="RUNNING", error=None):
        """Rebuild the derived files. They hold no evidence, so a file that is open elsewhere must not stop the work."""
        if self.refresh_enabled:
            from . import analyze
            try:
                write_progress(self.root, self.protocol, self.entries, state=state, error=error,
                               current=dict(instance=entry and entry["instance_id"], config=config), session=self.session)
                analyze.write_live(self.root, self.protocol)
            except OSError as problem:
                journal.append(self.log, "REFRESH_FAILED", reason=str(problem), session=self.session)

    def run(self):
        entry = None
        try:
            for entry in self.entries:
                complete = (self.root / "instances" / entry["instance_id"] / "instance_complete.json").exists()
                if not complete:
                    self.between_runs()
                    if self.requested() == "after-instance" and not any(
                            self.slot(entry, c).pointer.exists() for c in ("preprocess", "C1", "C2", "C3", "C4", "C5", "C6")):
                        raise Stop("Stopped as requested (after-instance)")
                if complete:
                    self.verify_complete(entry)
                else:
                    self.instance(entry)
        except Stop as error:
            self.close("STOPPED", entry, str(error))
            return STOPPED
        except (Blocker, journal.Corrupt, ProtocolError) as error:
            journal.write(self.root / "campaign/blocked.json", dict(reason=str(error), kind=type(error).__name__, utc=adapter.utc(),
                                                                    instance=entry and entry["instance_id"]))
            self.close("BLOCKED", entry, str(error))
            return BLOCKED
        except OSError as error:  # for example a full disk: nothing half-written counts, and resume continues here
            self.close("STOPPED", entry, f"File error: {error}")
            return STOPPED
        self.close("COMPLETE", None, None)
        return COMPLETE

    def verify_complete(self, entry):
        """A finished instance is checked again on every start, and never rerun."""
        name = entry["instance_id"]
        document = read(self.root / "instances" / name / "instance_complete.json")
        records = {c: self.slot(entry, c).load() for c in document["results"]}
        require(len(records) == 6 and all(records.values()), f"Finished instance lacks results: {name}", journal.Corrupt)
        require(all(sha(self.folder(entry, c) / "complete.json") == h for c, h in document["results"].items())
                and sha(self.folder(entry, "preprocess") / "complete.json") == document["preprocess"]
                and self.slot(entry, "preprocess").load() is not None, f"Finished instance changed: {name}", journal.Corrupt)
        self.records[name] = records
        check_family(list(records.values()))

    def close(self, state, entry, reason):
        journal.append(self.log, state, reason=reason, session=self.session)
        self.refresh(entry, None, state, reason)


# --- progress ---------------------------------------------------------------------------------------------------------

def committed(root, protocol, entries):
    """All committed results, each checked against its hashes once per process."""
    from .analyze import stored
    result, attempts = {}, []
    for entry in entries:
        for name in ("preprocess", *(c["id"] for c in protocol["configurations"])):
            slot = Slot(Path(root) / "instances" / entry["instance_id"] / name,
                        dict(campaign=protocol["campaign"], instance_id=entry["instance_id"], repetition=1, config=name))
            if (value := stored(root, protocol, entry["instance_id"], name)) is not None:
                result[entry["instance_id"], name] = value
            attempts += [(entry["instance_id"], name, p) for p in slot.attempts()]
    return result, attempts


def physical_seconds(attempts):
    total, interrupted = 0., 0
    for _, _, folder in attempts:
        for name in ("result.json", "interrupted.json"):
            path = folder / name
            if path.exists():
                total += read(path).get("attempt_wall_seconds") or 0.
                interrupted += name == "interrupted.json"
                break
    return total, interrupted


def progress(root, protocol, entries, *, state=None, error=None, current=None, session=None):
    results, attempts = committed(root, protocol, entries)
    arms = {k: v for k, v in results.items() if k[1] != "preprocess"}
    wall, interrupted = physical_seconds(attempts)
    whole = [e["instance_id"] for e in entries if all((e["instance_id"], c["id"]) in arms for c in protocol["configurations"])]
    pending = next(((e["instance_id"], c) for e in entries for c in ("preprocess", *manifest.arm_order(e["roster_index"]))
                    if (e["instance_id"], c) not in results), None)
    path = Path(root) / "campaign/progress.json"
    old = read(path) if path.exists() else {}
    planned = len(entries) * len(protocol["configurations"])
    stop = Path(root) / "campaign/stop.json"
    return dict(
        schema_version=1, campaign=protocol["campaign"], state=state or old.get("state", "NOT_STARTED"), error=error,
        session=session or old.get("session"), pid=os.getpid() if state == "RUNNING" else old.get("pid"),
        planned_configurations=planned, completed_configurations=len(arms), remaining_configurations=planned - len(arms),
        physical_preprocess_runs=sum(k[1] == "preprocess" for k in results), physical_final_runs=sum(r["executed_final"] for r in arms.values()),
        planned_instances=len(entries), completed_instances=len(whole),
        current=current or old.get("current"), pending=pending and dict(instance=pending[0], config=pending[1]),
        statuses={c["id"]: dict(sorted(Counter(r["status"] for (_, a), r in arms.items() if a == c["id"]).items()))
                  for c in protocol["configurations"]},
        errors=sum(r["status"] == "ERROR" for r in arms.values()), interrupted_attempts=interrupted,
        physical_seconds=wall, charged_seconds=sum(r["charged_seconds"] for r in arms.values()),
        remaining_charge_upper_bound_seconds=(planned - len(arms)) * protocol["total_seconds"],
        stop_requested=read(stop)["mode"] if stop.exists() else None, updated_utc=adapter.utc(),
        last_checkpoint_utc=max((r["ended_utc"] for r in results.values()), default=None))


def write_progress(root, protocol, entries, **facts):
    journal.write(Path(root) / "campaign/progress.json", progress(root, protocol, entries, **facts))


# --- preflight --------------------------------------------------------------------------------------------------------

PY = [sys.executable, "-B", "-m", "unittest"]


def suites():
    build = str(manifest.BUILD)
    ctest = str(Path(sys.executable).with_name("ctest" + (".exe" if os.name == "nt" else "")))
    router_worker = str(manifest.BUILD / "router" / ("ssp_router" + (".exe" if os.name == "nt" else "")))
    phase4 = "experiments.phase4_hard_literature_v1.tests."
    # On Windows a virtual environment's python.exe is a launcher, so the R5 kill test would look at a grandchild that
    # needs up to about 1 ms to disappear after the kill. The unchanged suite therefore runs in the base interpreter.
    base, packages = getattr(sys, "_base_executable", sys.executable), next(p for p in sys.path if p.endswith("site-packages"))
    return {
        "repository C++ tests": ([ctest, "--test-dir", build, "-C", "Release", "--output-on-failure", "--timeout", "60"], {}),
        "router": (PY + ["discover", "-s", "router/tests", "-p", "test_router.py"], {"SSP_ROUTER_TEST_WORKER": router_worker}),
        "R5": ([base, *PY[1:], "experiments.r2_r5_r8.tests.test_r5"], {"PYTHONPATH": os.pathsep.join([str(ROOT), packages])}),
        "R5 native": (PY + ["experiments.r2_r5_r8.tests.test_native"], {"SSP_R2_R5_R8_TEST_WORKER": str(manifest.WORKER)}),
        "Phase 3": (PY + ["discover", "-s", "experiments/phase3_loss_v1/tests", "-t", ".", "-p", "test_*.py"], {}),
        "Phase 3 native": (PY + ["experiments.phase3_loss_v1.tests.native_checks"], {"SSP_PHASE3_NATIVE": "1"}),
        "Phase 4": (PY + [phase4 + "test_campaign", phase4 + "test_analysis"], {}),
        "Phase 4 native": (PY + [phase4 + "test_native"], {"SSP_PHASE4_NATIVE": "1"}),
    }


def run_suites():
    report, records = [], {}
    for name, (command, extra) in suites().items():
        done = subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT), **extra}, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=1200)
        found = re.search(r"Ran (\d+) tests?", done.stdout) or re.search(r"tests passed out of (\d+)", done.stdout)
        ran = int(found[1]) if found else 0
        records[name] = dict(command=command, exit_code=done.returncode, ran=ran, passed=done.returncode == 0 and ran > 0,
                             skipped=len(re.findall(r"skipped", done.stdout)), output_sha256=digest(done.stdout))
        report.append(f"===== {name}\n$ {' '.join(command)}\n{done.stdout}\n[exit code {done.returncode}]\n")
        print(f"{'ok    ' if records[name]['passed'] else 'FAILED'} {name}: {ran} tests", flush=True)
    return records, "\n".join(report)


def fidelity(protocol, facts):
    return f"""# Fidelity to the published C-B&B

- Total limit {protocol['total_seconds']:.0f} s per original, threshold {protocol['threshold']}, {protocol['short_stage_seconds'] * 1000:g} ms for each short stage, original stage order: as published (Algorithm 2, sections 7 and 8).
- Compared with `router/PAPER_FIDELITY_MATRIX.md`. The solver is the project's own implementation of the published description. It is not the authors' program, and no parity with it is claimed.
- HGS settings {json.dumps(protocol['hgs'])} (0 means the native default of 20 times n offspring without improvement) are project conventions. The paper does not report them. The R5 protocol uses the same values, so nothing was overridden.
- The memo limit of {protocol['memo_entry_limit']:,} entries is a project convention.
- Memory ceiling {protocol['worker_memory_bytes']:,} bytes per process tree is a local safety ceiling, the same for all configurations. The R5 launch check needs about 1.25 times the ceiling as free memory, which this host can never have, so it is replaced by monitoring and a Windows job limit. The owner approved this.
- Preprocessing runs once per original. Its full time is charged to each of the six configurations. These are matched estimates, not six cold end-to-end runs.
- R5's 120 s preprocessing cap, its size-dependent final caps and Phase 3's 2 GiB memory are not used.
- The native limit ends min(0.25 s, 10%) before the outer deadline so that the answer still arrives in time. This reserve is inside the 1200 s.
- The launch, input reading, search, model loading and result checks are all inside the measured time. Saving results is outside.
- Hardware: {facts.get('cpu_name')}, {facts['ram_bytes'] / 2**30:.1f} GiB RAM, {facts['signature']['os']}. The paper used an Apple M3 with 16 GB. Times are not comparable with the paper.
- The raw source files are not in the repository. Their hashes come from the catalog and were not checked again. The normalized files were hashed and match the appendix.
- The first preflight was blocked by one R5 test about killed processes. The cause was the Python launcher used by the test, not the solver. The evidence is in `preflight_attempts/`. That suite now runs without the launcher, and a new test checks the real solver.
- The Hadj Salem data was not used. R2 and R8 tooling tests that parse it were not run.
"""


def preflight(root=manifest.RESULTS):
    protocol = manifest.load_protocol()
    manifest.use_runtime(protocol)
    root, folder = Path(root), Path(root) / "preflight"
    require(not (root / "campaign").exists(), "The campaign has started. Its inputs are frozen")
    problems, facts = [], {}
    tests, output = run_suites()
    journal.write(folder / "test_output.txt", output.encode())
    problems += [f"Test suite failed: {n}" for n, r in tests.items() if not r["passed"]]
    if any(r["skipped"] for n, r in tests.items() if n.startswith("Phase 4")):
        problems.append("A Phase 4 test was skipped")
    try:
        revision = manifest.revision()
        require(revision["descends_from_reference"], "The code does not descend from the reference commit")
        require(not revision["inputs_changed_since_reference"], "Reused code or inputs differ from the reference commit")
        require(not [d for d in revision["dirty"] if "results/phase4_hard_literature_v1" not in d], f"Uncommitted changes: {revision['dirty'][:5]}")
        require(sha(manifest.WORKER) == protocol["worker_sha256"], "The worker is not the Phase 3 binary")
        require(manifest.rebuilt_sources_sha256() == protocol["worker_sources_sha256"], "The worker was built from other sources")
        entries, exposed, files = manifest.build(protocol)
        environment = loads(files["environment.json"])
        require(environment["build"]["build_type"] == "Release" and environment["build"]["sources_sha256"] == protocol["worker_sources_sha256"],
                "Not the expected Release build")
        require(environment["ram_bytes"] >= protocol["minimum_ram_bytes"], "Less than 16 GB of RAM")
        require(sys.maxsize > 2**32, "Not a 64-bit process")
        free = shutil.disk_usage(ROOT).free
        require(free >= protocol["launch_free_disk_bytes"], "Less than 10 GiB of free disk space")
        for name, data in files.items():
            journal.write(root / "manifest" / name, data)
        journal.write(folder / "fidelity.md", fidelity(protocol, environment).encode())
        facts = dict(revision=revision, free_disk_bytes=free, instances=len(entries), models=read(root / "manifest/models.json"),
                     frozen_sha256=manifest.frozen_digest(root), protocol_sha256=manifest.fingerprint_of(protocol))
    except (ProtocolError, OSError, KeyError, subprocess.SubprocessError) as error:
        problems.append(f"{type(error).__name__}: {error}")
    verdict = dict(schema_version=1, status="BLOCKED" if problems else "PASS", problems=problems, tests=tests, utc=adapter.utc(),
                   test_output_sha256=sha(folder / "test_output.txt"), **facts)
    journal.write(folder / "verification.json", verdict)
    print(json.dumps(dict(status=verdict["status"], problems=problems), indent=2))
    return COMPLETE if not problems else BLOCKED


# --- commands ---------------------------------------------------------------------------------------------------------

def launch(resume, root=manifest.RESULTS):
    protocol = manifest.load_protocol()
    manifest.use_runtime(protocol)
    root, campaign = Path(root), Path(root) / "campaign"
    verification = root / "preflight/verification.json"
    if not verification.exists() or read(verification)["status"] != "PASS":
        print("Preflight has not passed. Run the preflight command first.", file=sys.stderr)
        return BLOCKED
    started = (campaign / "events.jsonl").exists()
    if started != resume:
        print("The campaign has already started. Use: resume" if started else "Nothing to resume. Use: run", file=sys.stderr)
        return USAGE
    if (campaign / "blocked.json").exists():
        print(f"The campaign is blocked: {read(campaign / 'blocked.json')['reason']}", file=sys.stderr)
        return BLOCKED
    campaign.mkdir(parents=True, exist_ok=True)
    with exclusive(campaign / "lock"), exclusive(HOST_LOCK):
        require(manifest.frozen_digest(root) == read(verification)["frozen_sha256"], "The frozen manifest changed")
        entries, exposed = manifest.check_frozen(root, protocol)
        models = read(root / "manifest/models.json")
        session = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{os.getpid()}"
        stop = campaign / "stop.json"
        if stop.exists():
            journal.append(campaign / "events.jsonl", "STOP_ACKNOWLEDGED", request=read(stop))
            stop.unlink()
        environment = manifest.environment(protocol)
        journal.append(campaign / "events.jsonl", "RESUME" if resume else "START", session=session,
                       windows_revision=environment.get("windows_revision"), power_plan=environment.get("power_plan"))
        signals = adapter.StopSignals()
        signals.install()
        hashes = dict(protocol=read(verification)["protocol_sha256"], frozen=read(verification)["frozen_sha256"],
                      worker=protocol["worker_sha256"], revision=read(verification)["revision"]["head"],
                      models={k: v["sha256"] for k, v in models.items()})
        work = Campaign(root, protocol, entries, exposed, None, hashes=hashes, session=session, signals=signals)
        work.backend = adapter.Backend(protocol, models, stop=work.immediate)
        with timing_safety().keep_awake() if os.name == "nt" else nullcontext():
            code = work.run()
    print(json.dumps({k: v for k, v in read(campaign / "progress.json").items() if k in
                      ("state", "error", "completed_configurations", "completed_instances", "pending")}, indent=2))
    return code


def is_running(root):
    try:
        with exclusive(Path(root) / "campaign/lock"):
            return False
    except ProtocolError:
        return True


def status(root=manifest.RESULTS):
    protocol, root = manifest.load_protocol(), Path(root)
    if not (root / "campaign").exists():
        print("Not started")
        return COMPLETE
    value = progress(root, protocol, manifest.roster())
    print(json.dumps(dict(value, running=is_running(root)), indent=2))
    return COMPLETE


def request_stop(mode, root=manifest.RESULTS):
    root = Path(root)
    if not (root / "campaign").exists() or not is_running(root):
        print("No campaign is running", file=sys.stderr)
        return USAGE
    journal.write(root / "campaign/stop.json", dict(mode=mode, utc=adapter.utc(), pid=os.getpid()))
    print(f"Stop requested: {mode}")
    return COMPLETE


def main(arguments=None):
    parser = argparse.ArgumentParser(prog="python -m experiments.phase4_hard_literature_v1.run", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run", "status", "resume", "verify", "report"):
        commands.add_parser(name)
    commands.add_parser("stop").add_argument("--mode", choices=MODES, required=True)
    options = parser.parse_args(arguments)
    try:
        if options.command == "preflight":
            return preflight()
        if options.command in ("run", "resume"):
            return launch(options.command == "resume")
        if options.command == "status":
            return status()
        if options.command == "stop":
            return request_stop(options.mode)
        from . import analyze
        return analyze.verify_command() if options.command == "verify" else analyze.report_command()
    except (ProtocolError, Blocker) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return BLOCKED


if __name__ == "__main__":
    sys.exit(main())
