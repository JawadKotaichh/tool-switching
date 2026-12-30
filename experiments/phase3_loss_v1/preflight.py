"""All gates before training. ``preflight`` starts no solver; the test suites are run first, one command per suite:

    python -m experiments.phase3_loss_v1.preflight --suite NAME
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

from .protocol import (BUILD, FREE_DISK, MODULE, PACKAGE, PAPER, RESULTS, ROOT, STUDY, WORKER, Blocked, check_root, digest, read,
                       require, save, sha, step, utc)

PY = [sys.executable, "-B", "-m", "unittest", "discover", "-v"]
R5_TESTS = PY + ["-s", "experiments/r2_r5_r8/tests", "-t", "."]
CTEST = [str(Path(sys.executable).with_name("ctest" + (".exe" if os.name == "nt" else ""))), "--test-dir", str(BUILD), "-C", "Release",
         "--output-on-failure", "--timeout", "30"]
SUITES = {
    "phase3": (PY + ["-s", "experiments/phase3_loss_v1/tests", "-t", ".", "-p", "test_*.py"], {}),
    "phase3-native": ([sys.executable, "-B", "-m", "unittest", "-v", "experiments.phase3_loss_v1.tests.native_checks"],
                      {"SSP_PHASE3_NATIVE": "1"}),
    "r5-r2": (R5_TESTS + ["-p", "test_r2.py"], {}),
    "r5-r5": (R5_TESTS + ["-p", "test_r5.py"], {}),
    "r5-r8": (R5_TESTS + ["-p", "test_r8.py"], {}),
    "r5-native": (R5_TESTS + ["-p", "test_native.py"], {"SSP_R2_R5_R8_TEST_WORKER": str(WORKER)}),
    "continuation": (PY + ["-s", str(STUDY), "-p", "test_continuation.py"], {}),
    "ctest": (CTEST, {}),
}


def sources():
    """The code a test record belongs to."""
    files = [*PACKAGE.glob("*.py"), *(PACKAGE / "tests").glob("*.py")]
    return digest({p.relative_to(PACKAGE).as_posix(): sha(p) for p in sorted(files)})


def parse(name, output, code):
    if name == "ctest":
        found = re.search(r"(\d+)% tests passed(?:, (\d+) tests? failed)? out of (\d+)", output)
        ran, failed = (int(found[3]), int(found[2] or 0)) if found else (0, None)
        return dict(ran=ran, failed=failed, skipped=[], passed=code == 0 and ran == 7 and failed == 0)
    found = re.search(r"Ran (\d+) tests?", output)
    ran = int(found[1]) if found else 0
    skipped = re.findall(r"^(.*) \.\.\. skipped (.*)$", output, re.M)
    allowed = all("archive" in s.lower() or "zip" in s.lower() or "SSP_" in s for _, s in skipped)
    return dict(ran=ran, failed=None if code else 0, skipped=[" ".join(s) for s in skipped],
                passed=code == 0 and ran > len(skipped) and allowed)


def run_suite(root, name):
    command, extra = SUITES[name]
    done = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT), **extra), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", timeout=1200)
    log = root / f"logs/tests/{name}.log"
    save(log, done.stdout.encode())
    record = dict(suite=name, command=command, exit_code=done.returncode, utc=utc(), sources=sources(),
                  worker_sha256=sha(WORKER) if WORKER.exists() else None, log_sha256=sha(log),
                  **parse(name, done.stdout, done.returncode))
    save(root / f"logs/tests/{name}.json", record)
    return record


def check_suites(root):
    result = {}
    for name in SUITES:
        path = root / f"logs/tests/{name}.json"
        require(path.is_file(), f"Test suite was not run: {name}", Blocked)
        record = read(path)
        require(record["passed"] is True, f"Test suite did not pass: {name}")
        require(record["sources"] == sources() and record["worker_sha256"] == sha(WORKER)
                and record["log_sha256"] == sha(root / f"logs/tests/{name}.log"), f"Code or build changed since the tests: {name}")
        result[name] = {k: record[k] for k in ("ran", "skipped", "utc")}
    return result


def old_export_check():
    """Score saved states with the three old models in ssp_paper, before any new model exists."""
    import tempfile
    import joblib
    import torch
    from . import data, native_adapter
    splits, module, result = data.load_clean(), data.students(), {}
    for name, item in data.check_historical().items():
        folder = (ROOT / item["path"]).parent
        model = module.make_mlp(torch, 31)
        model.load_state_dict(torch.load(folder / "mlp.pt", weights_only=True))
        scaler = joblib.load(folder / "mlp_scaler.joblib")
        with tempfile.TemporaryDirectory() as scratch:
            path = native_adapter.export(model.eval(), scaler, scratch)
            require(sha(path) == item["sha256"], f"Exporting an old model again gives other bytes: {name}")
            result[name] = native_adapter.check_export(scratch, splits, model, scaler)
    return result


def run(root):
    import psutil
    from experiments.r2_r5_r8 import rosters
    from . import campaign, data, native_adapter

    def memory():
        worker = native_adapter.worker(native_adapter.timing_protocol(root))
        worker.preflight()
        return dict(available_bytes=psutil.virtual_memory().available, worker_bytes=worker.protocol["worker_memory_bytes"])

    def roster():
        document = read(root / "approvals/roster.json")
        require(document["approval"]["approved_by"].strip(), "The roster is not approved", Blocked)
        entries = [{k: v for k, v in e.items() if k != "path"} for e in rosters.load_classical(root / "approvals/roster.json")]
        return data.check_roster(entries)

    def clean():
        splits = data.load_clean()
        overlap = data.retired_overlap(splits)
        return dict(states={s: len(v) for s, v in splits.items()}, retired_overlap=overlap)

    def release_build():
        facts = native_adapter.build_facts()
        require(facts["build_type"] == "Release" and PAPER.is_file(), "Not a Release build")
        return facts

    def disk():
        free = campaign.free_disk()
        require(free >= FREE_DISK, "Less than 20 GB of free disk space")
        return dict(free_bytes=free)

    def environment():
        value = campaign.environment()
        save(root / "environment.json", value)
        return dict(sha256=sha(root / "environment.json"))

    gates = {"file hashes": data.check_frozen, "label check": data.check_labels, "clean counts": clean,
             "approved roster and R5 checker": roster, "old models": data.check_historical, "tests": lambda: check_suites(root),
             "Release build": release_build, "old models pass the export check": old_export_check,
             "R5 protocol hash, only memory changed": lambda: dict(sha256=native_adapter.timing_protocol(root).sha256),
             "2 GiB worker memory available": memory, "disk space": disk, "environment saved": environment}

    def work():
        found = {}
        for name, gate in gates.items():
            try:
                found[name] = dict(passed=True, detail=gate())
            except Exception as error:  # every failed gate is recorded, then the command fails
                found[name] = dict(passed=False, detail=f"{type(error).__name__}: {error}")
            print(("ok    " if found[name]["passed"] else "FAILED"), name, "" if found[name]["passed"] else found[name]["detail"],
                  flush=True)
        passed = all(g["passed"] for g in found.values())
        save(root / "preflight.json", dict(passed=passed, utc=utc(), gates=found))
        require(passed, "A preflight gate failed", Blocked)
        return [root / "preflight.json", root / "environment.json"]
    return step(root, "preflight", {"roster": root / "approvals/roster.json", "worker": WORKER, "paper": PAPER}, work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog=f"python -m {MODULE}.preflight")
    parser.add_argument("--root", default=str(RESULTS))
    parser.add_argument("--suite", choices=SUITES, required=True)
    a = parser.parse_args()
    result = run_suite(check_root(a.root), a.suite)
    print({k: result[k] for k in ("suite", "ran", "failed", "skipped", "passed")})
    sys.exit(0 if result["passed"] else 2)
