"""Fixed values of the Phase 3 plan, plus small file helpers. Nothing here can be set from the command line."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import time

from experiments.r2_r5_r8.common import (Blocked, ProtocolError, ROOT, STUDY, digest, dumps, freeze, read,  # noqa: F401
                                         require, sha, sha_bytes)

PACKAGE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/phase3_loss_v1"
MODULE = "experiments.phase3_loss_v1"
BUILD = Path(os.environ.get("SSP_PHASE3_BUILD") or Path.home() / "ssp-build-phase3")
EXE = ".exe" if os.name == "nt" else ""
WORKER = BUILD / "r2_r5_r8" / f"ssp_r2_r5_r8_cbb{EXE}"
PAPER = BUILD / "pi" / f"ssp_paper{EXE}"

FROZEN = {
    "dataset/deployment_aware_optimized/manifest.json": "d8474ac2f2b98eb0b38e4c7760d9bcadf81a6692b9bf66a2805cdd42639d2cf9",
    "manifests/rosters-v1.json": "0f7894a964e2030251964e14d8eca8beb9cb861f78987ac2745e1464bf396d34",
    "configs/collection-optimized-frozen.json": "5236b542b0b632cb7fd8131a06a43179c17cd12e8fe212a14179982b70662980",
    "manifests/audit-v1.json": "1c343699c730214b7511d98b28af63f202e902ab304b0d1e8f748aad1941d35a",
}
MANIFEST = STUDY / "dataset/deployment_aware_optimized/manifest.json"
OLD_ROSTERS = STUDY / "manifests/rosters-v1.json"
CACHE = STUDY / "dataset/deployment_aware_optimized/verified-training-input"
HISTORICAL = {
    "hist42": (42, "seed_42/attempt-1796069117466358400/models/mlp.sspmodel",
               "ca6d1b8c64a323b662585276634c4c144d76854d4d934a59682273df703c549d"),
    "hist43": (43, "seed_43/attempt-1796069142491333700/models/mlp.sspmodel",
               "86b7180e47eb6d8e2a3ab170d0acc2e84b7f212392addfb9ca4a3196edbf5510"),
    "hist44": (44, "seed_44/attempt-1796069161497171900/models/mlp.sspmodel",
               "5a3eb323b66d2dee8848d1a1754f74b97084ca9032817c3b100d4cddac5dd437"),
}
OLD_MODELS = STUDY / "models/deployment_aware/mlp"
RETIRED = ("frozen_e11", "cross_size", "fresh_holdout", "independent_holdout")

REMOVED = tuple("""Catanzaro__Tabela1__datA3 Catanzaro__Tabela2__datA1 Catanzaro__Tabela2__datA2 Catanzaro__Tabela2__datA5
Catanzaro__Tabela2__datA6 Catanzaro__Tabela3__datA2 Catanzaro__Tabela3__datA5 Catanzaro__Tabela3__datB7
Catanzaro__Tabela4__datA5 Crama__Tabela1__s1n009 Crama__Tabela2__s1n003 Crama__Tabela2__s1n009 Crama__Tabela2__s2n006
Crama__Tabela2__s2n010 Crama__Tabela3__s1n006 Crama__Tabela3__s1n007 Crama__Tabela3__s2n006 Crama__Tabela3__s2n009
Crama__Tabela3__s2n010 Crama__Tabela4__s1n003 Crama__Tabela4__s1n007 Crama__Tabela4__s2n006 Crama__Tabela4__s2n009
Crama__Tabela4__s2n010""".split())
REMOVED_SHA256 = "f41b25759765d7fd784feabfdaaad4295d1b27d3e57e41096523ec533ada80ca"
COUNTS = {"train": dict(originals=776, labelled=422, states=39928, candidates=227431),
          "validation": dict(originals=102, labelled=68, states=3635, candidates=20041)}
TRAIN_BY_REMAINING = {2: 2888, 3: 4811, 4: 5831, 5: 5877, 6: 5869, 7: 4872, 8: 4882, 9: 3918, 10: 294, 11: 392,
                      12: 197, 13: 97}
OVERLAP = dict(train_originals=54, train_labelled=16, train_states=2454, validation_originals=12)

FAMILIES = ("m0", "m1", "m2", "m3", "m4")
COMBINED = {"m3": "lambda_A", "m4": "lambda_R"}
FACTORS = (0.01, 0.1, 1.0, 10.0, 100.0)
SEEDS = (42, 43, 44)
TRAINING = dict(layers=[31, 64, 32, 1], activation="ReLU", optimizer="AdamW", learning_rate=.001, weight_decay=.0001,
                batch_states=128, max_epochs=100, patience=10, dtype="float64", threads=1)
MAX_FITS = 23
FIT_SECONDS = 600.
BUDGET_SECONDS = 48 * 3600.
MEMORY_WAIT_SECONDS, MEMORY_TRIES = 600., 13  # now, then every 10 minutes for 2 hours
WORKER_MEMORY = 2 * 1024**3

FREE_DISK = 20 * 1024**3
MAX_PREPROCESS_AFFECTED = 5
PROTOCOL_FILE = "r5_protocol_2gib.json"
OWNER = dict(approved_by="Jawad Kotaich", approved_on="2026-12-29",
             statement="Approved in advance by the owner in chat. The conditions in PLAN.md section 8 were checked by "
                       "software. The owner did not review these hashes.")
PHASES = ("3A", "3B", "3C", "3D", "3E", "3F")
STATES = ("PENDING", "IN_PROGRESS", "PASSED", "BLOCKED", "INCOMPLETE")
# These files decide what is trained and timed. They may not change once the work they control has begun.
CORE = ("protocol.py", "data.py", "losses.py", "coefficients.py", "trainer.py")
TIMING_CORE = ("protocol.py", "native_adapter.py", "campaign.py")


def fits(stage, chosen=None):
    """The fixed fit list of one stage. ``chosen`` maps m3 and m4 to a trial number, or None for no choice."""
    if stage == 1:
        rows = [(f, 42, None) for f in ("m0", "m1", "m2")] + [(f, 42, k) for f in COMBINED for k in range(5)]
        first = 1
    else:
        require(stage == 2 and chosen is not None and set(chosen) == set(COMBINED), "Stage 2 needs the saved choices")
        rows, first = [(f, s, chosen.get(f)) for s in (43, 44) for f in FAMILIES], 14
    result = []
    for order, (family, seed, trial) in enumerate(rows, first):
        if family in COMBINED and trial is None:
            continue
        name = f"{family}-s{seed}" + (f"-k{trial}" if stage == 1 and trial is not None else "")
        result.append(dict(id=name, order=order, stage=stage, family=family, seed=seed, trial=trial))
    return result


def configurations(stage, available, chosen=None):
    """(policy, routing) pairs of one timing stage, limited to models that exist."""
    if stage == 1:
        pairs = [(p, "always_pi") for p in ("classical", "hist42", *(f["id"] for f in fits(1)))]
    else:
        new = [f["id"] for f in fits(2, chosen)]
        winners = [f"{f}-s42-k{k}" for f, k in chosen.items() if k is not None]
        pairs = [(p, "always_pi") for p in ("hist43", "hist44", *new)]
        pairs += [(p, 4) for p in ("classical", "hist42", "hist43", "hist44", "m0-s42", "m1-s42", "m2-s42", *winners, *new)]
    return [(p, t) for p, t in pairs if p == "classical" or p in available]


def planned_configurations(stage):
    """What the plan asks for when nothing fails, used only for the planned and actual counts."""
    names = {f["id"] for f in fits(1)} | {f"{f}-s{s}" for f in FAMILIES for s in (43, 44)} | set(HISTORICAL)
    return configurations(stage, names, {"m3": 0, "m4": 0})


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, value):
    """Atomic replace. Used for files that legitimately change, such as the status file."""
    path = Path(path)
    data = value if isinstance(value, bytes) else dumps(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        for attempt in range(20):  # a virus scanner may hold the old file for a moment
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(.1)
    finally:
        Path(name).unlink(missing_ok=True)


def check_root(root):
    """Results go to the agreed folder, or to a folder outside the repository in tests."""
    root = Path(root).resolve()
    require(root == RESULTS.resolve() or ROOT.resolve() not in (root, *root.parents),
            f"Refusing to write outside results/phase3_loss_v1: {root}")
    return root


def core_sources(names=CORE):
    return {name: sha(PACKAGE / name) for name in names}


def status(root, phase, state, reason="", outputs=()):
    require(phase in PHASES and state in STATES, "Unknown phase or state")
    path = Path(root) / "task_status.json"
    value = read(path) if path.exists() else {p: dict(status="PENDING", utc=None, reason="", outputs=[]) for p in PHASES}
    value[phase] = dict(status=state, utc=utc(), reason=reason, outputs=sorted(map(str, outputs)))
    save(path, value)


def step(root, name, inputs, work, *, facts=None):
    """Run one command once. A finished command only checks that nothing it used or wrote has changed."""
    root = Path(root)
    record = root / "steps" / f"{name}.json"
    live = {k: sha(p) for k, p in inputs.items()}
    if facts:
        live.update(facts)
    if record.exists():
        old = read(record)
        require(old["inputs"] == live, f"An input of '{name}' changed after it finished: "
                f"{sorted(k for k in live.keys() | old['inputs'].keys() if live.get(k) != old['inputs'].get(k))}")
        for path, expected in old["outputs"].items():
            require((root / path).is_file() and sha(root / path) == expected, f"An output of '{name}' changed: {path}")
        return False
    outputs = work()
    save(record, dict(step=name, finished_utc=utc(), inputs=live,
                      outputs={Path(p).resolve().relative_to(root).as_posix(): sha(p) for p in outputs}))
    return True


def finished(root, *names):
    for name in names:
        require((Path(root) / "steps" / f"{name}.json").is_file(), f"Earlier step has not passed: {name}", Blocked)


class Clock:
    """The 48 hours. It starts at the first real fit and never pauses."""

    def __init__(self, root, now=lambda: datetime.now(timezone.utc)):
        self.path, self.now = Path(root) / "campaign_clock.json", now

    def start(self):
        if not self.path.exists():
            begun = self.now()
            save(self.path, dict(started_utc=begun.isoformat(), budget_seconds=BUDGET_SECONDS,
                                 deadline_utc=(begun + timedelta(seconds=BUDGET_SECONDS)).isoformat(), used_seconds=0.))
        return self

    @property
    def used(self):
        if not self.path.exists():
            return 0.
        return (self.now() - datetime.fromisoformat(read(self.path)["started_utc"])).total_seconds()

    @property
    def left(self):
        return BUDGET_SECONDS - self.used

    def allows(self, seconds):
        return seconds <= self.left

    def touch(self, **extra):
        if self.path.exists():
            save(self.path, dict(read(self.path), used_seconds=min(self.used, BUDGET_SECONDS), updated_utc=utc(), **extra))
