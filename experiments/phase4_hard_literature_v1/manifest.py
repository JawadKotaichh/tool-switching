"""Fixed constants, roster, model and exposure checks, and the hashes that freeze them."""
from __future__ import annotations

from collections import Counter
import hashlib
import importlib.metadata
import itertools
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

from experiments.r2_r5_r8 import configs, graphs
from experiments.r2_r5_r8.common import (CATALOG, PI, ROOT, STUDY, ProtocolError, csv_bytes, csv_rows, digest, dumps,
                                         loads, read, read_canonical, require, router, sha, sha_bytes)

PACKAGE = Path(__file__).resolve().parent
RESULTS = ROOT / "results/phase4_hard_literature_v1"
PHASE3 = ROOT / "results/phase3_loss_v1"
BUILD = Path(os.environ.get("SSP_PHASE4_BUILD") or Path.home() / "ssp-build-phase3")
WORKER = BUILD / "r2_r5_r8" / ("ssp_r2_r5_r8_cbb" + (".exe" if os.name == "nt" else ""))
RUNTIME = Path(r"C:\msys64\ucrt64\bin")
RUNTIME_FILES = ("libstdc++-6.dll", "libgcc_s_seh-1.dll", "libwinpthread-1.dll")
CELLS = {("Crama", 30, 40, c): 10 for c in (15, 17, 20, 25)} | {("Catanzaro", 30, 40, c): 10 for c in (15, 17, 20, 25)} \
    | {("Yanasse", 20, 25, 15): 40, ("Yanasse", 25, 20, 15): 10}
COHORTS = {("Crama", 30): "CR30", ("Catanzaro", 30): "CA30", ("Yanasse", 20): "YA20", ("Yanasse", 25): "YA25"}
PRIMARY = ("CR30", "CA30")
TESTED = ("frozen_e11", "cross_size", "fresh_holdout", "independent_holdout")
APPENDIX = re.compile(r"^\| (\d+) \| `([^`]+)` \| (\d+)/(\d+)/(\d+) \| `([0-9a-f]{64})` \|$", re.M)


def load_protocol():
    values = read(PACKAGE / "protocol.json")
    require(sha(PACKAGE / "SPEC.md") == values["spec_sha256"], "SPEC.md differs from the agreed protocol text")
    canonical = router()
    require(values["threshold"] == canonical.PAPER_DELTA and values["short_stage_seconds"] == canonical.PAPER_T_MAX
            and values["hgs"] == canonical.HGS_DEFAULTS and values["memo_entry_limit"] == canonical.MEMO_LIMIT,
            "Published settings no longer match the router")
    return values


def use_runtime(protocol):
    """The worker needs the MSYS2 runtime files, and one thread everywhere."""
    os.environ.update(protocol["thread_environment"])
    if os.name == "nt" and not os.environ["PATH"].startswith(str(RUNTIME)):
        os.environ["PATH"] = str(RUNTIME) + os.pathsep + os.environ["PATH"]


# --- roster -----------------------------------------------------------------------------------------------------------

def appendix():
    rows = [dict(index=int(i), instance_id=name, n=int(n), m=int(m), C=int(c), sha256=h)
            for i, name, n, m, c, h in APPENDIX.findall((PACKAGE / "SPEC.md").read_text(encoding="utf-8"))]
    require([r["index"] for r in rows] == list(range(130)), "The appendix does not list 130 rows in order")
    return rows


def order_key(row):
    big = row["n"] == 30
    return (0, row["C"], row["family"] != "Crama", row["instance_id"].encode()) if big else \
        (1, row["n"], False, row["instance_id"].encode())


def structure(matrix, capacity):
    """The fixed input covariates of section 10."""
    jobs = [{t for t, used in enumerate(row) if used} for row in matrix]
    n, m = len(matrix), len(matrix[0])
    pairs = list(itertools.combinations(jobs, 2))
    return dict(density=sum(map(len, jobs)) / (n * m), utilization=sum(map(len, jobs)) / n / capacity,
                incompatibility=sum(len(a | b) > capacity for a, b in pairs) / len(pairs),
                mean_jaccard=sum(len(a & b) / len(a | b) if a | b else 0. for a, b in pairs) / len(pairs),
                capacity_ratio=capacity / m)


def load_instance(entry):
    n, m, c, matrix = read_canonical((ROOT / entry["path"]).read_bytes())
    return router().identity(dict(parent_id=entry["instance_id"], family=entry["family"], n=n, m=m, c=c,
                                  requirements=matrix))


def roster(catalog=CATALOG):
    """Exactly the 130 catalog rows of the filter, equal to the appendix. Nothing is replaced or skipped."""
    rows = csv_rows(catalog)
    chosen = [r for r in rows if (r["family"], int(r["n_jobs"]), int(r["n_tools"]), int(r["capacity"])) in CELLS]
    entries = []
    for r in chosen:
        path = PI / r["normalized_path"]
        require(path.is_file(), f"Missing instance file: {path}")
        entry = dict(instance_id=r["instance_id"], family=r["family"], n=int(r["n_jobs"]), m=int(r["n_tools"]),
                     C=int(r["capacity"]), path=path.relative_to(ROOT).as_posix(), source_path=r["source_relative_path"],
                     raw_sha256=r["raw_sha256"], raw_sha256_status="catalog value, raw file not in the repository",
                     normalized_sha256=sha(path))
        require(entry["normalized_sha256"] == r["canonical_sha256"], f"Instance file changed: {r['instance_id']}")
        instance = load_instance(entry)
        require((instance["n"], instance["m"], instance["c"]) == (entry["n"], entry["m"], entry["C"]),
                f"Dimensions differ: {r['instance_id']}")
        entries.append(dict(entry, cohort=COHORTS[entry["family"], entry["n"]], fingerprint=instance["fingerprint"],
                            **structure(instance["requirements"], entry["C"])))
    entries.sort(key=order_key)
    require(Counter((e["family"], e["n"], e["m"], e["C"]) for e in entries) == Counter(CELLS), "Roster counts differ")
    require(len({e["instance_id"] for e in entries}) == len({e["normalized_sha256"] for e in entries}) == 130,
            "Repeated instance ID or content")
    found = [dict(index=i, instance_id=e["instance_id"], n=e["n"], m=e["m"], C=e["C"], sha256=e["normalized_sha256"])
             for i, e in enumerate(entries)]
    require(found == appendix(), "Roster differs from the appendix")
    return [dict(roster_index=i, **e) for i, e in enumerate(entries)]


def arm_order(index, ids=("C1", "C2", "C3", "C4", "C5", "C6")):
    shift = index % len(ids)
    return list(ids[shift:] + ids[:shift])


def run_plan(entries):
    return [dict(sequence=6 * e["roster_index"] + k, roster_index=e["roster_index"], instance_id=e["instance_id"],
                 cohort=e["cohort"], position=k + 1, config=c, repetition=1)
            for e in entries for k, c in enumerate(arm_order(e["roster_index"]))]


# --- models -----------------------------------------------------------------------------------------------------------

def models(protocol):
    """Resolve both frozen exports through their own records. Any doubt blocks the campaign."""
    fixed = protocol["models"]
    record_path = ROOT / fixed["old"]["record"]
    record = read(record_path)
    require(record["attempt"] == fixed["old"]["attempt"], "The old model record names another attempt")
    for name, value in record["outputs"].items():
        file = record_path.parent / name
        require(not file.exists() or sha(file) == value, f"Old model output changed: {name}")
    old = record_path.parent / record["attempt"] / "models/mlp.sspmodel"
    require(sha(old) == fixed["old"]["sha256"] == record["outputs"][f"{record['attempt']}/models/mlp.sspmodel"],
            "The old model is not the agreed file")

    m3_record_path = ROOT / fixed["m3"]["record"]
    fit = read(m3_record_path)
    spec = fit["spec"]
    require((fit["id"], fit["status"], spec["family"], spec["seed"], spec["trial"], spec["coefficient"]) ==
            (fixed["m3"]["fit"], "COMPLETE", "m3", 42, 2, fixed["m3"]["coefficient"]), "The M3 fit record differs")
    selection = read(PHASE3 / "selection.json")
    require(selection["chosen"]["m3"] == 2 and selection["families"]["m3"]["coefficient"] == spec["coefficient"],
            "Phase 3 selected another M3 fit")
    listed = {}
    def collect(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(v, str):
                    listed[k] = v
                collect(v)
    collect(read(PHASE3 / "artifact_manifest.json"))
    for name, value in fit["outputs"].items():
        file = m3_record_path.parent / name
        key = f"models/{fixed['m3']['fit']}/attempt-1/{name}"
        require(sha(file) == value == listed.get(key), f"M3 output changed or not in the Phase 3 manifest: {name}")
    m3 = m3_record_path.parent / "models/mlp.sspmodel"
    routes = {}
    for stage in ("stage1", "stage2"):
        for item in read(PHASE3 / "timing" / stage / "plan.json")["configurations"]:
            if item["policy"] == fixed["m3"]["fit"]:
                routes.setdefault(item["config_id"], set()).add(item["model_sha256"])
    require(routes == {name: {sha(m3)} for name in ("m3-s42-k2@4", "m3-s42-k2@always_pi")},
            "Phase 3 did not time both routes with exactly these M3 bytes")
    routes = {name: next(iter(value)) for name, value in sorted(routes.items())}

    schema = configs.feature_schema_sha256()
    data = read(old.parent.parent / "data_manifest.json")
    features = list(router().targeted.FEATURE_NAMES)
    require(data["feature_names"] == features, "The old model used another feature order")
    for file in (old, m3):
        text = file.read_text(encoding="ascii", errors="replace")
        require(all(name in text for name in features), f"Feature names missing in {file}")
    common = dict(method="mlp", seed=42, feature_schema_sha256=schema, features=features)
    return dict(old=dict(common, path=old.relative_to(ROOT).as_posix(), sha256=sha(old), name=fixed["old"]["name"],
                         record=fixed["old"]["record"], record_sha256=sha(record_path),
                         scaler_sha256=record["outputs"][f"{record['attempt']}/models/mlp_scaler.joblib"]),
                m3=dict(common, path=m3.relative_to(ROOT).as_posix(), sha256=sha(m3), name=fixed["m3"]["name"],
                        record=fixed["m3"]["record"], record_sha256=sha(m3_record_path), timing_records=routes,
                        coefficient=spec["coefficient"], scaler_sha256=fit["outputs"]["models/mlp_scaler.joblib"]))


# --- exposure ---------------------------------------------------------------------------------------------------------

def exposure(entries):
    """Known contact of each model with each original, by identity, content and exact reduced structure."""
    from experiments.phase3_loss_v1.data import REMOVED
    from experiments.phase3_loss_v1.protocol import MANIFEST, OLD_ROSTERS
    frozen = read(PHASE3 / "input_manifest.json")["frozen"]
    require(sha(MANIFEST) == frozen["dataset/deployment_aware_optimized/manifest.json"]
            and sha(OLD_ROSTERS) == frozen["manifests/rosters-v1.json"], "Training records changed")
    splits, cohorts = read(MANIFEST)["splits"], read(OLD_ROSTERS)["cohorts"]
    fitted = {i["instance_id"] for i in splits["train"]}
    validation = {i["instance_id"] for i in splits["validation"]} | {r["instance_id"] for r in cohorts["validation"]}
    phase3 = {r["instance_id"] for r in read(PHASE3 / "approvals/roster.json")["instances"] if r["role"] == "validation"}
    tested = {r["instance_id"] for name in TESTED for r in cohorts[name]}
    pool = {r["instance_id"] for r in cohorts["train"]}
    known = {"old": dict(train=fitted, validation=validation, test=tested),
             "m3": dict(train=fitted - set(REMOVED), validation=validation | phase3, test=tested)}

    rows = {r["instance_id"]: r for r in csv_rows(CATALOG)}
    wanted = set().union(*(s for v in known.values() for s in v.values()))
    missing = wanted - set(rows)
    buckets = {}
    for name in sorted(wanted & set(rows)):
        n, m, c, matrix = read_canonical((PI / rows[name]["normalized_path"]).read_bytes())
        small = graphs.reduced(matrix)
        buckets.setdefault((n, len(small[0]), sum(map(sum, small))), []).append((name, c, small, graphs.signature(small)))
    result = []
    for e in entries:
        small = graphs.reduced(load_instance(e)["requirements"])
        mark = graphs.signature(small)
        same = {name: c for name, c, other, sig in buckets.get((e["n"], len(small[0]), sum(map(sum, small))), ())
                if sig == mark and graphs.isomorphism(small, other) is not None}
        row = dict(roster_index=e["roster_index"], instance_id=e["instance_id"], cohort=e["cohort"])
        for model, sets in known.items():
            for kind, names in sets.items():
                hits = sorted(set(same) & names)
                row[f"{model}_{kind}_identity"] = e["instance_id"] in names
                row[f"{model}_{kind}_same_capacity"] = any(same[h] == e["C"] for h in hits)
                row[f"{model}_{kind}_any_capacity"] = bool(hits)
                row[f"{model}_{kind}_matches"] = ";".join(hits)
            row[model] = "unknown" if missing else next(
                (label for kind, label in (("train", "training_seen"), ("validation", "validation_seen"),
                                           ("test", "prior_test_only")) if row[f"{model}_{kind}_any_capacity"]),
                "no_known_exposure")
        row["training_pool_not_fitted"] = e["instance_id"] in pool - fitted
        seen = {m: row[m] in ("training_seen", "validation_seen") for m in known}
        row["stratum"] = "unknown" if "unknown" in (row["old"], row["m3"]) else \
            "both_seen" if all(seen.values()) else "old_seen" if seen["old"] else "m3_seen" if seen["m3"] else "neither_seen"
        result.append(row)
    return result


# --- environment and sources ------------------------------------------------------------------------------------------

def git(*arguments):
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8").stdout.strip()


def sources():
    from experiments.r2_r5_r8.campaign import CANONICAL_SOURCES
    files = [*PACKAGE.glob("*.py"), *(PACKAGE / "tests").glob("*.py"), PACKAGE / "protocol.json", PACKAGE / "SPEC.md",
             PACKAGE / "README.md", *(ROOT / "experiments/r2_r5_r8").glob("*.py"),
             *(ROOT / "experiments/r2_r5_r8/native").glob("*"), *(ROOT / name for name in CANONICAL_SOURCES), CATALOG]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files)) if p.is_file()}


def rebuilt_sources_sha256():
    """Regenerate the instrumented sources and hash them as the build did."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run([sys.executable, "-B", str(ROOT / "experiments/r2_r5_r8/native/generate.py"), folder],
                       check=True, capture_output=True)
        return sha(Path(folder) / "sources.json")


def environment(protocol):
    import psutil
    import time
    runtime = {name: sha(RUNTIME / name) for name in RUNTIME_FILES} if os.name == "nt" else {}
    packages = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "matplotlib", "psutil", "torch")}
    clock = time.get_clock_info("monotonic")
    signature = dict(host=hashlib.sha256(platform.node().encode()).hexdigest(), machine=platform.machine(),
                     cpu=platform.processor(), physical_cores=psutil.cpu_count(logical=False), logical_cores=psutil.cpu_count(),
                     ram_gb=round(psutil.virtual_memory().total / 1e9, 1), os=platform.platform(),
                     python=platform.python_version(), packages=packages, worker_sha256=sha(WORKER), runtime=runtime)
    facts = dict(signature=signature, ram_bytes=psutil.virtual_memory().total, build=read(WORKER.with_name("ssp_r2_r5_r8_build.json")),
                 worker=str(WORKER), clock=dict(name="time.monotonic", implementation=clock.implementation, resolution=clock.resolution),
                 threads=protocol["thread_environment"], cgroup_limit=None, results=str(RESULTS),
                 directory_fsync="Not available on Windows. Files are flushed, then replaced with MOVEFILE_WRITE_THROUGH.")
    if os.name == "nt":
        name = subprocess.run(["powershell", "-NoProfile", "-Command",
                               "(Get-CimInstance Win32_Processor).Name; (Get-ItemProperty 'HKLM:\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion').UBR; powercfg /getactivescheme"],
                              capture_output=True, text=True).stdout.split("\n")
        facts.update(cpu_name=name[0].strip(), windows_revision=name[1].strip(), power_plan=name[2].strip())
    return facts


def revision():
    head = git("rev-parse", "HEAD")
    reference = load_protocol()["reference_commit"]
    inputs = ["PI-B&B", "PE-B&B", "router", "experiments/r2_r5_r8", "experiments/phase3_loss_v1", "results/deployment_aware_pi_v1",
              "results/phase3_loss_v1"]
    changed = git("diff", "--name-only", reference, "--", *inputs)
    return dict(head=head, branch=git("branch", "--show-current"), descends_from_reference=subprocess.run(
        ["git", "merge-base", "--is-ancestor", reference, head], cwd=ROOT).returncode == 0,
        dirty=git("status", "--short").splitlines()[:50], inputs_changed_since_reference=changed.splitlines())


INSTANCE_COLUMNS = ("roster_index", "instance_id", "cohort", "family", "n", "m", "C", "path", "source_path", "raw_sha256",
                    "raw_sha256_status", "normalized_sha256", "fingerprint", "density", "utilization", "incompatibility",
                    "mean_jaccard", "capacity_ratio")


def build(protocol):
    """Every frozen manifest file, as bytes."""
    entries = roster()
    exposed = exposure(entries)
    plan = run_plan(entries)
    return entries, exposed, {
        "protocol.json": (PACKAGE / "protocol.json").read_bytes(),
        "instances.csv": csv_bytes(INSTANCE_COLUMNS, entries),
        "models.json": dumps(models(protocol)),
        "environment.json": dumps(environment(protocol)),
        "source_hashes.json": dumps(sources()),
        "run_plan.csv": csv_bytes(list(plan[0]), plan),
        "exposure.csv": csv_bytes(list(exposed[0]), exposed)}


def frozen_digest(root):
    return digest({p.name: sha(p) for p in sorted((Path(root) / "manifest").iterdir())})


def check_frozen(root, protocol):
    """Before any timed work: inputs, code, binary and host must equal the frozen manifest."""
    folder = Path(root) / "manifest"
    entries, exposed, files = build(protocol)
    for name, data in files.items():
        stored = (folder / name).read_bytes()
        if name == "environment.json":
            require(loads(stored)["signature"] == loads(data)["signature"], "This is not the frozen host, binary or software")
        else:
            require(stored == data, f"Frozen input changed: {name}")
    return entries, exposed


def fingerprint_of(protocol):
    return sha_bytes((PACKAGE / "protocol.json").read_bytes())
