"""Links to the existing native code: the export check, and the R5 timing engine with 2 GiB per solver run."""
from __future__ import annotations

from pathlib import Path

from experiments.r2_r5_r8 import campaign as r5_campaign
from experiments.r2_r5_r8 import configs, plans, release, rosters, schedule
from experiments.r2_r5_r8 import protocol as r5
from experiments.r2_r5_r8.common import loads, router

from .protocol import (BUILD, HISTORICAL, MANIFEST, OLD_MODELS, OLD_ROSTERS, PAPER, PROTOCOL_FILE, ROOT, WORKER,
                       WORKER_MEMORY, digest, dumps, freeze, read, require, sha, sha_bytes)


# --- export -----------------------------------------------------------------------------------------------------------

def export(model, scaler, folder):
    """The existing .sspmodel format, plus the PyTorch weights and the scaler."""
    import joblib
    import torch
    from .data import students
    target = Path(folder) / "models"
    target.mkdir(parents=True, exist_ok=True)
    students().portable_model("mlp", model, scaler, target / "mlp.sspmodel")
    torch.save(model.state_dict(), target / "mlp.pt")
    joblib.dump(scaler, target / "mlp_scaler.joblib")
    return target / "mlp.sspmodel"


def check_export(folder, splits, model, scaler):
    """The existing student_validate comparison. It scores saved states and searches nothing."""
    from .data import students
    require(PAPER.is_file(), f"ssp_paper is not built: {PAPER}")
    module = students()
    module.compare_native(PAPER, splits, module.catalog_instances(), {"mlp": (model, scaler)}, destination=Path(folder))
    result = read(Path(folder) / "native_parity.json")["methods"]["mlp"]
    require(result["states"] >= 100, "Export check is incomplete")  # compare_native itself refuses a gap above 1e-9
    return dict(result, paper_sha256=sha(PAPER))


# --- R5 protocol with 2 GiB ---------------------------------------------------------------------------------------------

def protocol_values():
    """R5's own values with one change. The original file must have its frozen hash."""
    data = r5.PATH.read_bytes()
    require(sha_bytes(data) == r5.SHA256, "R5's protocol.json differs from the frozen protocol")
    return dict(loads(data), worker_memory_bytes=WORKER_MEMORY)


def check_protocol(values):
    """Refuse anything that differs from R5 in more than the worker memory."""
    original = loads(r5.PATH.read_bytes())
    require(sha_bytes(r5.PATH.read_bytes()) == r5.SHA256, "R5's protocol.json differs from the frozen protocol")
    require(set(values) == set(original), "The protocol has other settings than R5")
    changed = sorted(k for k in original if digest(values[k]) != digest(original[k]))
    require(changed == ["worker_memory_bytes"] and values["worker_memory_bytes"] == WORKER_MEMORY,
            f"The protocol may differ from R5 only in the 2 GiB memory: {changed}")
    canonical = router()  # the same comparison that R5's protocol.load() makes
    require(values["published_threshold"] == canonical.PAPER_DELTA
            and values["short_stage_seconds"] == canonical.PAPER_T_MAX
            and values["hgs"] == canonical.HGS_DEFAULTS and values["memo_entry_limit"] == canonical.MEMO_LIMIT,
            "Canonical router settings no longer match the protocol")
    return values


def write_protocol(root):
    path = Path(root) / PROTOCOL_FILE
    freeze(path, dumps(check_protocol(protocol_values())))
    return path


def timing_protocol(root):
    data = (Path(root) / PROTOCOL_FILE).read_bytes()
    return r5.Protocol(check_protocol(loads(data)), sha_bytes(data), False)


# --- timing plan --------------------------------------------------------------------------------------------------------

def model_entry(policy, seed, path, training):
    path = Path(path).resolve()
    return dict(policy=policy, method="mlp", seed=seed, path=path.relative_to(ROOT).as_posix(), sha256=sha(path),
                feature_schema_sha256=configs.feature_schema_sha256(), training=training)


def historical_entries(names):
    training = dict(dataset_sha256=sha(MANIFEST), roster_sha256=sha(OLD_ROSTERS),
                    provenance="Old deployment-aware MLP. Trained on all 41,000 states, including the 24 originals removed here.")
    return [model_entry(n, HISTORICAL[n][0], OLD_MODELS / HISTORICAL[n][1], training) for n in names]


def model_manifest(entries):
    return dict(schema_version=1, kind="frozen_models", test_only=False, models=entries)


def build_plan(roster_path, models_path, pairs, protocol, sources=None):
    """Same checks as R5's own builder, with exactly the given (policy, routing) pairs."""
    sources = sources or plans.Sources()
    classical = rosters.load_classical(roster_path, index=sources.index, guard=sources.guard)
    _, models = configs.load_models(models_path)
    entries = [e for e in classical if e["role"] == "validation"]
    rosters.check_contents(entries, sources.guard, "Phase 3 validation timing")
    require(len(set(pairs)) == len(pairs) and {p for p, _ in pairs} == {"classical", *models} or
            {p for p, _ in pairs} == set(models), "Configurations and models do not match")
    require(all(t == "always_pi" or t == 4 and type(t) is int for _, t in pairs), "Only the two fixed routings are allowed")
    chosen = [configs.config(f"{p}@{t}", p, t, models) for p, t in pairs]
    evidence = dict(roster_sha256=sha(roster_path), models=models, models_sha256=digest(models), **sources.hashes)
    return schedule.build("validation", entries, chosen, protocol, evidence=evidence)


def worker(protocol):
    from experiments.r2_r5_r8.worker import NativeWorker
    return NativeWorker(WORKER, protocol)


def authorization(plan, protocol, live_worker, roster_path, models_path):
    """Every value that release.check compares, without an approval."""
    facts = release.facts(plan, protocol, live_worker)
    return dict(schema_version=1, kind="validation_authorization", test_only=False, scope="validation",
                worker=dict(path=str(WORKER), sha256=live_worker.sha256),
                rosters=dict(path=Path(roster_path).relative_to(ROOT).as_posix(), sha256=sha(roster_path)),
                models=dict(path=Path(models_path).relative_to(ROOT).as_posix(), sha256=sha(models_path)),
                **{k: facts[k] for k in release.APPROVED})


def check_authorization(document, plan, protocol, live_worker):
    release.check(document, "validation_authorization", plan, protocol, live_worker)


def build_facts():
    return dict(folder=str(BUILD), worker_sha256=sha(WORKER), paper_sha256=sha(PAPER),
                **read(WORKER.with_name("ssp_r2_r5_r8_build.json")))


R5Campaign = r5_campaign.Campaign
