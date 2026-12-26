"""Gates for real runs. A person must supply each authorization; this code never writes one.

The hashes tie an approval to exact inputs. They are not a signature and do not prove who approved.
"""
from __future__ import annotations

from pathlib import Path

from . import campaign as runs
from . import plans, schedule
from .common import RESULTS, ROOT, Blocked, digest, freeze, is_sha, read, require, sha
from .protocol import load
from .worker import NativeWorker

PHASES = ("2", "3", "4")
APPROVED = ("plan_sha256", "schedule_sha256", "protocol_sha256", "roster_sha256", "models_sha256", "model_files",
            "worker_sha256", "sources_sha256", "build_sha256", "environment_sha256")
FINAL_APPROVED = APPROVED + ("external_manifest_sha256", "structure_groups_sha256", "classical_catalog_sha256",
                             "threshold_selection_sha256")


def _file(entry, what):
    require(isinstance(entry, dict) and is_sha(entry.get("sha256")) and isinstance(entry.get("path"), str),
            f"{what} is not named by path and hash")
    path = Path(entry["path"])
    path = path if path.is_absolute() else ROOT / path
    require(path.is_file() and sha(path) == entry["sha256"], f"{what} is missing or changed")
    return path


def facts(plan, protocol, worker):
    """The live values that an authorization must name."""
    evidence = plan["evidence"]
    return dict(plan_sha256=plan["plan_sha256"], schedule_sha256=plan["schedule_sha256"],
                protocol_sha256=protocol.sha256, roster_sha256=evidence["roster_sha256"],
                models_sha256=evidence["models_sha256"],
                model_files={p: m["sha256"] for p, m in evidence["models"].items()}, worker_sha256=worker.sha256,
                sources_sha256=digest(runs.source_digests()), build_sha256=digest(worker.build),
                environment_sha256=digest(runs.environment(protocol)),
                external_manifest_sha256=evidence["external_manifest_sha256"],
                structure_groups_sha256=evidence["structure_groups_sha256"],
                classical_catalog_sha256=evidence["classical_catalog_sha256"],
                threshold_selection_sha256=(evidence.get("selection") or {}).get("sha256"))


def check(document, kind, plan, protocol, worker, *, allow_test=False):
    """Compare one authorization with the live inputs. Any difference refuses the run."""
    require(isinstance(document, dict) and document.get("schema_version") == 1 and document.get("kind") == kind,
            f"Not a {kind} document")
    require(document.get("test_only") is False or allow_test and document.get("test_only") is True,
            "A test-only authorization cannot start a real run")
    require(allow_test or not (plan["test_only"] or protocol.test_only), "Test-only inputs cannot start a real run")
    require(document.get("scope") == plan["mode"], "The authorization covers a different run scope")
    approval = document.get("approval") or {}
    require(all(isinstance(approval.get(k), str) and approval[k].strip() for k in
                ("approved_by", "approved_on", "statement")), "The authorization has no recorded human approval", Blocked)
    _file(document.get("approval_artifact"), "The human approval artifact")
    final = kind == "final_release"
    if final:
        phases = document.get("completed_phases") or {}
        require(set(phases) == set(PHASES), "Phases 2, 3 and 4 are not all recorded as complete", Blocked)
        for number in PHASES:
            report = read(_file(phases[number], f"The Phase {number} report"))
            require(str(report.get("phase")) == number and report.get("status") == "complete",
                    f"Phase {number} is not complete", Blocked)
        selected = plan["evidence"]["selection"]
        require(selected["worker_sha256"] == worker.sha256, "Thresholds were selected with a different worker")
    live = facts(plan, protocol, worker)
    for key in FINAL_APPROVED if final else APPROVED:
        require(document.get(key) is not None and document[key] == live[key], f"The authorization does not match: {key}")


def _start(plan_path, document_path, kind, modes, protocol, sources, make_worker, make_meter, output):
    plan_path, document_path = Path(plan_path), Path(document_path)
    require(document_path.is_file(), f"No authorization file: {document_path}", Blocked)
    allow_test = sources.allow_test
    plan = schedule.validate(read(plan_path), protocol, allow_test=allow_test)
    require(plan["mode"] in modes, f"This command cannot run a {plan['mode']} plan")
    document = read(document_path)
    worker_path = _file(document.get("worker"), "The native worker")
    worker = make_worker(worker_path, protocol)
    check(document, kind, plan, protocol, worker, allow_test=allow_test)
    # Rebuild the plan from the approved files. This repeats every roster, role, model and selection check.
    inputs = {name: _file(document.get(name), f"The approved {name} file") for name in ("rosters", "models")}
    require(plans.build(plan["mode"], inputs["rosters"], inputs["models"], protocol, sources) == plan,
            "The plan differs from its approved inputs")
    models = {p: {**m, "file": str(sources.model_root / m["path"])} for p, m in plan["evidence"]["models"].items()}
    meter, keep_awake = make_meter(protocol, worker)
    base = Path(output)
    run = runs.Campaign(base, plan, protocol, worker, models, authorization_sha256=sha(document_path), meter=meter,
                        keep_awake=keep_awake)
    run.directory = base / run.campaign_id
    freeze(run.directory / "authorization.json", document_path.read_bytes())
    return run.run()


def run_validation(plan_path, authorization_path):
    return _start(plan_path, authorization_path, "validation_authorization", ("validation",), load(), plans.Sources(),
                  NativeWorker, runs.default_meter, RESULTS / "campaigns")


def run_final(plan_path, release_path):
    return _start(plan_path, release_path, "final_release", ("final", "matched"), load(), plans.Sources(),
                  NativeWorker, runs.default_meter, RESULTS / "campaigns")
