"""Build run plans from approved inputs. Nothing here starts a solver."""
from __future__ import annotations

from pathlib import Path

from . import configs as r8
from . import rosters, schedule, selection
from .common import CATALOG, EXTERNAL, ROOT, Blocked, digest, require, sha


class Sources:
    """Where approved inputs come from. Tests replace this with small fixtures."""

    def __init__(self, *, index=None, guard=None, external=None, hashes=None, model_root=ROOT,
                 allow_test=False):
        self._index, self._guard, self._external, self._hashes = index, guard, external, hashes
        self.model_root, self.allow_test = model_root, allow_test

    @property
    def index(self):
        self._index = self._index or rosters.classical_index()
        return self._index

    @property
    def guard(self):
        self._guard = self._guard or rosters.ExternalGuard.frozen()
        return self._guard

    @property
    def external(self):
        if self._external is None:
            self._external = rosters.external_entries()
        return self._external

    @property
    def hashes(self):
        return self._hashes or dict(classical_catalog_sha256=sha(CATALOG),
                                    external_manifest_sha256=sha(EXTERNAL / "manifest.json"),
                                    structure_groups_sha256=sha(EXTERNAL / "structure_groups.csv"))


def build(mode, roster_path, models_path, protocol, sources=None):
    """Return a complete plan. Every approved input is identified by its hash."""
    sources = sources or Sources()
    require(mode in schedule.MODES, f"Unknown mode: {mode}")
    classical = rosters.load_classical(roster_path, index=sources.index, guard=sources.guard,
                                       allow_test=sources.allow_test)
    document, models = r8.load_models(models_path, allow_test=sources.allow_test, root=sources.model_root)
    evidence = dict(roster_sha256=sha(roster_path), models=models, models_sha256=digest(models), **sources.hashes)
    if mode == "validation":
        entries = [e for e in classical if e["role"] == "validation"]
        require(entries, "The roster has no validation instances")
        rosters.check_contents(entries, sources.guard, "threshold selection")
        configurations = r8.validation_configs(models, protocol.thresholds)
    else:
        entries = [e for e in classical if e["role"] == rosters.CLASSICAL_FINAL] + list(sources.external)
        chosen, evidence["selection"] = frozen_selection(document, models, evidence["roster_sha256"], protocol, sources)
        configurations = (r8.final_configs(models, chosen["selected"], protocol["published_threshold"])
                          if mode == "final" else r8.matched_configs(models))
    require(all(e["role"] in (("validation",) if mode == "validation" else rosters.FINAL_ROLES) for e in entries),
            "Wrong role in the plan")
    return schedule.build(mode, entries, configurations, protocol, evidence=evidence,
                          test_only=sources.allow_test)


def frozen_selection(document, models, roster_sha256, protocol, sources):
    """Replay the stored threshold selection from its validation evidence."""
    stored = document.get("threshold_selection")
    require(isinstance(stored, dict), "The model manifest names no frozen threshold selection", Blocked)
    path, index = (ROOT / stored[key] if not Path(stored[key]).is_absolute() else Path(stored[key])
                   for key in ("path", "result_index"))
    require(path.is_file() and sha(path) == stored["sha256"], "Threshold selection is missing or changed")
    chosen = selection.verify(path, index, protocol, allow_test=sources.allow_test)
    require(chosen["models_sha256"] == digest(models), "Threshold selection used different models")
    require(chosen["roster_sha256"] == roster_sha256, "Threshold selection used a different roster")
    return chosen, dict(sha256=stored["sha256"], result_index_sha256=chosen["result_index_sha256"],
                        selected=chosen["selected"], worker_sha256=chosen["worker_sha256"])
