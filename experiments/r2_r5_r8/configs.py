"""R8 configurations, frozen model inputs and the routing rule."""
from __future__ import annotations

import re

from .common import ROOT, Blocked, digest, inside, is_sha, read, require, router, sha

CLASSICAL = "classical"
METHODS = ("mlp", "xgboost")
SNAPSHOT = "snapshot"
CONTRASTS = (
    ("A", "B", "learned branching at the published threshold", "primary"),
    ("A", "D", "combined learned system against the published reference", "primary"),
    ("C", "D", "learned system against the equally tuned classical control", "primary"),
    ("A", "C", "classical routing change only", "secondary"),
    ("B", "D", "learned routing change only", "secondary"),
)


def route(upper, tools, capacity, threshold):
    if threshold == "always_pi":
        return "PI"
    if threshold == "always_pe":
        return "PE"
    require(type(threshold) is int, f"Unknown threshold: {threshold}")
    return router().threshold(upper, tools, capacity, threshold)


def feature_schema_sha256():
    return digest(list(router().targeted.FEATURE_NAMES))


def load_models(path, *, allow_test=False, root=ROOT):
    """Check a frozen model manifest. No model is ever picked by default."""
    document = read(path)
    require(document.get("schema_version") == 1 and document.get("kind") == "frozen_models", "Not a model manifest")
    require(document.get("test_only", False) is False or allow_test, "A test-only model manifest cannot be used here")
    models = {}
    for entry in document.get("models") or []:
        policy = entry.get("policy")
        require(isinstance(policy, str) and re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", policy) and policy != CLASSICAL
                and policy not in models, f"Invalid or repeated policy name: {policy}")
        require(entry.get("method") in METHODS and type(entry.get("seed")) is int, f"Invalid model method or seed: {policy}")
        training = entry.get("training") or {}
        require(all(is_sha(training.get(key)) for key in ("dataset_sha256", "roster_sha256"))
                and training.get("provenance"), f"Missing training provenance: {policy}", Blocked)
        require(entry.get("feature_schema_sha256") == feature_schema_sha256(), f"Feature schema differs: {policy}")
        file = inside(root, entry.get("path"))
        require(file.is_file() and sha(file) == entry.get("sha256"), f"Model file missing or changed: {policy}")
        models[policy] = {key: entry[key] for key in ("policy", "method", "seed", "path", "sha256",
                                                      "feature_schema_sha256", "training")}
    require(models, "The model manifest names no frozen model", Blocked)
    return document, models


def config(name, policy, threshold, models):
    model = None if policy == CLASSICAL else models[policy]["sha256"]
    return dict(config_id=name, policy=policy, threshold=threshold, model_sha256=model)


def final_configs(models, selected, published=4):
    """A and C are classical. B and D use the same frozen file for each learned policy."""
    result = [config("r8:A", CLASSICAL, published, models), config("r8:C", CLASSICAL, selected[CLASSICAL], models)]
    for policy in models:
        result += [config(f"r8:B/{policy}", policy, published, models),
                   config(f"r8:D/{policy}", policy, selected[policy], models)]
    return result


def validation_configs(models, thresholds):
    return [config(f"r8:val/{policy}@{threshold}", policy, threshold, models)
            for policy in (CLASSICAL, *models) for threshold in thresholds]


def matched_configs(models):
    """Final-search arms. PE is one shared control and runs once per repetition."""
    arms = [dict(config_id="arm:PE", algorithm="PE", policy=CLASSICAL, model_sha256=None),
            dict(config_id=f"arm:PI/{CLASSICAL}", algorithm="PI", policy=CLASSICAL, model_sha256=None)]
    arms += [dict(config_id=f"arm:PI/{p}", algorithm="PI", policy=p, model_sha256=m["sha256"]) for p, m in models.items()]
    return arms
