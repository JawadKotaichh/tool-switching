"""Deterministic run schedules. Building one never reads or runs a solver result."""
from __future__ import annotations

import hashlib
import random

from . import configs as r8
from .common import digest, require

MODES = ("validation", "final", "matched")


def order_seed(seed, mode, instance_id, rep):
    text = f"{seed}|{mode}|{instance_id}|{rep}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def items(instance_ids, config_ids, mode, protocol):
    require(mode in MODES, f"Unknown mode: {mode}")
    require(len(set(instance_ids)) == len(instance_ids) and len(set(config_ids)) == len(config_ids),
            "Schedule inputs repeat an ID")
    instances, choices = sorted(instance_ids), sorted(config_ids)
    seed = protocol["schedule_seed"]
    random.Random(seed).shuffle(instances)
    result = []
    for rep in protocol.repetitions:
        for instance_id in instances:
            order = choices.copy()
            random.Random(order_seed(seed, mode, instance_id, rep)).shuffle(order)
            if mode == "matched":
                order.insert(0, r8.SNAPSHOT)
            result.extend(dict(instance_id=instance_id, rep=rep, config_id=name) for name in order)
    return result


def build(mode, entries, configurations, protocol, *, evidence, test_only=False):
    """Make the immutable plan. ``evidence`` holds the hashes of every approved input."""
    entries = sorted(entries, key=lambda e: e["instance_id"])
    listing = items([e["instance_id"] for e in entries], [c["config_id"] for c in configurations], mode, protocol)
    body = dict(schema_version=1, kind="run_plan", mode=mode, test_only=bool(test_only or protocol.test_only),
                protocol_sha256=protocol.sha256, evidence=evidence, instances=entries,
                configurations=sorted(configurations, key=lambda c: c["config_id"]), items=listing,
                schedule_sha256=digest(listing))
    return dict(body, plan_sha256=digest(body))


def validate(plan, protocol, *, allow_test=False):
    """Rebuild the plan from its own inputs and require an exact match."""
    require(isinstance(plan, dict) and plan.get("kind") == "run_plan", "Not a run plan")
    require(allow_test or not (plan.get("test_only") or protocol.test_only), "A test-only plan cannot be used here")
    require(plan["protocol_sha256"] == protocol.sha256, "The plan was made for a different protocol")
    rebuilt = build(plan["mode"], plan["instances"], plan["configurations"], protocol,
                    evidence=plan["evidence"], test_only=plan["test_only"])
    require(rebuilt == plan, "The plan or its schedule was changed")
    return plan
