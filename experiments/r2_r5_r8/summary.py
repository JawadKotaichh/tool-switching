"""Aggregate three repetitions per original instance and report the fixed contrasts."""
from __future__ import annotations

from fractions import Fraction
import math

from . import configs as r8
from . import external
from .campaign import Results, key_of
from .common import require

TIMED = ("wall_seconds", "charged_seconds", "preprocess_seconds", "final_seconds", "other_seconds")


def mean(values):
    """Exact arithmetic mean, or None when any value was not observed."""
    values = list(values)
    if not values or any(value is None for value in values):
        return None
    return float(sum(map(Fraction, values)) / len(values))


def sample_sd(values):
    values = [Fraction(value) for value in values]
    center = sum(values) / len(values)
    return math.sqrt(sum((value - center) ** 2 for value in values) / (len(values) - 1))


def aggregate(records, repetitions):
    """One original under one configuration. Fewer than all repetitions gives no mean."""
    records = [r for r in records if r is not None]
    if len(records) != repetitions:
        return dict(complete=False, qualified_repetitions=len(records))
    statuses = [r["status"] for r in records]
    proofs = sum(r["proof"] for r in records)
    result = dict(complete=True, qualified_repetitions=repetitions, statuses=statuses, proof_count=proofs,
                  proof_fraction=proofs / repetitions, time_limits=sum(s.endswith("TIME_LIMIT") for s in statuses),
                  memory_limits=sum(s.endswith("MEMORY_LIMIT") for s in statuses),
                  no_incumbents=statuses.count("NO_VERIFIED_PREPROCESS_INCUMBENT"),
                  routes=[r.get("route") for r in records],
                  sample_sd_wall_seconds=sample_sd(r["wall_seconds"] for r in records),
                  sample_sd_charged_seconds=sample_sd(r["charged_seconds"] for r in records))
    for name in TIMED:
        result[f"mean_{name}"] = mean(r[name] for r in records)
    result["mean_metrics"] = {name: mean(r["metrics"][name] for r in records) for name in sorted(records[0]["metrics"])}
    result["observed_metrics"] = {name: sum(r["metrics"][name] is not None for r in records)
                                  for name in sorted(records[0]["metrics"])}
    return result


def contrast(first, second, instances, cells):
    """Percentage reduction from ``first`` to ``second``. Positive means ``second`` costs less."""
    pairs = [(cells[name, first], cells[name, second]) for name in instances]
    ready = [(x, y) for x, y in pairs if x["complete"] and y["complete"]]
    row = dict(originals=len(instances), complete_originals=len(ready), runtime_reduction_percent=None,
               sum_mean_charged_seconds_from=None, sum_mean_charged_seconds_to=None,
               proved_repetitions_from=None, proved_repetitions_to=None, more_proofs_from=None, more_proofs_to=None,
               equal_proofs=None, joint_proof_originals=None, joint_proof_wall_ratio=None)
    if not pairs or len(ready) != len(pairs):
        return row
    old, new = (sum(Fraction(pair[side]["mean_charged_seconds"]) for pair in ready) for side in (0, 1))
    joint = [(x, y) for x, y in ready if x["proof_fraction"] == y["proof_fraction"] == 1]
    joint_old, joint_new = (sum(Fraction(pair[side]["mean_wall_seconds"]) for pair in joint) for side in (0, 1))
    row.update(runtime_reduction_percent=float(100 * (1 - new / old)) if old else None,
               sum_mean_charged_seconds_from=float(old), sum_mean_charged_seconds_to=float(new),
               proved_repetitions_from=sum(x["proof_count"] for x, _ in ready),
               proved_repetitions_to=sum(y["proof_count"] for _, y in ready),
               more_proofs_from=sum(x["proof_count"] > y["proof_count"] for x, y in ready),
               more_proofs_to=sum(y["proof_count"] > x["proof_count"] for x, y in ready),
               equal_proofs=sum(x["proof_count"] == y["proof_count"] for x, y in ready),
               joint_proof_originals=len(joint), joint_proof_wall_ratio=float(joint_old / joint_new) if joint_new else None)
    return row


def cohorts(instances):
    """Report groups. Classical and external instances are never pooled."""
    groups = {}
    for e in instances:
        if e["role"] == external.ROLE:
            groups.setdefault("external/all", []).append(e["instance_id"])
            if not e["structurally_trivial"]:
                groups.setdefault("external/nontrivial", []).append(e["instance_id"])
        else:
            groups.setdefault(f"classical/{e['role']}/{e['cohort']}", []).append(e["instance_id"])
    return dict(sorted(groups.items()))


def pairs(plan):
    """Yield (label, first, second, meaning, level) for the plan's mode."""
    policies = list(plan["evidence"]["models"])
    if plan["mode"] == "matched":
        for policy in policies:
            yield (f"PI/{r8.CLASSICAL}->PI/{policy}", f"arm:PI/{r8.CLASSICAL}", f"arm:PI/{policy}",
                   "final search only, from the same starting solution", "conditional diagnostic")
        return
    if plan["mode"] != "final":
        return
    selected = plan["evidence"]["selection"]["selected"]
    for policy in policies:
        name = {"A": "r8:A", "C": "r8:C", "B": f"r8:B/{policy}", "D": f"r8:D/{policy}"}
        same = selected[policy] == selected[r8.CLASSICAL]
        for first, second, meaning, level in r8.CONTRASTS:
            if (first, second) == ("C", "D") and not same:
                meaning += "; thresholds differ, so this is not a branching-only effect"
            yield f"{first}->{second}/{policy}", name[first], name[second], meaning, level
        if same:
            yield (f"same tuned threshold/{policy}", name["C"], name["D"],
                   "learned branching at one shared tuned threshold", "diagnostic")


def summarize(index_path, protocol, *, allow_test=False):
    results = Results(index_path, protocol, allow_test=allow_test)
    plan, state = results.plan, results.state
    repetitions = protocol["repetitions"]
    configurations = [c["config_id"] for c in plan["configurations"]]
    cells, rows = {}, []
    for entry in plan["instances"]:
        for name in configurations:
            keys = [(entry["instance_id"], rep, name) for rep in protocol.repetitions]
            cell = aggregate([state.qualified.get(k) for k in keys], repetitions)
            skipped = [state.skipped[k] for k in keys if k in state.skipped]
            if skipped:
                cell["skipped"] = skipped
            cells[entry["instance_id"], name] = cell
            rows.append(dict(instance_id=entry["instance_id"], role=entry["role"], cohort=entry["cohort"],
                             config_id=name, **cell))
    groups = cohorts(plan["instances"])
    contrasts = []
    for label, first, second, meaning, level in pairs(plan):
        require({first, second} <= set(configurations), f"Contrast needs a missing configuration: {label}")
        for group, names in groups.items():
            # Matched arms do not run after a preprocessing proof, so only runs with work left are compared.
            used = [n for n in names if plan["mode"] != "matched" or not
                    ("skipped" in cells[n, first] or "skipped" in cells[n, second])]
            contrasts.append(dict(contrast=label, meaning=meaning, level=level, group=group, first=first, second=second,
                                  excluded_without_final_search=len(names) - len(used),
                                  **contrast(first, second, used, cells)))
    totals = []
    for group, names in groups.items():
        for name in configurations:
            ready = [cells[n, name] for n in names if cells[n, name]["complete"]]
            totals.append(dict(group=group, config_id=name, originals=len(names), complete_originals=len(ready),
                               proved_repetitions=sum(c["proof_count"] for c in ready),
                               mean_of_mean_wall_seconds=mean(c["mean_wall_seconds"] for c in ready)
                               if len(ready) == len(names) else None,
                               mean_of_mean_charged_seconds=mean(c["mean_charged_seconds"] for c in ready)
                               if len(ready) == len(names) else None))
    return dict(schema_version=1, kind="summary", test_only=plan["test_only"], mode=plan["mode"],
                measurement="conditional final search only; not end-to-end" if plan["mode"] == "matched"
                else "direct cold end-to-end", campaign_id=results.index["campaign_id"],
                result_index_sha256=results.sha256, protocol_sha256=protocol.sha256,
                complete=results.complete, planned_runs=len(plan["items"]),
                qualified_runs=len(state.qualified), rejected_attempts=sum(map(len, state.rejected.values())),
                missing_runs=sum(key_of(i) not in state.qualified and key_of(i) not in state.skipped
                                 for i in plan["items"]),
                caveat="The solver is this repository's reimplementation. Agreement with the original authors' "
                       "program has not been established.",
                instances=rows, totals=totals, contrasts=contrasts)
