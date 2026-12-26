"""Validation-only threshold selection. It reads complete validation evidence and nothing else."""
from __future__ import annotations

from fractions import Fraction

from . import configs as r8
from .campaign import Results
from .common import digest, dumps, require

ALGORITHM = "max proved repetitions; min sum of per-instance mean charged seconds; first in threshold_order"


def score(records_by_instance):
    """Exact totals for one candidate. Fractions keep ties exact."""
    proved, charged = 0, Fraction(0)
    for records in records_by_instance:
        proved += sum(record["proof"] for record in records)
        charged += sum(Fraction(record["charged_seconds"]) for record in records) / len(records)
    return proved, charged


def choose(scores, order):
    """``scores`` maps each threshold to (proved, charged)."""
    require(set(scores) == set(order) and len(scores) == len(order), "Threshold grid is incomplete")
    return min(order, key=lambda t: (-scores[t][0], scores[t][1], order.index(t)))


def select(index_path, protocol, *, allow_test=False):
    results = Results(index_path, protocol, allow_test=allow_test)
    plan, evidence = results.plan, results.plan["evidence"]
    require(plan["mode"] == "validation", "Thresholds may only be selected from direct validation runs")
    require(plan["instances"] and all(e["role"] == "validation" for e in plan["instances"]),
            "Threshold selection may only see validation instances")
    models = evidence["models"]
    require(evidence["models_sha256"] == digest(models), "Model identities differ from the plan")
    expected = sorted(r8.validation_configs(models, protocol.thresholds), key=lambda c: c["config_id"])
    require(plan["configurations"] == expected, "Validation did not cover the exact threshold grid")
    require(results.complete, "Validation evidence is incomplete")
    names = [e["instance_id"] for e in plan["instances"]]
    selected, totals = {}, []
    for policy in (r8.CLASSICAL, *models):
        scores = {}
        for threshold in protocol.thresholds:
            triples = [results.triple(name, f"r8:val/{policy}@{threshold}") for name in names]
            require(all(triples), "Validation evidence is incomplete")
            for record in (record for triple in triples for record in triple):
                require(record["policy"] == policy and record["threshold"] == threshold
                        and record["model_sha256"] == (models[policy]["sha256"] if policy in models else None)
                        and record["worker_sha256"] == results.identity["worker_sha256"], "Record identity differs")
            scores[threshold] = score(triples)
            totals.append(dict(policy=policy, threshold=threshold, instances=len(names),
                               repetitions=len(names) * protocol["repetitions"], proved_repetitions=scores[threshold][0],
                               sum_mean_charged_seconds=float(scores[threshold][1])))
        selected[policy] = choose(scores, protocol.thresholds)
    identity = results.identity
    return dict(schema_version=1, kind="threshold_selection", test_only=plan["test_only"], algorithm=ALGORITHM,
                threshold_order=list(protocol.thresholds), selected=selected, candidates=totals,
                roster_sha256=evidence["roster_sha256"], models_sha256=evidence["models_sha256"],
                model_files={p: m["sha256"] for p, m in models.items()}, protocol_sha256=protocol.sha256,
                sources_sha256=digest(identity["sources"]), build_sha256=digest(identity["build"]),
                worker_sha256=identity["worker_sha256"], environment_sha256=digest(identity["environment"]),
                campaign_id=results.index["campaign_id"], result_index_sha256=results.sha256,
                schedule_sha256=plan["schedule_sha256"], plan_sha256=plan["plan_sha256"])


def verify(path, index_path, protocol, *, allow_test=False):
    """Repeat the selection and require the same bytes."""
    replay = select(index_path, protocol, allow_test=allow_test)
    require(path.read_bytes() == dumps(replay), "Threshold selection does not match its validation evidence")
    return replay
