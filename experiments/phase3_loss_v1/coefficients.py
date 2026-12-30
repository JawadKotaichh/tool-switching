"""Coefficient scales, the ten fixed trials and the fixed choice rule."""
from __future__ import annotations

import math

from experiments.r2_r5_r8 import selection
from experiments.r2_r5_r8.measure import PREPROCESS_FAILED

from .protocol import COMBINED, FACTORS, MAX_PREPROCESS_AFFECTED, require


def scales(costs):
    """Mean loss of a uniform policy on the clean training states, in the given order."""
    log, absolute, relative = [], [], []
    for q in costs:
        values = [int(v) for v in q]
        low = min(values)
        require(low >= 1, "Teacher costs must be at least 1")
        mean = math.fsum(v - low for v in values) / len(values)
        log.append(math.log(len(values) / values.count(low)))
        absolute.append(mean)
        relative.append(mean / low)
    n = len(log)
    require(n > 0, "No training states")
    result = dict(states=n, O_bar=math.fsum(log) / n, A_bar=math.fsum(absolute) / n, R_bar=math.fsum(relative) / n)
    require(all(math.isfinite(result[k]) and result[k] > 0 for k in ("O_bar", "A_bar", "R_bar")), "A scale is not positive")
    result.update(lambda_A0=result["O_bar"] / result["A_bar"], lambda_R0=result["O_bar"] / result["R_bar"])
    require(all(math.isfinite(result[k]) and result[k] > 0 for k in ("lambda_A0", "lambda_R0")), "A coefficient is invalid")
    return result


def trials(scale):
    base = dict(m3=scale["lambda_A0"], m4=scale["lambda_R0"])
    return {f: [dict(trial=k, factor=factor, coefficient=base[f] if factor == 1 else factor * base[f])
                for k, factor in enumerate(FACTORS)] for f in COMBINED}


def _winner(family, coefficients, records, names):
    scores = {}
    for k in range(len(FACTORS)):
        scores[k] = selection.score(records[f"{family}-s42-k{k}", name] for name in names)
    best = min(scores, key=lambda k: (-scores[k][0], scores[k][1], coefficients[k]))
    return best, [dict(trial=k, coefficient=coefficients[k], proofs=p, sum_mean_charged_seconds=float(c),
                       sum_mean_charged_exact=str(c)) for k, (p, c) in scores.items()]


def choose(records, instances, coefficient_table, *, dominant=()):
    """``records`` maps (policy, instance) to three complete always_pi records of the ten seed-42 trials.

    A family with any missing run gets no choice. ``dominant`` lists instances by falling classical time and is
    used only for the information in section 7.6.
    """
    instances = sorted(instances)
    present, affected, reasons = {}, {}, {}
    for family in COMBINED:
        ready = True
        for k in range(len(FACTORS)):
            policy = f"{family}-s42-k{k}"
            for name in instances:
                triple = records.get((policy, name))
                if not triple or len(triple) != 3 or any(r is None for r in triple):
                    ready = False
                    continue
                require(sorted(r["rep"] for r in triple) == [1, 2, 3], f"Duplicate repetitions: {policy}/{name}")
                for r in triple:
                    require(r["policy"] == policy and r["instance_id"] == name and r["threshold"] == "always_pi",
                            "A record of another configuration reached the choice")
                    if r["status"] in PREPROCESS_FAILED:
                        affected.setdefault(name, []).append(dict(policy=policy, rep=r["rep"], status=r["status"]))
        present[family] = ready
        reasons[family] = None if ready else "At least one run of the five trials is missing"
    kept = [n for n in instances if n not in affected]
    unreliable = len(affected) > MAX_PREPROCESS_AFFECTED
    result = dict(rule="most proofs over 102 instances x 3; then lowest sum of mean charged time; then smaller coefficient",
                  affected_instances=affected, instances=len(instances), instances_used=len(kept),
                  preprocessing_unreliable=unreliable, chosen={}, families={})
    for family in COMBINED:
        table = [t["coefficient"] for t in coefficient_table[family]]
        if not present[family] or unreliable:
            result["chosen"][family] = None
            result["families"][family] = dict(trial=None, reason=reasons[family] or
                                              "More than 5 instances had a preprocessing failure")
            continue
        winner, scores = _winner(family, table, records, kept)
        everything, all_scores = _winner(family, table, records, instances)
        checks = {}
        for count in (1, 3):
            left = [n for n in kept if n not in dominant[:count]]
            if dominant and left:
                other, values = _winner(family, table, records, left)
                checks[f"without_top_{count}"] = dict(removed=list(dominant[:count]), trial=other,
                                                      winner_changes=other != winner, scores=values)
        result["chosen"][family] = winner
        result["families"][family] = dict(
            trial=winner, coefficient=table[winner], reason="Chosen by the fixed rule", scores=scores,
            trial_with_all_instances=everything, scores_with_all_instances=all_scores,
            at_grid_edge=winner in (0, len(FACTORS) - 1), dominant_instance_check=checks)
    return result
