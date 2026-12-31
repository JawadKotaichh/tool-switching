"""Every table, plot and verdict of section 10, rebuilt from committed results only."""
from __future__ import annotations

from collections import Counter
import itertools
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from experiments.r2_r5_r8.common import ProtocolError, csv_bytes, csv_rows, read, require, sha

from . import journal, manifest

CONFIGS = ("C1", "C2", "C3", "C4", "C5", "C6")
PAIRS = tuple(itertools.combinations(CONFIGS, 2))  # base first
PRACTICAL = (("C1", "C2"), ("C1", "C3"), ("C1", "C5"), ("C1", "C6"))
LABELS = dict(C1="classical, published route", C2="old MLP, published route", C3="M3, published route",
              C4="classical, always PI", C5="old MLP, always PI", C6="M3, always PI")
MATERIAL_SECONDS, MATERIAL_SHARE = 0.1, 0.01
FAILED = ("ERROR", "RESOURCE_LIMIT")
BINS = ("proven <1 s", "proven 1-10 s", "proven 10-60 s", "proven 60-1200 s", "unproven at 1200 s", "error or resource")

RUN_COLUMNS = (
    "campaign", "instance_id", "roster_index", "family", "cohort", "n", "m", "C", "config", "repetition", "order_position",
    "status", "reason", "optimality_proven", "proof_stage", "intended_policy", "effective_policy", "routing", "published_route",
    "route", "route_statistic", "shared_preprocess", "executed_final", "p", "hgs_seconds", "f", "final_allowance",
    "native_cap_seconds", "reserve_seconds", "observed_seconds", "charged_seconds", "par2_seconds", "late_response", "objective",
    "UB", "LB", "gap_absolute", "gap_relative", "valid_witness", "bound_evidence", "initial_UB", "initial_LB", "root_L3",
    "nodes_preprocess", "nodes_final", "bound_evaluations", "pi_decisions", "learned_decisions", "learned_fallbacks", "score_ties",
    "model_load_seconds", "feature_seconds", "inference_seconds", "final_search_seconds", "final_native_seconds",
    "final_process_wall_seconds", "final_cpu_seconds", "preprocess_cpu_seconds", "peak_rss_bytes", "density", "utilization",
    "incompatibility", "mean_jaccard", "capacity_ratio", "exposure_old", "exposure_m3", "exposure_stratum", "snapshot_sha256",
    "model_sha256", "normalized_sha256", "raw_sha256", "fingerprint", "hgs_seed", "session", "attempt", "started_utc", "ended_utc",
    "attempt_wall_seconds", "payload_sha256")


# --- loading ----------------------------------------------------------------------------------------------------------

_cache = {}


def stored(root, protocol, instance, name, *, fresh=False):
    """One committed result. The live view keeps results it already checked."""
    slot = journal.Slot(Path(root) / "instances" / instance / name,
                        dict(campaign=protocol["campaign"], instance_id=instance, repetition=1, config=name))
    key = str(slot.pointer)
    if not slot.pointer.exists():
        return None
    if fresh or key not in _cache:
        _cache[key] = slot.load()
    return _cache[key]


def load(root, protocol, *, fresh=True):
    """{instance: {config: record}} in roster order, committed results only."""
    plan = list(dict.fromkeys(r["instance_id"] for r in csv_rows(Path(root) / "manifest/run_plan.csv")))
    result = {}
    for instance in plan:
        rows = {c: r for c in CONFIGS if (r := stored(root, protocol, instance, c, fresh=fresh)) is not None}
        if rows:
            result[instance] = rows
    return result


def flat(record):
    row = {k: record.get(k) for k in RUN_COLUMNS}
    row.update(record["structure"])
    row.update({f"exposure_{k}": v for k, v in record["exposure"].items()})
    return row


def complete(data):
    return {i: r for i, r in data.items() if len(r) == len(CONFIGS)}


def seconds(record):
    return record["charged_seconds"]


def cell(record):
    return record["cohort"], record["C"]


# --- paired comparison ------------------------------------------------------------------------------------------------

def bootstrap(values, cells, settings):
    """95% percentile interval of the sum of each column, resampling instances inside each cell."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return None
    rng = np.random.Generator(np.random.PCG64(settings["seed"]))
    totals = np.zeros((settings["resamples"], values.shape[1]))
    for name in sorted(set(cells)):
        rows = values[[i for i, c in enumerate(cells) if c == name]]
        totals += rows[rng.integers(0, len(rows), size=(settings["resamples"], len(rows)))].sum(axis=1)
    return np.percentile(totals, [2.5, 97.5], axis=0)


def mcnemar(only_base, only_candidate):
    """Exact two-sided binomial test on discordant pairs. No discordant pair gives p = 1."""
    n = only_base + only_candidate
    if n == 0:
        return 1.
    tail = sum(math.comb(n, k) for k in range(min(only_base, only_candidate) + 1)) / 2**n
    return min(1., 2 * tail)


def holm(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    adjusted, highest = [0.] * len(values), 0.
    for rank, i in enumerate(order):
        highest = max(highest, min(1., (len(values) - rank) * values[i]))
        adjusted[i] = highest
    return adjusted


def quartiles(values):
    return [float(v) for v in np.percentile(values, [25, 50, 75])] if values else [None] * 3


def compare(rows, base, candidate, protocol=None):
    """All fixed paired metrics. ``rows`` holds {config: record}; only pairs with both results count."""
    pairs = [(r[base], r[candidate]) for r in rows if base in r and candidate in r]
    out = dict(base=base, candidate=candidate, pairs=len(pairs))
    if not pairs:
        return out
    proofs = [(a["optimality_proven"], b["optimality_proven"]) for a, b in pairs]
    saving = [seconds(a) - seconds(b) for a, b in pairs]
    base_total, candidate_total = sum(seconds(a) for a, _ in pairs), sum(seconds(b) for _, b in pairs)
    material = [abs(s) >= MATERIAL_SECONDS and abs(s) >= MATERIAL_SHARE * seconds(a) for s, (a, _) in zip(saving, pairs)]
    gains = sorted((s for s in saving if s > 0), reverse=True)
    q1, q2, q3 = quartiles(saving)
    out.update(
        both_proved=proofs.count((True, True)), only_base=proofs.count((True, False)), only_candidate=proofs.count((False, True)),
        neither=proofs.count((False, False)), base_proofs=sum(a for a, _ in proofs), candidate_proofs=sum(b for _, b in proofs),
        net_proofs=sum(b - a for a, b in proofs),
        base_failures=sum(a["status"] in FAILED for a, _ in pairs), candidate_failures=sum(b["status"] in FAILED for _, b in pairs),
        base_seconds=base_total, candidate_seconds=candidate_total, saving_seconds=sum(saving),
        saving_percent=100 * sum(saving) / base_total if base_total else None,
        saving_mean=sum(saving) / len(saving), saving_median=q2, saving_q1=q1, saving_q3=q3,
        base_par2=sum(a["par2_seconds"] for a, _ in pairs), candidate_par2=sum(b["par2_seconds"] for _, b in pairs),
        faster=sum(s > 0 for s in saving), slower=sum(s < 0 for s in saving), tied=sum(s == 0 for s in saving),
        materially_faster=sum(m and s > 0 for m, s in zip(material, saving)),
        materially_slower=sum(m and s < 0 for m, s in zip(material, saving)),
        gross_gain_seconds=sum(gains), top1_gain_share=gains[0] / sum(gains) if gains else None,
        top3_gain_share=sum(gains[:3]) / sum(gains) if gains else None,
        saving_without_top1=sum(saving) - sum(gains[:1]), saving_without_top3=sum(saving) - sum(gains[:3]),
        route_changed=sum(a["route"] != b["route"] for a, b in pairs),
        preprocess_terminal=sum(not a["executed_final"] and not b["executed_final"] for a, b in pairs))
    clean = [s for s, (a, b) in zip(saving, pairs) if a["status"] not in FAILED and b["status"] not in FAILED]
    out.update(pairs_without_failures=len(clean), saving_without_failures=sum(clean))
    ratio = [(seconds(b) / seconds(a)) for a, b in pairs if a["optimality_proven"] and b["optimality_proven"]
             and seconds(a) > 0 and seconds(b) > 0]
    out.update(joint_proof_ratios=len(ratio),
               joint_proof_time_ratio_geomean=math.exp(sum(map(math.log, ratio)) / len(ratio)) if ratio else None)
    # Gaps: jointly unproved pairs with certified endpoints on both sides. Nothing is imputed.
    open_pairs = [(a, b) for a, b in pairs if not a["optimality_proven"] and not b["optimality_proven"]]
    valid = [(a, b) for a, b in open_pairs if a["gap_absolute"] is not None and b["gap_absolute"] is not None]
    out.update(joint_unproved=len(open_pairs), gap_pairs=len(valid), gap_missing=len(open_pairs) - len(valid))
    for key, name in (("UB", "ub_change_sum"), ("LB", "lb_change_sum"), ("gap_absolute", "gap_change_sum"),
                      ("gap_relative", "gap_relative_change_mean")):
        change = [b[key] - a[key] for a, b in valid]
        out[name] = (sum(change) / len(change) if name.endswith("mean") else sum(change)) if change else None
    out.update(gap_better=sum(b["gap_absolute"] < a["gap_absolute"] for a, b in valid),
               gap_worse=sum(b["gap_absolute"] > a["gap_absolute"] for a, b in valid))
    # Search work: like for like only where both final PI searches proved the optimum.
    pi = [(a, b) for a, b in pairs if a["route"] == b["route"] == "PI" and a["executed_final"] and b["executed_final"]]
    joint = [(a, b) for a, b in pi if a["status"] == b["status"] == "PROVEN" and a["nodes_final"] and b["nodes_final"]]
    out.update(pi_pairs=len(pi), pi_joint_proofs=len(joint), base_nodes=sum(a["nodes_final"] for a, _ in joint),
               candidate_nodes=sum(b["nodes_final"] for _, b in joint),
               base_final_seconds=sum(a["f"] for a, _ in joint), candidate_final_seconds=sum(b["f"] for _, b in joint),
               node_ratio_geomean=math.exp(sum(math.log(b["nodes_final"] / a["nodes_final"]) for a, b in joint) / len(joint)) if joint else None,
               fewer_nodes_but_slower=sum(b["nodes_final"] < a["nodes_final"] and b["f"] > a["f"] for a, b in joint),
               base_observed_nodes_all_pi=sum(a["nodes_final"] or 0 for a, _ in pi),
               candidate_observed_nodes_all_pi=sum(b["nodes_final"] or 0 for _, b in pi),
               candidate_pi_decisions=sum(b["pi_decisions"] or 0 for _, b in pi),
               candidate_learned_decisions=sum(b["learned_decisions"] or 0 for _, b in pi),
               candidate_model_load_seconds=sum(b["model_load_seconds"] or 0 for _, b in pi),
               candidate_feature_seconds=sum(b["feature_seconds"] or 0 for _, b in pi),
               candidate_inference_seconds=sum(b["inference_seconds"] or 0 for _, b in pi))
    if protocol:
        low, high = bootstrap([(s, b - a) for s, (a, b) in zip(saving, proofs)], [cell(a) for a, _ in pairs], protocol["bootstrap"])
        out.update(saving_low=low[0], saving_high=high[0], net_proofs_low=low[1], net_proofs_high=high[1])
    return out


def difficulty(record):
    if record["status"] in FAILED:
        return BINS[5]
    if not record["optimality_proven"]:
        return BINS[4]
    t = seconds(record)
    return BINS[0] if t < 1 else BINS[1] if t < 10 else BINS[2] if t < 60 else BINS[3]


def scopes(data):
    """Fixed groups of instances. Each entry: name -> list of {config: record}."""
    everything = list(data.values())
    any_record = lambda r: next(iter(r.values()))
    pick = lambda test: [r for r in everything if test(any_record(r))]
    primary = lambda r: r["cohort"] in manifest.PRIMARY
    result = {"primary 80": pick(primary), "all 130": everything}
    for cohort in ("CR30", "CA30", "YA20", "YA25"):
        result[cohort] = pick(lambda r: r["cohort"] == cohort)
    for cohort in manifest.PRIMARY:
        for c in (15, 17, 20, 25):
            result[f"{cohort} C={c}"] = pick(lambda r: r["cohort"] == cohort and r["C"] == c)
    result["primary restrictive (C 15, 17)"] = pick(lambda r: primary(r) and r["C"] in (15, 17))
    result["primary less restrictive (C 20, 25)"] = pick(lambda r: primary(r) and r["C"] in (20, 25))
    for cohort in manifest.PRIMARY:
        result[f"{cohort} restrictive"] = pick(lambda r: r["cohort"] == cohort and r["C"] in (15, 17))
        result[f"{cohort} less restrictive"] = pick(lambda r: r["cohort"] == cohort and r["C"] in (20, 25))
    for name in ("neither_seen", "old_seen", "m3_seen", "both_seen", "unknown"):
        result[f"exposure: {name}"] = pick(lambda r: r["exposure"]["stratum"] == name)
    for name in BINS:
        result[f"C1 {name}"] = [r for r in everything if "C1" in r and difficulty(r["C1"]) == name]
    return result


INTERVAL_SCOPES = ("primary 80", "all 130", "CR30", "CA30", "primary restrictive (C 15, 17)", "primary less restrictive (C 20, 25)")


def summarize(rows, config):
    records = [r[config] for r in rows if config in r]
    times = [seconds(r) for r in records]
    q1, q2, q3 = quartiles(times)
    count = Counter(r["status"] for r in records)
    return dict(config=config, results=len(records), proofs=sum(r["optimality_proven"] for r in records),
                **{s: count[s] for s in journal.TERMINAL}, route_PI=sum(r["route"] == "PI" for r in records),
                route_PE=sum(r["route"] == "PE" for r in records), route_not_reached=sum(r["route"] is None for r in records),
                learned_runs=sum(bool(r["learned_decisions"]) for r in records), seconds_sum=sum(times),
                seconds_mean=sum(times) / len(times) if times else None, seconds_q1=q1, seconds_median=q2, seconds_q3=q3,
                par2_sum=sum(r["par2_seconds"] for r in records), preprocess_seconds_sum=sum(r["p"] for r in records))


def interaction(rows, protocol):
    """Extra benefit of always-PI for a learned policy: (learned always - learned published) - (C4 - C1)."""
    result = []
    for name, learned_published, learned_always in (("old MLP", "C2", "C5"), ("M3", "C3", "C6")):
        used = [r for r in rows if all(c in r for c in ("C1", "C4", learned_published, learned_always))]
        values = [((r[learned_always]["optimality_proven"] - r[learned_published]["optimality_proven"])
                   - (r["C4"]["optimality_proven"] - r["C1"]["optimality_proven"]),
                   (seconds(r[learned_always]) - seconds(r[learned_published])) - (seconds(r["C4"]) - seconds(r["C1"])))
                  for r in used]
        row = dict(policy=name, contrast=f"({learned_always}-{learned_published})-(C4-C1)", instances=len(used))
        if used:
            low, high = bootstrap(values, [cell(r["C1"]) for r in used], protocol["bootstrap"])
            row.update(proofs=sum(v[0] for v in values), proofs_low=low[0], proofs_high=high[0],
                       seconds=sum(v[1] for v in values), seconds_low=low[1], seconds_high=high[1])
        result.append(row)
    return result


def spearman(x, y):
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def correlations(rows):
    result = []
    for base, candidate in (("C1", "C3"), ("C1", "C6"), ("C4", "C6")):
        used = [r for r in rows if base in r and candidate in r]
        saving = [seconds(r[base]) - seconds(r[candidate]) for r in used]
        result.append(dict(base=base, candidate=candidate, n=len(used),
                           rho_incompatibility_saving=spearman([r[base]["structure"]["incompatibility"] for r in used], saving),
                           rho_baseline_time_saving=spearman([seconds(r[base]) for r in used], saving)))
    return result


def repeat_noise(rows):
    """Arms that ran the same algorithm and policy from the same snapshot. Their differences are timing noise."""
    result = []
    for a, b in PAIRS:
        same = [(r[a], r[b]) for r in rows if a in r and b in r and r[a]["executed_final"] and r[b]["executed_final"]
                and r[a]["route"] == r[b]["route"] and r[a]["effective_policy"] == r[b]["effective_policy"]]
        if same:
            change = [abs(x["f"] - y["f"]) for x, y in same]
            result.append(dict(first=a, second=b, instances=len(same), different_proof_status=sum(
                x["optimality_proven"] != y["optimality_proven"] for x, y in same), median_abs_seconds=median(change),
                max_abs_seconds=max(change), nodes_equal_in_joint_proofs=sum(
                    x["nodes_final"] == y["nodes_final"] for x, y in same if x["optimality_proven"] and y["optimality_proven"]),
                joint_proofs=sum(x["optimality_proven"] and y["optimality_proven"] for x, y in same)))
    return result


# --- verdicts ---------------------------------------------------------------------------------------------------------

def direction(c):
    """The fixed rule: net proofs first, then restricted time, with conflicts called mixed."""
    if not c.get("pairs"):
        return "unassessable"
    worse_failures = c["candidate_failures"] > c["base_failures"]
    gap_conflict = bool(c["gap_pairs"]) and c["gap_change_sum"] > 0
    if c["net_proofs"] > 0:
        return "mixed" if c["saving_seconds"] < 0 or gap_conflict or worse_failures else "supported"
    if c["net_proofs"] < 0:
        return "mixed" if c["saving_seconds"] > 0 else "not supported"
    if c["saving_seconds"] > 0:
        return "mixed" if gap_conflict or worse_failures else "supported"
    return "not supported"


def combine(verdicts):
    kinds = set(verdicts)
    return kinds.pop() if len(kinds) == 1 else "unassessable" if "unassessable" in kinds else "mixed"


def search_verdict(c):
    """H3 also needs node evidence on jointly proved PI searches."""
    base = direction(c)
    if base == "supported" and (not c["pi_joint_proofs"] or c["candidate_nodes"] >= c["base_nodes"]):
        return "mixed"
    return base


def restrictive_verdict(pairs):
    """``pairs``: (restrictive, less restrictive) comparison for each contrast."""
    if any(not a.get("pairs") or not b.get("pairs") for a, b in pairs):
        return "unassessable"
    better = [a["net_proofs"] >= b["net_proofs"] and a["saving_mean"] >= b["saving_mean"]
              and (a["net_proofs"], a["saving_mean"]) != (b["net_proofs"], b["saving_mean"])
              and a["net_proofs"] >= 0 and a["saving_mean"] > 0 for a, b in pairs]
    return "supported" if all(better) else "mixed" if any(better) else "not supported"


def verdicts(data, protocol):
    group = scopes(data)
    primary = group["primary 80"]
    full = sum(len(r) == 6 for r in primary) == 80
    eligible = [r for r in primary if all(c in r and r[c]["executed_final"] for c in ("C4", "C5", "C6"))]
    c = lambda a, b, rows=primary: compare(rows, a, b)
    tight, loose = group["primary restrictive (C 15, 17)"], group["primary less restrictive (C 20, 25)"]
    result = {
        "H1a": direction(c("C1", "C2")), "H1b": direction(c("C1", "C3")),
        "H2": combine([direction(c("C2", "C3")), direction(c("C5", "C6"))]),
        "H3": combine([search_verdict(c("C4", "C5", eligible)), search_verdict(c("C4", "C6", eligible))]),
        "H4": restrictive_verdict([(c(a, b, tight), c(a, b, loose)) for a, b in (("C1", "C3"), ("C1", "C6"), ("C4", "C6"))]),
        "H5": combine([direction(c("C2", "C5")), direction(c("C3", "C6"))])}
    return {k: v if full else "unassessable" for k, v in result.items()}, full, eligible


# --- tables -----------------------------------------------------------------------------------------------------------

def table(rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    return csv_bytes(columns, rows) if rows else b""


def instance_rows(data):
    result = []
    for name, records in data.items():
        r = next(iter(records.values()))
        result.append(dict(instance_id=name, roster_index=r["roster_index"], cohort=r["cohort"], C=r["C"], results=len(records),
                           complete=len(records) == 6, p=r["p"], initial_UB=r["initial_UB"], initial_LB=r["initial_LB"],
                           route_statistic=r["route_statistic"], published_route=r["published_route"],
                           exposure=r["exposure"]["stratum"],
                           **{f"{c}_{k}": records[c][k] if c in records else None for c in CONFIGS
                              for k in ("status", "charged_seconds", "UB", "LB")}))
    return result


def write_live(root, protocol):
    data = load(root, protocol, fresh=False)
    folder = Path(root) / "summary"
    journal.write(folder / "runs.csv", csv_bytes(RUN_COLUMNS, [flat(r) for v in data.values() for r in v.values()]))
    journal.write(folder / "instances.csv", table(instance_rows(data)))


def analysis(data, protocol):
    group = scopes(data)
    paired = [dict(scope=name, **compare(rows, a, b, protocol if name in INTERVAL_SCOPES else None))
              for name, rows in group.items() if rows for a, b in PAIRS]
    primary = {(r["base"], r["candidate"]): r for r in paired if r["scope"] == "primary 80"}
    verdict, full, eligible = verdicts(data, protocol)
    if full:
        p = [mcnemar(primary[k]["only_base"], primary[k]["only_candidate"]) for k in PRACTICAL]
        for key, raw, adjusted in zip(PRACTICAL, p, holm(p)):
            primary[key].update(mcnemar_p=raw, holm_p=adjusted)
    groups = [dict(scope=name, **summarize(rows, c)) for name, rows in group.items() if rows for c in CONFIGS]
    proofs = [dict(instance_id=i, cohort=v["cohort"], C=v["C"], config=c, proven=v["optimality_proven"], proof_stage=v["proof_stage"],
                   status=v["status"], route=v["route"], seconds=v["charged_seconds"], objective=v["objective"])
              for i, r in data.items() for c, v in r.items()]
    bounds = [dict(instance_id=i, cohort=v["cohort"], C=v["C"], config=c, proven=v["optimality_proven"], UB=v["UB"], LB=v["LB"],
                   gap_absolute=v["gap_absolute"], gap_relative=v["gap_relative"], missing=v["gap_absolute"] is None,
                   evidence=v["bound_evidence"]) for i, r in data.items() for c, v in r.items()]
    strata = ("primary restrictive (C 15, 17)", "primary less restrictive (C 20, 25)", "CR30 restrictive", "CR30 less restrictive",
              "CA30 restrictive", "CA30 less restrictive")
    structural = [r for r in paired if r["scope"] in strata and (r["base"], r["candidate"]) in (("C1", "C3"), ("C1", "C6"), ("C4", "C6"))]
    exposed = [r for r in paired if r["scope"].startswith("exposure") and (r["base"], r["candidate"]) in
               (*PRACTICAL, ("C2", "C3"), ("C4", "C5"), ("C4", "C6"), ("C5", "C6"))]
    started = [r for r in data.values() if all(c in r and r[c]["executed_final"] for c in ("C4", "C5", "C6"))]
    controlled = [dict(scope=name, **compare(rows, a, b, protocol)) for name, rows in (("primary", eligible), ("all", started))
                  for a, b in (("C4", "C5"), ("C4", "C6"), ("C5", "C6"))]
    return dict(paired=paired, groups=groups, proofs=proofs, gaps=bounds, structural=structural, exposure=exposed, controlled=controlled,
                interactions=[dict(scope=s, **r) for s in ("primary 80", "all 130") for r in interaction(group[s], protocol)],
                correlations=correlations(group["primary 80"]), noise=repeat_noise(list(data.values())), verdicts=verdict, full=full)


def write_summary(root, protocol):
    data = load(root, protocol)
    result = analysis(data, protocol)
    folder = Path(root) / "summary"
    journal.write(folder / "runs.csv", csv_bytes(RUN_COLUMNS, [flat(r) for v in data.values() for r in v.values()]))
    journal.write(folder / "instances.csv", table(instance_rows(data)))
    for name in ("paired", "groups", "proofs", "gaps", "structural", "exposure"):
        journal.write(folder / f"{name}.csv", table(result[name]))
    journal.write(folder / "analysis.json", {k: result[k] for k in ("interactions", "correlations", "noise", "controlled", "verdicts", "full")})
    return data, result


# --- plots ------------------------------------------------------------------------------------------------------------

def plots(data, protocol, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    limit, rows = protocol["total_seconds"], list(data.values())
    colors = dict(zip(CONFIGS, ("#444444", "#1f77b4", "#d62728", "#999999", "#6baed6", "#ff9896")))
    cohorts = [c for c in ("CR30", "CA30", "YA20", "YA25") if any(next(iter(r.values()))["cohort"] == c for r in rows)]
    of = lambda cohort: [r for r in rows if next(iter(r.values()))["cohort"] == cohort]

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(folder / f"{name}.svg", metadata={"Date": None})
        figure.savefig(folder / f"{name}.png", dpi=130)
        plt.close(figure)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, c in enumerate(CONFIGS):
        values = [sum(r[c]["optimality_proven"] for r in of(h) if c in r) for h in cohorts]
        bars = ax.bar([i + (k - 2.5) * .13 for i in range(len(cohorts))], values, .13, label=c, color=colors[c])
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(range(len(cohorts)), [f"{h}\n(n={len(of(h))})" for h in cohorts])
    ax.set(ylabel="Instances proved within 1200 s", title="Proofs by configuration and cohort")
    ax.set_ylim(0, 1.15 * max(1, ax.get_ylim()[1]))
    ax.legend(ncols=6, fontsize=8, loc="upper center")
    save(fig, "proof_counts")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (title, keep) in zip(axes, (("Primary 30-job cases", manifest.PRIMARY), ("All cohorts", tuple(cohorts)))):
        used = [r for r in rows if next(iter(r.values()))["cohort"] in keep]
        for c in CONFIGS:
            times = sorted(seconds(r[c]) for r in used if c in r and r[c]["optimality_proven"])
            ax.step([0, *times, limit], [0, *range(1, len(times) + 1), len(times)], where="post", label=c, color=colors[c])
        ax.set(xlabel="Charged time (s)", ylabel="Instances proved", title=f"{title} (n={len(used)})", xlim=(0, limit))
        ax.legend(fontsize=8)
    save(fig, "cumulative_proofs")

    contrasts = (*PRACTICAL, ("C4", "C5"), ("C4", "C6"))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, (a, b) in zip(axes.flat, contrasts):
        used = [(r[a], r[b]) for r in rows if a in r and b in r]
        for primary, marker in ((True, "o"), (False, "^")):
            chosen = [(x, y) for x, y in used if (x["cohort"] in manifest.PRIMARY) == primary]
            ax.scatter([max(seconds(x), .01) for x, _ in chosen], [max(seconds(y), .01) for _, y in chosen], s=16, marker=marker, alpha=.6,
                       label=f"{'30 jobs' if primary else 'Yanasse'} (n={len(chosen)})")
        both = sum(not x["optimality_proven"] and not y["optimality_proven"] for x, y in used)
        ax.plot([.01, limit], [.01, limit], color="black", lw=.7)
        ax.axvline(limit, ls=":", color="grey")
        ax.axhline(limit, ls=":", color="grey")
        ax.set(xscale="log", yscale="log", xlabel=f"{a} charged time (s)", ylabel=f"{b} charged time (s)", title=f"{b} vs {a}; both unproved: {both}")
        ax.legend(fontsize=7)
    save(fig, "paired_times")

    fig, axes = plt.subplots(len(contrasts), 1, figsize=(12, 13), sharex=True)
    for ax, (a, b) in zip(axes, contrasts):
        used = [(r[a]["roster_index"], seconds(r[a]) - seconds(r[b])) for r in rows if a in r and b in r]
        ax.bar([i for i, _ in used], [s for _, s in used], color=["#2a7" if s > 0 else "#c44" for _, s in used])
        ax.axhline(0, color="black", lw=.6)
        ax.set(ylabel="Seconds saved", title=f"{b} vs {a} (n={len(used)}, unchanged {sum(s == 0 for _, s in used)})")
    axes[-1].set(xlabel="Roster index (0-79: 30 jobs by capacity; 80-129: Yanasse)")
    save(fig, "savings_by_instance")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    for ax, (a, b) in zip(axes.flat, contrasts):
        pairs = [(r[a], r[b]) for r in rows if a in r and b in r and not r[a]["optimality_proven"] and not r[b]["optimality_proven"]]
        used = [(x["gap_absolute"], y["gap_absolute"]) for x, y in pairs if x["gap_absolute"] is not None and y["gap_absolute"] is not None]
        top = max([1, *(v for u in used for v in u)])
        ax.scatter([u[0] for u in used], [u[1] for u in used], s=16, alpha=.5)
        ax.plot([0, top], [0, top], color="black", lw=.7)
        ax.set(xlabel=f"{a} gap (switches)", ylabel=f"{b} gap (switches)", title=f"Both unproved: n={len(used)}, missing {len(pairs) - len(used)}")
    save(fig, "paired_gaps")

    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6))
    for column, (a, b) in enumerate((("C4", "C5"), ("C4", "C6"))):
        used = [(r[a], r[b]) for r in rows if a in r and b in r and r[a]["status"] == r[b]["status"] == "PROVEN"
                and r[a]["route"] == r[b]["route"] == "PI"]
        for ax, key, label in ((axes[0, column], "nodes_final", "final nodes"), (axes[1, column], "f", "final time (s)")):
            x, y = [max(u[key] or 0, 1e-3) for u, _ in used], [max(v[key] or 0, 1e-3) for _, v in used]
            ax.scatter(x, y, s=16, alpha=.6)
            if used:
                ends = [min(x + y), max(x + y)]
                ax.plot(ends, ends, color="black", lw=.7)
                ax.set(xscale="log", yscale="log")
            ax.set(xlabel=f"{a} {label}", ylabel=f"{b} {label}", title=f"Joint PI proofs, n={len(used)}")
    save(fig, "nodes_and_time")

    group = scopes(data)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ("primary restrictive (C 15, 17)", "primary less restrictive (C 20, 25)")
    chosen = (("C1", "C3"), ("C1", "C6"), ("C4", "C6"))
    for k, name in enumerate(names):
        found = [compare(group[name], a, b) for a, b in chosen]
        x = [i + (k - .5) * .35 for i in range(3)]
        for ax, key in zip(axes, ("net_proofs", "saving_mean")):
            ax.bar_label(ax.bar(x, [f.get(key) or 0 for f in found], .35, label=f"{name}, n={found[0]['pairs']}"), fmt="%.3g", fontsize=8)
    for ax, title in zip(axes, ("Net extra proofs", "Mean seconds saved per instance")):
        ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(range(3), [f"{b} vs {a}" for a, b in chosen])
        ax.set(ylabel=title)
        ax.legend(fontsize=7)
    save(fig, "restrictiveness")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    kinds = ("proved in preprocessing", "preprocessing used 1200 s", "preprocessing failure", "PE", "PI")
    def kind(r):
        return {"PREPROCESS_PROVEN": kinds[0], "TIME_LIMIT_PREPROCESS": kinds[1]}.get(r["status"], r["route"] or kinds[2])
    for ax, config, title in zip(axes, ("C1", "C4"), ("Published route (C1-C3)", "Always PI (C4-C6)")):
        bottom = [0] * len(cohorts)
        for name in kinds:
            values = [sum(kind(r[config]) == name for r in of(h) if config in r) for h in cohorts]
            ax.bar(cohorts, values, bottom=bottom, label=name)
            bottom = [x + y for x, y in zip(bottom, values)]
        ax.set(ylabel="Instances", title=title, ylim=(0, 1.35 * max(1, ax.get_ylim()[1])))
        ax.legend(fontsize=7, ncols=2, loc="upper center")
    save(fig, "routes")


# --- verification -----------------------------------------------------------------------------------------------------

def verify(root, protocol):
    """Check everything again from the raw files, with separate arithmetic for the main totals."""
    root, problems, checks = Path(root), [], {}

    def check(name, action):
        try:
            checks[name] = action()
        except Exception as error:  # every failure must be listed, whatever its type
            problems.append(f"{name}: {type(error).__name__}: {error}")

    plan = csv_rows(root / "manifest/run_plan.csv")
    entries = {r["instance_id"]: r for r in csv_rows(root / "manifest/instances.csv")}
    models = read(root / "manifest/models.json")
    raw = {}

    def frozen():
        require(manifest.frozen_digest(root) == read(root / "preflight/verification.json")["frozen_sha256"], "frozen manifest changed")
        manifest.check_frozen(root, protocol)
        require(len(entries) == 130 and len(plan) == 780, "wrong plan size")
        return "130 instances, 780 planned results"

    def pointers():
        for row in plan:
            record = stored(root, protocol, row["instance_id"], row["config"], fresh=True)
            if record is not None:
                raw[row["instance_id"], row["config"]] = record
                require(record["order_position"] == int(row["position"]), f"wrong order: {row}")
        for name in entries:
            found = [c for c in CONFIGS if (name, c) in raw]
            path = root / "instances" / name / "instance_complete.json"
            require(path.exists() == (len(found) == 6) or not path.exists(), f"instance record without six results: {name}")
            if path.exists():
                document = read(path)
                for c in CONFIGS:
                    require(document["results"][c] == sha(root / "instances" / name / c / "complete.json"), f"{name} {c} pointer")
        return len(raw)

    def soundness():
        from experiments.r2_r5_r8.common import router
        from .run import check_family
        for name, entry in entries.items():
            records = [raw[name, c] for c in CONFIGS if (name, c) in raw]
            if not records:
                continue
            check_family(records)
            instance = manifest.load_instance(dict(entry, instance_id=name))
            pre = stored(root, protocol, name, "preprocess", fresh=True)
            require(pre is not None, f"no preprocessing: {name}")
            for r in records:
                config = next(c for c in protocol["configurations"] if c["id"] == r["config"])
                require(r["p"] == pre["p"] and r["status"] in journal.TERMINAL, f"{name} {r['config']} state")
                if r["witness"] is not None:
                    require(router().balanced.witness_objective(instance, r["witness"]) == r["UB"], f"{name} {r['config']} witness")
                if r["executed_final"]:
                    published = "PE" if pre["UB"] - (int(entry["m"]) - int(entry["C"])) <= 4 else "PI"
                    require(r["route"] == ("PI" if config["routing"] == "always_pi" else published), f"{name} {r['config']} route")
                    require(r["final_allowance"] == max(0., 1200. - r["p"]) and (r["native_cap_seconds"] is None
                            or r["native_cap_seconds"] + r["reserve_seconds"] <= r["final_allowance"] + 1e-9), f"{name} {r['config']} budget")
                expected = models[config["policy"]]["sha256"] if r["route"] == "PI" and config["policy"] != "classical" else None
                require(r["model_sha256"] == expected, f"{name} {r['config']} model")
                if expected is None:
                    require(not r["learned_decisions"], f"{name} {r['config']} used a model")
                require(r["charged_seconds"] == (r["p"] + r["f"] if r["optimality_proven"] else 1200.), f"{name} {r['config']} charge")
        return "routes, models, budgets, witnesses, bounds and charges agree"

    def totals():
        """Recompute the main numbers from JSON and compare them with the CSV files."""
        rows = {(r["instance_id"], r["config"]): r for r in csv_rows(root / "summary/runs.csv")}
        require(set(rows) == set(raw), "runs.csv lists other results")
        for key, r in raw.items():
            require(float(rows[key]["charged_seconds"]) == r["charged_seconds"] and rows[key]["status"] == r["status"], f"runs.csv {key}")
        for r in csv_rows(root / "summary/groups.csv"):
            if r["scope"] in ("primary 80", "all 130"):
                keep = [v for (i, c), v in raw.items() if c == r["config"] and (r["scope"] == "all 130" or entries[i]["cohort"] in ("CR30", "CA30"))]
                require(int(r["proofs"]) == len([v for v in keep if v["status"] in ("PROVEN", "PREPROCESS_PROVEN")])
                        and math.isclose(float(r["seconds_sum"]), math.fsum(v["charged_seconds"] for v in keep), rel_tol=1e-12),
                        f"groups.csv {r['scope']} {r['config']}")
        for r in csv_rows(root / "summary/paired.csv"):
            if r["scope"] in ("primary 80", "all 130") and int(r["pairs"]):
                both = [i for i in entries if (i, r["base"]) in raw and (i, r["candidate"]) in raw
                        and (r["scope"] == "all 130" or entries[i]["cohort"] in ("CR30", "CA30"))]
                gain = math.fsum(raw[i, r["base"]]["charged_seconds"] - raw[i, r["candidate"]]["charged_seconds"] for i in both)
                net = sum(raw[i, r["candidate"]]["objective"] is not None for i in both) - sum(raw[i, r["base"]]["objective"] is not None for i in both)
                require(int(r["pairs"]) == len(both) and int(r["net_proofs"]) == net
                        and math.isclose(float(r["saving_seconds"]), gain, rel_tol=1e-9, abs_tol=1e-6), f"paired.csv {r['base']} {r['candidate']}")
        return "summary tables agree with the raw results"

    check("frozen inputs", frozen)
    check("pointers and hashes", pointers)
    check("soundness", soundness)
    check("summary tables", totals)
    finished = len(raw) == len(plan) and all((root / "instances" / n / "instance_complete.json").exists() for n in entries)
    blocked = (root / "campaign/blocked.json").exists() or bool(problems)
    result = dict(schema_version=1, status="BLOCKED" if blocked else "COMPLETE" if finished else "PARTIAL", results=len(raw), planned=len(plan),
                  problems=problems, checks=checks, statuses=dict(Counter(r["status"] for r in raw.values())))
    journal.write(root / "summary/verification.json", result)
    return result


def verify_command(root=manifest.RESULTS):
    protocol = manifest.load_protocol()
    write_summary(root, protocol)
    result = verify(root, protocol)
    print(json.dumps(result, indent=2))
    return {"COMPLETE": 0, "PARTIAL": 3, "BLOCKED": 4}[result["status"]]


# --- report -----------------------------------------------------------------------------------------------------------

def show(value, digits=1):
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (float, np.floating)):
        return f"{value:,.{digits}f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def markdown(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers),
                      *("| " + " | ".join(show(v) for v in r) + " |" for r in rows)]) + "\n"


def interval(row, name, digits=0):
    return f"{show(row.get(name + '_low'), digits)} to {show(row.get(name + '_high'), digits)}" if row.get(name + "_low") is not None else "n/a"


HYPOTHESES = {
    "H1a": "The old MLP improves hard end-to-end cases over the classical solver (C2 vs C1)",
    "H1b": "M3 improves hard end-to-end cases over the classical solver (C3 vs C1)",
    "H2": "The M3 checkpoint is better than the old MLP (C3 vs C2, C6 vs C5)",
    "H3": "Learning improves the PI search itself from the same start (C5 vs C4, C6 vs C4)",
    "H4": "The benefit is larger for restrictive capacities (15, 17 against 20, 25)",
    "H5": "Always using PI helps a learned policy (C5 vs C2, C6 vs C3)"}


def report(root, protocol, data, result, verification):
    from . import run
    root = Path(root)
    entries = manifest.roster()
    progress = run.progress(root, protocol, entries)
    environment, models = read(root / "manifest/environment.json"), read(root / "manifest/models.json")
    preflight, exposed = read(root / "preflight/verification.json"), csv_rows(root / "manifest/exposure.csv")
    state = verification["status"]
    groups = {(r["scope"], r["config"]): r for r in result["groups"]}
    paired = {(r["scope"], r["base"], r["candidate"]): r for r in result["paired"]}
    pick = lambda scope, pairs: [paired[scope, a, b] for a, b in pairs if (scope, a, b) in paired]
    out = []
    add = out.append
    add("# Phase 4: learned branching on hard literature instances\n")
    add(f"Status: **{state}**. Results: {progress['completed_configurations']} of {progress['planned_configurations']}. "
        f"Finished instances: {progress['completed_instances']} of {progress['planned_instances']}. "
        f"Solver runs: {progress['physical_preprocess_runs']} preprocessing and {progress['physical_final_runs']} final. "
        f"Measured time: {progress['physical_seconds'] / 3600:.1f} h. Charged time: {progress['charged_seconds'] / 3600:.1f} h.\n")
    if not result["full"]:
        add("**This is an interim report.** The 80 primary cases are not finished, so there are no p-values and no verdicts. "
            "Unfinished instances are left out and are not counted as failures.\n")

    add("## Summary\n")
    if ("primary 80", "C1") in groups:
        add(markdown(["Configuration", "Meaning", "Primary results", "Proofs", "Total charged h", "All results", "All proofs"],
                     [[c, LABELS[c], groups["primary 80", c]["results"], groups["primary 80", c]["proofs"], groups["primary 80", c]["seconds_sum"] / 3600,
                       groups["all 130", c]["results"], groups["all 130", c]["proofs"]] for c in CONFIGS if ("primary 80", c) in groups]))
        for r in pick("primary 80", PRACTICAL):
            if r["pairs"]:
                add(f"- {r['candidate']} against {r['base']} on {r['pairs']} primary cases: {r['net_proofs']:+d} proofs "
                    f"({r['only_candidate']} gained, {r['only_base']} lost), {r['saving_seconds']:,.0f} s saved ({show(r['saving_percent'], 2)}%).")
        add("")
    add(markdown(["", "Hypothesis", "Result"], [[k, v, result["verdicts"][k]] for k, v in HYPOTHESES.items()]))
    add("The result words follow the fixed rule of the protocol: proofs first, then restricted time. They describe direction only. "
        "Small time differences can be noise, because each case ran once. See the intervals and the repeat check below.\n")

    add("## What was tested\n")
    add("Six frozen configurations on 130 literature instances, 1200 s in total per instance. Nothing was trained, tuned or replaced.\n")
    add(markdown(["Model", "File", "SHA-256"], [[m["name"], f"`{m['path']}`", f"`{m['sha256']}`"] for m in models.values()]))
    add("M3 and the old MLP were trained on different data. H2 compares two finished models. It does not show that the loss function caused a difference.\n")
    add("### Known contact with the instances\n")
    kinds = ("training_seen", "validation_seen", "prior_test_only", "no_known_exposure", "unknown")
    add(markdown(["Cohort", "Model", *kinds], [[cohort, model, *(sum(r["cohort"] == cohort and r[model] == k for r in exposed) for k in kinds)]
                                             for cohort in ("CR30", "CA30", "YA20", "YA25") for model in ("old", "m3")]))
    add("Matches use exact structure (unused tools removed, any capacity). Cases used in earlier tests are not fresh, so these results do not show performance on truly unseen data. "
        f"{sum(r['training_pool_not_fitted'] == 'True' for r in exposed)} cases were in the old training pool but gave no training states.\n")
    add("### Setup and limits of the comparison\n")
    add((root / "preflight/fidelity.md").read_text(encoding="utf-8").split("\n", 2)[2])
    add(f"- Code: commit `{preflight['revision']['head']}`. Worker SHA-256 `{environment['signature']['worker_sha256']}`. Frozen inputs `{preflight['frozen_sha256']}`.")
    add("- One run per case. Run-to-run variance was not measured.")
    add("- The paper reports 3 of 40 Crama and 1 of 40 Catanzaro 30-job proofs at 1200 s. That is context from other hardware and code, not a baseline.\n")

    add("## Coverage and routes\n")
    rows = []
    for scope in ("CR30", "CA30", "YA20", "YA25"):
        for c in ("C1", "C4"):
            if (scope, c) in groups:
                g = groups[scope, c]
                rows.append([scope, "published" if c == "C1" else "always PI", g["results"], g["PREPROCESS_PROVEN"], g["TIME_LIMIT_PREPROCESS"],
                             g["route_PE"], g["route_PI"], g["RESOURCE_LIMIT"] + g["ERROR"], g["preprocess_seconds_sum"] / max(1, g["results"])])
    add(markdown(["Cohort", "Route rule", "Results", "Proved in preprocessing", "Preprocessing used 1200 s", "Final PE", "Final PI", "Failures", "Mean preprocessing s"], rows))
    add("A learned model acts only in the final PI search. Cases proved or used up in preprocessing, and cases routed to PE, cannot show any effect of a model.\n")
    add("![Routes](summary/plots/routes.png)\n")

    add("## Proofs and time\n")
    add("### All cohorts and capacities\n")
    names = [s for s in dict.fromkeys(r["scope"] for r in result["groups"]) if s[:4] in ("prim", "all ", "CR30", "CA30", "YA20", "YA25")]
    add(markdown(["Group", "n", *(f"{c} proofs" for c in CONFIGS), *(f"{c} mean s" for c in CONFIGS)],
                 [[s, groups[s, "C1"]["results"], *(groups[s, c]["proofs"] for c in CONFIGS), *(groups[s, c]["seconds_mean"] for c in CONFIGS)] for s in names]))
    for scope in ("primary 80", "all 130"):
        add(f"### Paired comparisons, {scope}\n")
        chosen = (*PRACTICAL, ("C2", "C3"), ("C5", "C6"), ("C4", "C5"), ("C4", "C6"), ("C1", "C4"), ("C2", "C5"), ("C3", "C6"))
        add(markdown(["Comparison", "Pairs", "Both", "Only base", "Only candidate", "Neither", "Saved s", "95% interval", "Saved %", "Median s", "PAR2 saved s",
                      "Clearly faster / slower", "Route changed"],
                     [[f"{r['candidate']} vs {r['base']}", r["pairs"], r["both_proved"], r["only_base"], r["only_candidate"], r["neither"], r["saving_seconds"],
                       interval(r, "saving"), show(r["saving_percent"], 2), r["saving_median"], r["base_par2"] - r["candidate_par2"],
                       f"{r['materially_faster']} / {r['materially_slower']}", r["route_changed"]] for r in pick(scope, chosen) if r["pairs"]]))
    add("The 95% intervals resample instances inside each family and capacity (10,000 times, seed 42). They do not measure timing noise, and the instances are not a random sample of all problems. "
        "Clearly faster or slower means at least 0.1 s and 1%.\n")
    if result["full"]:
        add("### Exact test on the four main comparisons\n")
        add(markdown(["Comparison", "Gained", "Lost", "p", "Holm-adjusted p"],
                     [[f"{r['candidate']} vs {r['base']}", r["only_candidate"], r["only_base"], show(r["mcnemar_p"], 4), show(r["holm_p"], 4)] for r in pick("primary 80", PRACTICAL)]))
    add("### Proofs gained and lost\n")
    lines = []
    for a, b in (*PRACTICAL, ("C2", "C3"), ("C5", "C6"), ("C4", "C5"), ("C4", "C6"), ("C1", "C4")):
        won = [i for i, r in data.items() if a in r and b in r and r[b]["optimality_proven"] and not r[a]["optimality_proven"]]
        lost = [i for i, r in data.items() if a in r and b in r and r[a]["optimality_proven"] and not r[b]["optimality_proven"]]
        lines.append([f"{b} vs {a}", ", ".join(won) or "none", ", ".join(lost) or "none"])
    add(markdown(["Comparison", "Gained", "Lost"], lines))
    add("### How much depends on a few cases\n")
    add(markdown(["Comparison (primary)", "Gross gain s", "Top case share", "Top 3 share", "Saved without top case", "Saved without top 3", "Joint proofs", "Time ratio on joint proofs"],
                 [[f"{r['candidate']} vs {r['base']}", r["gross_gain_seconds"], show(r["top1_gain_share"], 2), show(r["top3_gain_share"], 2), r["saving_without_top1"],
                   r["saving_without_top3"], r["joint_proof_ratios"], show(r["joint_proof_time_ratio_geomean"], 3)] for r in pick("primary 80", (*PRACTICAL, ("C4", "C5"), ("C4", "C6"))) if r["pairs"]]))
    add("Time ratios below 1 favour the candidate. They cover only cases that both proved, so they leave out the hardest ones.\n")
    for name, title in (("proof_counts", "Proof counts"), ("cumulative_proofs", "Proofs over time"), ("paired_times", "Paired times"), ("savings_by_instance", "Savings by instance")):
        add(f"![{title}](summary/plots/{name}.png)\n")

    add("## The PI search from the same start (H3)\n")
    add("Only cases where the final search started.\n")
    add(markdown(["Cases", "Comparison", "Pairs", "Net proofs", "Saved s", "95% interval", "Joint PI proofs", "Base nodes", "Candidate nodes", "Node ratio", "Base final s", "Candidate final s",
                  "Fewer nodes but slower"],
                 [[r["scope"], f"{r['candidate']} vs {r['base']}", r["pairs"], r["net_proofs"], r["saving_seconds"], interval(r, "saving"), r["pi_joint_proofs"], r["base_nodes"], r["candidate_nodes"],
                   show(r["node_ratio_geomean"], 3), r["base_final_seconds"], r["candidate_final_seconds"], r["fewer_nodes_but_slower"]] for r in result["controlled"] if r["pairs"]]))
    add("Nodes are compared only where both searches finished. This selects the easier cases.\n")
    add(markdown(["Cases", "Comparison", "PI runs", "Learned decisions", "Model loading s", "Features s", "Inference s", "Observed nodes, base", "Observed nodes, candidate"],
                 [[r["scope"], f"{r['candidate']} vs {r['base']}", r["pi_pairs"], r["candidate_learned_decisions"], show(r["candidate_model_load_seconds"], 2), r["candidate_feature_seconds"],
                   r["candidate_inference_seconds"], r["base_observed_nodes_all_pi"], r["candidate_observed_nodes_all_pi"]] for r in result["controlled"] if r["pairs"]]))
    add("Observed nodes include stopped searches. They show work done, not a smaller tree.\n")
    add("![Nodes and time](summary/plots/nodes_and_time.png)\n")

    add("## Remaining gaps on unproved cases\n")
    add(markdown(["Comparison (primary)", "Both unproved", "Valid gaps", "Missing", "Change in upper bounds", "Change in lower bounds", "Change in gaps", "Better / worse", "Mean change, % points"],
                 [[f"{r['candidate']} vs {r['base']}", r["joint_unproved"], r["gap_pairs"], r["gap_missing"], r["ub_change_sum"], r["lb_change_sum"], r["gap_change_sum"],
                   f"{r['gap_better']} / {r['gap_worse']}", show(r["gap_relative_change_mean"], 3)] for r in pick("primary 80", (*PRACTICAL, ("C4", "C5"), ("C4", "C6"))) if r["pairs"]]))
    add("Changes are sums over the valid pairs, candidate minus base. Lower gaps are better.\n")
    add("![Gaps](summary/plots/paired_gaps.png)\n")

    add("## Restrictive capacities (H4)\n")
    add(markdown(["Group", "Comparison", "Pairs", "Net proofs", "Mean saved s", "Saved s", "Gap change", "Joint PI proofs", "Node ratio"],
                 [[r["scope"], f"{r['candidate']} vs {r['base']}", r["pairs"], r["net_proofs"], r["saving_mean"], r["saving_seconds"], r["gap_change_sum"], r["pi_joint_proofs"],
                   show(r["node_ratio_geomean"], 3)] for r in result["structural"] if r["pairs"]]))
    add(markdown(["Comparison (primary)", "n", "Rank correlation: incompatible job pairs and saving", "Rank correlation: base time and saving"],
                 [[f"{r['candidate']} vs {r['base']}", r["n"], show(r["rho_incompatibility_saving"], 3), show(r["rho_baseline_time_saving"], 3)] for r in result["correlations"]]))
    add("Base time is part of the saving, so the second correlation is partly automatic. Capacity, family and difficulty go together in these sets, so none of this shows a cause.\n")
    add("![Restrictiveness](summary/plots/restrictiveness.png)\n")

    add("## Always using PI (H5)\n")
    add(markdown(["Cases", "Policy", "Contrast", "n", "Extra proofs", "95% interval", "Extra seconds", "95% interval"],
                 [[r["scope"], r["policy"], r["contrast"], r["instances"], r.get("proofs"), interval(r, "proofs"), r.get("seconds"), interval(r, "seconds")] for r in result["interactions"]]))
    for scope in ("primary 80", "all 130"):
        for r in pick(scope, (("C1", "C4"),)):
            if r["pairs"]:
                add(f"- {scope}: the rule changes the route in {r['route_changed']} of {r['pairs']} instances. In the others it does nothing, so it cannot explain any gain there.")
    add("\nNegative seconds mean that always using PI helps the learned policy more than it helps the classical one. C4 against C1 shows the effect of the route alone. "
        "If C5 or C6 beats C1, that alone does not show that learning helped.\n")

    add("## By difficulty and by known contact\n")
    rows = [[r["scope"], f"{r['candidate']} vs {r['base']}", r["pairs"], r["net_proofs"], r["saving_seconds"], f"{r['faster']} / {r['slower']} / {r['tied']}"]
            for r in result["paired"] if (r["scope"].startswith("C1 ") or r["scope"].startswith("exposure")) and (r["base"], r["candidate"]) in PRACTICAL and r["pairs"]]
    add(markdown(["Group", "Comparison", "Pairs", "Net proofs", "Saved s", "Faster / slower / equal"], rows))

    add("## Repeat check: identical searches\n")
    add(markdown(["Runs", "Instances", "Proof status differs", "Median difference s", "Largest difference s", "Joint proofs", "Same node count"],
                 [[f"{r['first']} and {r['second']}", r["instances"], r["different_proof_status"], show(r["median_abs_seconds"], 3), show(r["max_abs_seconds"], 3), r["joint_proofs"], r["nodes_equal_in_joint_proofs"]]
                  for r in result["noise"]]) if result["noise"] else "No identical searches yet.\n")
    add("These pairs ran the same algorithm and policy from the same start. Their time differences show the size of timing noise.\n")

    add("## Failures and open cases\n")
    failed = [[i, c, r["status"], r["reason"]] for i, v in data.items() for c, r in v.items() if r["status"] in FAILED]
    add(markdown(["Instance", "Configuration", "Status", "Reason"], failed) if failed else "No errors and no resource failures.\n")
    unsolved = [i for i, v in complete(data).items() if not any(r["optimality_proven"] for r in v.values())]
    add(f"No configuration proved {len(unsolved)} of the {len(complete(data))} finished instances. Interrupted attempts that were run again: {progress['interrupted_attempts']}. "
        f"Verification problems: {len(verification['problems'])}.\n")
    for problem in verification["problems"]:
        add(f"- {problem}")

    add("## Sessions\n")
    events = [json.loads(line) for line in (root / "campaign/events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()] \
        if (root / "campaign/events.jsonl").exists() else []
    add(markdown(["Time (UTC)", "Event", "Detail"], [[e["utc"], e["event"], str(e.get("reason") or e.get("session") or "")[:160]] for e in events
                                                   if e["event"] in ("START", "RESUME", "STOPPED", "BLOCKED", "COMPLETE", "INTERRUPTED", "STOP_ACKNOWLEDGED")]))
    add("## How to repeat or continue\n")
    add("```bash\npython -m experiments.phase4_hard_literature_v1.run status\npython -m experiments.phase4_hard_literature_v1.run resume\n"
        "python -m experiments.phase4_hard_literature_v1.run verify\npython -m experiments.phase4_hard_literature_v1.run report\n```\n")
    if progress["pending"] and state != "COMPLETE":
        add(f"Next run: {progress['pending']['instance']}, {progress['pending']['config']}.\n")
    add("Full tables are in `summary/`. All 15 pairs are in `summary/paired.csv`.\n")
    return "\n".join(out)


def report_command(root=manifest.RESULTS):
    root, protocol = Path(root), manifest.load_protocol()
    if not (root / "campaign").exists():
        raise ProtocolError("The campaign has not started")
    data, result = write_summary(root, protocol)
    verification = verify(root, protocol)
    if data:
        plots(data, protocol, root / "summary/plots")
    path = root / "Phase_4_Experimental_Report.md"
    journal.write(path, report(root, protocol, data, result, verification).encode())
    print(json.dumps(dict(report=str(path), status=verification["status"], results=verification["results"], problems=verification["problems"]), indent=2))
    return {"COMPLETE": 0, "PARTIAL": 3, "BLOCKED": 4}[verification["status"]]
