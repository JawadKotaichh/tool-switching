"""Offline metrics from archived costs, and timing summaries from checked R5 records."""
from __future__ import annotations

from collections import Counter
from fractions import Fraction
import csv
import gzip
import io
import math
from pathlib import Path
from statistics import median

import numpy as np

from experiments.r2_r5_r8.summary import aggregate

from .protocol import FAMILIES, HISTORICAL, ROOT, SEEDS, read, require, save

OFFLINE_COLUMNS = ("state_id", "original", "family", "split", "remaining", "depth", "offset", "chosen_job", "pi_job",
                   "chosen_cost", "pi_cost", "optimal", "absolute_regret", "relative_regret", "D", "optimal_probability")


def csv_data(rows, columns=None):
    columns = columns or list(dict.fromkeys(k for r in rows for k in r))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


# --- offline ------------------------------------------------------------------------------------------------------------

def score_rows(states, split, scores=None):
    """One row per state. ``scores`` is flat over all candidates, or None for the classical policy."""
    from .data import students
    pick, rows, probabilities, offset = students().pick, [], [], 0
    for s in states:
        n = len(s.q)
        low = int(s.q.min())
        chosen, chance = s.pi, None
        if scores is not None:
            z = scores[offset:offset + n]
            chosen = pick(s.remaining, s.pi, z)
            p = np.exp(z - z.max())
            p /= p.sum()
            probabilities.append(p)
            chance = float(p[s.q == low].sum())
        cost, reference = int(s.q[s.remaining.index(chosen)]), int(s.q[s.remaining.index(s.pi)])
        rows.append(dict(state_id=s.key, original=s.instance, family=s.family, split=split, remaining=n,
                         depth=len(s.prefix) - 2, offset=offset, chosen_job=chosen, pi_job=s.pi, chosen_cost=cost,
                         pi_cost=reference, optimal=int(cost == low), absolute_regret=cost - low,
                         relative_regret=(cost - low) / low, D=cost - reference, optimal_probability=chance))
        offset += n
    return rows, (np.concatenate(probabilities) if probabilities else None)


def offline_summary(rows):
    n = len(rows)
    if not n:
        return dict(states=0, originals=0)
    d = [r["D"] for r in rows]
    regret, pi_regret = sum(r["absolute_regret"] for r in rows), sum(r["absolute_regret"] - r["D"] for r in rows)
    losses = sorted(((-r["D"], r["state_id"]) for r in rows if r["D"] > 0))
    gross_loss, savings = sum(v for v in d if v > 0), sum(-v for v in d if v < 0)
    worst = math.ceil(.01 * n)
    chance = [r["optimal_probability"] for r in rows]
    return dict(states=n, originals=len({r["original"] for r in rows}), optimal_share=sum(r["optimal"] for r in rows) / n,
                pi_agreement=sum(r["chosen_job"] == r["pi_job"] for r in rows) / n, better_share=sum(v < 0 for v in d) / n,
                equal_share=sum(v == 0 for v in d) / n, worse_share=sum(v > 0 for v in d) / n, sum_absolute_regret=regret,
                mean_absolute_regret=regret / n, mean_relative_regret=math.fsum(r["relative_regret"] for r in rows) / n,
                regret_reduction_vs_pi_percent=100 * (1 - regret / pi_regret) if pi_regret else None,
                gross_savings=savings, gross_losses=gross_loss, net_savings=savings - gross_loss,
                largest_loss=max([0, *(v for v in d if v > 0)]), mean_loss=gross_loss / len(losses) if losses else 0.,
                worst_1_percent_states=worst,
                worst_1_percent_loss_share=sum(-v for v, _ in losses[:worst]) / gross_loss if gross_loss else None,
                mean_optimal_probability=math.fsum(chance) / n if chance[0] is not None else None)


def groups(rows):
    yield "all", rows
    yield "remaining 2-9", [r for r in rows if r["remaining"] <= 9]
    yield "remaining 10-13", [r for r in rows if r["remaining"] >= 10]
    for n in sorted({r["remaining"] for r in rows}):
        yield f"remaining {n}", [r for r in rows if r["remaining"] == n]
    for family in sorted({r["family"] for r in rows}):
        yield f"family {family}", [r for r in rows if r["family"] == family]


def load_scorer(root, name):
    """(model, scaler) of a new or old model."""
    import joblib
    import torch
    from . import campaign, data
    folder = (ROOT / data.check_historical()[name]["path"]).parent if name in HISTORICAL else \
        campaign.check_fit(root, name)["folder"] / "models"
    model = data.students().make_mlp(torch, 31)
    model.load_state_dict(torch.load(folder / "mlp.pt", weights_only=True))
    return model.eval(), joblib.load(folder / "mlp_scaler.joblib")


def write_offline(root, stage):
    import torch
    from . import campaign, data
    torch.set_num_threads(1)
    root, splits = Path(root), data.load_clean()
    names = [f["id"] for f in read(root / f"fits/stage{stage}.json")["fits"]]
    names = [n for n in names if campaign.fit_state(root, n)["status"] == "COMPLETE"]
    if stage == 1:
        names = ["classical", *HISTORICAL, *names]
    outputs, table = [], []
    flat = {split: data.students().flat(states) for split, states in splits.items()}
    for split, (_, costs) in flat.items():
        path = root / f"offline/{split}/candidate-costs.npz"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, costs=costs, jobs=np.concatenate([s.remaining for s in splits[split]]))
        if stage == 1:
            outputs.append(path)
    for name in names:
        scorer = None if name == "classical" else load_scorer(root, name)
        for split, states in splits.items():
            scores = None if scorer is None else data.students().framework_scores("mlp", *scorer, flat[split][0])
            rows, chances = score_rows(states, split, scores)
            path = root / f"offline/{split}/{name}.csv.gz"
            save(path, gzip.compress(csv_data(rows, OFFLINE_COLUMNS), 6, mtime=0))
            outputs.append(path)
            if scores is not None:
                np.savez_compressed(path.with_name(f"{name}-scores.npz"), scores=scores, probabilities=chances)
                outputs.append(path.with_name(f"{name}-scores.npz"))
            table += [dict(model=name, split=split, group=g, **offline_summary(part)) for g, part in groups(rows)]
        print(f"offline {name}", flush=True)
    path = root / f"summary/offline-stage{stage}.csv"
    save(path, csv_data(table))
    save(path.with_suffix(".json"), table)
    return [*outputs, path, path.with_suffix(".json")]


# --- timing -------------------------------------------------------------------------------------------------------------

def collect(root):
    """Every qualified record of both stages by (config, instance), with the stage it came from."""
    from . import campaign
    cells, order, names, evidence = {}, [], [], {}
    for stage in (1, 2):
        found = campaign.results(root, stage)
        if found is None:
            continue
        evidence[stage] = found
        names = [e["instance_id"] for e in found.plan["instances"]]
        for c in found.plan["configurations"]:
            require(c["config_id"] not in {o["config"] for o in order}, "A configuration was timed twice")
            order.append(dict(config=c["config_id"], policy=c["policy"], routing=c["threshold"], stage=stage))
            for n in names:
                cells[c["config_id"], n] = [found.state.qualified.get((n, rep, c["config_id"])) for rep in (1, 2, 3)]
    return cells, order, names, evidence


def exact_mean(records, key="charged_seconds"):
    return sum(Fraction(r[key]) for r in records) / len(records)


def total(cells, config, names, key="charged_seconds"):
    return sum((exact_mean(cells[config, n], key) for n in names), Fraction(0))


def is_complete(cells, config, names):
    return bool(names) and all(cells.get((config, n)) and all(cells[config, n]) for n in names)


def config_row(cells, item, names):
    config = item["config"]
    runs = [r for n in names for r in cells[config, n] if r]
    done = is_complete(cells, config, names)
    row = dict(item, runs=len(runs), planned_runs=3 * len(names), complete=done, proofs=sum(r["proof"] for r in runs))
    for label, key in (("charged", "charged_seconds"), ("raw", "wall_seconds"), ("preprocess", "preprocess_seconds"),
                       ("final", "final_seconds"), ("other", "other_seconds")):
        row[f"sum_mean_{label}_seconds"] = float(total(cells, config, names, key)) if done else None
    row["statuses"] = dict(sorted(Counter(r["status"] for r in runs).items()))
    row["routes"] = dict(sorted(Counter(str(r["route"]) for r in runs).items()))
    for name in ("nodes", "feature_seconds", "inference_seconds", "model_load_seconds", "scored_decisions"):
        values = [r["metrics"][name] for r in runs]
        row[f"{name}_observed"] = sum(v is not None for v in values)
        row[f"{name}_sum_observed"] = math.fsum(v for v in values if v is not None)
    row["peak_rss_bytes"] = max((r["resources"]["peak_rss_bytes"] or 0 for r in runs), default=None)
    row["repetition_sums_charged"] = [math.fsum(cells[config, n][k]["charged_seconds"] for n in names) for k in range(3)] if done else None
    return row


def compare(cells, first, second, names, order=()):
    """Reference X = ``first`` against model Y = ``second``. Positive means Y costs less time."""
    row = dict(reference=first, model=second, complete=is_complete(cells, first, names) and is_complete(cells, second, names))
    if not row["complete"]:
        return row, []
    details = []
    for n in names:
        x, y = exact_mean(cells[first, n]), exact_mean(cells[second, n])
        px, py = (sum(r["proof"] for r in cells[c, n]) for c in (first, second))
        delta = x - y
        big = abs(delta) >= Fraction(1, 10) and abs(delta) >= x / 100
        verdict = (1 if py > px else -1) if py != px else (1 if delta > 0 else -1) if big else 0
        details.append(dict(reference=first, model=second, instance=n, delta_seconds=delta, reference_seconds=x, model_seconds=y,
                            proofs_reference=px, proofs_model=py, meaningful=verdict))
    old, new = sum(d["reference_seconds"] for d in details), sum(d["model_seconds"] for d in details)
    savings = sum((max(d["delta_seconds"], Fraction(0)) for d in details), Fraction(0))
    losses = sum((max(-d["delta_seconds"], Fraction(0)) for d in details), Fraction(0))
    top = sorted((d["delta_seconds"] for d in details if d["delta_seconds"] > 0), reverse=True)[:3]

    def without(count):
        gone = set(order[:count])
        part = [d for d in details if d["instance"] not in gone]
        a, b = sum(d["reference_seconds"] for d in part), sum(d["model_seconds"] for d in part)
        return float(100 * (1 - b / a)) if order and a else None

    row.update(reduction_pct=float(100 * (1 - new / old)), reference_seconds=float(old), model_seconds=float(new),
               proofs_reference=sum(d["proofs_reference"] for d in details), proofs_model=sum(d["proofs_model"] for d in details),
               gross_savings=float(savings), gross_losses=float(losses), net_savings=float(savings - losses),
               median_relative_reduction_pct=float(median(100 * d["delta_seconds"] / d["reference_seconds"] for d in details)),
               better=sum(d["delta_seconds"] > 0 for d in details), equal=sum(d["delta_seconds"] == 0 for d in details),
               worse=sum(d["delta_seconds"] < 0 for d in details),
               meaningful_better=sum(d["meaningful"] > 0 for d in details), meaningful_equal=sum(d["meaningful"] == 0 for d in details),
               meaningful_worse=sum(d["meaningful"] < 0 for d in details),
               more_proofs=sum(d["proofs_model"] > d["proofs_reference"] for d in details),
               equal_proofs=sum(d["proofs_model"] == d["proofs_reference"] for d in details),
               fewer_proofs=sum(d["proofs_model"] < d["proofs_reference"] for d in details),
               top3_share_of_gross_savings=float(sum(top) / savings) if savings else None,
               reduction_without_top1_pct=without(1), reduction_without_top3_pct=without(3))
    signs = [v for v in (row["reduction_pct"], row["reduction_without_top1_pct"], row["reduction_without_top3_pct"]) if v is not None]
    row["direction_changes_without_top"] = any((v > 0) != (signs[0] > 0) for v in signs[1:])
    both = [(a, b) for n in names for a, b in zip(cells[first, n], cells[second, n])
            if a["proof"] and b["proof"] and a["route"] and a["route"] == b["route"]
            and a["metrics"]["nodes"] is not None and b["metrics"]["nodes"] is not None]
    row.update(node_pairs=len(both), nodes_reference=sum(a["metrics"]["nodes"] for a, _ in both),
               nodes_model=sum(b["metrics"]["nodes"] for _, b in both))
    row["node_reduction_pct"] = 100 * (1 - row["nodes_model"] / row["nodes_reference"]) if row["nodes_reference"] else None
    return row, [dict(d, **{k: float(d[k]) for k in ("delta_seconds", "reference_seconds", "model_seconds")}) for d in details]


def seed_of(policy):
    return int(policy[4:6]) if policy.startswith("hist") else int(policy.split("-s")[1][:2])


def noise(cells, order, names):
    """Spread where nothing but the machine should differ."""
    spreads, across = [], []
    for (config, n), runs in cells.items():
        if all(runs):
            walls = [r["wall_seconds"] for r in runs]
            spreads.append((max(walls) - min(walls)) / (math.fsum(walls) / 3))
    solved = [n for n in names if all(r and r["status"] == "PREPROCESS_PROVEN" for o in order for r in cells[o["config"], n])]
    for stage in sorted({o["stage"] for o in order}):
        for n in solved:
            values = [float(exact_mean(cells[o["config"], n], "wall_seconds")) for o in order if o["stage"] == stage]
            across.append((max(values) - min(values)) / (math.fsum(values) / len(values)))
    totals = {}
    for o in order:
        if is_complete(cells, o["config"], names) and solved:
            totals.setdefault(o["stage"], []).append(float(total(cells, o["config"], solved, "wall_seconds")))
    return dict(cells=len(spreads), median_repetition_spread=median(spreads) if spreads else None,
                max_repetition_spread=max(spreads) if spreads else None, preprocess_solved_instances=len(solved),
                median_configuration_spread_on_solved=median(across) if across else None,
                solved_total_seconds_range={str(s): [min(v), max(v)] for s, v in totals.items()})


def timing(root):
    root = Path(root)
    cells, order, names, evidence = collect(root)
    from . import campaign
    chosen = read(root / "selection.json")["chosen"] if (root / "selection.json").exists() else {}
    ranked = campaign.dominant(cells, names) if is_complete(cells, "classical@always_pi", names) else []
    stage_of = {o["config"]: o["stage"] for o in order}
    comparisons, details = [], []
    for o in order:
        if o["policy"] == "classical":
            continue
        seed = seed_of(o["policy"])
        for kind, reference in (("classical", "classical"), ("M0 same seed", f"m0-s{seed}"), ("old model same seed", f"hist{seed}")):
            first = f"{reference}@{o['routing']}"
            if reference == o["policy"] or first not in stage_of:
                continue
            row, rows = compare(cells, first, o["config"], names, ranked)
            comparisons.append(dict(kind=kind, routing=o["routing"], seed=seed, cross_stage=stage_of[first] != o["stage"], **row))
            details += [dict(r, routing=o["routing"]) for r in rows]
    by = {(c["model"], c["kind"]): c for c in comparisons}
    configs = [config_row(cells, o, names) for o in order]
    config_by = {c["config"]: c for c in configs}

    def name(family, seed):
        if family == "hist":
            return f"hist{seed}"
        trial = chosen.get(family) if seed == 42 and family in ("m3", "m4") else None
        if seed == 42 and family in ("m3", "m4"):
            return f"{family}-s42-k{trial}" if trial is not None else None
        return f"{family}-s{seed}"

    seeds = []
    for routing in ("always_pi", 4):
        for family in ("hist", *FAMILIES):
            used = [f"{name(family, s)}@{routing}" for s in SEEDS if name(family, s)]
            row = dict(family=family, routing=routing, configurations=used,
                       complete=len(used) == 3 and all(config_by.get(u, {}).get("complete") for u in used))
            if row["complete"]:
                metrics = dict(proofs=[config_by[u]["proofs"] for u in used],
                               charged=[config_by[u]["sum_mean_charged_seconds"] for u in used])
                for kind, label in (("classical", "vs_classical"), ("M0 same seed", "vs_m0"), ("old model same seed", "vs_old")):
                    found = [by.get((u, kind), {}) for u in used]
                    if all(f.get("complete") for f in found):
                        metrics[label] = [f["reduction_pct"] for f in found]
                        metrics[label + "_without_top3"] = [f["reduction_without_top3_pct"] for f in found]
                for key, values in metrics.items():
                    row[key] = dict(values=values, mean=math.fsum(values) / 3, low=min(values), high=max(values))
            seeds.append(row)
    instances = []
    for o in order:
        for n in names:
            runs = cells[o["config"], n]
            row = aggregate(runs, 3)
            instances.append(dict(config=o["config"], routing=o["routing"], instance=n, complete=row["complete"],
                                  charged=[r and r["charged_seconds"] for r in runs], raw=[r and r["wall_seconds"] for r in runs],
                                  **{k: row.get(k) for k in ("mean_charged_seconds", "sample_sd_charged_seconds",
                                                             "mean_wall_seconds", "sample_sd_wall_seconds",
                                                             "mean_preprocess_seconds", "mean_final_seconds",
                                                             "proof_count", "statuses", "routes")}))
    runs = [dict(stage=stage_of[c], config=c, instance=n, rep=r["rep"], attempt=r["attempt"], status=r["status"], proof=r["proof"],
                 route=r["route"], charged_seconds=r["charged_seconds"], wall_seconds=r["wall_seconds"],
                 preprocess_seconds=r["preprocess_seconds"], final_seconds=r["final_seconds"], other_seconds=r["other_seconds"],
                 objective=r["objective"], UB=r["UB"], LB=r["LB"], peak_rss_bytes=r["resources"]["peak_rss_bytes"], **r["metrics"])
            for (c, n), cell in cells.items() for r in cell if r]
    stages = {str(s): dict(planned_runs=len(e.plan["items"]), finished_runs=len(e.state.qualified), complete=e.complete,
                           rejected_attempts=[dict(key=list(k), reason=r["reason"]) for k, v in e.state.rejected.items() for r in v],
                           exhausted=[list(k) for k in sorted(e.state.exhausted)], campaign_id=e.index["campaign_id"],
                           result_index_sha256=e.sha256) for s, e in evidence.items()}
    peaks = [r["peak_rss_bytes"] or 0 for r in runs]
    return dict(stages=stages, configurations=configs, comparisons=comparisons, seeds=seeds, dominant_instances=ranked[:10],
                noise=noise(cells, order, names) if runs else None,
                memory=dict(peak_rss_bytes=max(peaks, default=None), over_1_gib=sum(p > 1024**3 for p in peaks),
                            memory_limits=sum(r["status"].endswith("MEMORY_LIMIT") for r in runs))), instances, details, runs


def write_timing(root):
    summary, instances, details, runs = timing(root)
    base = Path(root) / "summary"
    files = {"timing.json": summary, "timing-configurations.csv": summary["configurations"],
             "timing-comparisons.csv": summary["comparisons"], "timing-instances.csv": instances,
             "timing-instance-deltas.csv": details, "timing-runs.csv": runs}
    for name, value in files.items():
        save(base / name, value if name.endswith(".json") else csv_data(value))
    return [base / name for name in files]
