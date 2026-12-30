"""Recompute every number, then write the report from saved files only. Works with no, partial or full results."""
from __future__ import annotations

import csv
from fractions import Fraction
import io
import json
import math
from pathlib import Path

from .protocol import (COMBINED, Clock, FACTORS, FAMILIES, MAX_FITS, PACKAGE, PHASES, REMOVED,
                       REMOVED_SHA256, SEEDS, fits, planned_configurations, read, require, save, sha, utc)

NAMES = {"m0": "M0 original", "m1": "M1 absolute", "m2": "M2 relative", "m3": "M3 original + absolute",
         "m4": "M4 original + relative", "hist": "old models"}
TOTAL_RUNS = 14076
REPORT = "Phase_3_Experimental_Report.md"


# --- verification -------------------------------------------------------------------------------------------------------

def rows_of(path):
    path = Path(path)
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8")))) if path.exists() else []


def optional(path, default=None):
    return read(path) if Path(path).exists() else default


def recount(root):
    """A second, separate count of the headline numbers, straight from the two journals."""
    result = {}
    for stage in (1, 2):
        latest = optional(root / f"timing/stage{stage}/latest.json")
        if not latest:
            continue
        cells = {}
        for line in ((root / latest["index"]).parent / "journal.jsonl").read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            if entry["kind"] == "attempt_qualified":
                r = entry["data"]["record"]
                w, p, f, o = (r[k] for k in ("wall_seconds", "preprocess_seconds", "final_seconds", "other_seconds"))
                cap = next(c for m, c in ((15, 120.), (20, 360.), (25, 600.), (10**9, 1200.)) if r["n_jobs"] <= m)
                expected = w if r["proof"] else o + p + max(f, cap) if r["status"].startswith("FINAL_") else o + max(p, 120.)
                require(math.isclose(expected, r["charged_seconds"], rel_tol=1e-12, abs_tol=1e-9), "A charged time is wrong")
                cells.setdefault(r["config_id"], {}).setdefault(r["instance_id"], []).append(r)
        for config, found in cells.items():
            runs = [r for group in found.values() for r in group]
            complete = len(found) == 102 and all(len(g) == 3 for g in found.values())
            result[config] = dict(runs=len(runs), proofs=sum(r["proof"] for r in runs), complete=complete, charged=float(sum(
                sum(Fraction(r["charged_seconds"]) for r in g) / 3 for g in found.values())) if complete else None)
    return result


def verify(root):
    from . import campaign, data, metrics
    root, checks = Path(root), {}

    def check(name, work):
        try:
            checks[name] = dict(passed=True, detail=work())
        except Exception as error:  # every problem is listed in the report
            checks[name] = dict(passed=False, detail=f"{type(error).__name__}: {error}")

    def steps():
        done = []
        for path in sorted((root / "steps").glob("*.json")):
            record = read(path)
            for name, expected in record["outputs"].items():
                require(sha(root / name) == expected, f"Output of {path.stem} changed: {name}")
            done.append(path.stem)
        return done

    def all_fits():
        result = {}
        for stage in (1, 2):
            path = root / f"fits/stage{stage}.json"
            if path.exists():
                for spec in campaign.check_fit_plan(root, stage)["fits"]:
                    state = campaign.fit_state(root, spec["id"])
                    if state["status"] == "COMPLETE":
                        campaign.check_fit(root, spec["id"])
                    result[spec["id"]] = state["status"]
        campaign.same_start(root)
        return result

    def scales():
        from . import coefficients
        if not (root / "coefficient_scales.json").exists():
            return "not reached"
        value = coefficients.scales([s.q for s in data.load_clean()["train"]])
        require(value == read(root / "coefficient_scales.json")
                and coefficients.trials(value) == read(root / "coefficient_trials.json"), "Scales differ")
        return value

    def choice():
        if not (root / "selection.json").exists():
            return "not reached"
        require(campaign.selection_document(root) == read(root / "selection.json"), "The choice cannot be repeated")
        return read(root / "selection.json")["chosen"]

    def offline():
        """Recompute the headline offline numbers from the saved rows."""
        import gzip
        done = 0
        for stage in (1, 2):
            for row in optional(root / f"summary/offline-stage{stage}.json", []):
                if row["group"] != "all":
                    continue
                text = gzip.decompress((root / f"offline/{row['split']}/{row['model']}.csv.gz").read_bytes()).decode()
                states = list(csv.DictReader(io.StringIO(text)))
                require(len(states) == row["states"] and sum(int(s["absolute_regret"]) for s in states) == row["sum_absolute_regret"]
                        and sum(int(s["optimal"]) for s in states) / len(states) == row["optimal_share"]
                        and -sum(int(s["D"]) for s in states) == row["net_savings"], f"Offline numbers differ: {row['model']}")
                done += 1
        return done

    def timing():
        metrics.write_timing(root)
        summary, second = read(root / "summary/timing.json"), recount(root)
        require({c["config"] for c in summary["configurations"]} == set(second), "Configurations differ between two counts")
        for c in summary["configurations"]:
            other = second[c["config"]]
            require((c["runs"], c["proofs"], c["complete"]) == (other["runs"], other["proofs"], other["complete"])
                    and (c["sum_mean_charged_seconds"] is None or
                         math.isclose(c["sum_mean_charged_seconds"], other["charged"], rel_tol=1e-12)),
                    f"Two counts differ: {c['config']}")
        return dict(configurations=len(second), runs=sum(s["runs"] for s in second.values()))

    check("frozen inputs", data.check_frozen)
    check("old models", data.check_historical)
    check("finished steps", steps)
    check("fits", all_fits)
    check("scales and coefficients", scales)
    check("offline numbers", offline)
    check("timing numbers, counted twice", timing)
    check("coefficient choice", choice)
    save(root / "summary/verification.json", dict(utc=utc(), passed=all(c["passed"] for c in checks.values()), checks=checks))
    for name, c in checks.items():
        print("ok    " if c["passed"] else "FAILED", name, "" if c["passed"] else c["detail"])
    require(all(c["passed"] for c in checks.values()), "Verification found a problem")
    return True


# --- formatting ---------------------------------------------------------------------------------------------------------

def num(value, digits=2):
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    return f"{value:,.{digits}f}"


def pct(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}%"


def share(value, digits=1):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def table(head, rows):
    if not rows:
        return "No results.\n"
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    return "\n".join(lines + ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows]) + "\n"


def spread(item, digits=1, unit=""):
    if not item:
        return "n/a"
    return f"{item['mean']:.{digits}f}{unit} ({item['low']:.{digits}f} to {item['high']:.{digits}f})"


# --- plots --------------------------------------------------------------------------------------------------------------

INK, MUTED, GRID, BLUE, ORANGE, AQUA = "#191919", "#666666", "#dddddd", "#257de0", "#f47230", "#00b894"


def axes(width=8, height=4, **options):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots(figsize=(width, height), dpi=150, **options)
    for a in (ax if hasattr(ax, "__len__") else [ax]):
        a.spines[["top", "right"]].set_visible(False)
        a.spines[["left", "bottom"]].set_color(GRID)
        a.tick_params(colors=MUTED, length=0)
        a.set_axisbelow(True)
    return figure, ax


def finish(figure, path):
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, facecolor="white", metadata={"Software": None})
    plt.close(figure)
    return path


def plots(root, timing, selection):
    """Static charts. Every plotted number is also in a table of the report or a CSV file."""
    made = {}
    folder = root / "summary/plots"
    configs = {c["config"]: c for c in timing.get("configurations", ())}
    trials = {f: [configs.get(f"{f}-s42-k{k}@always_pi") for k in range(5)] for f in COMBINED}
    if all(c and c["complete"] for v in trials.values() for c in v):
        figure, both = axes(9, 3.6, ncols=2, sharey=True)
        for ax, family in zip(both, COMBINED):
            values = [c["sum_mean_charged_seconds"] for c in trials[family]]
            ax.plot(range(5), values, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2)
            reference = configs["m0-s42@always_pi"]["sum_mean_charged_seconds"]
            ax.axhline(reference, color=MUTED, lw=1.5, ls=(0, (6, 4)))
            ax.annotate(f"M0: {reference:,.0f} s", (4, reference), xytext=(0, 4), textcoords="offset points", ha="right", color=MUTED,
                        fontsize=8)
            ax.set_xticks(range(5), [f"k{k}\n×{f:g}" for k, f in enumerate(FACTORS)])
            ax.set_title(NAMES[family], loc="left", color=INK, fontsize=10)
            ax.set_xlabel("Trial (multiple of the base coefficient)", color=MUTED)
            ax.grid(axis="y", color=GRID, lw=.8)
            chosen = (selection or {}).get("chosen", {}).get(family)
            if chosen is not None:
                ax.annotate("chosen", (chosen, values[chosen]), xytext=(0, -16), textcoords="offset points", ha="center", color=INK, fontsize=8)
        low, high = both[0].get_ylim()
        both[0].set_ylim(low - .1 * (high - low), high)
        both[0].set_ylabel("Sum of mean charged time (s)", color=MUTED)
        made["Stage 1 coefficient trials, seed 42, always_pi"] = finish(figure, folder / "coefficient-trials.png")
    seeds = [s for s in timing.get("seeds", ()) if s["complete"] and s.get("vs_m0") and s["family"] in ("m1", "m2", "m3", "m4")]
    if seeds:
        figure, both = axes(9, 3.6, ncols=2, sharey=True)
        for ax, routing in zip(both, ("always_pi", 4)):
            part = [s for s in seeds if s["routing"] == routing]
            for x, s in enumerate(part):
                for color, seed, value, shift in zip((BLUE, ORANGE, AQUA), SEEDS, s["vs_m0"]["values"], (-.18, 0, .18)):
                    ax.plot(x + shift, value, "o", ms=9, color=color, mec="white", mew=2, label=f"seed {seed}" if x == 0 else None)
                ax.hlines(s["vs_m0"]["mean"], x - .32, x + .32, color=INK, lw=2, label="mean" if x == 0 else None)
            ax.axhline(0, color=MUTED, lw=1)
            ax.set_xticks(range(len(part)), [s["family"].upper() for s in part])
            ax.set_title(f"Routing {routing}", loc="left", color=INK, fontsize=10)
            ax.grid(axis="y", color=GRID, lw=.8)
        both[0].set_ylabel("Charged time saved against M0, same seed (%)", color=MUTED)
        both[1].legend(frameon=False, fontsize=8, labelcolor=INK)
        made["Change in charged time against M0. Above zero is faster"] = finish(figure, folder / "seeds-against-m0.png")
    instances = [r for r in rows_of(root / "summary/timing-instances.csv") if r["config"] == "classical@always_pi" and r["mean_charged_seconds"]]
    if instances:
        top = sorted(instances, key=lambda r: -float(r["mean_charged_seconds"]))[:12][::-1]
        figure, ax = axes(8, 4)
        ax.barh([r["instance"] for r in top], [float(r["mean_charged_seconds"]) for r in top], height=.6, color=BLUE)
        for i, r in enumerate(top):
            ax.annotate(f"{float(r['mean_charged_seconds']):.1f}", (float(r["mean_charged_seconds"]), i), xytext=(4, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=8)
        ax.set_xlabel("Mean charged time of classical PI, always_pi (s)", color=MUTED)
        ax.tick_params(axis="y", labelcolor=INK, labelsize=8)
        ax.grid(axis="x", color=GRID, lw=.8)
        made["The 12 slowest instances for classical PI"] = finish(figure, folder / "dominant-instances.png")
    return made


# --- report -------------------------------------------------------------------------------------------------------------

def gather(root):
    from . import campaign
    root = Path(root)
    selection = optional(root / "selection.json")
    chosen = (selection or {}).get("chosen", {})
    specs = fits(1) + [dict(f, planned=True) for f in fits(2, dict(m3=0, m4=0))]
    offline = [r for s in (1, 2) for r in optional(root / f"summary/offline-stage{s}.json", [])]
    return dict(root=root, status=optional(root / "task_status.json", {}), selection=selection, chosen=chosen,
                fits=[dict(spec, state=campaign.fit_state(root, spec["id"])) for spec in specs],
                timing=optional(root / "summary/timing.json", {}), offline=offline, scales=optional(root / "coefficient_scales.json"),
                trials=optional(root / "coefficient_trials.json"), preflight=optional(root / "preflight.json", {}),
                environment=optional(root / "environment.json", {}), clock=optional(root / "campaign_clock.json"),
                verification=optional(root / "summary/verification.json"), decisions=optional(root / "decisions.json", []),
                conclusions=(root / "summary/conclusions.md"))


def overall(g):
    done = sum(f["state"]["status"] == "COMPLETE" for f in g["fits"])
    runs = sum(s["finished_runs"] for s in g["timing"].get("stages", {}).values())
    if done == MAX_FITS and runs == TOTAL_RUNS and (g["verification"] or {}).get("passed"):
        state = "COMPLETE"
    else:
        state = "PARTIAL" if done or runs else "BLOCKED"
    return state, done, runs


def offline_of(g, model, split="validation", group="all"):
    return next((r for r in g["offline"] if (r["model"], r["split"], r["group"]) == (model, split, group)), {})


def comparison(g, model, kind):
    return next((c for c in g["timing"].get("comparisons", ()) if c["model"] == model and c["kind"] == kind), {})


def config_of(g, name):
    return next((c for c in g["timing"].get("configurations", ()) if c["config"] == name), {})


def model_name(g, family, seed):
    if family == "hist":
        return f"hist{seed}"
    if seed == 42 and family in COMBINED:
        return f"{family}-s42-k{g['chosen'][family]}" if g["chosen"].get(family) is not None else None
    return f"{family}-s{seed}"


def evidence_line(g, family):
    """Plain facts for one loss. The words follow from the signs of the saved numbers."""
    lines = []
    for routing in ("always_pi", 4):
        item = next((s for s in g["timing"].get("seeds", ()) if s["family"] == family and s["routing"] == routing), None)
        if not item or not item["complete"] or not item.get("vs_m0"):
            lines.append(f"- Routing `{routing}`: the three seeds are not all complete, so no summary is given.")
            continue
        values, top = item["vs_m0"], item["vs_m0_without_top3"]
        faster = sum(v > 0 for v in values["values"])
        verdict = {3: "faster than M0 at all three seeds", 0: "slower than M0 at all three seeds"}.get(faster, f"faster than M0 at {faster} of 3 seeds, so the direction is not stable")
        base = next(s for s in g["timing"]["seeds"] if s["family"] == "m0" and s["routing"] == routing)
        lines.append(f"- Routing `{routing}`: {verdict}. Charged time saved: {spread(values, 1, '%')}. Without the 3 largest instances: "
                     f"{spread(top, 1, '%')}. Proofs: {spread(item['proofs'], 1)} against {spread(base['proofs'], 1)} for M0. "
                     f"Against classical PI: {spread(item.get('vs_classical'), 1, '%')}.")
    pairs = [(offline_of(g, model_name(g, family, s) or ""), offline_of(g, f"m0-s{s}")) for s in SEEDS]
    if all(a and b for a, b in pairs):
        for key, label, better in (("mean_absolute_regret", "mean absolute regret", -1), ("mean_relative_regret", "mean relative regret", -1),
                                   ("optimal_share", "share of optimal choices", 1)):
            wins = sum((a[key] - b[key]) * better > 0 for a, b in pairs)
            a, b = (sum(p[i][key] for p in pairs) / 3 for i in (0, 1))
            lines.append(f"- Offline, {label}: better than M0 at {wins} of 3 seeds (mean {a:.4g} against {b:.4g}).")
        item = next((s for s in g["timing"].get("seeds", ()) if s["family"] == family and s["routing"] == "always_pi"), {})
        if item.get("vs_m0"):
            agree = sum(((a["mean_absolute_regret"] < b["mean_absolute_regret"]) == (v > 0)) for (a, b), v in zip(pairs, item["vs_m0"]["values"]))
            lines.append(f"- Offline absolute regret and `always_pi` time point the same way at {agree} of 3 seeds.")
    return lines


def compose(g, made):
    out, root = [], g["root"]
    state, done, runs = overall(g)
    timing, memory = g["timing"], g["timing"].get("memory") or {}
    used = (g["clock"] or {}).get("used_seconds")
    add = out.append
    add("# Phase 3: training-loss experiment. Report\n")
    peak = memory.get("peak_rss_bytes")
    if memory.get("memory_limits") or memory.get("over_1_gib"):
        add(f"> **Memory warning.** {memory['memory_limits']} runs ended with a memory limit and {memory['over_1_gib']} used more than 1 GiB. "
            "Each solver run had 2 GiB. This may have changed results.\n")
    add("This is validation research. It is not a final performance claim.\n")

    add("## 1. Summary\n")
    add(f"- Status: **{state}**\n- Fits complete: {done} of {MAX_FITS}\n- Timed runs complete: {runs:,} of {TOTAL_RUNS:,}\n"
        f"- Time used: {num(used / 3600) + ' of 48 hours' if used is not None else 'the clock never started'}\n"
        + (f"- Highest memory use of a solver run: {peak / 2**20:.0f} MB of the 2,048 MB allowed\n" if peak else ""))
    if g["conclusions"].exists():
        add(g["conclusions"].read_text(encoding="utf-8").split("<!-- details -->")[0].strip() + "\n")
    add(table(["Phase", "Status", "UTC", "Reason"], [[p, g["status"].get(p, {}).get("status", "PENDING"), g["status"].get(p, {}).get("utc") or "",
                                                       g["status"].get(p, {}).get("reason", "")] for p in PHASES]))

    add("## 2. Data and limits\n")
    inputs = optional(root / "input_manifest.json", {})
    add(table(["Frozen file", "SHA-256"], [[f"`{k}`", f"`{v}`"] for k, v in inputs.get("frozen", {}).items()]))
    add("Removed training originals: 24. Each has the same job-tool structure as a validation original and differs only in capacity. "
        f"List checksum: `{REMOVED_SHA256}`.\n\n" + ", ".join(f"`{n}`" for n in REMOVED) + "\n")
    add(table(["", "Train", "Validation"], [["Originals", 776, 102], ["Originals with labels", 422, 68], ["States", "39,928", "3,635"],
                                             ["Candidate rows", "227,431", "20,041"]]))
    gates = g["preflight"].get("gates", {})
    labels = gates.get("label check", {}).get("detail")
    if isinstance(labels, dict):
        add(f"All {labels['labels_checked']:,} label files were compared with the frozen manifest and the cached arrays. They match exactly. "
            f"The preprocessing snapshots of {labels['training_snapshots_missing']} labelled training originals are not in the repository, so their contents could not be checked again.\n")
    overlap = gates.get("clean counts", {}).get("detail")
    if isinstance(overlap, dict):
        o = overlap["retired_overlap"]
        add(f"Overlap with the retired test cohorts: {o['train_originals']} of 776 training originals ({o['train_labelled']} with labels, {o['train_states']:,} states) and "
            f"{o['validation_originals']} of 102 validation originals. This {'matches' if o['matches_plan'] else 'does NOT match'} the plan. "
            "Those cohorts were not run or used. Hadj Salem was not run.\n")

    add("## 3. Method\n")
    add("Only the loss changes. `O` is the original log-loss on the optimal jobs. `A` is the expected extra teacher nodes. `R` is `A` divided by the best cost.\n")
    add(table(["Family", "Loss per state"], [["M0", "`O`"], ["M1", "`A`"], ["M2", "`R`"], ["M3", "`O + lambda_A * A`"], ["M4", "`O + lambda_R * R`"]]))
    add("Network 31-64-32-1 with ReLU, float64, AdamW (0.001, weight decay 0.0001), batches of 128 states, at most 100 epochs, patience 10, best checkpoint by the model's own "
        "validation loss, one scaler from the clean training rows, 1 thread, 600 s per fit. All losses share the same start weights and batch order at a given seed.\n")
    add("Solver: the R5 code, unchanged. One new process per run, 3 repetitions, one run at a time. The only changed setting is the worker memory, 2 GiB in place of 8 GiB.\n")
    if g["scales"]:
        s = g["scales"]
        add(table(["Scale", "Value"], [[f"`{k}`", f"{s[k]!r}"] for k in ("O_bar", "A_bar", "R_bar", "lambda_A0", "lambda_R0")]))
        add(table(["Trial", "Factor", "M3 coefficient", "M4 coefficient"], [[f"k{k}", f"{f:g}", repr(g["trials"]["m3"][k]["coefficient"]), repr(g["trials"]["m4"][k]["coefficient"])]
                                                                          for k, f in enumerate(FACTORS)]))

    add("## 4. Fits\n")
    rows = []
    for f in g["fits"]:
        s = f["state"]
        rows.append([f"`{f['id']}`", s["status"], s.get("best_epoch") or "", s.get("epochs") or "", num(s.get("training_seconds"), 1), num(s.get("best_validation_loss"), 5),
                     f"{s['gradient_norm_mean']:.3g} / {s['gradient_norm_max']:.3g}" if s.get("gradient_norm_max") is not None else "", s.get("attempts", 0),
                     s.get("reason") or "; ".join(s.get("warnings") or []) or "none"])
    add(table(["Fit", "Status", "Best epoch", "Epochs", "Seconds", "Best own validation loss", "Gradient norm, mean / max", "Attempts", "Warnings or failure"], rows))
    add("Own validation losses of different families have different units and cannot be compared. Epoch logs are in `models/<id>/attempt-*/history.json`.\n")

    add("## 5. Stage 1: coefficient trials\n")
    sel = g["selection"]
    for family in COMBINED:
        rows = []
        for k in range(5):
            name = f"{family}-s42-k{k}"
            c, o = config_of(g, f"{name}@always_pi"), offline_of(g, name)
            rows.append([f"`{name}`", repr(g["trials"][family][k]["coefficient"]) if g["trials"] else "", c.get("runs", 0), num(c.get("proofs")),
                         num(c.get("sum_mean_charged_seconds")), num(c.get("sum_mean_raw_seconds")), share(o.get("optimal_share")),
                         num(o.get("mean_absolute_regret")), num(o.get("mean_relative_regret"), 4), pct(o.get("regret_reduction_vs_pi_percent"))])
        add(f"### {NAMES[family]}\n")
        add(table(["Trial", "Coefficient", "Runs", "Proofs of 306", "Charged (s)", "Raw (s)", "Optimal choices", "Mean absolute regret", "Mean relative regret", "Regret saved against PI"], rows))
        item = (sel or {}).get("families", {}).get(family)
        if not item:
            add("No choice was saved.\n")
        elif item["trial"] is None:
            add(f"No choice: {item['reason']}.\n")
        else:
            checks = item["dominant_instance_check"]
            text = "; ".join(f"without the {'largest instance' if n == 1 else '3 largest instances'} the winner is k{checks[f'without_top_{n}']['trial']}"
                             f" ({'changes' if checks[f'without_top_{n}']['winner_changes'] else 'no change'})" for n in (1, 3) if f"without_top_{n}" in checks)
            add(f"Chosen: **k{item['trial']}**, coefficient {item['coefficient']!r}. With all instances: k{item['trial_with_all_instances']}. "
                f"{'It is at the edge of the grid, so a better value may lie outside. ' if item['at_grid_edge'] else ''}How firm it is: {text}.\n")
    if sel:
        add(f"Instances left out of the choice because preprocessing failed: {len(sel['affected_instances'])}"
            + (f" ({', '.join(sel['affected_instances'])})" if sel["affected_instances"] else "") + ".\n")

    add("## 6. Stage 2: five losses at three seeds\n")
    add("**M0 is the fair control.** The old models saw all 41,000 states, including the 24 removed originals, so they had an advantage on validation.\n")
    for routing in ("always_pi", 4):
        add(f"### Routing `{routing}`\n")
        rows = []
        order = [("classical", f"classical@{routing}")] + [(NAMES[f], f"{model_name(g, f, s)}@{routing}") for f in ("hist", *FAMILIES) for s in SEEDS if model_name(g, f, s)]
        for label, name in order:
            c = config_of(g, name)
            cells = [comparison(g, name, k).get("reduction_pct") for k in ("M0 same seed", "classical", "old model same seed")]
            rows.append([f"{label} `{name}`", c.get("runs", 0), num(c.get("proofs")), num(c.get("sum_mean_charged_seconds")), num(c.get("sum_mean_raw_seconds")), *map(pct, cells)])
        add(table(["Configuration", "Runs", "Proofs of 306", "Charged (s)", "Raw (s)", "Saved against M0", "Saved against classical", "Saved against old model"], rows))
        rows = [[NAMES[s["family"]], spread(s.get("proofs")), spread(s.get("charged"), 1), spread(s.get("vs_m0"), 1, "%"), spread(s.get("vs_m0_without_top3"), 1, "%"),
                 spread(s.get("vs_classical"), 1, "%"), spread(s.get("vs_old"), 1, "%")] for s in timing.get("seeds", ()) if s["routing"] == routing]
        add("Mean and range of the three seeds:\n")
        add(table(["Loss", "Proofs", "Charged (s)", "Saved against M0", "Same, without 3 largest", "Saved against classical", "Saved against old"], rows))
    add("The two routings are reported apart. Comparisons that use a reference from the other stage are marked `cross_stage` in `summary/timing-comparisons.csv`.\n")

    add("## 7. Details\n")
    rows = [[f"`{c['model']}`", f"`{c['reference']}`", pct(c["reduction_pct"]), pct(c["reduction_without_top1_pct"]), pct(c["reduction_without_top3_pct"]), num(c["direction_changes_without_top"]),
             num(c["gross_savings"]), num(c["gross_losses"]), num(c["net_savings"]), pct(c["median_relative_reduction_pct"]), f"{c['better']}/{c['equal']}/{c['worse']}",
             f"{c['meaningful_better']}/{c['meaningful_equal']}/{c['meaningful_worse']}", f"{c['more_proofs']}/{c['equal_proofs']}/{c['fewer_proofs']}", share(c["top3_share_of_gross_savings"]),
             f"{pct(c['node_reduction_pct'])} ({c['node_pairs']})"] for c in timing.get("comparisons", ()) if c["complete"]]
    add("### Comparisons\n")
    add(table(["Model", "Reference", "Saved", "Without largest", "Without 3 largest", "Direction changes", "Gross savings (s)", "Gross losses (s)", "Net (s)", "Median saved", "Better/equal/worse",
               "Meaningful better/equal/worse", "More/equal/fewer proofs", "Top 3 share of savings", "Nodes saved (run pairs)"], rows))
    add("A change is meaningful if the proof count differs, or the time differs by at least 0.1 s and 1%. This is not a significance test. Nodes are compared only on run pairs that both solved in the final search.\n")
    add("### Largest wins and losses against M0\n")
    deltas = [r for r in rows_of(root / "summary/timing-instance-deltas.csv") if r["reference"].startswith("m0-") and r["model"].split("@")[0] in
              {model_name(g, f, s) for f in ("m1", "m2", "m3", "m4") for s in SEEDS}]
    deltas.sort(key=lambda r: float(r["delta_seconds"]))
    add(table(["Model", "Instance", "Saved (s)", "M0 (s)", "Model (s)", "Proofs M0/model"], [[f"`{r['model']}`", r["instance"], num(float(r["delta_seconds"])), num(float(r["reference_seconds"])),
              num(float(r["model_seconds"])), f"{r['proofs_reference']}/{r['proofs_model']}"] for r in [*deltas[::-1][:10], *(deltas[:10] if len(deltas) > 20 else [])]]))
    add("All instances are in `summary/timing-instances.csv` and `summary/timing-instance-deltas.csv`.\n")
    add("### Offline results\n")
    add("Training rows are resubstitution. Validation was used to choose checkpoints. Teacher trees overlap, so summed regret is not a number of saved solver nodes.\n")
    for split in ("validation", "train"):
        rows = [[f"`{r['model']}`", num(r["states"]), share(r["optimal_share"]), share(r["pi_agreement"]), f"{share(r['better_share'])}/{share(r['equal_share'])}/{share(r['worse_share'])}",
                 num(r["sum_absolute_regret"]), num(r["mean_absolute_regret"]), num(r["mean_relative_regret"], 4), pct(r["regret_reduction_vs_pi_percent"]), num(r["gross_savings"]), num(r["gross_losses"]),
                 num(r["largest_loss"]), share(r["worst_1_percent_loss_share"])] for r in g["offline"] if r["split"] == split and r["group"] == "all"]
        add(f"Split: {split}\n")
        add(table(["Model", "States", "Optimal", "Same as PI", "Better/equal/worse than PI", "Sum regret", "Mean regret", "Mean relative regret", "Regret saved against PI", "Gross savings", "Gross losses", "Largest loss",
                   "Loss share of worst 1% states"], rows))
    add("Results by remaining jobs and by instance family are in `summary/offline-stage1.csv` and `summary/offline-stage2.csv`, with the numbers of states and originals.\n")
    rows = [[f"`{r['model']}`", r["group"], num(r["states"]), num(r["originals"]), share(r["optimal_share"]), num(r["mean_absolute_regret"]), pct(r["regret_reduction_vs_pi_percent"])] for r in g["offline"]
            if r["split"] == "validation" and r["group"] in ("remaining 2-9", "remaining 10-13")]
    add(table(["Model", "Validation group", "States", "Originals", "Optimal", "Mean regret", "Regret saved against PI"], rows))
    add("### Time parts and model overhead\n")
    rows = [[f"`{c['config']}`", num(c["sum_mean_preprocess_seconds"]), num(c["sum_mean_final_seconds"]), num(c["sum_mean_other_seconds"]), num(c["nodes_sum_observed"], 0), num(c["feature_seconds_sum_observed"]),
             num(c["inference_seconds_sum_observed"]), num(c["model_load_seconds_sum_observed"]), " ".join(f"{k}:{v}" for k, v in c["routes"].items()), " ".join(f"{k}:{v}" for k, v in c["statuses"].items())]
            for c in timing.get("configurations", ())]
    add(table(["Configuration", "Preprocessing (s)", "Final (s)", "Rest (s)", "Nodes, all runs", "Features (s), all runs", "Inference (s), all runs", "Model load (s), all runs", "Routes", "Statuses"], rows))
    noise = timing.get("noise")
    if noise:
        add("### Noise\n")
        add(f"- Median spread between the 3 repetitions of one instance: {share(noise['median_repetition_spread'])} of the mean raw time. Largest: {share(noise['max_repetition_spread'])}.\n"
            f"- {noise['preprocess_solved_instances']} instances were solved in preprocessing in every run, where all models do the same work. Their raw time still differs between configurations by a median of "
            f"{share(noise['median_configuration_spread_on_solved'])}.\n" + "".join(f"- Stage {s}: total raw time on those instances ranges from {v[0]:.2f} to {v[1]:.2f} s between configurations.\n"
                                                                        for s, v in noise["solved_total_seconds_range"].items()))
    for title, path in made.items():
        add(f"![{title}]({path.relative_to(root).as_posix()})\n\n*{title}.*\n")

    add("## 8. Conclusions\n")
    for family in ("m1", "m2", "m3", "m4"):
        add(f"### {NAMES[family]}\n")
        add("\n".join(evidence_line(g, family)) + "\n")
    if g["conclusions"].exists() and "<!-- details -->" in g["conclusions"].read_text(encoding="utf-8"):
        add(g["conclusions"].read_text(encoding="utf-8").split("<!-- details -->")[1].strip() + "\n")

    add("## 9. Limits\n")
    add("- Validation was used for checkpoints, for the two coefficients and for this comparison. The results are optimistic.\n- A few instances carry most of the time.\n"
        "- Each solver run had 2 GiB of memory, not the 8 GiB of the R5 protocol. The setting is the same for all configurations.\n- Only one computer was used. It is not the one that made the old results, so new and old run times are never compared.\n"
        "- The two stages ran at different times.\n- The solver is a reimplementation. Agreement with the original authors' program has not been shown.\n"
        "- The old models saw the 24 removed originals.\n- Three seeds are too few for a statistical claim, so none is made.\n")
    add("## 10. Next steps\n")
    add("Suggestions only.\n\n- Test a chosen loss once on the untouched Hadj Salem set, after a separate release decision.\n- Add more hard 11 to 15 job validation instances, so that a few do not decide the total.\n"
        "- If a chosen coefficient is at the edge of the grid, plan a wider grid on new validation data.\n")

    add("## 11. Decisions made without the owner\n")
    add("The roster, the Stage 1 timing and the Stage 2 timing were approved **in advance** by the owner in chat. Software checked the conditions of section 8 of the plan before each use. The owner did not review the hashes.\n")
    add("\n".join(f"- {d}" for d in g["decisions"]) + "\n" if g["decisions"] else "No other decisions are recorded.\n")

    add("## 12. Files and commands\n")
    env = g["environment"]
    if env:
        add(table(["Computer", ""], [["System", env["system"]], ["Processor", env["processor"]], ["Cores", f"{env['physical_cores']} physical, {env['logical_cores']} logical"],
                                       ["Memory", f"{env['memory_bytes'] / 2**30:.1f} GiB"], ["Free disk space at preflight", f"{((gates.get('disk space', {}).get('detail') or {}).get('free_bytes', 0)) / 2**30:.0f} GiB"],
                                       ["Python", env["python"].split(" (")[0]], ["Packages", ", ".join(f"{n} {env['packages'].get(n)}" for n in ("numpy", "scipy", "scikit-learn", "joblib", "torch", "psutil"))],
                                       ["Commit", f"`{env['commit']}`"]]))
    tests = gates.get("tests", {}).get("detail")
    if isinstance(tests, dict):
        add(table(["Test suite", "Tests", "Skipped"], [[k, v["ran"], len(v["skipped"])] for k, v in tests.items()]))
    checks = (g["verification"] or {}).get("checks", {})
    add(table(["Final check", "Result"], [[k, "passed" if v["passed"] else f"FAILED: {v['detail']}"] for k, v in checks.items()]) if checks else "The final check has not run.\n")
    rows = []
    for stage, s in timing.get("stages", {}).items():
        plan = optional(root / f"timing/stage{stage}/plan-summary.json", {})
        rows.append([f"Stage {stage}", num(plan.get("planned_runs")), num(plan.get("actual_runs")), num(s["finished_runs"]), len(s["rejected_attempts"]), len(s["exhausted"]), f"`{s['campaign_id']}`"])
    add(table(["Timing", "Planned runs", "Runs in the plan", "Finished", "Rejected attempts", "Lost repetitions", "Campaign"], rows))
    missing = [f"`{p}@{t}`" for stage in (1, 2) for p, t in planned_configurations(stage) if not config_of(g, f"{p}@{t}") and not
               (p.split("-k")[0] in ("m3-s42", "m4-s42") and stage == 2)]
    add("Planned configurations without any run: " + (", ".join(missing) if missing else "none") + ".\n")
    add("Commands, all run from the repository root with the `.venv` Python. The full order is in `experiments/phase3_loss_v1/README.md`.\n")
    add("```\npython -m experiments.phase3_loss_v1 --root results/phase3_loss_v1 <command>\n```\n")
    add("Checksums of every result file are in `artifact_manifest.json`.\n")
    return "\n".join(out)


def write(root):
    root = Path(root)
    Clock(root).touch() if (root / "campaign_clock.json").exists() and not (root / "campaign_ended.json").exists() else None
    from .protocol import status
    status(root, "3F", "PASSED", "Report written from saved files", [REPORT, "artifact_manifest.json"])
    g = gather(root)
    save(root / REPORT, compose(g, plots(root, g["timing"], g["selection"])).encode())
    files = {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file() and p.name not in
             ("artifact_manifest.json", "campaign.lock") and not p.name.startswith(".pending-")}
    save(root / "artifact_manifest.json", dict(files=files, code={p.relative_to(PACKAGE).as_posix(): sha(p) for p in sorted(PACKAGE.rglob("*")) if
                                                                  p.is_file() and p.suffix in (".py", ".md")}, utc=utc()))
    state, done, runs = overall(g)
    print(f"{root / REPORT}: {state}, {done}/{MAX_FITS} fits, {runs}/{TOTAL_RUNS} runs")
    return True
