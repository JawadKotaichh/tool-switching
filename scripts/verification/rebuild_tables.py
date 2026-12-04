"""Reconstruct published tables from frozen measurements. This module never starts a solver."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results/deployment_aware_pi_v1"
EVALUATION = STUDY / "evaluation"
COHORTS = ("frozen_e11", "cross_size", "independent_holdout", "fresh_holdout")
ARMS = ("C0", "C1", "C2", "C3", "C4")
THRESHOLDS = (4, 0, 1, 2, 3, 5, 6, 7, 8, "always_pi", "always_pe")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, context):
    if not condition:
        raise ValueError(context)


def charges(load):
    pre = load("preprocess")
    snapshot = pre["snapshot"]
    measured = pre["diagnostics"]["wall_seconds"]
    overhead = pre["original_load_seconds"] + pre["snapshot_verification_seconds"]
    wall = measured + overhead
    if not snapshot:
        status = pre["native"]["status"]
        if pre["native"].get("termination_reason") == "NO_VERIFIED_PREPROCESS_INCUMBENT":
            status = "NO_ROUTABLE_SNAPSHOT"
        result = (max(measured, 60.0) + overhead, wall, status, None)
        return {(a, t): result for a in ARMS for t in THRESHOLDS}
    if snapshot["status"] == "PREPROCESS_PROVEN":
        require(snapshot["LB"] == snapshot["UB"], "Open preprocessing certificate")
        result = (wall, wall, "PREPROCESS_PROVEN", None)
        return {(a, t): result for a in ARMS for t in THRESHOLDS}
    routing = load("routing")
    arms = {arm: load(arm) for arm in (*ARMS, "PE")}
    result = {}
    for arm in ARMS:
        for threshold in THRESHOLDS:
            route = routing[str(threshold)]
            selected = "PE" if route["route"] == "PE" else arm
            row = arms[selected]
            native = row["native"]
            status = native["status"]
            require(row["snapshot_id"] == snapshot["sha256"], "Final arm snapshot differs")
            require(status in {"PROVEN", "TIME_LIMIT", "MEMORY_LIMIT"}, f"Unexpected final status {status}")
            final = row["diagnostics"]["wall_seconds"]
            if status == "PROVEN":
                require(native["global_optimality_proven"] and native["valid_LB"] == native["UB"]
                        == native["optimal_objective"], "Open final certificate")
            else:
                final = max(final, row["cap"])
            route_time = route["wall_seconds"]
            result[arm, threshold] = (
                wall + route_time + final,
                wall + route_time + row["diagnostics"]["wall_seconds"], status, selected,
            )
    return result


def cohort_rows(cohort, entries):
    result = {}
    corrected = EVALUATION / "timing_corrected" / cohort
    for item in entries:
        name = item["instance_id"]
        original = EVALUATION / cohort / name
        overlay = corrected / name
        active = original
        if (overlay / "correction.json").exists():
            active = overlay
            correction = read(overlay / "correction.json")
            for location, field in ((original, "original_records"), (overlay, "valid_records")):
                for filename, digest in correction[field].items():
                    require(sha(location / filename) == digest, f"Correction integrity: {location / filename}")
        for (a, t), row in charges(lambda stem: read(active / f"{stem}.json")).items():
            result[name, a, t] = row
    saved = corrected / "reconstructed.json" if cohort in COHORTS else EVALUATION / cohort / "reconstructed.json"
    rows = read(saved)
    require(len(rows) == len(result) == len({(x["original"], x["config"], x["threshold"]) for x in rows}), cohort)
    for x in rows:
        c, w, status, arm = result[x["original"], x["config"], x["threshold"]]
        require(math.isclose(c, x["charged_seconds"], abs_tol=1e-10)
                and math.isclose(w, x["wall_seconds"], abs_tol=1e-10)
                and (status, arm) == (x["status"], x["arm"]), f"Stored reconstruction differs: {x['original']}")
    return result


def proof(row):
    return row[2] in {"PROVEN", "PREPROCESS_PROVEN"}


def validate_selection(rows, entries):
    frozen = read(EVALUATION / "validation/thresholds.json")
    gate = read(EVALUATION / "validation/frozen-test-gate.json")
    require(sha(EVALUATION / "validation/thresholds.json") == gate["thresholds_sha256"], "Validation gate mismatch")
    require(sha(EVALUATION / "validation/reconstructed.json") == frozen["rows_sha256"], "Validation records mismatch")
    selected = {}
    for arm in ARMS:
        scores = {}
        for t in THRESHOLDS:
            values = [rows[e["instance_id"], arm, t] for e in entries]
            score = sum(map(proof, values)), math.fsum(x[0] for x in values)
            recorded = frozen["selections"][arm]["totals"][str(t)]
            require(score[0] == recorded["proofs"] and math.isclose(score[1], recorded["charged_seconds"]),
                    f"Validation aggregate mismatch: {arm} {t}")
            scores[t] = score
        choice = min(THRESHOLDS, key=lambda t: (-scores[t][0], scores[t][1], THRESHOLDS.index(t)))
        require(choice == frozen["selections"][arm]["chosen"], f"Validation choice mismatch: {arm}")
        selected[arm] = choice
    return selected


def compare(label, rows, originals, ref, proposed, sensitivity=None):
    ids = [x["instance_id"] for x in sorted(originals, key=lambda r: r["canonical_sha256"])]
    base = [rows[(name, *ref)] for name in ids]
    changed = [rows[(name, *proposed)] for name in ids]
    b, p = (np.array([x[0] for x in arm]) for arm in (base, changed))
    if sensitivity:
        for i, name in enumerate(ids):
            if name in sensitivity:
                pair = sensitivity[name]
                b[i] = median([b[i], *(values[ref][0] for values in pair)])
                p[i] = median([p[i], *(values[proposed][0] for values in pair)])
    ref_proofs = np.asarray(list(map(proof, base)))
    new_proofs = np.asarray(list(map(proof, changed)))
    routes = [x[3] for x in changed]
    boot = np.random.default_rng(42).integers(0, len(ids), size=(10000, len(ids)))
    low, high = np.quantile(100 * (1 - p[boot].sum(axis=1) / b[boot].sum(axis=1)), [.025, .975])
    jointly = ref_proofs & new_proofs
    ratios = b[jointly] / p[jointly]
    return dict(comparison=label, originals=len(ids), reference=f"{ref[0]}@{ref[1]}",
                proposed=f"{proposed[0]}@{proposed[1]}", reference_seconds=float(b.sum()),
                proposed_seconds=float(p.sum()), reduction_pct=float(100 * (1 - p.sum() / b.sum())),
                ci_low=float(low), ci_high=float(high), reference_proofs=int(ref_proofs.sum()),
                proposed_proofs=int(new_proofs.sum()), proof_gains=int((new_proofs & ~ref_proofs).sum()),
                proof_losses=int((ref_proofs & ~new_proofs).sum()), proposed_pi_routes=sum(x in ARMS for x in routes),
                joint_geomean=float(np.exp(np.log(ratios).mean())) if ratios.size else "",
                joint_median=float(np.median(ratios)) if ratios.size else "")


def repeated_e11():
    directory = EVALUATION / "frozen_e11/repeats"
    names = read(directory / "plan.json")["flags"]
    archive = ROOT / "data/archives/native-solver-streams-and-repeats.zip"
    with ZipFile(archive) as bundle:
        return {
            name: [
                charges(lambda stem: json.loads(bundle.read(
                    f"{directory.relative_to(ROOT).as_posix()}/{name}/run-{number}/{stem}.json")))
                for number in (2, 3)
            ] for name in names
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cohorts = read(STUDY / "manifests/rosters-v1.json")["cohorts"]
    with (ROOT / "PI-B&B/data/catalog.csv").open(newline="", encoding="utf-8-sig") as stream:
        catalog = {row["instance_id"]: row for row in csv.DictReader(stream)}
    seen = set()
    for name, entries in cohorts.items():
        hashes = {e["canonical_sha256"] for e in entries}
        require(len(hashes) == len(entries) and not hashes & seen, f"Duplicate identity in {name}")
        seen.update(hashes)
        for item in entries:
            source = catalog[item["instance_id"]]
            require(sha(ROOT / "PI-B&B" / source["normalized_path"]) == item["canonical_sha256"],
                    f"Catalog mismatch: {item['instance_id']}")
    choices = validate_selection(cohort_rows("validation", cohorts["validation"]), cohorts["validation"])
    print("Frozen validation:", choices)
    pooled, originals, output = {}, [], []
    policies = [(("C0", 4), ("C3", 1)), (("C0", 1), ("C3", 1)), (("C0", 4), ("C3", 4)),
                (("C0", 1), ("C4", 1)), (("C1", "always_pi"), ("C3", 1)), (("C2", 1), ("C4", 1))]
    digest_map = read(EVALUATION / "timing_corrected/complete.json")["rows_sha256"]
    for cohort in COHORTS:
        require(sha(EVALUATION / "timing_corrected" / cohort / "reconstructed.json") == digest_map[cohort],
                f"Corrected rows digest mismatch: {cohort}")
        primary = cohort_rows(cohort, cohorts[cohort])
        pooled.update(primary)
        originals.extend(cohorts[cohort])
        output.extend(compare(cohort, primary, cohorts[cohort], ref, proposed) for ref, proposed in policies)
        if cohort == "frozen_e11":
            sensitivity = repeated_e11()
            output.extend(compare("frozen_e11_repeat_median", primary, cohorts[cohort], ref, proposed, sensitivity)
                          for ref, proposed in policies[:3])
    output.extend(compare("all_170", pooled, originals, ref, proposed) for ref, proposed in policies)
    for n in sorted({r["n_jobs"] for r in originals}):
        group = [r for r in originals if r["n_jobs"] == n]
        output.extend(compare(f"size_{n}", pooled, group, ref, proposed) for ref, proposed in policies[:2])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    for item in output:
        if item["comparison"] in {"frozen_e11", "all_170"}:
            print(item["comparison"], item["reference"], item["proposed"],
                  f"{item['reduction_pct']:.2f}%", item["reference_proofs"], item["proposed_proofs"])


if __name__ == "__main__":
    main()

