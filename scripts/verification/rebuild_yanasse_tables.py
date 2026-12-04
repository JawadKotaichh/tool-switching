"""Rebuild retrospective Yanasse comparisons from archived measurements."""
import argparse
import csv
from itertools import combinations
from math import fsum
from pathlib import Path

from rebuild_tables import (
    COHORTS, EVALUATION, ROOT, STUDY, cohort_rows, compare, read,
    repeated_e11, require, sha,
)


# These cases were identified during exploratory analysis of the observed savings.
CONCENTRATION_CASES = {
    "Yanasse__Tabela3__L1-1",
    "Yanasse__Tabela3__L1-4",
    "Yanasse__Tabela3__L1-8",
}


def report_instance_checks(rows, e11_y, catalog):
    savings = {
        original: rows[original, "C0", 4][0] - rows[original, "C3", 1][0]
        for original in (item["instance_id"] for item in e11_y)
    }
    total = fsum(savings.values())
    top_three = fsum(savings[original] for original in CONCENTRATION_CASES)
    size_15 = fsum(savings[item["instance_id"]] for item in e11_y if item["n_jobs"] == 15)
    print(f"Net E11-Y savings from 15-job originals: {100 * size_15 / total:.2f}%")
    print(f"Net E11-Y savings from the three specified originals: {100 * top_three / total:.2f}%")
    print(f"Net E11-Y savings from L1-8: {100 * savings['Yanasse__Tabela3__L1-8'] / total:.2f}%")

    for suffix in ("L1-8", "L1-5"):
        original = f"Yanasse__Tabela3__{suffix}"
        source = ROOT / "PI-B&B" / catalog[original]["normalized_path"]
        jobs = [
            {i for i, flag in enumerate(row.split()) if flag == "1"}
            for row in source.read_text(encoding="utf-8").splitlines()[2:]
        ]
        similarities = [len(a & b) / len(a | b) for a, b in combinations(jobs, 2)]
        directory = EVALUATION / "frozen_e11" / original
        corrected = EVALUATION / "timing_corrected" / "frozen_e11" / original
        if (corrected / "correction.json").exists():
            directory = corrected
        baseline = read(directory / "C0.json")["native"]
        learned = read(directory / "C3.json")["native"]
        require(baseline["status"] == learned["status"] == "PROVEN"
                and baseline["optimal_objective"] == learned["optimal_objective"]
                and baseline["witness"] == learned["witness"]
                and rows[original, "C0", 4][3] == "C0"
                and rows[original, "C3", 1][3] == "C3",
                f"Case comparison changed: {original}")
        print(f"{original}: PI nodes {baseline['nodes']} -> {learned['nodes']}, "
              f"objective {baseline['optimal_objective']}, "
              f"mean job-pair Jaccard {fsum(similarities) / len(similarities):.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cohorts = read(STUDY / "manifests/rosters-v1.json")["cohorts"]
    corrected = EVALUATION / "timing_corrected"
    digests = read(corrected / "complete.json")["rows_sha256"]
    with (ROOT / "PI-B&B/data/catalog.csv").open(encoding="utf-8-sig", newline="") as stream:
        catalog = {row["instance_id"]: row for row in csv.DictReader(stream)}

    rows, yanasse, seen = {}, {}, set()
    for cohort in COHORTS:
        entries = cohorts[cohort]
        for entry in entries:
            original = entry["instance_id"]
            source = catalog[original]
            digest = entry["canonical_sha256"]
            require(digest not in seen, f"Duplicate frozen original: {original}")
            seen.add(digest)
            require(sha(ROOT / "PI-B&B" / source["normalized_path"]) == digest,
                    f"Normalized content changed: {original}")
        require(sha(corrected / cohort / "reconstructed.json") == digests[cohort],
                f"Corrected cohort digest mismatch: {cohort}")
        yanasse[cohort] = [entry for entry in entries
                           if catalog[entry["instance_id"]]["family"].casefold() == "yanasse"]
        rows.update(cohort_rows(cohort, entries))

    require(list(map(len, yanasse.values())) == [83, 13, 10, 19], "Changed Yanasse cohort counts")
    e11_y = yanasse["frozen_e11"]
    non_y = [entry for entry in cohorts["frozen_e11"]
             if catalog[entry["instance_id"]]["family"].casefold() != "yanasse"]
    pooled_y = [entry for group in yanasse.values() for entry in group]
    without_three = [entry for entry in e11_y if entry["instance_id"] not in CONCENTRATION_CASES]
    require(len(without_three) == 80, "Concentration cases missing from E11-Y")
    sensitivity = repeated_e11()
    print(f"E11-Y originals using repeat medians: "
          f"{sum(entry['instance_id'] in sensitivity for entry in e11_y)}")

    groups = [
        ("e11_yanasse", e11_y, None),
        ("e11_remainder", non_y, None),
        ("cross_size_yanasse", yanasse["cross_size"], None),
        ("independent_holdout_yanasse", yanasse["independent_holdout"], None),
        ("fresh_holdout_yanasse", yanasse["fresh_holdout"], None),
        ("pooled_yanasse", pooled_y, None),
        ("e11_yanasse_without_three", without_three, None),
        ("e11_yanasse_repeat_median", e11_y, sensitivity),
    ]
    output = [
        compare(label, rows, entries, ("C0", threshold), ("C3", 1), repeat_costs)
        for label, entries, repeat_costs in groups for threshold in (4, 1)
    ]
    report_instance_checks(rows, e11_y, catalog)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    main()
