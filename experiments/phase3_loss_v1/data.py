"""Clean training data. Everything here only reads the frozen study."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np

from experiments.r2_r5_r8 import rosters
from experiments.r2_r5_r8.common import EXTERNAL, csv_rows

from .protocol import (CACHE, COUNTS, FROZEN, HISTORICAL, MANIFEST, OLD_MODELS, OLD_ROSTERS, OVERLAP, REMOVED,
                       REMOVED_SHA256, RETIRED, ROOT, STUDY, TRAIN_BY_REMAINING, read, require, sha, sha_bytes)

ARCHIVES = {s: ROOT / f"data/archives/deployment-{s}.zip" for s in ("train", "validation")}
PREFIX = "results/deployment_aware_pi_v1/"


def students():
    """The existing training helpers. Importing them does no work."""
    import run_pi_depth1_students_v1
    return run_pi_depth1_students_v1


def check_frozen(files=FROZEN, base=STUDY):
    result = {}
    for name, expected in files.items():
        require(sha(base / name) == expected, f"Frozen file changed: {name}")
        result[name] = expected
    metadata = read(CACHE / "metadata.json")
    require(sha(CACHE / "features-and-costs.npz") == metadata["arrays_sha256"], "Cached training arrays changed")
    require(metadata["identity"]["manifest_sha256"] == sha(MANIFEST)
            and metadata["identity"]["rosters_sha256"] == sha(OLD_ROSTERS), "Cached arrays belong to other inputs")
    return dict(result, **{"features-and-costs.npz": metadata["arrays_sha256"], "metadata.json": sha(CACHE / "metadata.json")})


def check_historical():
    """The three old models, against the plan and against the record beside them."""
    result = {}
    for name, (seed, path, expected) in HISTORICAL.items():
        file = OLD_MODELS / path
        folder = OLD_MODELS / f"seed_{seed}"
        require(sha(file) == expected, f"Old model changed: {name}")
        outputs = read(folder / "complete.json")["outputs"]
        require(outputs[file.relative_to(folder).as_posix()] == expected, f"Old completion record differs: {name}")
        require(all(sha(folder / p) == h for p, h in outputs.items()), f"Old training artifact changed: {name}")
        result[name] = dict(seed=seed, path=file.relative_to(ROOT).as_posix(), sha256=expected)
    return result


def removed_originals(cohorts, groups):
    """Training originals that share a job-tool structure with a validation original."""
    used = {groups[r["instance_id"]] for r in cohorts["validation"]}
    return sorted(r["instance_id"] for r in cohorts["train"] if groups[r["instance_id"]] in used)


def check_removed(names):
    require(tuple(names) == REMOVED and sha_bytes("\n".join(names).encode()) == REMOVED_SHA256,
            "The computed list of removed originals differs from the plan")
    return list(names)


def structure_groups():
    return {r["instance_id"]: r["group_id"] for r in csv_rows(EXTERNAL / "structure_groups.csv") if r["source"] == "classical"}


def build(records, arrays):
    """Rebuild the state list in manifest order from the hashed cache."""
    State = students().State
    result = {}
    for split, items in records.items():
        features, costs, position, states = arrays[f"{split}_x"], arrays[f"{split}_q"], 0, []
        for item in items:
            end = position + len(item["remaining"])
            states.append(State(**item, q=costs[position:end], x=features[position:end]))
            position = end
        require(position == len(features) == len(costs), "Cached array sizes differ")
        result[split] = states
    return result


def load_full():
    metadata = read(CACHE / "metadata.json")
    require(sha(CACHE / "features-and-costs.npz") == metadata["arrays_sha256"], "Cached training arrays changed")
    with np.load(CACHE / "features-and-costs.npz", allow_pickle=False) as arrays:
        return build(metadata["records"], {k: arrays[k] for k in arrays.files})


def clean(full, removed=REMOVED):
    """Drop the removed training originals. Order and everything else stay as they are."""
    gone = set(removed)
    require(not gone & {s.instance for s in full["validation"]}, "A validation original is on the removal list")
    return dict(train=[s for s in full["train"] if s.instance not in gone], validation=list(full["validation"]))


def counts(splits, originals):
    result = {}
    for split, states in splits.items():
        result[split] = dict(originals=originals[split], labelled=len({s.instance for s in states}), states=len(states),
                             candidates=sum(len(s.q) for s in states))
    return result


def check_counts(splits, originals):
    found = counts(splits, originals)
    require(found == COUNTS, f"Clean counts differ from the plan: {found}")
    remaining = dict(sorted(Counter(len(s.q) for s in splits["train"]).items()))
    require(remaining == TRAIN_BY_REMAINING, f"Training states by remaining jobs differ: {remaining}")
    return dict(found, train_by_remaining={str(k): v for k, v in remaining.items()})


def check_order(splits, manifest):
    """The clean list must be the frozen manifest order with the removed originals left out."""
    for split, states in splits.items():
        expected = [(i["instance_id"], Path(i["path"]).stem) for i in manifest["splits"][split]
                    if split != "train" or i["instance_id"] not in REMOVED]
        require([(s.instance, s.key) for s in states] == expected, f"State order differs from the manifest: {split}")


def load_clean():
    cohorts = read(OLD_ROSTERS)["cohorts"]
    splits = clean(load_full(), check_removed(removed_originals(cohorts, structure_groups())))
    check_counts(splits, dict(train=len(cohorts["train"]) - len(REMOVED), validation=len(cohorts["validation"])))
    check_order(splits, read(MANIFEST))
    return splits


def check_state(state, names):
    require(len(state.remaining) == len(state.q) == len(state.x) and len(set(state.remaining)) == len(state.remaining)
            and state.pi in state.remaining, f"Candidates are incomplete: {state.key}")
    require(np.issubdtype(state.q.dtype, np.integer) and state.q.min() >= 1, f"Invalid teacher cost: {state.key}")
    require(state.x.shape[1] == len(names) == 31 and np.isfinite(state.x).all(), f"Invalid features: {state.key}")


def _check_labels(job):
    """Compare a slice of archived labels with the cache. Returns the number of labels checked."""
    split, start, stop = job
    names = list(students().FEATURE_NAMES)
    states, items = load_full()[split][start:stop], read(MANIFEST)["splits"][split][start:stop]
    with zipfile.ZipFile(ARCHIVES[split]) as archive:
        for state, item in zip(states, items, strict=True):
            data = archive.read(PREFIX + item["path"])
            require(sha_bytes(data) == item["sha256"], f"Label file changed: {item['path']}")
            row = json.loads(data)
            label, saved = row["label"], row["state"]
            require(row["instance_id"] == item["instance_id"] == state.instance and row["state_key"] == state.key
                    and Path(item["path"]).stem == state.key, f"Label identity differs: {item['path']}")
            require(label["status"] == "COMPLETE" and label["feature_names"] == names, f"Label schema differs: {state.key}")
            require(all(type(c["Q1"]) is int for c in label["Q1"]), f"Teacher cost is not an integer: {state.key}")
            n = int(saved["remaining_n"])
            require([c["job"] for c in label["Q1"]] == saved["remaining"] == state.remaining and n == len(state.remaining)
                    and saved["prefix"] == state.prefix and saved["PI_job"] == state.pi == label["PI_job"]
                    and sorted(saved["prefix"] + saved["remaining"]) == list(range(len(saved["prefix"]) + n)),
                    f"Label does not hold every legal candidate: {state.key}")
            require(np.array_equal(np.array([c["Q1"] for c in label["Q1"]], dtype=np.int64), state.q)
                    and np.array_equal(np.array(label["features"], dtype=np.float64), state.x),
                    f"Label differs from the cached arrays: {state.key}")
            check_state(state, names)
            require(all(math.isfinite(v) for v in state.x.flat), f"Feature is not finite: {state.key}")
    return stop - start


def check_labels(workers=6, size=4000):
    """All 44,635 labels, read from the archives without extracting them."""
    manifest = read(MANIFEST)["splits"]
    jobs = [(s, a, min(a + size, len(manifest[s]))) for s in manifest for a in range(0, len(manifest[s]), size)]
    for split, archive in ARCHIVES.items():
        with zipfile.ZipFile(archive) as z:
            names = z.namelist()
            require(sorted(names) == sorted(PREFIX + i["path"] for i in manifest[split]), f"Archive members differ: {split}")
    keys = [Path(i["path"]).stem for s in manifest for i in manifest[s]]
    require(len(set(keys)) == len(keys), "State keys repeat")
    with ProcessPoolExecutor(min(workers, os.cpu_count() or 1)) as pool:
        done = sum(pool.map(_check_labels, jobs))
    require(done == len(keys) == 44635, f"Wrong number of labels checked: {done}")
    missing = sum(not (MANIFEST.parent / "train" / n / "preprocess.json").is_file()
                  for n in {i["instance_id"] for i in manifest["train"]})
    return dict(labels_checked=done, archives={s: sha(p) for s, p in ARCHIVES.items()},
                training_snapshots_missing=missing,
                note="The preprocessing snapshots of the training originals are not in the repository, so their contents "
                     "could not be checked again. Labels were compared with the archives and the hashed cache.")


def roster_entries():
    """878 entries: 776 for training and 102 for validation, in the frozen order."""
    cohorts, index = read(OLD_ROSTERS)["cohorts"], rosters.classical_index()
    gone = set(check_removed(removed_originals(cohorts, structure_groups())))
    result = []
    for role in ("train", "validation"):
        for row in cohorts[role]:
            name = row["instance_id"]
            if role == "train" and name in gone:
                continue
            known = index[name]
            require(row["canonical_sha256"] == known["canonical_sha256"], f"Catalog differs from the old roster: {name}")
            result.append(dict({k: known[k] for k in ("instance_id", "canonical_sha256", "n_jobs", "n_tools", "capacity",
                                                      "group_id")}, role=role, cohort=row["family"]))
    return result


def check_roster(entries):
    """Exactly the clean roster of the plan. Old test cohorts and external data have no place in it."""
    expected = roster_entries()
    require(entries == expected, "The roster differs from the clean roster of the plan")
    roles = Counter(e["role"] for e in entries)
    require(roles == dict(train=776, validation=102), f"Wrong roster size: {dict(roles)}")
    shared = {e["group_id"] for e in entries if e["role"] == "train"} & {e["group_id"] for e in entries
                                                                         if e["role"] == "validation"}
    require(not shared, "Training and validation share a structure")
    retired = {r["instance_id"] for c in RETIRED for r in read(OLD_ROSTERS)["cohorts"][c]}
    require(not retired & {e["instance_id"] for e in entries}, "A retired test original is in the roster")
    return dict(roles)


def retired_overlap(splits):
    """How many clean originals share a structure with the retired test cohorts."""
    cohorts, groups = read(OLD_ROSTERS)["cohorts"], structure_groups()
    used = {groups[r["instance_id"]] for c in RETIRED for r in cohorts[c]}
    train = {r["instance_id"] for r in cohorts["train"] if r["instance_id"] not in REMOVED and groups[r["instance_id"]] in used}
    found = dict(train_originals=len(train), train_labelled=len({s.instance for s in splits["train"]} & train),
                 train_states=sum(s.instance in train for s in splits["train"]),
                 validation_originals=sum(groups[r["instance_id"]] in used for r in cohorts["validation"]))
    return dict(found, matches_plan=found == OVERLAP)


def fit_scaler(splits):
    """One scaler, from the clean training candidate rows only."""
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(students().flat(splits["train"])[0])
