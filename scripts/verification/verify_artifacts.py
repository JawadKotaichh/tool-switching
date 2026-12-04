"""Verify preserved source files, benchmark inputs, model outputs and archived data."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "results/deployment_aware_pi_v1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def verify_sources():
    rows = csv_rows(ROOT / "provenance/SOURCE_FILE_MANIFEST.csv")
    for row in rows:
        path = ROOT / row["destination"]
        require(sha(path) == row["sha256"], f"Source digest differs: {path}")
    sums = (ROOT / "provenance/SHA256SUMS.txt").read_text().splitlines()
    for line in sums:
        digest, name = line.split("  ", 1)
        require(sha(ROOT / name) == digest, f"Package checksum differs: {name}")
    print(f"{len(rows)} source and evidence file digests and {len(sums)} package checksums match")


def verify_models():
    for method in ("mlp", "xgboost"):
        for seed in (42, 43, 44):
            folder = STUDY / f"models/deployment_aware/{method}/seed_{seed}"
            manifest = read(folder / "complete.json")
            require(all(sha(folder / name) == digest for name, digest in manifest["outputs"].items()),
                    f"Model output changed: {folder}")
            inputs = read(folder / "inputs.json")
            require(inputs["dataset_sha256"] == sha(STUDY / "dataset/deployment_aware_optimized/manifest.json")
                    and inputs["trainer_sha256"] == sha(ROOT / "PI-B&B/scripts/run_pi_depth1_students_v1.py")
                    and inputs["wrapper_sha256"] == sha(STUDY / "train.py"), f"Training input hash: {folder}")
    audit = read(STUDY / "manifests/audit-v1.json")
    for version, entry in audit["historical_models"].items():
        for method, model in entry["models"].items():
            for filename, digest in model["artifacts"].items():
                path = ROOT / entry["path"] / "models" / filename
                require(sha(path) == digest, f"Historical {method} artifact changed: {version}/{filename}")
    print("Six deployment fits and both sets of historical MLP/XGBoost artifacts match")


def verify_archives(destination):
    entries = csv_rows(ROOT / "data/ARCHIVE_CONTENTS.csv")
    by_archive = {}
    for row in entries:
        by_archive.setdefault(row["archive"], []).append(row)
    label_manifest = read(STUDY / "dataset/deployment_aware_optimized/manifest.json")["splits"]
    prefix = STUDY.relative_to(ROOT).as_posix()
    expected_labels = {f"{prefix}/{item['path']}": item["sha256"]
                       for split in label_manifest.values() for item in split}
    accepted = set()
    for archive, records in by_archive.items():
        with ZipFile(ROOT / archive) as bundle:
            require(len(bundle.infolist()) == len(records)
                    and set(bundle.namelist()) == {row["member"] for row in records}, f"Archive index: {archive}")
            for row in records:
                name = row["member"]
                member = PurePosixPath(name)
                require(not member.is_absolute() and ".." not in member.parts and ":" not in name and "\\" not in name,
                        f"Unsafe archive member: {name}")
                obj = bundle.read(name)
                digest = hashlib.sha256(obj).hexdigest()
                require(len(obj) == int(row["bytes"]) and digest == row["sha256"], f"Archive integrity: {name}")
                if archive.startswith("data/archives/deployment-"):
                    require(expected_labels.get(name) == digest and name not in accepted, f"Label index: {name}")
                    data = json.loads(obj)
                    remaining = data["state"]["remaining"]
                    require(data["label"]["status"] == "COMPLETE" and
                            [item["job"] for item in data["label"]["Q1"]] == remaining
                            and data["state_key"] == member.stem, f"Label completeness: {name}")
                    accepted.add(name)
                if destination:
                    path = destination.joinpath(*member.parts)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.exists():
                        require(sha(path) == digest, f"Existing file differs: {path}")
                    else:
                        path.write_bytes(obj)
    require(accepted == expected_labels.keys(), "Some manifest labels are missing")
    print(f"{len(entries)} archive members verified, including {len(accepted)} selected deployment vectors")


def verify_catalog():
    catalog = csv_rows(ROOT / "PI-B&B/data/catalog.csv")
    require(len({r["instance_id"] for r in catalog}) == len(catalog), "Duplicate catalog ID")
    for row in catalog:
        require(sha(ROOT / "PI-B&B" / row["normalized_path"]) == row["canonical_sha256"], row["instance_id"])
    dataset = STUDY / "dataset/deployment_aware_optimized"
    metadata = read(dataset / "verified-training-input/metadata.json")
    require(sha(dataset / "verified-training-input/features-and-costs.npz") == metadata["arrays_sha256"]
            and sha(dataset / "manifest.json") == metadata["identity"]["manifest_sha256"], "Materialization mismatch")
    print(f"{len(catalog)} normalized benchmarks and the materialized feature/cost arrays verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract-to", type=Path, help="Restore indexed evidence under a separate existing or new folder")
    args = parser.parse_args()
    if args.extract_to:
        target = args.extract_to.resolve()
        if target == ROOT or ROOT in target.parents:
            sys.exit("Choose an extraction directory outside the checkout")
    verify_sources()
    verify_models()
    verify_catalog()
    verify_archives(args.extract_to.resolve() if args.extract_to else None)
