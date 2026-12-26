"""R2: freeze Hadj Salem et al. Set-III as classical SSP inputs and audit overlap.

Static work only. Nothing in this module can start a solver.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from . import graphs
from .common import (CATALOG, EXTERNAL, PI, ROOT, Blocked, canonical_bytes, csv_bytes, csv_rows, dumps, freeze,
                     inside, read, read_canonical, require, router, sha, sha_bytes)

CONVERTER_VERSION = "1.0.0"
FAMILY = "HadjSalem2025V3_SetIII"
ROLE = "external_final_test"
ID_PREFIX = "HadjSalem2025V3__SetIII__"
ARCHIVE_NAME = "Instances_SSP-NPM_Hadj Salem_Kramer_Robbes_2025.zip"
ARCHIVE_ROOT = "Instances_SSP-NPM_Hadj Salem_Kramer_Robbes_2025"
ARCHIVE_SHA256 = "001afb1eb910cef6ce81c36dfd16c76fb597cd7e33190db8eb0dd86f659f2f25"
ARCHIVE_BYTES = 990495
ARCHIVE_COUNTS = {"Set-I": 140, "Set-II": 160, "Set-III": 720}
DOWNLOAD_URL = ("https://data.mendeley.com/public-files/datasets/6vxr354dpk/files/"
                "e1e60626-26c1-43c1-bc09-3e3066270303/file_downloaded")
CATALOG_SHA256 = "365c6f1e76efa7628276a1db2480451cab4fd9a8c6638af7f19f4564dd8f7f84"
CATALOG_COUNT = 1730
CACHE = ROOT / "build/external-cache"  # ignored by git

SOURCE = {
    "schema_version": 1,
    "title": "Instances for the Job Sequencing and Tool Switching Problem with Non-identical Parallel Machines (SSP-NPM)",
    "authors": ["Khadija Alice Hadj Salem", "Arthur Kramer", "Alexis Robbes"],
    "repository": "Mendeley Data", "version": 3, "published": "2025-08-05", "doi": "10.17632/6vxr354dpk.3",
    "page_url": "https://data.mendeley.com/datasets/6vxr354dpk/3", "download_url": DOWNLOAD_URL,
    "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "archive_filename": ARCHIVE_NAME, "archive_sha256": ARCHIVE_SHA256, "archive_bytes": ARCHIVE_BYTES,
    "archive_csv_counts": ARCHIVE_COUNTS, "adopted_set": "Set-III", "converter_version": CONVERTER_VERSION,
    "paper": {"title": "Job sequencing and tool switching problem with non-identical parallel machines: "
                       "mathematical formulations and modeling improvements",
              "journal": "European Journal of Operational Research 330(2), 416-426 (2026)",
              "url": "https://doi.org/10.1016/j.ejor.2025.09.026"},
    "transformation": [
        "Read each Set-III file and transpose its tools-by-jobs matrix to jobs by tools.",
        "Set C to the smallest original machine capacity that fits every job.",
        "Drop machine assignment, processing times and switching times from the instance.",
        "Keep all jobs, tools, orderings and declared dimensions. Serialize as SSP1.",
        "The objective is the classical unweighted number of tool switches, not the source paper's makespan.",
    ],
}

COLUMNS = ["instance_id", "family", "role", "source_member", "source_member_sha256", "normalized_path",
           "canonical_sha256", "fingerprint", "requirements_sha256", "n_jobs", "n_tools", "machines",
           "original_capacities", "capacity", "max_job_size", "capacity_slack", "nominal_density_percent",
           "ones", "density", "used_tools", "structurally_trivial", "structure_signature", "group_id"]
GROUP_COLUMNS = ["instance_id", "source", "n_jobs", "n_tools", "capacity", "used_tools", "canonical_sha256",
                 "group_same_dimensions_and_capacity", "group_reduced_same_capacity", "group_id"]
MEMBER = re.compile(r"(\d\d)-(\d\d)-(\d\d)/(ins\d+_m=(\d+)_j=(\d+)_t=(\d+)_dens=([2-5])_var=\d+)\.csv")

EXPECTED = {
    "instances": 720, "distinct_reduced_structures": 720,
    "classical_overlap": {"exact_hash": 0, "same_dimensions_and_capacity": 0,
                          "reduced_same_capacity": 0, "reduced_ignoring_capacity": 0},
    "invalid_instances": 0, "empty_jobs": 0, "instances_with_unused_tools": 0,
    "all_job_feasible_machine_exists": 720, "all_machines_feasible": 218, "several_feasible_capacities": 259,
    "structurally_trivial": 7, "structurally_nontrivial": 713, "capacity_equals_largest_job": 543,
    "by_n": {str(n): 240 for n in (10, 15, 20)}, "by_m": {str(m): 240 for m in (10, 15, 20)},
    "by_n_m": {f"{n},{m}": 80 for n in (10, 15, 20) for m in (10, 15, 20)},
    "by_k_n_m": {f"{k},{n},{m}": 40 for k in (2, 3) for n in (10, 15, 20) for m in (10, 15, 20)},
    "by_k_n_m_density": {f"{k},{n},{m},{d}": 10 for k in (2, 3) for n in (10, 15, 20)
                         for m in (10, 15, 20) for d in (20, 30, 40, 50)},
    "by_density": {str(d): 180 for d in (20, 30, 40, 50)},
    "density_rounding": {"15x15 nominal 30: 68/225": 20, "15x15 nominal 50: 113/225": 20, "exact": 680},
    "capacity_frequency": {"3": 16, "4": 43, "5": 64, "6": 94, "7": 112, "8": 70, "9": 73, "10": 64, "11": 46,
                           "12": 36, "13": 37, "14": 30, "15": 16, "16": 10, "17": 2, "18": 2, "19": 4, "20": 1},
    "slack_frequency": {"0": 543, "1": 94, "2": 38, "3": 29, "4": 12, "5": 2, "6": 1, "7": 1},
}


def choose_capacity(capacities, largest_job):
    feasible = [c for c in capacities if c >= largest_job]
    require(feasible, "No original machine capacity fits every job")
    return min(feasible)


def _integers(cells, what, low, high=None):
    require(all(re.fullmatch(r"[0-9]+", cell) for cell in cells), f"Malformed {what}")
    values = [int(cell) for cell in cells]
    require(all(v >= low and (high is None or v <= high) for v in values), f"{what} out of range")
    return values


def parse_source(data):
    """Parse one source CSV. The matrix is returned as jobs by tools."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Source file is not UTF-8") from error
    rows = [line.split(";") for line in text.replace("\r\n", "\n").removesuffix("\n").split("\n")]
    require(len(rows) >= 3 and len(rows[0]) == 3, "Missing source header")
    k, n, m = _integers(rows[0], "header", 1)
    require(len(rows) == 3 + k + m, "Wrong number of source rows")
    require(len(rows[1]) == k and len(rows[2]) == k, "Wrong machine row length")
    capacities = _integers(rows[1], "capacities", 1, m)
    switching = _integers(rows[2], "switching times", 0)
    times = rows[3:3 + k]
    require(all(len(row) == n for row in times), "Wrong processing-time shape")
    for row in times:
        _integers([cell for cell in row if cell != "NA"], "processing times", 1)
    tools_by_jobs = rows[3 + k:]
    require(all(len(row) == n and set(row) <= {"0", "1"} for row in tools_by_jobs), "Wrong or nonbinary tool matrix")
    matrix = [[int(tools_by_jobs[t][j]) for t in range(m)] for j in range(n)]
    sizes = [sum(row) for row in matrix]
    require(all(sizes), "A job needs no tools")
    require(graphs.used_tools(matrix) == m, "A tool is never used")
    for capacity, row in zip(capacities, times):
        require(all((cell == "NA") == (size > capacity) for cell, size in zip(row, sizes)),
                "Machine eligibility does not match job sizes")
    return {"k": k, "n": n, "m": m, "capacities": capacities, "switching": switching, "matrix": matrix}


def convert(member, data):
    """Convert one Set-III member. Return its manifest row and canonical bytes."""
    prefix = f"{ARCHIVE_ROOT}/Set-III/"
    match = MEMBER.fullmatch(member.removeprefix(prefix)) if member.startswith(prefix) else None
    require(match is not None, f"Unexpected Set-III member: {member}")
    source = parse_source(data)
    k, n, m = source["k"], source["n"], source["m"]
    directory = tuple(int(v) for v in match.group(1, 2, 3))
    named = tuple(int(v) for v in match.group(5, 6, 7))
    require(directory == named == (k, n, m), f"Name and content disagree: {member}")
    require(k in (2, 3) and n in (10, 15, 20) and m in (10, 15, 20), f"Dimensions outside Set-III: {member}")
    matrix, tenths = source["matrix"], int(match.group(8))
    ones = sum(map(sum, matrix))
    require(ones == (2 * tenths * n * m + 10) // 20, f"Density differs from its nominal value: {member}")
    largest = max(map(sum, matrix))
    capacity = choose_capacity(source["capacities"], largest)
    content = canonical_bytes(n, m, capacity, matrix)
    require(read_canonical(content) == (n, m, capacity, matrix), f"Round trip failed: {member}")
    folder, stem = "-".join(match.group(1, 2, 3)), match.group(4)
    instance_id = f"{ID_PREFIX}{folder}__{stem}"
    identity = router().identity(dict(parent_id=instance_id, family=FAMILY, n=n, m=m, c=capacity,
                                      requirements=matrix))
    row = dict(instance_id=instance_id, family=FAMILY, role=ROLE, source_member=member,
               source_member_sha256=sha_bytes(data), normalized_path=f"normalized/{folder}/{stem}.ssp",
               canonical_sha256=sha_bytes(content), fingerprint=identity["fingerprint"],
               requirements_sha256=identity["requirements_sha256"], n_jobs=n, n_tools=m, machines=k,
               original_capacities=source["capacities"], capacity=capacity, max_job_size=largest,
               capacity_slack=capacity - largest, nominal_density_percent=10 * tenths, ones=ones,
               density=round(ones / (n * m), 12), used_tools=graphs.used_tools(matrix),
               structurally_trivial=capacity >= graphs.used_tools(matrix),
               structure_signature=graphs.signature(graphs.reduced(matrix)))
    return row, content, matrix


def check_member(info):
    name = info.filename
    path = PurePosixPath(name)
    require("\\" not in name and ":" not in name and "\0" not in name and not path.is_absolute()
            and not {"..", "."} & set(name.split("/")) and "//" not in name, f"Unsafe archive path: {name}")
    require(not stat.S_ISLNK(info.external_attr >> 16), f"Archive member is a link: {name}")


def read_archive(path, *, digest=ARCHIVE_SHA256, size=ARCHIVE_BYTES, counts=None):
    """Yield (member, bytes) for Set-III, in path order, after checking the whole archive."""
    path = Path(path)
    require(path.is_file(), f"Dataset archive not found: {path}", Blocked)
    require(path.stat().st_size == size and sha(path) == digest,
            "Archive is not the official V3 file. No other version is accepted.")
    try:
        with ZipFile(path) as bundle:
            infos = bundle.infolist()
            for info in infos:
                check_member(info)
            folded = [info.filename.casefold() for info in infos]
            require(len(set(folded)) == len(folded), "Archive has duplicate members")
            files = [info for info in infos if not info.is_dir() and not info.filename.startswith("__MACOSX/")]
            found = Counter()
            for info in files:
                parts = info.filename.split("/")
                require(parts[0] == ARCHIVE_ROOT and len(parts) == 4 and info.filename.endswith(".csv")
                        and parts[1] in ARCHIVE_COUNTS, f"Unexpected archive member: {info.filename}")
                found[parts[1]] += 1
            require(dict(found) == (counts or ARCHIVE_COUNTS), f"Unexpected archive counts: {dict(found)}")
            chosen = sorted(i.filename for i in files if i.filename.split("/")[1] == "Set-III")
            return [(name, bundle.read(name)) for name in chosen]
    except BadZipFile as error:
        raise ValueError(f"Damaged archive: {error}") from error


def classical_records(catalog=CATALOG, base=PI, *, digest=CATALOG_SHA256, count=CATALOG_COUNT):
    """Load and check every classical instance. The catalog is read, never changed."""
    require(sha(catalog) == digest, "Classical catalog differs from the audited revision")
    rows = csv_rows(catalog)
    require(len(rows) == count and len({row["instance_id"] for row in rows}) == count, "Classical catalog count differs")
    result = []
    for row in rows:
        path = inside(base, row["normalized_path"])
        data = path.read_bytes()
        require(sha_bytes(data) == row["canonical_sha256"], f"Classical file changed: {row['instance_id']}")
        n, m, c, matrix = read_canonical(data)
        require((n, m, c) == tuple(int(row[key]) for key in ("n_jobs", "n_tools", "capacity")),
                f"Classical dimensions differ: {row['instance_id']}")
        result.append(dict(instance_id=row["instance_id"], canonical_sha256=row["canonical_sha256"],
                           n=n, m=m, c=c, matrix=matrix))
    return result


def structure_rows(classical, external):
    """Exact groups at three levels.

    Two matrices match with unused tools kept exactly when their reduced forms match
    and their declared sizes agree. The finer levels therefore split the coarse group.
    """
    everything = [dict(r, source="classical") for r in classical] + [dict(r, source="external") for r in external]
    require(len({r["instance_id"] for r in everything}) == len(everything), "Instance ID collision")
    coarse = graphs.group([(r["instance_id"], r["matrix"]) for r in everything])
    fixed, full = {}, {}
    rows = []
    for r in sorted(everything, key=lambda r: r["instance_id"]):
        base = coarse[r["instance_id"]]
        rows.append(dict(
            instance_id=r["instance_id"], source=r["source"], n_jobs=r["n"], n_tools=r["m"], capacity=r["c"],
            used_tools=graphs.used_tools(r["matrix"]), canonical_sha256=r["canonical_sha256"],
            group_same_dimensions_and_capacity=full.setdefault((base, r["n"], r["m"], r["c"]), r["instance_id"]),
            group_reduced_same_capacity=fixed.setdefault((base, r["c"]), r["instance_id"]), group_id=base))
    return rows


def audit(manifest, groups):
    def tally(*keys):
        return {",".join(map(str, key)): value for key, value in sorted(
            Counter(tuple(r[k] for k in keys) for r in manifest).items())}

    def overlap(column):
        old = {g[column] for g in groups if g["source"] == "classical"}
        return sum(g[column] in old for g in groups if g["source"] == "external")

    old_hashes = {g["canonical_sha256"] for g in groups if g["source"] == "classical"}
    fits = [[c for c in r["original_capacities"] if c >= r["max_job_size"]] for r in manifest]
    exact = [r for r in manifest if 100 * r["ones"] == r["nominal_density_percent"] * r["n_jobs"] * r["n_tools"]]
    rounded = Counter((r["n_jobs"], r["n_tools"], r["nominal_density_percent"], r["ones"])
                      for r in manifest if r not in exact)
    return {
        "instances": len(manifest), "distinct_reduced_structures": len({r["group_id"] for r in manifest}),
        "classical_overlap": {
            "exact_hash": sum(r["canonical_sha256"] in old_hashes for r in manifest),
            "same_dimensions_and_capacity": overlap("group_same_dimensions_and_capacity"),
            "reduced_same_capacity": overlap("group_reduced_same_capacity"),
            "reduced_ignoring_capacity": overlap("group_id")},
        "invalid_instances": 0,  # parse_source and convert reject the whole run on any invalid file
        "empty_jobs": 0, "instances_with_unused_tools": sum(r["used_tools"] != r["n_tools"] for r in manifest),
        "all_job_feasible_machine_exists": sum(bool(f) for f in fits),
        "all_machines_feasible": sum(len(f) == r["machines"] for f, r in zip(fits, manifest)),
        "several_feasible_capacities": sum(len(set(f)) > 1 for f in fits),
        "structurally_trivial": sum(r["structurally_trivial"] for r in manifest),
        "structurally_nontrivial": sum(not r["structurally_trivial"] for r in manifest),
        "capacity_equals_largest_job": sum(r["capacity_slack"] == 0 for r in manifest),
        "by_n": tally("n_jobs"), "by_m": tally("n_tools"), "by_n_m": tally("n_jobs", "n_tools"),
        "by_k_n_m": tally("machines", "n_jobs", "n_tools"),
        "by_k_n_m_density": tally("machines", "n_jobs", "n_tools", "nominal_density_percent"),
        "by_density": tally("nominal_density_percent"),
        "density_rounding": {"exact": len(exact), **{f"{n}x{m} nominal {d}: {ones}/{n * m}": count
                                                     for (n, m, d, ones), count in sorted(rounded.items())}},
        "capacity_frequency": tally("capacity"), "slack_frequency": tally("capacity_slack"),
    }


def bundle(manifest, contents, matrices, classical):
    """Build every frozen file in memory. The result depends only on the inputs."""
    external = [dict(instance_id=r["instance_id"], canonical_sha256=r["canonical_sha256"], n=r["n_jobs"],
                     m=r["n_tools"], c=r["capacity"], matrix=matrices[r["instance_id"]]) for r in manifest]
    groups = structure_rows(classical, external)
    group_of = {g["instance_id"]: g["group_id"] for g in groups}
    manifest = [{**r, "group_id": group_of[r["instance_id"]]} for r in manifest]
    counts = audit(manifest, groups)
    wrong = sorted(key for key in EXPECTED if counts[key] != EXPECTED[key])
    require(not wrong and counts.keys() == EXPECTED.keys(),
            "Audit counts differ from the agreed values: " + "; ".join(f"{k}: {counts[k]}" for k in wrong))
    sizes = Counter(g["group_id"] for g in groups if g["source"] == "classical")
    files = {
        "source.json": dumps(SOURCE),
        "manifest.json": dumps({"schema_version": 1, "dataset": FAMILY, "role": ROLE, "instances": manifest}),
        "manifest.csv": csv_bytes(COLUMNS, [{**r, "original_capacities": ";".join(map(str, r["original_capacities"])),
                                             "structurally_trivial": str(r["structurally_trivial"]).lower()}
                                            for r in manifest]),
        "structure_groups.csv": csv_bytes(GROUP_COLUMNS, groups),
        "audit.json": dumps({
            "schema_version": 1, "status": "pass", "solver_used": False, "counts": counts, "expected": EXPECTED,
            "classical_catalog": {"path": "PI-B&B/data/catalog.csv", "sha256": CATALOG_SHA256,
                                  "instances": len(classical), "structure_groups": len(sizes),
                                  "groups_with_several_instances": sum(v > 1 for v in sizes.values())},
            "report_subsets": {"all": len(manifest), "nontrivial": counts["structurally_nontrivial"]},
            "method": "Weisfeiler-Lehman buckets, then exact side-preserving isomorphism with a checked bijection"}),
    }
    files["manifest.sha256"] = "".join(f"{sha_bytes(files[name])}  {name}\n" for name in sorted(files)).encode()
    for r in manifest:
        files[r["normalized_path"]] = contents[r["instance_id"]]
    return files


def unique(manifest):
    for key in ("instance_id", "normalized_path", "source_member"):
        values = [r[key].casefold() for r in manifest]
        require(len(set(values)) == len(values), f"Collision in {key}")


def prepare(archive, root=EXTERNAL):
    """Convert the verified archive, audit it and freeze the result."""
    manifest, contents, matrices = [], {}, {}
    for member, data in read_archive(archive):
        row, content, matrix = convert(member, data)
        manifest.append(row)
        contents[row["instance_id"]], matrices[row["instance_id"]] = content, matrix
    unique(manifest)
    files = bundle(manifest, contents, matrices, classical_records())
    # Compare everything first, so a mismatch never leaves a half-updated dataset.
    for name, content in files.items():
        path = Path(root) / name
        require(not path.exists() or path.read_bytes() == content, f"Refusing to overwrite a different file: {path}")
    written = sum(freeze(Path(root) / name, content) for name, content in files.items())
    no_strays(root, files)
    return {"instances": len(manifest), "files": len(files), "written": written}


def no_strays(root, files):
    present = {p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file()}
    require(present - {"README.md"} == set(files), "Dataset folder has missing or unexpected files")


def load_manifest(root=EXTERNAL):
    """Read the frozen manifest after checking its checksum file."""
    root = Path(root)
    require((root / "manifest.sha256").is_file(), "The external dataset is not frozen yet", Blocked)
    names = set()
    for line in (root / "manifest.sha256").read_text(encoding="ascii").splitlines():
        value, name = line.split("  ", 1)
        require(sha(inside(root, name)) == value, f"Frozen dataset file changed: {name}")
        names.add(name)
    require({"manifest.json", "manifest.csv", "source.json", "structure_groups.csv"} <= names,
            "Checksum file is incomplete")
    require(read(root / "source.json") == SOURCE, "Dataset source metadata differs")
    return read(root / "manifest.json")["instances"]


def verify(root=EXTERNAL):
    """Rebuild every derived file from the normalized inputs and compare bytes."""
    root = Path(root)
    stored = load_manifest(root)
    unique(stored)
    manifest, contents, matrices = [], {}, {}
    for old in stored:
        data = inside(root, old["normalized_path"]).read_bytes()
        n, m, c, matrix = read_canonical(data)
        identity = router().identity(dict(parent_id=old["instance_id"], family=FAMILY, n=n, m=m, c=c,
                                          requirements=matrix))
        largest, used = max(map(sum, matrix)), graphs.used_tools(matrix)
        derived = dict(family=FAMILY, role=ROLE, canonical_sha256=sha_bytes(data), n_jobs=n, n_tools=m, capacity=c,
                       fingerprint=identity["fingerprint"], requirements_sha256=identity["requirements_sha256"],
                       max_job_size=largest, capacity_slack=c - largest, ones=sum(map(sum, matrix)),
                       density=round(sum(map(sum, matrix)) / (n * m), 12), used_tools=used,
                       structurally_trivial=c >= used, structure_signature=graphs.signature(graphs.reduced(matrix)))
        require(all(old[key] == value for key, value in derived.items())
                and choose_capacity(old["original_capacities"], largest) == c,
                f"Manifest row differs from its file: {old['instance_id']}")
        manifest.append({key: value for key, value in old.items() if key != "group_id"})
        contents[old["instance_id"]], matrices[old["instance_id"]] = data, matrix
    files = bundle(manifest, contents, matrices, classical_records())
    for name, content in files.items():
        require((root / name).read_bytes() == content, f"Frozen dataset file differs from its audit: {name}")
    no_strays(root, files)
    return {"instances": len(manifest), "files": len(files), "classical": CATALOG_COUNT}


def cache_archive(archive):
    """Keep the verified download in the ignored build folder."""
    require(Path(archive).is_file(), f"Dataset archive not found: {archive}", Blocked)
    require(sha(archive) == ARCHIVE_SHA256, "Archive is not the official V3 file. No other version is accepted.")
    target = CACHE / ARCHIVE_NAME
    if Path(archive).resolve() != target.resolve() and not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive, target)
    require(sha(target) == ARCHIVE_SHA256, "Cached archive differs from the official file")
    return target


def download(opener=urlopen):
    """Fetch the official file once. Any other content is refused."""
    target = CACHE / ARCHIVE_NAME
    if not target.exists():
        try:
            with opener(DOWNLOAD_URL, timeout=60) as response:
                data = response.read(ARCHIVE_BYTES + 1)
        except OSError as error:
            raise Blocked(f"Official download failed ({error}). Download the file by hand and use --archive.") from error
        require(len(data) == ARCHIVE_BYTES and sha_bytes(data) == ARCHIVE_SHA256,
                "Download is not the official V3 file")
        freeze(target, data)
    return target
