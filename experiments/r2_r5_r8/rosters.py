"""Role checks for classical rosters, and the guard that keeps external data out."""
from __future__ import annotations

from pathlib import Path

from . import external, graphs
from .common import CATALOG, EXTERNAL, PI, ROOT, Blocked, csv_rows, inside, read, read_canonical, require, sha, sha_bytes

CLASSICAL_FINAL = "classical_final_test"
CLASSICAL_ROLES = ("train", "validation", "development", CLASSICAL_FINAL)
FINAL_ROLES = (CLASSICAL_FINAL, external.ROLE)
ENTRY_FIELDS = {"instance_id", "canonical_sha256", "n_jobs", "n_tools", "capacity", "role", "group_id", "cohort"}


class ExternalGuard:
    """Refuse external data by ID, by file hash and by exact structure."""

    def __init__(self, manifest, load_matrix):
        self.ids = {r["instance_id"].casefold() for r in manifest}
        self.hashes = {r[key] for r in manifest for key in ("canonical_sha256", "fingerprint", "requirements_sha256",
                                                            "source_member_sha256")}
        self.groups = {r["group_id"] for r in manifest}
        self.buckets = {}
        for r in manifest:
            self.buckets.setdefault(r["structure_signature"], []).append(r)
        self.load_matrix = load_matrix

    @classmethod
    def frozen(cls, root=EXTERNAL):
        return cls(external.load_manifest(root),
                   lambda row: read_canonical(inside(root, row["normalized_path"]).read_bytes())[3])

    def reject(self, purpose, *, instance_id=None, hashes=(), group_id=None, matrix=None, role=None):
        message = f"External final-test data cannot be used for {purpose}: {instance_id}"
        name = (instance_id or "").casefold()
        require(role != external.ROLE and name not in self.ids and not name.startswith(external.ID_PREFIX.casefold())
                and not self.hashes & set(hashes) and group_id not in self.groups, message)
        if matrix is not None:
            small = graphs.reduced(matrix)
            for row in self.buckets.get(graphs.signature(small), ()):
                require(graphs.isomorphism(graphs.reduced(self.load_matrix(row)), small) is None, message)


def classical_index():
    """Catalog rows by ID, with the frozen structure groups. Reads no solver result."""
    require(sha(CATALOG) == external.CATALOG_SHA256, "Classical catalog differs from the audited revision")
    external.load_manifest()  # checks the hash of structure_groups.csv too
    groups = {r["instance_id"]: r["group_id"] for r in csv_rows(EXTERNAL / "structure_groups.csv")
              if r["source"] == "classical"}
    return {r["instance_id"]: dict(
        instance_id=r["instance_id"], canonical_sha256=r["canonical_sha256"], n_jobs=int(r["n_jobs"]),
        n_tools=int(r["n_tools"]), capacity=int(r["capacity"]), group_id=groups[r["instance_id"]],
        path=(PI / r["normalized_path"]).relative_to(ROOT).as_posix()) for r in csv_rows(CATALOG)}


def validate_classical(document, index, guard, *, allow_test=False):
    """Return checked roster entries. Any doubt stops the run; nothing is repaired."""
    require(isinstance(document, dict) and document.get("schema_version") == 1
            and document.get("kind") == "classical_partition", "Not a classical partition manifest")
    require(document.get("test_only", False) is False or allow_test, "A test-only roster cannot be used here")
    approval = document.get("approval") or {}
    require(all(isinstance(approval.get(key), str) and approval[key].strip()
                for key in ("approved_by", "approved_on", "statement")), "The roster has no recorded approval", Blocked)
    entries = document.get("instances")
    require(isinstance(entries, list) and entries, "The roster is empty")
    ids, hashes, roles = set(), {}, {}
    result = []
    for entry in entries:
        require(isinstance(entry, dict) and set(entry) == ENTRY_FIELDS, "Roster entry has wrong fields")
        name = entry["instance_id"]
        guard.reject("a classical roster", instance_id=name, hashes=(entry["canonical_sha256"],),
                     group_id=entry["group_id"], role=entry["role"])
        require(entry["role"] in CLASSICAL_ROLES, f"Unknown role for {name}: {entry['role']}")
        require(name in index, f"Instance is not in the classical catalog: {name}")
        require(name not in ids, f"Instance appears twice: {name}")
        ids.add(name)
        original = index[name]
        require(all(entry[key] == original[key] for key in ("canonical_sha256", "n_jobs", "n_tools", "capacity",
                                                            "group_id")), f"Roster entry differs from the catalog: {name}")
        for seen, key, what in ((hashes, entry["canonical_sha256"], "file"), (roles, original["group_id"], "structure")):
            other = seen.setdefault(key, (entry["role"], name))
            require(other[0] == entry["role"], f"Same {what} in two roles: {other[1]} ({other[0]}) and "
                                              f"{name} ({entry['role']})")
        result.append({**entry, "path": original["path"]})
    return result


def load_classical(path, *, index=None, guard=None, allow_test=False):
    require(Path(path).is_file(), f"Corrected classical roster not available: {path}", Blocked)
    return validate_classical(read(path), index or classical_index(), guard or ExternalGuard.frozen(),
                              allow_test=allow_test)


def external_entries(root=EXTERNAL):
    base = Path(root).relative_to(ROOT).as_posix()
    return [dict(instance_id=r["instance_id"], canonical_sha256=r["canonical_sha256"], n_jobs=r["n_jobs"],
                 n_tools=r["n_tools"], capacity=r["capacity"], role=r["role"], group_id=r["group_id"],
                 cohort=external.FAMILY, structurally_trivial=r["structurally_trivial"],
                 path=f"{base}/{r['normalized_path']}") for r in external.load_manifest(root)]


def check_contents(entries, guard, purpose):
    """Static check that development inputs are not disguised external data."""
    for entry in entries:
        data = inside(ROOT, entry["path"]).read_bytes()
        require(sha_bytes(data) == entry["canonical_sha256"], f"Instance file changed: {entry['instance_id']}")
        guard.reject(purpose, instance_id=entry["instance_id"], hashes=(entry["canonical_sha256"],),
                     group_id=entry["group_id"], matrix=read_canonical(data)[3], role=entry["role"])
