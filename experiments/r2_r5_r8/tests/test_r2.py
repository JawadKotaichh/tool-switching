"""R2: conversion, exact structure comparison, archive checks and holdout guards."""
import io
import itertools
import random
import unittest
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from experiments.r2_r5_r8 import external, graphs, rosters
from experiments.r2_r5_r8.common import (CATALOG, EXTERNAL, RESULTS, Blocked, canonical_bytes, csv_rows, read,
                                         read_canonical, sha, sha_bytes)
from experiments.r2_r5_r8.tests import support

NAME = "Set-III/02-10-15/ins1_m=2_j=10_t=15_dens=2_var=0.csv"


def source(capacities=(4, 3), *, dense=(4, 2, 3, 3, 3, 3, 3, 3, 3, 3)):
    """A 10-job, 15-tool file with 30 ones: exactly 20 percent."""
    n, m = 10, 15
    matrix = [[0] * m for _ in range(n)]
    tool = 0
    for job, size in enumerate(dense):
        for _ in range(size):
            matrix[job][tool % m] = 1
            tool += 1
    times = [["NA" if sum(row) > c else str(5 + j) for j, row in enumerate(matrix)] for c in capacities]
    rows = [[str(len(capacities)), str(n), str(m)], list(map(str, capacities)), ["2"] * len(capacities), *times,
            *[[str(matrix[j][t]) for j in range(n)] for t in range(m)]]
    return "\n".join(";".join(row) for row in rows) + "\n", matrix


def tiny(capacities, matrix, eligible=None):
    n, m = len(matrix), len(matrix[0])
    times = eligible or [["NA" if sum(row) > c else "1" for row in matrix] for c in capacities]
    rows = [[len(capacities), n, m], capacities, [1] * len(capacities), *times,
            *[[matrix[j][t] for j in range(n)] for t in range(m)]]
    return "\n".join(";".join(map(str, row)) for row in rows).encode()


class ParseTests(unittest.TestCase):
    matrix = [[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 0, 0], [0, 0, 0, 0, 0, 0, 1, 1]]

    def test_non_square_transpose_and_unsorted_capacities(self):
        parsed = external.parse_source(tiny([8, 3, 5], self.matrix))
        self.assertEqual((parsed["n"], parsed["m"]), (3, 8))
        self.assertEqual(parsed["matrix"], self.matrix)
        self.assertEqual(external.choose_capacity(parsed["capacities"], 4), 5)

    def test_no_feasible_capacity(self):
        with self.assertRaisesRegex(ValueError, "No original machine"):
            external.choose_capacity([3, 2], 4)

    def test_bom_and_crlf_give_the_same_instance(self):
        plain = tiny([8, 3, 5], self.matrix)
        self.assertEqual(external.parse_source(b"\xef\xbb\xbf" + plain.replace(b"\n", b"\r\n")),
                         external.parse_source(plain))

    def test_malformed_sources(self):
        good = tiny([8, 3, 5], self.matrix).decode()
        lines = good.split("\n")
        cases = {
            "nonbinary": good[:-1] + "2", "short row": good[:-2], "extra row": good + "\n1;0;0",
            "text capacity": good.replace("8;3;5", "8;x;5"), "signed": good.replace("8;3;5", "8;+3;5"),
            "zero capacity": good.replace("8;3;5", "8;0;5"), "large capacity": good.replace("8;3;5", "9;3;5"),
            "decimal": good.replace("8;3;5", "8;3.0;5"), "spaces": good.replace("8;3;5", "8; 3;5"),
            "zero time": "\n".join([*lines[:3], "0;1;1", *lines[4:]]), "header": "3;3\n" + good.split("\n", 1)[1]}
        for name, text in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                external.parse_source(text.encode())
        with self.assertRaises(ValueError):
            external.parse_source(b"\xff\xfe")

    def test_machine_eligibility_must_match_job_sizes(self):
        with self.assertRaisesRegex(ValueError, "eligibility"):
            external.parse_source(tiny([8, 3, 5], self.matrix, [[1, 1, 1], [1, 1, 1], [1, 1, 1]]))

    def test_empty_job_and_unused_tool(self):
        for matrix in ([[1, 1], [0, 0]], [[1, 0], [1, 0]]):
            with self.subTest(matrix), self.assertRaises(ValueError):
                external.parse_source(tiny([2], matrix, [["1", "1"]]))


class ConvertTests(unittest.TestCase):
    member = f"{external.ARCHIVE_ROOT}/{NAME}"

    def test_row_and_canonical_bytes(self):
        text, matrix = source()
        row, content, parsed = external.convert(self.member, text.encode())
        self.assertEqual(parsed, matrix)
        self.assertEqual(content, canonical_bytes(10, 15, 4, matrix))
        self.assertEqual(read_canonical(content), (10, 15, 4, matrix))
        self.assertEqual(row["canonical_sha256"], sha_bytes(content))
        self.assertEqual(row["source_member_sha256"], sha_bytes(text.encode()))
        self.assertEqual(row["instance_id"], "HadjSalem2025V3__SetIII__02-10-15__ins1_m=2_j=10_t=15_dens=2_var=0")
        self.assertEqual((row["role"], row["capacity"], row["capacity_slack"], row["ones"], row["machines"]),
                         ("external_final_test", 4, 0, 30, 2))

    def test_name_set_and_density_must_agree(self):
        data = source()[0].encode()
        for old, new in (("Set-III", "Set-II"), ("02-10-15", "02-15-10"), ("_j=10", "_j=15"), ("dens=2", "dens=3"),
                         (".csv", ".txt"), ("ins1", "../ins1")):
            with self.subTest(new), self.assertRaises(ValueError):
                external.convert(self.member.replace(old, new), data)

    def test_half_ones_round_up(self):
        # 15 x 15 at 30 percent is 67.5 ones, stored as 68 in the source files.
        self.assertEqual((2 * 3 * 15 * 15 + 10) // 20, 68)
        self.assertEqual((2 * 5 * 15 * 15 + 10) // 20, 113)


class ArchiveTests(unittest.TestCase):
    def build(self, names, *, link=None):
        path = support.temporary(self) / "a.zip"
        with ZipFile(path, "w") as bundle:
            for name in names:
                info = ZipInfo(name)
                if name == link:
                    info.external_attr = 0o120777 << 16
                bundle.writestr(info, b"x")
        return path

    def read(self, path, counts):
        return external.read_archive(path, digest=sha(path), size=path.stat().st_size, counts=counts)

    def test_only_set_three_is_returned(self):
        root = external.ARCHIVE_ROOT
        path = self.build([f"{root}/Set-I/a/x.csv", f"{root}/Set-III/a/z.csv", f"{root}/Set-III/a/y.csv",
                           "__MACOSX/._x"])
        self.assertEqual([n for n, _ in self.read(path, {"Set-I": 1, "Set-III": 2})],
                         [f"{root}/Set-III/a/y.csv", f"{root}/Set-III/a/z.csv"])

    def test_wrong_hash_size_or_missing_file(self):
        path = self.build(["x"])
        with self.assertRaisesRegex(ValueError, "official V3"):
            external.read_archive(path)
        with self.assertRaisesRegex(ValueError, "official V3"):
            external.read_archive(path, digest=sha(path), size=1)
        with self.assertRaises(Blocked):
            external.read_archive(path.with_name("missing.zip"))

    def test_unsafe_members(self):
        good = f"{external.ARCHIVE_ROOT}/Set-III/a/x.csv"
        cases = {"traversal": [f"{external.ARCHIVE_ROOT}/Set-III/../x.csv"], "absolute": ["/etc/x.csv"],
                 "drive": ["C:/x.csv"], "case duplicate": [good, good.replace("x.csv", "X.csv")],
                 "wrong set": [good.replace("Set-III", "Set-IV")], "wrong count": [good, good.replace("x.csv", "y.csv")]}
        for name, members in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.read(self.build(members), {"Set-III": 1})
        with self.assertRaisesRegex(ValueError, "link"):
            self.read(self.build([good], link=good), {"Set-III": 1})

    def test_download_accepts_only_the_official_bytes(self):
        with patch.object(external, "CACHE", support.temporary(self)):
            with self.assertRaisesRegex(ValueError, "official V3"):
                external.download(lambda url, timeout: io.BytesIO(b"not it"))

            def refused(url, timeout):
                raise OSError("403")
            with self.assertRaises(Blocked):
                external.download(refused)


def brute_force(first, second):
    """Exhaustive oracle for tiny matrices."""
    jobs, tools = len(first), len(first[0])
    if (jobs, tools) != (len(second), len(second[0])):
        return False
    return any(all(first[j][t] == second[p[j]][q[t]] for j in range(jobs) for t in range(tools))
               for p in itertools.permutations(range(jobs)) for q in itertools.permutations(range(tools)))


def shuffled(matrix, generator):
    rows, columns = list(range(len(matrix))), list(range(len(matrix[0])))
    generator.shuffle(rows)
    generator.shuffle(columns)
    return [[matrix[j][t] for t in columns] for j in rows]


def cycles(*lengths):
    """Jobs and tools joined in separate rings. All degrees are two."""
    size, start = sum(lengths), 0
    matrix = [[0] * size for _ in range(size)]
    for length in lengths:
        for i in range(length):
            matrix[start + i][start + i] = matrix[start + i][start + (i + 1) % length] = 1
        start += length
    return matrix


class GraphTests(unittest.TestCase):
    def test_permuted_ids_match(self):
        generator = random.Random(1)
        for _ in range(20):
            matrix = [[int(generator.random() < .4) for _ in range(9)] for _ in range(7)]
            other = shuffled(matrix, generator)
            self.assertEqual(graphs.signature(matrix), graphs.signature(other))
            jobs, tools = graphs.isomorphism(matrix, other)
            self.assertTrue(all(matrix[j][t] == other[jobs[j]][tools[t]] for j in range(7) for t in range(9)))

    def test_equal_signature_is_not_enough(self):
        one, two = cycles(6), cycles(3, 3)
        self.assertEqual(graphs.signature(one), graphs.signature(two))
        self.assertIsNone(graphs.isomorphism(one, two))
        self.assertEqual(graphs.group([("a", one), ("b", two), ("c", cycles(3, 3))]), {"a": "a", "b": "b", "c": "b"})

    def test_matches_exhaustive_oracle(self):
        generator = random.Random(2)
        seen = set()
        for _ in range(150):
            first = [[generator.randint(0, 1) for _ in range(4)] for _ in range(3)]
            second = shuffled(first, generator)
            if generator.random() < .6:
                j, t = generator.randrange(3), generator.randrange(4)
                second[j][t] ^= 1
                j, t = generator.randrange(3), generator.randrange(4)
                second[j][t] ^= 1
            expected = brute_force(first, second)
            seen.add(expected)
            self.assertEqual(graphs.isomorphism(first, second) is not None, expected)
        self.assertEqual(seen, {True, False})

    def test_sides_cannot_be_swapped(self):
        star = [[1, 1], [1, 0], [0, 0]]
        square = [[1, 1, 1], [1, 0, 0], [0, 0, 0]]
        self.assertIsNone(graphs.isomorphism(star, [list(c) for c in zip(*star)]))
        self.assertIsNone(graphs.isomorphism(square, [list(c) for c in zip(*square)]))
        self.assertNotEqual(graphs.signature(square), graphs.signature([list(c) for c in zip(*square)]))

    def test_unused_tools_and_capacity_modes(self):
        small, padded = [[1, 1], [0, 1]], [[0, 1, 1], [0, 0, 1]]
        self.assertTrue(graphs.same_structure((small, 2), (padded, 2)))
        self.assertTrue(graphs.same_structure((small, 2), (padded, 3)))
        self.assertFalse(graphs.same_structure((small, 2), (padded, 3), capacity=True))
        self.assertFalse(graphs.same_structure((small, 2), (padded, 2), dimensions=True))
        self.assertEqual(graphs.reduced(padded), small)


class FrozenDatasetTests(unittest.TestCase):
    """Static checks on the real public files. No solver is involved."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = external.load_manifest()

    def test_agreed_counts_and_roles(self):
        counts = read(EXTERNAL / "audit.json")["counts"]
        self.assertEqual((counts["instances"], counts["structurally_trivial"], counts["structurally_nontrivial"]),
                         (720, 7, 713))
        self.assertEqual(set(counts["classical_overlap"].values()), {0})
        self.assertEqual({r["role"] for r in self.manifest}, {"external_final_test"})
        self.assertEqual(sum(r["structurally_trivial"] for r in self.manifest), 7)
        self.assertEqual(sum(r["capacity"] == r["max_job_size"] for r in self.manifest), 543)
        self.assertEqual(len({r["canonical_sha256"] for r in self.manifest}), 720)
        self.assertEqual(len(csv_rows(EXTERNAL / "structure_groups.csv")), 2450)

    def test_rebuild_from_the_official_archive_is_byte_identical(self):
        archive = external.CACHE / external.ARCHIVE_NAME
        if not archive.is_file():
            self.skipTest("Official archive is not in the local cache")
        root = support.temporary(self) / "copy"
        self.assertEqual(external.prepare(archive, root)["written"], 726)
        self.assertEqual(external.prepare(archive, root)["written"], 0)
        for path in root.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (EXTERNAL / path.relative_to(root)).read_bytes())
        target = root / self.manifest[0]["normalized_path"]
        original = target.read_bytes()
        target.write_bytes(original + b"\n")
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            external.prepare(archive, root)
        with self.assertRaises(ValueError):
            external.verify(root)
        target.write_bytes(original)
        (root / "manifest.json").write_bytes((root / "manifest.json").read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed"):
            external.load_manifest(root)

    def test_full_verification(self):
        self.assertEqual(external.verify()["instances"], 720)

    def test_no_external_solver_output_or_release_exists(self):
        self.assertFalse((RESULTS / "campaigns").exists())
        self.assertFalse([p for p in RESULTS.rglob("*") if "release" in p.name or "authorization" in p.name])

    def test_classical_catalog_has_no_external_rows(self):
        self.assertFalse([r for r in csv_rows(CATALOG) if "HadjSalem" in r["instance_id"]])


class GuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = rosters.classical_index()
        cls.guard = rosters.ExternalGuard.frozen()
        cls.external = cls.guard.buckets[next(iter(cls.guard.buckets))][0]
        by_group = {}
        for row in cls.index.values():
            by_group.setdefault(row["group_id"], []).append(row)
        cls.single = [rows[0] for rows in by_group.values() if len(rows) == 1][:4]
        cls.pair = next(rows for rows in by_group.values() if len(rows) > 1)

    def check(self, entries, **changes):
        return rosters.validate_classical(support.roster(entries, **changes), self.index, self.guard, allow_test=True)

    def test_valid_fixture_roster(self):
        entries = [support.catalog_entry(r, role) for r, role in zip(self.single, rosters.CLASSICAL_ROLES)]
        checked = self.check(entries)
        self.assertEqual([e["role"] for e in checked], list(rosters.CLASSICAL_ROLES))
        rosters.check_contents(checked, self.guard, "a test roster")

    def test_same_structure_in_two_roles(self):
        first, second = self.pair[:2]
        self.assertEqual(len(self.check([support.catalog_entry(first, "train"), support.catalog_entry(second, "train")])), 2)
        with self.assertRaisesRegex(ValueError, "Same (file|structure) in two roles"):
            self.check([support.catalog_entry(first, "train"), support.catalog_entry(second, "validation")])

    def test_wrong_entries(self):
        good = support.catalog_entry(self.single[0], "validation")
        cases = {"hash": dict(good, canonical_sha256="0" * 64), "size": dict(good, n_jobs=good["n_jobs"] + 1),
                 "group": dict(good, group_id="other"), "role": dict(good, role="holdout"),
                 "unknown": dict(good, instance_id="nobody"), "extra field": dict(good, note="x"),
                 "external role": dict(good, role="external_final_test")}
        for name, entry in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.check([entry])
        with self.assertRaisesRegex(ValueError, "twice"):
            self.check([good, good])
        with self.assertRaises(Blocked):
            self.check([good], approval={})
        with self.assertRaisesRegex(ValueError, "test-only"):
            rosters.validate_classical(support.roster([good]), self.index, self.guard)
        with self.assertRaises(Blocked):
            rosters.load_classical("no-such-roster.json")

    def test_external_data_is_refused_under_any_disguise(self):
        row, reject = self.external, self.guard.reject
        matrix = self.guard.load_matrix(row)
        disguised = shuffled([[*r, 0] for r in matrix], random.Random(3))
        for name, values in {
                "id": dict(instance_id=row["instance_id"]), "case": dict(instance_id=row["instance_id"].upper()),
                "prefix": dict(instance_id="HadjSalem2025V3__SetIII__new"),
                "hash": dict(instance_id="Crama__x", hashes=(row["canonical_sha256"],)),
                "group": dict(instance_id="Crama__x", group_id=row["group_id"]),
                "role": dict(instance_id="Crama__x", role="external_final_test"),
                "structure": dict(instance_id="Crama__x", hashes=("0" * 64,), matrix=disguised)}.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "cannot be used"):
                reject("threshold selection", **values)
        reject("threshold selection", instance_id="Crama__x", matrix=[[1, 0], [1, 1]])

    def test_spoofed_roster_entry(self):
        entry = dict(support.catalog_entry(self.single[0], "validation"),
                     canonical_sha256=self.external["canonical_sha256"])
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            self.check([entry])


if __name__ == "__main__":
    unittest.main()
