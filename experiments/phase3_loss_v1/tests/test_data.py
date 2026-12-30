import copy
import unittest
from unittest.mock import patch

import numpy as np

from experiments.phase3_loss_v1 import data, protocol
from experiments.phase3_loss_v1.tests import support


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries = data.roster_entries()
        cls.cohorts = protocol.read(protocol.OLD_ROSTERS)["cohorts"]
        cls.groups = data.structure_groups()

    def test_wrong_hash(self):
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            data.check_frozen({"manifests/audit-v1.json": "0" * 64})
        with patch.object(data, "HISTORICAL", {"hist42": (42, protocol.HISTORICAL["hist42"][1], "0" * 64)}):
            with self.assertRaisesRegex(ValueError, "Old model changed"):
                data.check_historical()

    def test_the_24_removed_originals(self):
        names = data.removed_originals(self.cohorts, self.groups)
        self.assertEqual(data.check_removed(names), list(protocol.REMOVED))
        for wrong in (names[:-1], names + ["Yanasse__Tabela1__L1-1"], names[::-1]):
            with self.assertRaises(ValueError):
                data.check_removed(wrong)

    def test_roster_content(self):
        self.assertEqual(data.check_roster(self.entries), dict(train=776, validation=102))
        moved = copy.deepcopy(self.entries)
        moved[0]["role"] = "validation"
        for wrong in (self.entries[1:], self.entries[::-1], moved):
            with self.assertRaises(ValueError):
                data.check_roster(wrong)

    def test_r5_refuses_overlap_and_external_data(self):
        from experiments.r2_r5_r8 import rosters
        index, guard = rosters.classical_index(), rosters.ExternalGuard.frozen()

        def check(entries):
            return rosters.validate_classical(support.r5.roster(entries), index, guard, allow_test=True)
        self.assertEqual(len(check(self.entries)), 878)
        original = index[protocol.REMOVED[0]]
        overlap = dict({k: original[k] for k in ("instance_id", "canonical_sha256", "n_jobs", "n_tools", "capacity", "group_id")}, role="train", cohort="Catanzaro")
        with self.assertRaisesRegex(ValueError, "Same structure in two roles"):
            check(self.entries + [overlap])
        outside = next(iter(guard.ids))
        with self.assertRaises(ValueError):
            check(self.entries + [dict(overlap, instance_id=outside)])
        with self.assertRaisesRegex(ValueError, "no recorded approval"):
            rosters.validate_classical(dict(support.r5.roster(self.entries), approval={}), index, guard, allow_test=True)

    def test_old_test_cohorts_are_refused(self):
        known = {e["instance_id"] for e in self.entries}
        for cohort in protocol.RETIRED:
            for row in self.cohorts[cohort]:
                self.assertNotIn(row["instance_id"], known)
        extra = dict(self.entries[0], instance_id=self.cohorts["frozen_e11"][0]["instance_id"])
        with patch.object(data, "roster_entries", lambda: self.entries + [extra]):
            with self.assertRaises(ValueError):
                data.check_roster(self.entries + [extra])

    def test_wrong_counts_and_order(self):
        rows = support.splits(20, 5)
        with self.assertRaisesRegex(ValueError, "counts differ"):
            data.check_counts(rows, dict(train=776, validation=102))
        manifest = dict(splits={s: [dict(instance_id=r.instance, path=f"x/{r.key}.json") for r in v] for s, v in rows.items()})
        data.check_order(rows, manifest)
        with self.assertRaisesRegex(ValueError, "order"):
            data.check_order(dict(rows, train=rows["train"][::-1]), manifest)

    def test_cleaning_keeps_everything_else(self):
        rows = support.splits(21, 5)
        kept = data.clean(rows, ["t3"])
        self.assertEqual([s.key for s in kept["train"]], [s.key for s in rows["train"] if s.instance != "t3"])
        self.assertEqual(kept["validation"], rows["validation"])
        with self.assertRaises(ValueError):
            data.clean(rows, ["v1"])

    def test_bad_states(self):
        names = list(data.students().FEATURE_NAMES)
        good = support.state([3, 4])
        data.check_state(good, names)
        bad = [support.state([0, 4]), support.state([3, 4], pi=9), support.state([3, 4], x=np.full((2, 31), np.nan)), support.state([3, 4], features=30)]
        short = support.state([3, 4])
        short.remaining = [0]
        for state in bad + [short]:
            with self.assertRaises(ValueError):
                data.check_state(state, names)

    def test_scaler_uses_training_rows_only(self):
        rows = support.splits(30, 9)
        scaler = data.fit_scaler(rows)
        x = np.concatenate([s.x for s in rows["train"]])
        np.testing.assert_allclose(scaler.mean_, x.mean(0), atol=1e-14)
        self.assertEqual(int(scaler.n_samples_seen_), len(x))

    def test_old_folders_are_never_written(self):
        for bad in (protocol.STUDY, protocol.ROOT, protocol.ROOT / "results", protocol.ROOT / "experiments/r2_r5_r8"):
            with self.assertRaises(ValueError):
                protocol.check_root(bad)
        self.assertEqual(protocol.check_root(protocol.RESULTS), protocol.RESULTS.resolve())


if __name__ == "__main__":
    unittest.main()
