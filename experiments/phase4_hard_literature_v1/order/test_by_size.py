"""Mocked checks of the changed order. No production instance is solved here."""
import json
import unittest

from experiments.phase4_hard_literature_v1 import manifest, run
from experiments.phase4_hard_literature_v1.order import by_size
from experiments.phase4_hard_literature_v1.tests.support import HARD, Study, entry


class Order(unittest.TestCase):
    def study(self):
        study = Study(self, 4)
        for index in (2, 3):  # two smaller instances at the end of the original order
            study.entries[index], study.instances[f"fixture-{index}"] = entry(index, HARD[:-1])
        return study

    def continue_with(self, study):
        original, run.Campaign = run.Campaign, by_size.BySize
        try:
            return study.campaign("two").run()
        finally:
            run.Campaign = original

    def solved(self, study):
        lines = [json.loads(x) for x in (study.root / "campaign/events.jsonl").read_text(encoding="utf-8").splitlines()]
        return [(x["instance"], x["config"]) for x in lines if x["event"] == "RUNNING"]

    def test_small_first_and_nothing_repeated(self):
        study = self.study()
        first = study.campaign("one")
        first.instance(study.entries[0])                                  # finished
        pre = first.preprocess(study.entries[1])                          # half finished
        first.arm(study.entries[1], "C2", 1, pre)
        before = self.solved(study)
        kept = {p: p.read_bytes() for p in (study.root / "instances").rglob("*") if p.is_file()}
        self.assertEqual(self.continue_with(study), run.COMPLETE)
        after = self.solved(study)[len(before):]
        self.assertEqual(list(dict.fromkeys(i for i, _ in after)), ["fixture-2", "fixture-3", "fixture-1"])
        self.assertEqual(len(set(before + after)), len(before + after))
        self.assertEqual(len(before + after), 4 * 7)
        self.assertTrue(all(p.read_bytes() == data for p, data in kept.items()))

    def test_configuration_order_inside_an_instance_is_unchanged(self):
        study = self.study()
        self.continue_with(study)
        for e in study.entries:
            got = [c for i, c in self.solved(study) if i == e["instance_id"]]
            self.assertEqual(got, ["preprocess", *manifest.arm_order(e["roster_index"])])

    def test_real_roster(self):
        entries = manifest.roster()
        got = by_size.ordered("no-such-folder", entries)
        self.assertEqual(sorted(e["roster_index"] for e in got), list(range(130)))
        self.assertEqual([e["n"] for e in got], [20] * 40 + [25] * 10 + [30] * 80)


if __name__ == "__main__":
    unittest.main()
