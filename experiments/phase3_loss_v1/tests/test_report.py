import unittest
from unittest.mock import patch

from experiments.phase3_loss_v1 import metrics, protocol, report
from experiments.phase3_loss_v1.protocol import save
from experiments.phase3_loss_v1.tests import support

NAMES = ["i1", "i2", "i3", "i4"]


def run(policy, name, rep, seconds, routing):
    return dict(support.record(policy, name, rep, charged=seconds, threshold=routing), wall_seconds=seconds, attempt=1, route="PI", preprocess_seconds=.1,
                final_seconds=seconds - .2, other_seconds=.1, objective=3, UB=3, LB=3, resources=dict(peak_rss_bytes=5_000_000),
                metrics=dict(nodes=10, feature_seconds=.1, inference_seconds=.1, model_load_seconds=.1, scored_decisions=3))


def fake(stages):
    order, cells = [], {}
    for stage in stages:
        for k, (policy, routing) in enumerate(protocol.configurations(stage, FakeAll(), dict(m3=0, m4=1))):
            config = f"{policy}@{routing}"
            order.append(dict(config=config, policy=policy, routing=routing, stage=stage))
            for j, n in enumerate(NAMES):
                cells[config, n] = [run(policy, n, rep, 1. + j * j + .01 * k, routing) for rep in (1, 2, 3)]
    evidence = {s: type("E", (), dict(plan=dict(items=[0] * 9), complete=True, index=dict(campaign_id="c"), sha256="0", state=type("S", (), dict(
        qualified=[0] * (4590 if s == 1 else 9486), rejected={}, exhausted=set()))()))() for s in stages}
    return lambda root: (cells, order, NAMES, evidence)


class FakeAll:
    def __contains__(self, name):
        return True


class ReportTests(unittest.TestCase):
    def make(self, stages=(), fits=()):
        root = support.temporary(self)
        if stages:
            save(root / "coefficient_trials.json", {f: [dict(coefficient=.1 * k + .1) for k in range(5)] for f in ("m3", "m4")})
            save(root / "selection.json", dict(chosen=dict(m3=0, m4=1), affected_instances={}, families={f: dict(
                trial=t, coefficient=.1, trial_with_all_instances=t, at_grid_edge=t == 0, reason="", dominant_instance_check={}) for f, t in (("m3", 0), ("m4", 1))}))
            with patch.object(metrics, "collect", fake(stages)):
                metrics.write_timing(root)
        for name in fits:
            save(root / f"models/{name}/attempt-1/result.json", dict(id=name, status="COMPLETE", best_epoch=1, epochs=11, training_seconds=1., best_validation_loss=1.,
                                                                     gradient_norm_mean=1., gradient_norm_max=2., warnings=[], outputs={}, reason=None))
        report.write(root)
        return root, (root / report.REPORT).read_text(encoding="utf-8")

    def check(self, text):
        for number in range(1, 13):
            self.assertIn(f"\n## {number}. ", text)
        planned = protocol.fits(1) + protocol.fits(2, dict(m3=0, m4=0))
        self.assertEqual(len(planned), 23)
        for f in planned:
            self.assertIn(f"`{f['id']}`", text)
        for stage in (1, 2):
            for policy, routing in protocol.planned_configurations(stage):
                if stage == 1 or not policy.startswith(("m3-s42", "m4-s42")):
                    self.assertIn(f"{policy}@{routing}`", text)

    def test_nothing_ran(self):
        with patch("builtins.print"):
            root, text = self.make()
        self.check(text)
        self.assertIn("Status: **BLOCKED**", text)
        self.assertTrue((root / "artifact_manifest.json").exists())

    def test_partial(self):
        with patch("builtins.print"):
            _, text = self.make((1,), ["m0-s42", "m1-s42"])
        self.check(text)
        self.assertIn("Status: **PARTIAL**", text)
        self.assertIn("NOT_STARTED", text)
        self.assertIn("the three seeds are not all complete", text)

    def test_full(self):
        fits = [f["id"] for f in protocol.fits(1) + protocol.fits(2, dict(m3=0, m4=0))]
        with patch("builtins.print"):
            root, text = self.make((1, 2), fits)
        self.check(text)
        self.assertIn("Fits complete: 23 of 23", text)
        self.assertIn("14,076 of 14,076", text)
        self.assertIn("Status: **PARTIAL**", text)  # complete runs without a passed verification are not COMPLETE
        self.assertEqual(len(list((root / "summary/plots").glob("*.png"))), 3)
        self.assertIn("slower than M0 at all three seeds", text)
        self.assertIn("5 MB of the 2,048 MB", text)

    def test_offline_numbers(self):
        rows = [support.state([5, 3, 9], key="a"), support.state([4, 4, 8], key="b", pi=2), support.state([2, 6], key="c", pi=1)]
        import numpy as np
        scores = np.array([0., 0., 9., 1., 1., 0., 3., 1.])
        found, chances = metrics.score_rows(rows, "validation", scores)
        self.assertEqual([r["chosen_job"] for r in found], [2, 0, 0])  # tie at b: PI is not among the best, so the smallest job wins
        self.assertEqual([r["D"] for r in found], [4, -4, -4])
        self.assertAlmostEqual(found[1]["optimal_probability"], 2 * np.exp(1) / (2 * np.exp(1) + 1))
        self.assertEqual(len(chances), 8)
        s = metrics.offline_summary(found)
        self.assertEqual((s["sum_absolute_regret"], s["gross_savings"], s["gross_losses"], s["net_savings"], s["largest_loss"], s["worst_1_percent_loss_share"]), (6, 8, 4, 4, 4, 1.))
        self.assertAlmostEqual(s["regret_reduction_vs_pi_percent"], 40.)
        classical, none = metrics.score_rows(rows, "validation")
        self.assertEqual(([r["D"] for r in classical], classical[0]["optimal_probability"], none), ([0, 0, 0], None, None))


if __name__ == "__main__":
    unittest.main()
