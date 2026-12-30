import math
import unittest

from experiments.phase3_loss_v1 import coefficients, protocol
from experiments.phase3_loss_v1.tests.support import record

TABLE = {f: [dict(coefficient=c) for c in (.01, .1, 1., 10., 100.)] for f in ("m3", "m4")}
NAMES = ["a", "b", "c", "d", "e", "f", "g"]


def runs(change=None):
    result = {(f"{f}-s42-k{k}", n): [record(f"{f}-s42-k{k}", n, rep) for rep in (1, 2, 3)]
              for f in ("m3", "m4") for k in range(5) for n in NAMES}
    for (policy, name, rep), values in (change or {}).items():
        result[policy, name][rep - 1].update(values)
    return result


class CoefficientTests(unittest.TestCase):
    def test_scales_by_hand(self):
        s = coefficients.scales([[2, 4, 6], [5, 5], [1, 1, 4, 10]])
        o = (math.log(3) + 0 + math.log(2)) / 3
        a = (2 + 0 + 3) / 3
        r = (1 + 0 + 3) / 3
        for key, want in dict(O_bar=o, A_bar=a, R_bar=r, lambda_A0=o / a, lambda_R0=o / r).items():
            self.assertAlmostEqual(s[key], want, 14)
        for bad in ([], [[3, 3]], [[0, 1]]):
            with self.assertRaises(ValueError):
                coefficients.scales(bad)

    def test_five_fixed_factors(self):
        t = coefficients.trials(dict(lambda_A0=.5, lambda_R0=3.))
        self.assertEqual([x["coefficient"] for x in t["m3"]], [.01 * .5, .1 * .5, .5, 10 * .5, 100 * .5])
        self.assertEqual([x["coefficient"] for x in t["m4"]], [.01 * 3., .1 * 3., 3., 10 * 3., 100 * 3.])

    def test_proofs_come_before_time(self):
        change = {(f"m3-s42-k{k}", "a", 1): dict(proof=False, status="FINAL_TIME_LIMIT") for k in (0, 1, 2, 4)}
        change[("m3-s42-k3", "b", 1)] = dict(charged_seconds=900.)
        self.assertEqual(coefficients.choose(runs(change), NAMES, TABLE)["chosen"]["m3"], 3)

    def test_time_then_smaller_coefficient(self):
        found = coefficients.choose(runs({("m4-s42-k2", "a", 1): dict(charged_seconds=1 - 1e-12)}), NAMES, TABLE)
        self.assertEqual(found["chosen"], dict(m3=0, m4=2))
        self.assertTrue(found["families"]["m3"]["at_grid_edge"])

    def test_missing_and_duplicate_runs(self):
        missing = runs()
        missing["m3-s42-k4", "a"][2] = None
        found = coefficients.choose(missing, NAMES, TABLE)
        self.assertEqual((found["chosen"]["m3"], found["chosen"]["m4"]), (None, 0))
        with self.assertRaises(ValueError):
            coefficients.choose(runs({("m3-s42-k1", "a", 2): dict(rep=1)}), NAMES, TABLE)
        with self.assertRaises(ValueError):
            coefficients.choose(runs({("m3-s42-k1", "a", 2): dict(threshold=4)}), NAMES, TABLE)

    def test_preprocessing_failures(self):
        bad = dict(proof=False, status="NO_VERIFIED_PREPROCESS_INCUMBENT", charged_seconds=130.)
        found = coefficients.choose(runs({("m3-s42-k0", "a", 1): bad}), NAMES, TABLE)
        self.assertEqual((found["chosen"]["m3"], found["families"]["m3"]["trial_with_all_instances"]), (0, 1))
        self.assertEqual((found["instances_used"], list(found["affected_instances"])), (6, ["a"]))
        # The same instance is also left out for the other family.
        self.assertEqual(found["families"]["m4"]["scores"][0]["proofs"], 18)
        many = {("m4-s42-k0", n, 1): dict(proof=False, status="PREPROCESS_TIME_LIMIT") for n in NAMES[:6]}
        found = coefficients.choose(runs(many), NAMES, TABLE)
        self.assertEqual(found["chosen"], dict(m3=None, m4=None))
        five = {k: v for k, v in list(many.items())[:5]}
        self.assertEqual(coefficients.choose(runs(five), NAMES, TABLE)["chosen"], dict(m3=0, m4=0))

    def test_dominant_check_never_changes_the_choice(self):
        change = {("m3-s42-k2", "a", r): dict(charged_seconds=.1) for r in (1, 2, 3)}
        change.update({("m3-s42-k1", "b", 1): dict(charged_seconds=.9)})
        found = coefficients.choose(runs(change), NAMES, TABLE, dominant=["a", "b", "c"])["families"]["m3"]
        self.assertEqual(found["trial"], 2)
        self.assertEqual(found["dominant_instance_check"]["without_top_1"]["trial"], 1)
        self.assertTrue(found["dominant_instance_check"]["without_top_1"]["winner_changes"])

    def test_no_stage_2_fit_without_a_choice(self):
        self.assertEqual([f["id"] for f in protocol.fits(2, dict(m3=None, m4=1))],
                         ["m0-s43", "m1-s43", "m2-s43", "m4-s43", "m0-s44", "m1-s44", "m2-s44", "m4-s44"])
        with self.assertRaises(ValueError):
            protocol.fits(2)


if __name__ == "__main__":
    unittest.main()
