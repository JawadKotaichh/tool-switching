import math
import unittest

import numpy as np
import torch

from experiments.phase3_loss_v1 import data, losses
from experiments.phase3_loss_v1.tests import support


def tables(costs, size=None):
    size = size or len(costs)
    valid = np.arange(size) < len(costs)
    best, a, r = np.zeros(size, bool), np.zeros(size), np.zeros(size)
    best[:len(costs)] = np.array(costs) == min(costs)
    a[:len(costs)], r[:len(costs)] = losses.regrets(np.array(costs))
    return [torch.from_numpy(v)[None] for v in (valid, best, a, r)]


def score_of(p, size=None, fill=0.):
    z = np.full(size or len(p), fill)
    z[:len(p)] = np.log(p)
    return torch.tensor(z[None], dtype=torch.float64, requires_grad=True)


class LossTests(unittest.TestCase):
    def test_worked_example(self):
        o, a, r = (v.item() for v in losses.components(score_of([.5, .25, .25]), *tables([100, 110, 1000])))
        self.assertAlmostEqual(o, -math.log(.5), 14)
        self.assertAlmostEqual(a, 227.5, 11)
        self.assertAlmostEqual(r, 2.275, 13)

    def test_moving_probability_between_bad_jobs(self):
        first = [v.item() for v in losses.components(score_of([.5, .4, .1]), *tables([100, 110, 1000]))]
        second = [v.item() for v in losses.components(score_of([.5, .1, .4]), *tables([100, 110, 1000]))]
        self.assertAlmostEqual(first[0], second[0], 14)
        self.assertGreater(second[1], first[1] + 200)
        self.assertGreater(second[2], first[2] + 2)

    def test_m0_equals_the_old_formula(self):
        rows = support.splits()["train"]
        size = max(len(s.q) for s in rows)
        x, valid, best, a, r = losses.tensors(rows, data.fit_scaler(dict(train=rows)), size)
        score = torch.randn(len(rows), size, dtype=torch.float64)
        old = (score.masked_fill(~valid, -torch.inf).logsumexp(1) - score.masked_fill(~best, -torch.inf).logsumexp(1)).mean()
        self.assertEqual(losses.per_state("m0", None, score, valid, best, a, r).mean().item(), old.item())

    def test_combined_losses_and_coefficients(self):
        z, t = score_of([.2, .5, .3]), tables([3, 4, 9])
        o, a, r = (v.item() for v in losses.components(z, *t))
        for family, lam, want in (("m1", None, a), ("m2", None, r), ("m3", .25, o + .25 * a), ("m4", 2., o + 2 * r)):
            self.assertAlmostEqual(losses.per_state(family, lam, z, *t).item(), want, 13)
        for family, lam in (("m0", 1.), ("m1", 1.), ("m3", None), ("m3", float("nan")), ("m4", 0.), ("m5", None)):
            with self.assertRaises(ValueError):
                losses.per_state(family, lam, z, *t)

    def test_padding_adds_nothing_and_gets_no_gradient(self):
        for family, lam in (("m0", None), ("m1", None), ("m2", None), ("m3", .5), ("m4", .5)):
            short = losses.per_state(family, lam, score_of([.2, .5, .3]), *tables([3, 4, 9]))
            z = score_of([.2, .5, .3], size=6, fill=700.)
            long = losses.per_state(family, lam, z, *tables([3, 4, 9], 6))
            self.assertAlmostEqual(short.item(), long.item(), 13)
            long.sum().backward()
            self.assertTrue(torch.isfinite(z.grad).all())
            self.assertEqual(z.grad[0, 3:].abs().sum().item(), 0.)

    def test_ties_single_candidate_and_equal_costs(self):
        o, a, _ = losses.components(score_of([.3, .3, .4]), *tables([5, 5, 8]))
        self.assertAlmostEqual(o.item(), -math.log(.6), 14)
        self.assertAlmostEqual(a.item(), 1.2, 14)
        for costs, p in (([7], [1.]), ([4, 4, 4], [.7, .2, .1])):
            for family, lam in (("m0", None), ("m1", None), ("m2", None), ("m3", .5), ("m4", .5)):
                z = score_of(p, size=5)
                value = losses.per_state(family, lam, z, *tables(costs, 5))
                value.sum().backward()
                self.assertEqual((value.item(), z.grad.abs().sum().item()), (0., 0.))

    def test_large_and_bad_costs(self):
        big = 2**53 + 3
        absolute, _ = losses.regrets(np.array([2**53 + 1, big], dtype=np.int64))
        self.assertEqual(absolute.tolist(), [0., 2.])
        self.assertTrue(math.isfinite(losses.components(score_of([.5, .5]), *tables([1, 10**15]))[1].item()))
        for bad in (np.array([0, 1]), np.array([-1, 4]), np.array([1., 2.]), np.array([], dtype=int), np.array([np.nan])):
            with self.assertRaises(ValueError):
                losses.regrets(bad)

    def test_gradients_against_finite_differences(self):
        for family, lam in (("m0", None), ("m1", None), ("m2", None), ("m3", .37), ("m4", 1.9)):
            t = tables([3, 9, 3, 20], 6)
            z = torch.tensor([[.3, -.7, 1.1, .2, 0., 0.]], dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda v: losses.per_state(family, lam, v, *t), (z,), eps=1e-6, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
