from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import torch

from experiments.phase3_loss_v1 import campaign, data, protocol, trainer
from experiments.phase3_loss_v1.protocol import Clock, save
from experiments.phase3_loss_v1.tests import support


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.use_deterministic_algorithms(True)
        cls.rows = support.splits()
        cls.scaler = data.fit_scaler(cls.rows)

    def test_m0_is_the_old_trainer_bit_for_bit(self):
        old = data.students()
        with patch.object(old, "SEED", 43), patch("builtins.print"):
            trainer.set_seeds(43)
            model, log, best = old.train_mlp(self.rows, self.scaler, torch)
        mine, history, epoch, _ = trainer.fit(self.rows, self.scaler, "m0", None, 43)
        self.assertEqual(best, epoch)
        self.assertEqual(trainer.weights_sha(model.state_dict()), trainer.weights_sha(mine.state_dict()))
        self.assertEqual([r["validation_loss"] for r in log], [r["validation_loss"] for r in history])
        self.assertEqual([r["train_loss"] for r in log], [r["train_loss"] for r in history])

    def test_same_start_and_order_for_every_loss(self):
        found = {}
        for family, lam in (("m0", None), ("m1", None), ("m2", None), ("m3", .1), ("m4", .1)):
            _, log, _, info = trainer.fit(self.rows, self.scaler, family, lam, 42, max_epochs=2)
            found[family] = info
            self.assertTrue(all(r[k] is not None for r in log for k in ("train_O", "validation_A", "validation_R", "gradient_norm_mean", "gradient_norm_max")))
        self.assertEqual(len({(i["initial_weights_sha256"], i["first_order_sha256"]) for i in found.values()}), 1)
        other = trainer.fit(self.rows, self.scaler, "m0", None, 44, max_epochs=1)[3]
        self.assertNotEqual(other, found["m0"])

    def test_checkpoint_and_patience(self):
        from experiments.phase3_loss_v1 import losses
        real, calls = losses.per_state, []

        def fixed(*args):
            value = real(*args)
            if torch.is_grad_enabled():
                return value
            calls.append(1)
            return value * 0 + [3., 2., 2., 5.][min(len(calls), 4) - 1]
        with patch.object(losses, "per_state", fixed):
            _, log, best, _ = trainer.fit(self.rows, self.scaler, "m1", None, 42)
        self.assertEqual((best, len(log)), (2, 12))  # the tie at epoch 3 keeps epoch 2; ten epochs without a gain stop it

    def test_nonfinite_values_and_the_time_limit(self):
        from experiments.phase3_loss_v1 import losses
        with patch.object(losses, "per_state", lambda f, c, score, *t: score.sum(1) * float("nan")):
            with self.assertRaisesRegex(trainer.FitFailed, "NONFINITE"):
                trainer.fit(self.rows, self.scaler, "m1", None, 42)
        with self.assertRaisesRegex(trainer.FitFailed, "TIME_LIMIT"):
            trainer.fit(self.rows, self.scaler, "m0", None, 42, deadline=0)


class CampaignTests(unittest.TestCase):
    def test_ids_seeds_and_limits(self):
        first, second = protocol.fits(1), protocol.fits(2, dict(m3=2, m4=4))
        self.assertEqual((len(first), len(second)), (13, 10))
        self.assertEqual([f["order"] for f in first + second], list(range(1, 24)))
        self.assertEqual({f["seed"] for f in first}, {42})
        self.assertEqual({f["seed"] for f in second}, {43, 44})
        self.assertEqual([f["id"] for f in first][3:5] + [second[0]["id"], second[-1]["id"]], ["m3-s42-k0", "m3-s42-k1", "m0-s43", "m4-s44"])
        self.assertTrue(all(f["id"] == f["id"].lower() for f in first + second))

    def start(self, behave):
        root = support.temporary(self)
        plan = dict(fits=[dict(id=n, order=i, family="m0", seed=42) for i, n in enumerate(("a", "b", "c"), 1)])
        save(root / "fits/stage1.json", plan)
        calls = []

        def launch(root, plan_path, name, folder):
            calls.append(name)
            return behave(name, folder, len(calls))
        with patch.object(campaign, "check_fit_plan", lambda *a: plan), patch.object(campaign, "same_start", lambda *a: None), patch("builtins.print"):
            yield root, calls, lambda **k: campaign.train(root, 1, start=launch, **k)

    @staticmethod
    def done(folder, status="COMPLETE", reason=None):
        save(folder / "result.json", dict(id=folder.parent.name, status=status, reason=reason, outputs={}))
        return 0 if status == "COMPLETE" else 2

    def test_failures_are_final_and_interruptions_run_once_more(self):
        def behave(name, folder, number):
            if name == "a":
                return self.done(folder, "FAILED", "NONFINITE")
            if name == "b" and folder.name == "attempt-1":
                return 1  # killed: no result file
            return self.done(folder)
        for root, calls, run in self.start(behave):
            run()
            self.assertEqual(calls, ["a", "b", "b", "c"])
            run()
            self.assertEqual(len(calls), 4)
            self.assertEqual([campaign.fit_state(root, n)["status"] for n in "abc"], ["FAILED", "COMPLETE", "COMPLETE"])
            self.assertTrue((root / "models/b/attempt-1/started.json").exists())

    def test_only_one_repeat_after_an_interruption(self):
        for root, calls, run in self.start(lambda name, folder, number: 1 if name == "a" else self.done(folder)):
            with self.assertRaises(protocol.Blocked):
                run()
            self.assertEqual(calls, ["a", "a", "b", "c"])

    def test_timeout_is_a_failure(self):
        def behave(name, folder, number):
            if name == "a":
                raise subprocess.TimeoutExpired("x", 1)
            return self.done(folder)
        for root, calls, run in self.start(behave):
            run()
            self.assertEqual((campaign.fit_state(root, "a")["reason"], calls), ("TIME_LIMIT", ["a", "b", "c"]))

    def test_no_fit_after_the_budget(self):
        for root, calls, run in self.start(lambda name, folder, number: self.done(folder)):
            clock = Clock(root).start()
            with patch.object(Clock, "allows", lambda self, seconds: False):
                with self.assertRaises(protocol.Blocked):
                    run(clock=clock)
            self.assertEqual(calls, [])

    def test_export_check_must_pass(self):
        from experiments.phase3_loss_v1 import native_adapter
        with patch.object(native_adapter, "PAPER", Path("missing")):
            with self.assertRaisesRegex(ValueError, "not built"):
                native_adapter.check_export("x", {}, None, None)


if __name__ == "__main__":
    unittest.main()
