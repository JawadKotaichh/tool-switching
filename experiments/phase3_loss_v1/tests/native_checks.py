"""A few short solver starts on a handmade fixture. Run through: preflight --suite phase3-native.

Five starts, each with a limit below 3 s. The agreed total for all executions of this file is 24 starts.
"""
import os
from pathlib import Path
import time
import unittest

from experiments.phase3_loss_v1 import native_adapter, protocol, trainer
from experiments.phase3_loss_v1.tests import support
from experiments.r2_r5_r8 import measure
from experiments.r2_r5_r8 import protocol as r5_protocol
from experiments.r2_r5_r8.common import router, sha
from experiments.r2_r5_r8.worker import NativeWorker


@unittest.skipUnless(os.environ.get("SSP_PHASE3_NATIVE"), "SSP_PHASE3_NATIVE is not set")
class NativeChecks(unittest.TestCase):
    def test_a_new_export_runs_with_2_gib(self):
        from experiments.phase3_loss_v1 import data
        rules = r5_protocol.for_tests(preprocessing_cap_seconds=1., final_caps=[dict(max_jobs=None, seconds=1.)],
                                      worker_memory_bytes=protocol.WORKER_MEMORY, short_stage_seconds=.02)
        worker = NativeWorker(protocol.WORKER, rules)
        safety, folder = r5_protocol.timing_safety(), support.temporary(self)
        config = router().source_config(rules["short_stage_seconds"], rules["hgs"])
        meter = measure.Meter(rules, worker, lambda e: e["fixture"], config, time.monotonic, safety.awake_seconds, safety.timing_fault)
        rows = support.splits(60, 20)
        scaler = data.fit_scaler(rows)
        instance = support.r5.make_instance(support.r5.HARD, 3)
        entry, best = dict(support.r5.make_entry(instance), fixture=instance), support.r5.optimum(support.r5.HARD, 3)
        models = [None]
        for family, lam in (("m1", None), ("m3", .5)):
            model, *_ = trainer.fit(rows, scaler, family, lam, 42, max_epochs=1)
            file = native_adapter.export(model, scaler, folder / family)
            models.append(dict(method="mlp", file=str(Path(file)), sha256=sha(file)))
        for i, model in enumerate(models):
            found = meter.direct(entry, dict(policy="x", threshold="always_pi"), model, folder / f"direct-{i}")
            self.assertEqual((found["proof"], found["objective"]), (True, best), found["status"])
            self.assertEqual(found["resources"]["memory_bytes"], 2147483648)
        snapshot = measure.snapshot_of(instance, support.r5.preprocessing(instance, seconds=.01), .01, config)
        for i, model in enumerate(models[1:]):
            found = meter.arm(entry, dict(algorithm="PI"), model, snapshot, folder / f"arm-{i}")
            self.assertEqual((found["status"], found["objective"], found["learned_used"]), ("PROVEN", best, True))


if __name__ == "__main__":
    unittest.main()
