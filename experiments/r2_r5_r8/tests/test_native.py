"""Bounded checks of the built worker on tiny handmade fixtures.

Set SSP_R2_R5_R8_TEST_WORKER to the built worker. The checks start at most 24 processes,
each limited to 3 seconds, with test-only limits. They measure nothing for reporting.
"""
import os
from pathlib import Path
import unittest

from experiments.r2_r5_r8 import measure, protocol
from experiments.r2_r5_r8.common import STUDY, read_canonical, router, sha
from experiments.r2_r5_r8.tests import support
from experiments.r2_r5_r8.worker import NativeWorker

WORKER = os.environ.get("SSP_R2_R5_R8_TEST_WORKER")
MAX_PROCESSES = 24
MODEL_SHA256 = {"mlp": "ca6d1b8c64a323b662585276634c4c144d76854d4d934a59682273df703c549d",
                "xgboost": "a458ea73ea049caf847a8cd05ca91553280beae3eba3f5d74a1f9aef61cfc025"}
CLASSICAL = dict(config_id="A", policy="classical", model_sha256=None)


class CountingWorker(NativeWorker):
    started = 0

    def run(self, request, directory, cap):
        type(self).started += 1
        assert self.started <= MAX_PROCESSES and cap <= 3, "native test budget exceeded"
        return super().run(request, directory, cap)


def audited_model(method):
    base = STUDY / "models/deployment_aware" / method / "seed_42"
    found = [p for p in base.glob(f"*/models/{method}.sspmodel") if sha(p) == MODEL_SHA256[method]]
    return dict(method=method, file=str(found[0]), sha256=MODEL_SHA256[method]) if found else None


@unittest.skipUnless(WORKER, "SSP_R2_R5_R8_TEST_WORKER is not set")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = protocol.for_tests(preprocessing_cap_seconds=1., final_caps=[dict(max_jobs=None, seconds=1.)],
                                       worker_memory_bytes=512 * 1024**2, memo_entry_limit=100_000, short_stage_seconds=.02)
        cls.worker = CountingWorker(Path(WORKER), cls.rules)
        safety = protocol.timing_safety()
        cls.config = router().source_config(cls.rules["short_stage_seconds"], cls.rules["hgs"])
        import time
        cls.meter = measure.Meter(cls.rules, cls.worker, lambda e: e["fixture"], cls.config, time.monotonic,
                                  safety.awake_seconds, safety.timing_fault)

    def setUp(self):
        self.folder = support.temporary(self)
        self.runs = 0

    def entry(self, matrix, capacity):
        instance = support.make_instance(matrix, capacity)
        return dict(support.make_entry(instance), fixture=instance), support.optimum(matrix, capacity)

    def direct(self, entry, threshold, model=None):
        self.runs += 1
        choice = dict(CLASSICAL, threshold=threshold)
        return self.meter.direct(entry, choice, model, self.folder / f"direct-{self.runs}")

    def test_direct_runs_match_the_exhaustive_optimum(self):
        fixtures = [([[1, 0], [0, 1]], 1), (support.HARD, 3)]
        for name in ("repeated_tools", "zero_switch"):
            _, _, c, matrix = read_canonical((support.FIXTURES / f"{name}.ssp").read_bytes())
            fixtures.append((matrix, c))
        for matrix, capacity in fixtures:
            entry, best = self.entry(matrix, capacity)
            for threshold in (4, "always_pi"):
                with self.subTest(jobs=len(matrix), threshold=threshold):
                    result = self.direct(entry, threshold)
                    self.assertTrue(result["proof"], result["status"])
                    self.assertEqual(result["objective"], best)
                    self.assertEqual(support.ktns(matrix, capacity, result["witness"]), best)
                    self.assertFalse(result["learned_used"])
                    self.assertEqual(result["resources"]["memory_bytes"], 512 * 1024**2)
                    self.assertGreaterEqual(result["other_seconds"], 0)

    def test_final_arms_from_one_weak_snapshot(self):
        entry, best = self.entry(support.HARD, 3)
        instance = entry["fixture"]
        state = support.preprocessing(instance, seconds=.01)
        snapshot = measure.snapshot_of(instance, state, .01, self.config)
        self.assertGreater(snapshot["UB"], best)
        results = {}
        for name, algorithm, method in (("pi", "PI", None), ("pe", "PE", None), ("mlp", "PI", "mlp"),
                                        ("xgboost", "PI", "xgboost")):
            model = audited_model(method) if method else None
            if method and model is None:
                self.skipTest(f"Audited {method} export is missing: learned native check is blocked")
            with self.subTest(name):
                result = self.meter.arm(entry, dict(algorithm=algorithm), model, snapshot, self.folder / name)
                self.assertEqual((result["status"], result["objective"]), ("PROVEN", best))
                self.assertEqual(support.ktns(support.HARD, 3, result["witness"]), best)
                self.assertEqual(result["learned_used"], method is not None)
                self.assertEqual((result["metrics"]["model_load_seconds"] or 0) > 0, method is not None)
                self.assertGreater(result["metrics"]["nodes"], 0)
                results[name] = result
        self.assertEqual(len({r["snapshot_id"] for r in results.values()}), 1)

    def test_fresh_snapshot_and_model_checks(self):
        entry, best = self.entry(support.HARD, 3)
        first = self.meter.snapshot(entry, self.folder / "one")
        self.assertIn(first["status"], ("PREPROCESS_PROVEN", "ROUTE_ELIGIBLE"))
        self.assertGreaterEqual(first["UB"], best)
        instance = entry["fixture"]
        snapshot = measure.snapshot_of(instance, support.preprocessing(instance, seconds=.01), .01, self.config)
        broken = self.folder / "broken.sspmodel"
        broken.write_bytes(b"not a model")
        with self.assertRaises(ValueError):
            self.meter.arm(entry, dict(algorithm="PI"), dict(method="mlp", file=str(broken)), snapshot, self.folder / "bad")
        with self.assertRaisesRegex(ValueError, "Only final PI"):
            self.meter.arm(entry, dict(algorithm="PE"), dict(method="mlp", file=str(broken)), snapshot, self.folder / "pe")

    @classmethod
    def tearDownClass(cls):
        assert CountingWorker.started <= MAX_PROCESSES
        print(f"\nnative worker processes started: {CountingWorker.started}")


if __name__ == "__main__":
    unittest.main()
