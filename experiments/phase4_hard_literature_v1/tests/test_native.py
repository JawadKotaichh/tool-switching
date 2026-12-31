"""Short real solver runs on handmade and random tiny inputs. Set SSP_PHASE4_NATIVE=1.

No production instance is used, and no time measured here is reported.
"""
from __future__ import annotations

import json
import math
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

from experiments.phase4_hard_literature_v1 import adapter, manifest, run
from experiments.phase4_hard_literature_v1.tests import support
from experiments.r2_r5_r8 import measure
from experiments.r2_r5_r8.common import csv_bytes, router
from experiments.r2_r5_r8.tests.support import HARD, ktns, make_instance, optimum, preprocessing

PROTOCOL = manifest.load_protocol()


def random_case(seed, jobs=6, tools=7, capacity=4):
    r = random.Random(seed)
    matrix = [[0] * tools for _ in range(jobs)]
    for row in matrix:
        for t in r.sample(range(tools), r.randint(2, capacity)):
            row[t] = 1
    # The solver tries the input order first, so number the jobs to make that order a poor one.
    instance = make_instance(matrix, capacity)
    worst = max((r.sample(range(jobs), jobs) for _ in range(40)), key=lambda o: router().balanced.witness_objective(instance, o))
    return [matrix[j] for j in worst], capacity


@unittest.skipUnless(os.environ.get("SSP_PHASE4_NATIVE") == "1", "SSP_PHASE4_NATIVE is not set")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest.use_runtime(PROTOCOL)
        cls.models = manifest.models(PROTOCOL)

    def backend(self, instance, total=20., models=None):
        protocol = dict(PROTOCOL, total_seconds=total)
        return adapter.Backend(protocol, models or self.models, load=lambda entry: instance), protocol

    def run_with(self, method, *arguments):
        folder = support.temporary(self)
        log = adapter.EventLog(folder / "events.jsonl", 1.)
        try:
            return method(*arguments, folder, log)
        finally:
            log.close()

    def weak(self, backend, instance, p=.01):
        """A valid start that is far from optimal, so that the final search must do the work."""
        state = preprocessing(instance, seconds=p)
        snapshot = measure.snapshot_of(instance, state, p, backend.config)
        return dict(p=p, snapshot=snapshot, witness=snapshot["witness"], UB=snapshot["UB"], LB=snapshot["LB"], status="ROUTE_ELIGIBLE",
                    route_statistic=snapshot["gap"])

    def test_all_six_configurations_match_the_exhaustive_optimum(self):
        cases = [(HARD, 3), *(random_case(s) for s in range(4))]
        learned = 0
        for number, (matrix, capacity) in enumerate(cases):
            best = optimum(matrix, capacity)
            entry, instance = support.entry(number, matrix, capacity)
            backend, protocol = self.backend(instance)
            pre = self.weak(backend, instance)
            for config in protocol["configurations"]:
                route, _ = run.choose_route(config, pre)
                with self.subTest(case=number, config=config["id"], route=route):
                    found = self.run_with(backend.final, entry, config, route, pre)
                    self.assertEqual((found["status"], found["UB"], found["LB"]), ("PROVEN", best, best))
                    self.assertEqual(ktns(matrix, capacity, found["witness"]), best)
                    counts = found["counters"]
                    self.assertEqual(counts["model_load_seconds"] > 0, route == "PI" and config["policy"] != "classical")
                    self.assertLessEqual(counts["model_load_seconds"] + counts["feature_seconds"] + counts["inference_seconds"], found["f"])
                    self.assertLessEqual(found["native_seconds"], found["f"])
                    learned += counts["scored_decisions"] or 0
        self.assertGreater(learned, 0)

    def test_real_preprocessing_and_whole_small_campaign(self):
        entries, instances = [], {}
        for i, (matrix, capacity) in enumerate([(HARD, 3), random_case(11, 9, 12, 5)]):
            entry, instance = support.entry(i, matrix, capacity)
            entries.append(entry)
            instances[entry["instance_id"]] = instance
        root = support.temporary(self)
        plan = manifest.run_plan(entries)
        run.journal.write(root / "manifest/run_plan.csv", csv_bytes(list(plan[0]), plan))
        protocol = dict(PROTOCOL, total_seconds=30.)
        work = run.Campaign(root, protocol, entries, support.exposure(entries), None, hashes=support.HASHES)
        work.backend = adapter.Backend(protocol, self.models, load=lambda e: instances[e["instance_id"]], stop=work.immediate)
        self.assertEqual(work.run(), run.COMPLETE)
        for entry in entries:
            rows = work.records[entry["instance_id"]]
            self.assertTrue(all(r["optimality_proven"] for r in rows.values()))
            self.assertEqual(len({r["objective"] for r in rows.values()}), 1)
        self.assertEqual(work.records["fixture-0"]["C1"]["objective"], optimum(HARD, 3))

    def test_real_time_limits_in_both_stages(self):
        matrix, capacity = random_case(5, 30, 40, 15)
        entry, instance = support.entry(0, matrix, capacity)
        backend, protocol = self.backend(instance, total=3.)
        pre = self.run_with(backend.preprocess, entry)
        self.assertEqual(pre["status"], "TIME_LIMIT_PREPROCESS")
        self.assertLessEqual(pre["p"], 3.2)
        self.assertGreater(pre["p"], 2.5)
        self.assertEqual(router().balanced.witness_objective(instance, pre["witness"]), pre["UB"])
        start = self.weak(backend, instance, p=1.)
        for name in ("C4", "C5", "C6"):
            found = self.run_with(backend.final, entry, run.config_of(protocol, name), "PI", start)
            self.assertEqual(found["status"], "TIME_LIMIT_FINAL")
            self.assertAlmostEqual(found["allowance"], 2.)
            self.assertLessEqual(found["f"], 2.2)
            self.assertLessEqual(found["LB"], found["UB"])
            self.assertGreater(found["counters"]["nodes"], 0)

    def test_a_killed_solver_is_gone_before_the_next_run(self):
        import psutil
        matrix, capacity = random_case(5, 30, 40, 15)
        _, instance = support.entry(0, matrix, capacity)
        request = dict(mode="preprocess", instance=instance, t_max=PROTOCOL["short_stage_seconds"], hgs=PROTOCOL["hgs"],
                       memo_limit=PROTOCOL["memo_entry_limit"], native_preprocess_seconds=60.)
        seen = []

        class Watch:
            def sample(self, child, _):
                seen.append(child.pid)

        for number in range(5):
            done = adapter.Worker(manifest.WORKER, PROTOCOL).run(request, support.temporary(self) / "run", 1.2, log=Watch())
            self.assertFalse(psutil.pid_exists(seen[-1]))
            self.assertEqual(done.reason, "STAGE_TIME_LIMIT")

    def test_damaged_models_are_rejected_without_a_fallback(self):
        entry, instance = support.entry(0)
        source = (manifest.ROOT / self.models["old"]["path"]).read_bytes()
        nan = struct.pack("<d", math.nan)
        for name, bad in (("not finite", source[:-8] + nan), ("other feature", source.replace(b"PI_margin_over_m", b"PI_margin_over_x")),
                          ("cut off", source[:-8]), ("not a model", b"text")):
            self.assertNotEqual(bad, source)
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "bad.sspmodel"
                path.write_bytes(bad)
                models = dict(self.models, old=dict(self.models["old"], path=str(path), sha256=manifest.sha(path)))
                backend, protocol = self.backend(instance, models=models)
                with self.assertRaises((adapter.Transient, adapter.Blocker)):
                    self.run_with(backend.final, entry, run.config_of(protocol, "C5"), "PI", self.weak(backend, instance))

    def test_changed_model_file_blocks(self):
        entry, instance = support.entry(0)
        models = dict(self.models, m3=dict(self.models["m3"], sha256="0" * 64))
        backend, protocol = self.backend(instance, models=models)
        with self.assertRaises(adapter.Blocker):
            self.run_with(backend.final, entry, run.config_of(protocol, "C6"), "PI", self.weak(backend, instance))

    def test_exported_models_equal_their_training_weights_on_stored_states(self):
        """Python and native scores, features and ties agree on 240 stored states for both frozen files."""
        import joblib
        import torch
        from experiments.phase3_loss_v1 import data, native_adapter
        splits, module = data.load_clean(), data.students()
        for name, item in self.models.items():
            folder = (manifest.ROOT / item["path"]).parent
            model = module.make_mlp(torch, 31)
            model.load_state_dict(torch.load(folder / "mlp.pt", weights_only=True))
            scaler = joblib.load(folder / "mlp_scaler.joblib")
            with self.subTest(name), tempfile.TemporaryDirectory() as scratch:
                path = native_adapter.export(model.eval(), scaler, scratch)
                self.assertEqual(manifest.sha(path), item["sha256"])
                found = native_adapter.check_export(scratch, splits, model, scaler)
                self.assertGreaterEqual(found["states"], 100)
                self.assertLess(found["max_score_error"], 1e-9)
                self.assertGreater(found["synthetic_tie_checks"], 0)

    def test_repeated_runs_visit_the_same_tree(self):
        matrix, capacity = random_case(21, 9, 12, 5)
        entry, instance = support.entry(0, matrix, capacity)
        backend, protocol = self.backend(instance)
        pre = self.weak(backend, instance)
        for name in ("C4", "C5", "C6"):
            nodes = {self.run_with(backend.final, entry, run.config_of(protocol, name), "PI", pre)["counters"]["nodes"] for _ in range(2)}
            self.assertEqual(len(nodes), 1)


if __name__ == "__main__":
    print(json.dumps(dict(worker=str(manifest.WORKER))))
    unittest.main()
