import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import unittest
from unittest.mock import patch

from experiments.phase3_loss_v1 import campaign, data, metrics, native_adapter, protocol
from experiments.phase3_loss_v1.protocol import Blocked, Clock, digest, read, save, sha
from experiments.phase3_loss_v1.tests import support
from experiments.r2_r5_r8 import campaign as r5_campaign
from experiments.r2_r5_r8 import configs, measure, release, schedule
from experiments.r2_r5_r8 import protocol as r5_protocol
from experiments.r2_r5_r8.common import ROOT, loads
from experiments.r2_r5_r8.worker import Refused

ALL = {f["id"] for f in protocol.fits(1)} | {f["id"] for f in protocol.fits(2, dict(m3=1, m4=3))} | set(protocol.HISTORICAL)


class ProtocolTests(unittest.TestCase):
    def test_only_the_memory_differs_from_r5(self):
        values = native_adapter.protocol_values()
        self.assertEqual(values["worker_memory_bytes"], 2147483648)
        native_adapter.check_protocol(values)
        for key, value in dict(repetitions=2, preprocessing_cap_seconds=60., memo_entry_limit=1, schedule_seed=43, worker_memory_bytes=8589934592,
                               published_threshold=3, short_stage_seconds=.002, attempts_per_repetition=5, timed_workers=2,
                               final_caps=[dict(max_jobs=None, seconds=120.)], hgs=dict(values["hgs"], seed=1)).items():
            with self.subTest(key), self.assertRaises(ValueError):
                native_adapter.check_protocol(dict(values, **{key: value}))
        with self.assertRaises(ValueError):
            native_adapter.check_protocol(dict(values, extra=1))
        with self.assertRaises(ValueError):
            native_adapter.check_protocol({k: v for k, v in values.items() if k != "clock"})
        with self.assertRaises(ValueError):
            native_adapter.check_protocol(loads(r5_protocol.PATH.read_bytes()))

    def test_saved_file_has_its_own_hash(self):
        root = support.temporary(self)
        path = native_adapter.write_protocol(root)
        found = native_adapter.timing_protocol(root)
        self.assertEqual((found.sha256, found.test_only, found["worker_memory_bytes"]), (sha(path), False, 2147483648))
        self.assertNotEqual(found.sha256, r5_protocol.SHA256)
        path.write_bytes(path.read_bytes().replace(b"120.0", b"121.0", 1))
        with self.assertRaises(ValueError):
            native_adapter.timing_protocol(root)


class PlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent
        cls.rules = r5_protocol.Protocol(native_adapter.protocol_values(), "e" * 64, False)
        cls.entries = [dict(e, path="x") for e in data.roster_entries() if e["role"] == "validation"]
        cls.models = {n: dict(sha256=digest(n)) for n in ALL}
        cls.root = root

    def plan(self, pairs):
        return schedule.build("validation", self.entries, [configs.config(f"{p}@{t}", p, t, self.models) for p, t in pairs], self.rules, evidence={})

    def test_exact_counts(self):
        one, two = protocol.configurations(1, ALL), protocol.configurations(2, ALL, dict(m3=1, m4=3))
        self.assertEqual((len(one), len(two)), (15, 31))
        self.assertEqual((sum(t == "always_pi" for _, t in two), sum(t == 4 for _, t in two)), (12, 19))
        self.assertEqual((len(self.plan(one)["items"]), len(self.plan(two)["items"])), (4590, 9486))
        self.assertEqual({t for _, t in one}, {"always_pi"})
        self.assertFalse(set(one) & set(two))
        self.assertIn(("m3-s42-k1", 4), two)
        self.assertNotIn(("m3-s42-k0", 4), two)
        self.assertEqual((len(protocol.planned_configurations(1)), len(protocol.planned_configurations(2))), (15, 31))

    def test_order_is_the_order_of_r5(self):
        pairs = protocol.configurations(1, ALL)
        plan = self.plan(pairs)
        self.assertEqual(plan["items"], schedule.items([e["instance_id"] for e in self.entries], [f"{p}@{t}" for p, t in pairs], "validation", self.rules))
        self.assertEqual(self.plan(pairs[::-1]), plan)
        self.assertEqual(schedule.validate(plan, self.rules), plan)
        broken = copy.deepcopy(plan)
        broken["items"][0], broken["items"][1] = broken["items"][1], broken["items"][0]
        with self.assertRaises(ValueError):
            schedule.validate(broken, self.rules)

    def test_failed_models_are_left_out(self):
        less = protocol.configurations(1, ALL - {"m1-s42"})
        self.assertEqual(len(self.plan(less)["items"]), 14 * 306)
        none = protocol.configurations(2, ALL, dict(m3=None, m4=3))
        self.assertEqual(len(none), 31 - 2 * 2 - 1)
        self.assertFalse(any(p.startswith("m3") for p, _ in none))

    def test_both_routings(self):
        self.assertEqual(configs.route(12, 10, 4, "always_pi"), "PI")
        self.assertEqual([configs.route(ub, 10, 4, 4) for ub in (10, 11)], ["PE", "PI"])

    def test_only_the_agreed_routings_and_models(self):
        root = support.temporary(self)
        with patch.object(native_adapter.rosters, "load_classical", lambda *a, **k: self.entries), \
                patch.object(native_adapter.rosters, "check_contents", lambda *a: None), \
                patch.object(native_adapter.configs, "load_models", lambda p: ({}, {"a": self.models["m0-s42"]})):
            save(root / "r.json", {})
            sources = type("S", (), dict(index=1, guard=1, hashes={}))()
            made = native_adapter.build_plan(root / "r.json", None, [("classical", "always_pi"), ("a", 4)], self.rules, sources)
            self.assertEqual(len(made["items"]), 612)
            for pairs in ([("classical", 3), ("a", 4)], [("a", "always_pe")], [("classical", 4)], [("a", 4), ("a", 4)], [("a", True)]):
                with self.assertRaises(ValueError):
                    native_adapter.build_plan(root / "r.json", None, pairs, self.rules, sources)

    def test_charged_time(self):
        rule = dict(preprocess_cap=120., final_cap=360., tolerance=.001)
        for status, wall, prep, final, want in (("PROVEN", 9., 2., 6., 9.), ("NO_VERIFIED_PREPROCESS_INCUMBENT", 3., 2., 0., 121.),
                                                ("PREPROCESS_TIME_LIMIT", 122., 121., 0., 122.), ("FINAL_TIME_LIMIT", 363., 2., 359., 364.),
                                                ("FINAL_MEMORY_LIMIT", 10., 2., 7., 363.)):
            self.assertAlmostEqual(measure.final_result(status, wall, prep, final, **rule)["charged_seconds"], want)
        self.assertEqual([self.rules.final_cap(n) for n in (15, 16, 20, 21, 25, 26)], [120., 360., 360., 600., 600., 1200.])


class RunTests(support.r5.Fixture):
    """Mock runs through the real R5 campaign, journal and result checks."""

    def setUp(self):
        super().setUp()
        self.rules = r5_protocol.for_tests(worker_memory_bytes=protocol.WORKER_MEMORY)
        self.file = self.folder / "m.sspmodel"
        self.file.write_bytes(b"TEST_ONLY")
        self.models = {"m0-s42": dict(policy="m0-s42", method="mlp", file=str(self.file), sha256=sha(self.file))}
        self.instances = {n: support.r5.make_instance(support.r5.JOBS, 3, n) for n in ("one", "two")}
        self.evidence = dict(models=self.models)
        entries = [support.r5.make_entry(i) for i in self.instances.values()]
        pairs = [("classical", "always_pi"), ("classical", 4), ("m0-s42", "always_pi")]
        self.plan = schedule.build("validation", entries, [configs.config(f"{p}@{t}", p, t, self.models) for p, t in pairs], self.rules, evidence=self.evidence)

    def start(self, behave=lambda r: {}, clock=None, preflight=None):
        self.worker = support.r5.MockWorker(self.clock, behave, memory=protocol.WORKER_MEMORY)
        if preflight:
            self.worker.preflight = preflight
        meter = support.r5.meter(self.rules, self.worker, self.clock, lambda e: self.instances[e["instance_id"]])
        run = campaign.BudgetCampaign(self.folder / "stage/run", self.plan, self.rules, self.worker, self.models, authorization_sha256="f" * 64, meter=meter)
        run.clock = clock or Clock(self.folder)
        run.sleep = lambda s: self.slept.append(s)
        self.slept = []
        return run

    def results(self, path):
        return r5_campaign.Results(path, self.rules, allow_test=True)

    def test_complete_run_and_metrics(self):
        with patch("builtins.print"):
            found = self.results(self.start().run())
        self.assertTrue(found.complete)
        self.assertEqual(len(self.worker.calls), 18)
        self.assertTrue(all(r["resources"]["memory_bytes"] == protocol.WORKER_MEMORY for r in found.state.qualified.values()))
        cells = campaign.triples(found)
        row, details = metrics.compare(cells, "classical@always_pi", "m0-s42@always_pi", ["one", "two"], ["one", "two"])
        self.assertEqual((row["reduction_pct"], row["proofs_model"], row["meaningful_equal"], len(details)), (0., 6, 2, 2))
        self.assertEqual({r["route"] for c, t in cells.items() if c[0].endswith("always_pi") for r in t}, {"PI"})

    def test_solver_limits_are_results_and_host_faults_are_retried(self):
        with patch("builtins.print"):
            self.start(lambda r: dict(proven=False, final=119.98)).run()
        self.assertEqual(len(self.worker.calls), 18)
        first = iter([True])
        self.folder = support.temporary(self)
        with patch("builtins.print"):
            self.start(lambda r: dict(reason="GLOBAL_DEADLINE") if next(first, False) else {}).run()
        self.assertEqual(len(self.worker.calls), 19)

    def test_resume_keeps_finished_runs_and_order(self):
        calls = iter(range(99))

        def behave(request):
            if next(calls) == 5:
                raise KeyboardInterrupt
            return {}
        with self.assertRaises(KeyboardInterrupt):
            self.start(behave).run()
        first = [(c["instance"]["instance_id"], c["threshold"], c.get("model_path")) for c in self.worker.calls][:5]
        with patch("builtins.print"):
            path = self.start().run()
        second = [(c["instance"]["instance_id"], c["threshold"], c.get("model_path")) for c in self.worker.calls]
        want = [(i["instance_id"], i["config_id"]) for i in self.plan["items"]]
        name = lambda c: f"{'m0-s42' if c[2] else 'classical'}@{c[1]}"  # noqa: E731
        self.assertEqual([(c[0], name(c)) for c in first + second], want)
        self.assertTrue(self.results(path).complete)

    def test_budget_stops_before_a_run_that_does_not_fit(self):
        now = [datetime(2027, 1, 1, tzinfo=timezone.utc)]
        clock = Clock(self.folder, now=lambda: now[0]).start()
        self.assertEqual(clock.left, 48 * 3600)
        now[0] += timedelta(seconds=48 * 3600 - 240)
        self.assertTrue(clock.allows(240.))
        self.assertFalse(clock.allows(240.1))

        def behave(request):
            now[0] += timedelta(seconds=1)
            return {}
        with patch("builtins.print"):
            found = self.results(self.start(behave, clock).run())
        self.assertEqual(len(self.worker.calls), 1)
        self.assertFalse(found.complete)
        self.assertIsNone(found.triple("one", "classical@4"))
        Clock(self.folder, now=lambda: now[0]).start()  # starting again never resets the clock
        self.assertLess(clock.left, 240)

    def test_waits_for_memory(self):
        answers = iter([True, True])

        def preflight():
            if next(answers, False):
                raise Refused("no memory")
        with patch("builtins.print"):
            self.start(preflight=preflight).run()
        self.assertEqual(self.slept, [600., 600.])

        def never():
            raise Refused("no memory")
        self.folder = support.temporary(self)
        run = self.start(preflight=never)
        with patch("builtins.print"), self.assertRaises(Refused):
            run.run()
        self.assertEqual((len(self.slept), self.worker.calls), (12, []))

    def test_blocked_campaign_stays_blocked_and_is_not_replaced(self):
        with patch("builtins.print"):
            with self.assertRaises(ValueError):
                self.start(lambda r: dict(change=dict(UB=0))).run()
            with self.assertRaisesRegex(ValueError, "blocked"):
                self.start().run()
        save(self.folder / "auth.json", {})
        with self.assertRaisesRegex(ValueError, "may not be replaced"):
            campaign.start_campaign(self.folder / "stage", self.plan, self.rules, self.worker, self.models, self.folder / "auth.json", None, None, None)

    def test_incomplete_triples_give_no_comparison(self):
        cells = {("a", "x"): [None, None, None], ("b", "x"): [support.record("b", "x", r) for r in (1, 2, 3)]}
        self.assertEqual(metrics.compare(cells, "a", "b", ["x"]), (dict(reference="a", model="b", complete=False), []))

    def test_comparison_numbers(self):
        def cell(times, proofs):
            return [dict(support.record("p", "i", r), charged_seconds=t, wall_seconds=t, proof=p, route="PI", metrics=dict(nodes=n))
                    for r, (t, p, n) in enumerate(zip(times, proofs, (10, 10, 10)), 1)]
        cells = {("x", "a"): cell([10, 10, 10], [1, 1, 1]), ("y", "a"): cell([4, 5, 6], [1, 1, 1]),
                 ("x", "b"): cell([2, 2, 2], [1, 1, 1]), ("y", "b"): cell([3, 3, 3], [1, 1, 0]),
                 ("x", "c"): cell([1, 1, 1], [1, 1, 1]), ("y", "c"): cell([1.05] * 3, [1, 1, 1])}
        row, _ = metrics.compare(cells, "x", "y", ["a", "b", "c"], ["a", "b", "c"])
        self.assertAlmostEqual(row["reduction_pct"], 100 * (1 - 9.05 / 13))
        self.assertAlmostEqual(row["gross_savings"], 5)
        self.assertAlmostEqual(row["gross_losses"], 1.05)
        self.assertEqual((row["better"], row["worse"], row["meaningful_better"], row["meaningful_equal"], row["meaningful_worse"]), (1, 2, 1, 1, 1))
        self.assertEqual((row["fewer_proofs"], row["node_pairs"], row["direction_changes_without_top"]), (1, 8, True))
        self.assertAlmostEqual(row["median_relative_reduction_pct"], -5)


class AuthorizationTests(unittest.TestCase):
    """The section 8 conditions and the final comparison of every approved hash."""

    def setUp(self):
        self.root = support.temporary(self)
        native_adapter.write_protocol(self.root)
        self.rules = native_adapter.timing_protocol(self.root)
        text = "I am Jawad Kotaich. I approve in advance the clean roster, the Stage 1 timing and the Stage 2 timing"
        save(self.root / campaign.APPROVAL, dict(messages=[dict(message_verbatim=text), dict(message_verbatim=text + " I approve this memory change")]))
        save(self.root / "preflight.json", dict(passed=True))
        entries = [dict(e, path="x") for e in data.roster_entries() if e["role"] == "validation"]
        self.pairs = protocol.configurations(1, {"hist42"})
        evidence = dict(roster_sha256="1" * 64, models_sha256="2" * 64, models={"hist42": dict(sha256="3" * 64)}, external_manifest_sha256="4" * 64,
                        structure_groups_sha256="5" * 64, classical_catalog_sha256="6" * 64)
        self.plan = schedule.build("validation", entries, [configs.config(f"{p}@{t}", p, t, evidence["models"]) for p, t in self.pairs], self.rules, evidence=evidence)
        save(campaign.timing_paths(self.root, 1)["plan"], self.plan)
        for name, value in dict(pairs_for=lambda r, s: self.pairs, rebuild_plan=lambda r, s: self.plan).items():
            patcher = patch.object(campaign, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def conditions(self, **k):
        return {n for n, v in campaign.conditions(self.root, 1, **k).items() if v is not True}

    def test_all_conditions_hold(self):
        self.assertEqual(self.conditions(), set())

    def test_every_condition_can_refuse(self):
        paths = campaign.timing_paths(self.root, 1)
        with patch.object(campaign, "pairs_for", lambda r, s: self.pairs[:1]):
            self.assertIn("the plan holds exactly the agreed configurations", self.conditions())
        with patch.object(campaign, "rebuild_plan", lambda r, s: {}):
            self.assertIn("the plan can be rebuilt from the approved files", self.conditions())
        save(paths["plan"], dict(self.plan, instances=self.plan["instances"][1:]))
        self.assertIn("102 validation instances and three repetitions", self.conditions())
        save(paths["plan"], dict(self.plan, configurations=[dict(self.plan["configurations"][0], threshold=3)]))
        self.assertIn("nothing but the two fixed routings", self.conditions())
        save(paths["plan"], dict(self.plan, protocol_sha256=r5_protocol.SHA256))
        self.assertIn("only the memory differs from R5", self.conditions())
        save(paths["plan"], dict(self.plan, configurations=self.plan["configurations"] + [dict(policy="m0-s42", threshold="always_pi")]))
        self.assertIn("every new model passed its export check", self.conditions())
        save(paths["plan"], self.plan)
        save(self.root / "preflight.json", dict(passed=False))
        self.assertIn("all preflight gates passed", self.conditions())
        late = Clock(self.root, now=lambda: datetime(2027, 1, 3, tzinfo=timezone.utc))
        save(self.root / "campaign_clock.json", dict(started_utc="2027-01-01T00:00:00+00:00"))
        self.assertIn("time is left in the 48 hours", self.conditions(clock=late))
        (self.root / campaign.APPROVAL).unlink()
        self.assertIn("owner message is saved", self.conditions())
        with self.assertRaises(Blocked):
            campaign.authorize(self.root, 1)

    def test_a_message_without_the_approval(self):
        save(self.root / campaign.APPROVAL, dict(messages=[dict(message_verbatim="Please run it. Jawad Kotaich")]))
        with self.assertRaises(Blocked):
            campaign.approval_artifact(self.root)

    def test_any_change_after_the_approval_is_refused(self):
        worker = support.r5.MockWorker(support.r5.Clock(), sha256="a" * 64)
        artifact = campaign.approval_artifact(self.root)
        artifact = dict(artifact, path=str(self.root / campaign.APPROVAL))
        facts = release.facts(self.plan, self.rules, worker)
        document = dict(schema_version=1, kind="validation_authorization", test_only=False, scope="validation", approval=protocol.OWNER,
                        approval_artifact=artifact, **{k: facts[k] for k in release.APPROVED})
        native_adapter.check_authorization(document, self.plan, self.rules, worker)
        self.assertEqual(document["protocol_sha256"], self.rules.sha256)
        for key in release.APPROVED:
            with self.subTest(key), self.assertRaises(ValueError):
                native_adapter.check_authorization(dict(document, **{key: "0" * 64}), self.plan, self.rules, worker)
        for change in (dict(test_only=True), dict(approval={}), dict(scope="final"), dict(kind="final_release")):
            with self.assertRaises(ValueError):
                native_adapter.check_authorization(dict(document, **change), self.plan, self.rules, worker)
        with self.assertRaises(ValueError):
            native_adapter.check_authorization(document, self.plan, self.rules, support.r5.MockWorker(support.r5.Clock(), sha256="b" * 64))

    def test_evaluate_needs_an_authorization(self):
        with self.assertRaises(Blocked):
            campaign.evaluate(self.root, 1)


class StepTests(unittest.TestCase):
    def test_finished_step_is_checked_and_not_repeated(self):
        root, calls = support.temporary(self), []
        save(root / "in.json", 1)

        def work():
            calls.append(1)
            save(root / "out.json", 2)
            return [root / "out.json"]
        self.assertTrue(protocol.step(root, "x", {"in": root / "in.json"}, work))
        self.assertFalse(protocol.step(root, "x", {"in": root / "in.json"}, work))
        self.assertEqual(calls, [1])
        save(root / "out.json", 3)
        with self.assertRaisesRegex(ValueError, "output"):
            protocol.step(root, "x", {"in": root / "in.json"}, work)
        save(root / "out.json", 2)
        save(root / "in.json", 9)
        with self.assertRaisesRegex(ValueError, "input"):
            protocol.step(root, "x", {"in": root / "in.json"}, work)

    def test_exit_codes(self):
        from experiments.phase3_loss_v1.__main__ import main
        root = support.temporary(self)
        with patch("sys.stderr"), patch("sys.stdout"):
            self.assertEqual(main(["--root", str(root), "derive-scales"]), 3)
            self.assertEqual(main(["--root", str(ROOT / "results"), "derive-scales"]), 2)
        self.assertEqual(read(root / "task_status.json")["3C"]["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
