"""R5: caps, charging, qualification, schedules, records and resume. All workers are mocks."""
import copy
import hashlib
import itertools
import math
import sys
import unittest
from unittest.mock import patch

import psutil

from experiments.r2_r5_r8 import campaign, configs, measure, protocol, schedule, summary
from experiments.r2_r5_r8.common import ProtocolError, dumps, sha
from experiments.r2_r5_r8.journal import Journal, exclusive
from experiments.r2_r5_r8.measure import Infrastructure, NoBoundary, final_result
from experiments.r2_r5_r8.tests import support
from experiments.r2_r5_r8.worker import BUILD_FILE, NativeWorker, Refused

CLASSICAL = dict(config_id="A", policy="classical", threshold="always_pi", model_sha256=None)
LEARNED = dict(config_id="B", policy="mock", threshold="always_pi", model_sha256="b" * 64)
MODEL = dict(method="mlp", file="mock-model", sha256="b" * 64)


class ProtocolTests(unittest.TestCase):
    def test_agreed_constants(self):
        rules = protocol.load()
        self.assertEqual([rules.final_cap(n) for n in (1, 15, 16, 20, 21, 25, 26, 60)],
                         [120, 120, 360, 360, 600, 600, 1200, 1200])
        self.assertEqual((rules.preprocessing_cap, rules["worker_memory_bytes"], rules["memo_entry_limit"],
                          rules["short_stage_seconds"], list(rules.repetitions), rules["attempts_per_repetition"],
                          rules["timed_workers"], rules["schedule_seed"], rules["clock_tolerance_seconds"]),
                         (120, 8 * 1024**3, 10_000_000, .001, [1, 2, 3], 3, 1, 42, 1))
        self.assertEqual(rules["hgs"], dict(seed=42, population=20, offspring_batch=40, elite=10, closest=3,
                                            no_improvement=0))
        self.assertEqual(rules.thresholds, (4, 0, 1, 2, 3, 5, 6, 7, 8, "always_pi", "always_pe"))
        self.assertEqual(rules.margin(120), .02)
        self.assertAlmostEqual(rules.margin(.1), .01)
        self.assertFalse(rules.test_only)

    def test_changed_protocol_file_is_refused(self):
        path = support.temporary(self) / "protocol.json"
        path.write_bytes(protocol.PATH.read_bytes().replace(b'"repetitions": 3', b'"repetitions": 1'))
        with patch.object(protocol, "PATH", path), self.assertRaisesRegex(ValueError, "frozen protocol"):
            protocol.load()


class ChargeTests(unittest.TestCase):
    def charge(self, status, wall, prep, final, n=20):
        rules = protocol.load()
        return final_result(status, wall, prep, final, preprocess_cap=rules.preprocessing_cap,
                            final_cap=rules.final_cap(n), tolerance=rules["component_tolerance_seconds"])

    def test_agreed_examples(self):
        for status, times, charged in (("FINAL_TIME_LIMIT", (371, 20, 350), 381), ("FINAL_MEMORY_LIMIT", (26, 20, 5), 381),
                                       ("NO_VERIFIED_PREPROCESS_INCUMBENT", (31, 30, 0), 121),
                                       ("PREPROCESS_TIME_LIMIT", (126, 125, 0), 126),
                                       ("PREPROCESS_MEMORY_LIMIT", (4, 3, 0), 121),
                                       ("PROVEN", (51, 20, 30), 51), ("PREPROCESS_PROVEN", (2, 1, 0), 2)):
            with self.subTest(status):
                result = self.charge(status, *times)
                self.assertEqual((result["charged_seconds"], result["wall_seconds"]), (charged, times[0]))
                self.assertEqual(result["other_seconds"], times[0] - times[1] - times[2])

    def test_bad_components(self):
        for arguments in (("PROVEN", 10, 8, 3), ("PROVEN", math.nan, 1, 1), ("PROVEN", 5, -1, 1), ("MAYBE", 5, 1, 1),
                          ("PREPROCESS_TIME_LIMIT", 130, 120, 5)):
            with self.subTest(arguments), self.assertRaises(ValueError):
                self.charge(*arguments)


class AggregateTests(unittest.TestCase):
    def record(self, wall, status="PROVEN", **metrics):
        return dict(status=status, proof=status in measure.PROVEN, route="PI", wall_seconds=wall, charged_seconds=wall,
                    preprocess_seconds=1., final_seconds=0., other_seconds=0., metrics=dict(nodes=3, **metrics))

    def test_arithmetic_mean_and_sample_sd(self):
        cell = summary.aggregate([self.record(w) for w in (1., 2., 9.)], 3)
        self.assertEqual(cell["mean_wall_seconds"], 4)
        self.assertAlmostEqual(cell["sample_sd_wall_seconds"], math.sqrt(19))
        self.assertEqual((cell["proof_count"], cell["proof_fraction"]), (3, 1))

    def test_missing_repetition_has_no_mean(self):
        cell = summary.aggregate([self.record(1.), None, self.record(2.)], 3)
        self.assertEqual(cell, dict(complete=False, qualified_repetitions=2))

    def test_mixed_outcomes_and_unobserved_metrics(self):
        records = [self.record(1., "PROVEN", hits=1), self.record(2., "FINAL_TIME_LIMIT", hits=None),
                   self.record(3., "NO_VERIFIED_PREPROCESS_INCUMBENT", hits=0)]
        cell = summary.aggregate(records, 3)
        self.assertEqual((cell["proof_count"], cell["time_limits"], cell["memory_limits"], cell["no_incumbents"]),
                         (1, 1, 0, 1))
        self.assertIsNone(cell["mean_metrics"]["hits"])
        self.assertEqual((cell["observed_metrics"]["hits"], cell["mean_metrics"]["nodes"]), (2, 3))


class ScheduleTests(unittest.TestCase):
    def test_order_is_fixed_and_complete(self):
        rules = protocol.load()
        names, choices = [f"i{k}" for k in range(7)], ["c", "a", "b"]
        items = schedule.items(names, choices, "final", rules)
        self.assertEqual(items, schedule.items(names[::-1], choices[::-1], "final", rules))
        self.assertEqual(len({campaign.key_of(i) for i in items}), 7 * 3 * 3)
        order = [i["instance_id"] for i in items[::3]]
        self.assertEqual(order[:7], order[7:14])
        self.assertNotEqual(order[:7], sorted(names))
        self.assertEqual([i["rep"] for i in items], sorted(i["rep"] for i in items))
        self.assertEqual(schedule.order_seed(42, "final", "i0", 1), int.from_bytes(
            hashlib.sha256(b"42|final|i0|1").digest()[:8], "big"))
        self.assertGreater(len({tuple(i["config_id"] for i in items[k:k + 3]) for k in range(0, 63, 3)}), 1)

    def test_changed_plan_is_refused(self):
        rules = protocol.load()
        entry = support.make_entry(support.make_instance(support.JOBS, 3))
        plan = schedule.build("final", [entry], [CLASSICAL], rules, evidence={})
        self.assertEqual(schedule.validate(copy.deepcopy(plan), rules), plan)
        for change in (lambda p: p["items"].reverse(), lambda p: p["items"].pop(),
                       lambda p: p["configurations"][0].update(threshold=1), lambda p: p.update(mode="matched"),
                       lambda p: p["instances"][0].update(role="train"), lambda p: p.update(test_only=True)):
            changed = copy.deepcopy(plan)
            change(changed)
            with self.assertRaises(ValueError):
                schedule.validate(changed, rules)


class MeterTests(support.Fixture):
    def setUp(self):
        super().setUp()
        self.instance = support.make_instance(support.JOBS, 3)
        self.entry = support.make_entry(self.instance)
        self.count = 0

    def run_direct(self, rule=None, choice=CLASSICAL, model=None):
        self.count += 1
        self.worker = support.MockWorker(self.clock, lambda request: rule or {})
        meter = support.meter(self.rules, self.worker, self.clock, lambda entry: self.instance)
        return meter.direct(self.entry, choice, model, self.folder / str(self.count))

    def test_proof_and_exact_time_split(self):
        result = self.run_direct()
        self.assertEqual((result["status"], result["proof"], result["route"]), ("PROVEN", True, "PI"))
        self.assertEqual((result["wall_seconds"], result["preprocess_seconds"], result["final_seconds"],
                          result["other_seconds"], result["charged_seconds"]), (51, 20, 30, 1, 51))
        self.assertEqual(result["caps"], dict(preprocess_requested=120., preprocess_native=119.98, final_requested=120.,
                                              final_native=119.98, parent=240.))
        self.assertEqual(result["metrics"]["nodes"], 11)
        self.assertIsNone(result["metrics"]["memo_hits"])      # ran, but was not reported
        self.assertEqual(result["metrics"]["scored_decisions"], 0)  # certainly did not run
        self.assertEqual(self.worker.calls[0]["t_max"], .001)
        self.assertNotIn("model_path", self.worker.calls[0])

    def test_preprocessing_proof_skips_everything_else(self):
        result = self.run_direct(dict(preproven=True, prep=2.), LEARNED, MODEL)
        self.assertEqual((result["status"], result["route"], result["learned_used"], result["final_seconds"]),
                         ("PREPROCESS_PROVEN", None, False, 0))
        self.assertEqual((result["wall_seconds"], result["charged_seconds"], result["metrics"]["nodes"]), (3, 3, 0))

    def test_learned_model_only_on_a_pi_route(self):
        result = self.run_direct({}, LEARNED, MODEL)
        self.assertTrue(result["learned_used"])
        self.assertEqual(result["metrics"]["model_load_seconds"], .3)
        self.assertEqual(self.worker.calls[0]["strict_learned"], True)
        result = self.run_direct({}, dict(LEARNED, threshold="always_pe"), MODEL)
        self.assertEqual((result["route"], result["learned_used"], result["metrics"]["inference_seconds"]),
                         ("PE", False, 0))

    def test_time_limits(self):
        result = self.run_direct(dict(stop_after="preprocess_begin", then=240.))
        self.assertEqual((result["status"], result["preprocess_seconds"], result["charged_seconds"]),
                         ("PREPROCESS_TIME_LIMIT", 240, 240.25))
        self.assertIsNone(result["UB"])
        result = self.run_direct(dict(stop_after="final_begin", then=219.))
        self.assertEqual((result["status"], result["proof"], result["final_seconds"]), ("FINAL_TIME_LIMIT", False, 219))
        self.assertIsNone(result["metrics"]["nodes"])
        self.assertEqual(result["UB"], support.ktns(support.JOBS, 3, range(5)))
        result = self.run_direct(dict(proven=False, final=119.98))
        self.assertEqual((result["status"], result["charged_seconds"]), ("FINAL_TIME_LIMIT", 141))
        self.assertAlmostEqual(result["wall_seconds"], 140.98)

    def test_native_memory_limit_and_no_incumbent(self):
        result = self.run_direct(dict(result=dict(status="MEMORY_LIMIT", termination_reason="MEMORY_LIMIT",
                                                  stage_seconds=5.), final=5.))
        self.assertEqual((result["status"], result["charged_seconds"]), ("FINAL_MEMORY_LIMIT", 141))
        state = dict(status="ERROR", termination_reason="NO_VERIFIED_PREPROCESS_INCUMBENT", UB=None, LB=0, witness=[],
                     stages={}, stage_seconds=30.)
        result = self.run_direct(dict(state=state, prep=30.))
        self.assertEqual((result["status"], result["charged_seconds"], result["wall_seconds"]),
                         ("NO_VERIFIED_PREPROCESS_INCUMBENT", 121, 31))

    def test_late_proof_is_a_time_limit(self):
        self.assertEqual(self.run_direct(dict(stop_after="final_end", then=1.))["status"], "FINAL_TIME_LIMIT")
        result = self.run_direct(dict(preproven=True, stop_after="preprocess_end", then=1.))
        self.assertEqual((result["status"], result["proof"], result["objective"]), ("PREPROCESS_TIME_LIMIT", False, None))

    def test_early_native_time_limit_is_refused(self):
        with self.assertRaisesRegex(ProtocolError, "before its cap"):
            self.run_direct(dict(proven=False, final=5.))

    def test_lost_boundary_blocks(self):
        for stop in ("accepted", "preprocess_end", "route"):
            rule = dict(stop_after=stop, then=1.)
            if stop == "accepted":
                rule = dict(edit=lambda run: (run.events.__delitem__(slice(1, None)), run.arrivals.__delitem__(slice(1, None))),
                            reason="STAGE_TIME_LIMIT")
            with self.subTest(stop), self.assertRaises(NoBoundary):
                self.run_direct(rule)

    def test_host_faults_are_retryable(self):
        for rule in (dict(reason="GLOBAL_DEADLINE"), dict(reason="AGGREGATE_MEMORY_LIMIT"), dict(sleep=2.),
                     dict(stop_after="final_begin", then=300.), {"raise": Refused("memory")}):
            with self.subTest(rule), self.assertRaises(Infrastructure):
                self.run_direct(rule)

    def test_wrong_evidence_blocks(self):
        rules = {
            "witness": dict(change=dict(witness=[0, 1, 2, 3, 3])), "objective": dict(change=dict(UB=0)),
            "bound": dict(change=dict(valid_LB=0)), "scope": dict(change=dict(search_scope="partial")),
            "start": dict(change=dict(initial_UB=99)), "snapshot": dict(change=dict(snapshot_sha256="other")),
            "error": dict(change=dict(status="ERROR")), "exit code": dict(exit_code=2),
            "crash": dict(reason="PROCESS_ERROR"), "memory": dict(memory=1), "stage time": dict(change=dict(stage_seconds=80.)),
            "torn output": dict(edit=lambda run: setattr(run, "well_formed", False)),
            "no result": dict(edit=lambda run: (run.events.pop(), run.arrivals.pop())),
            "order": dict(edit=lambda run: run.events.reverse())}
        for name, rule in rules.items():
            with self.subTest(name), self.assertRaises(ProtocolError):
                self.run_direct(rule)
        for name, change in {"fallback": dict(learned_fallback_count=1), "degraded": dict(learned_policy_degraded=True),
                             "other model": dict(branching_policy="xgboost"),
                             "model time": dict(inference_seconds=99.)}.items():
            with self.subTest(name), self.assertRaises(ProtocolError):
                self.run_direct(dict(change=change), LEARNED, MODEL)
        with self.assertRaisesRegex(ProtocolError, "classical arm"):
            self.run_direct(dict(change=dict(branching_policy="mlp")))

    def test_matched_snapshot_and_arms(self):
        worker = support.MockWorker(self.clock)
        meter = support.meter(self.rules, worker, self.clock, lambda entry: self.instance)
        snapshot = meter.snapshot(self.entry, self.folder / "s")
        self.assertEqual(snapshot["status"], "ROUTE_ELIGIBLE")
        for name, arm, model in (("pi", dict(algorithm="PI"), None), ("pe", dict(algorithm="PE"), None),
                                 ("ml", dict(algorithm="PI"), MODEL)):
            result = meter.arm(self.entry, arm, model, snapshot["snapshot"], self.folder / name)
            self.assertEqual((result["snapshot_id"], result["preprocess_seconds"], result["wall_seconds"],
                              result["charged_seconds"]), (snapshot["snapshot_id"], 0, 30.75, 30.75))
        forged = dict(snapshot["snapshot"], UB=snapshot["snapshot"]["UB"] + 1)
        with self.assertRaises(ValueError):
            meter.arm(self.entry, dict(algorithm="PI"), None, forged, self.folder / "forged")


class CampaignFixture(support.Fixture):
    mode = "final"

    def setUp(self):
        super().setUp()
        second = [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]]
        self.instances = {name: support.make_instance(matrix, 3 if name == "one" else 2, name)
                          for name, matrix in (("one", support.JOBS), ("two", second))}
        self.model_file = self.folder / "model.bin"
        self.model_file.write_bytes(b"TEST_ONLY")
        self.models = {"mock": dict(method="mlp", file=str(self.model_file), sha256=sha(self.model_file))}
        choices = [CLASSICAL, dict(LEARNED, model_sha256=self.models["mock"]["sha256"])]
        if self.mode == "matched":
            choices = configs.matched_configs(self.models)
        self.plan = schedule.build(self.mode, [support.make_entry(i) for i in self.instances.values()], choices,
                                   self.rules, evidence=dict(models=self.models))

    def start(self, behave=lambda request: {}, *, plan=None, **worker):
        self.worker = support.MockWorker(self.clock, behave, **worker)
        self.meter = support.meter(self.rules, self.worker, self.clock, lambda e: self.instances[e["instance_id"]])
        return campaign.Campaign(self.folder / "run", plan or self.plan, self.rules, self.worker, self.models,
                                 authorization_sha256="c" * 64, meter=self.meter, now=lambda: "TEST_ONLY")

    def journal(self):
        return Journal(self.folder / "run/journal.jsonl")


class CampaignTests(CampaignFixture):
    def test_every_run_is_fresh_and_recorded(self):
        path = self.start().run()
        self.assertEqual(len(self.worker.calls), 2 * 2 * 3)
        self.assertEqual({c["mode"] for c in self.worker.calls}, {"direct"})
        self.assertFalse([c for c in self.worker.calls if "snapshot" in c])
        results = campaign.Results(path, self.rules, allow_test=True)
        self.assertTrue(results.complete)
        self.assertEqual(len(results.triple("one", "A")), 3)
        record = results.triple("one", "B")[0]
        for name in ("campaign_id", "mode", "role", "cohort", "canonical_sha256", "rep", "attempt", "policy", "threshold",
                     "model_sha256", "worker_sha256", "protocol_sha256", "plan_sha256", "caps", "resources", "timing",
                     "raw_sha256", "status", "proof", "witness", "UB", "LB", "objective", "metrics", "qualification"):
            self.assertIn(name, record)
        with self.assertRaisesRegex(ValueError, "[Tt]est-only"):
            campaign.Results(path, self.rules)

    def test_three_infrastructure_attempts_then_incomplete(self):
        path = self.start(lambda r: dict(sleep=5.) if r["instance"]["instance_id"] == "one" else {}).run()
        self.assertEqual(sum(c["instance"]["instance_id"] == "one" for c in self.worker.calls), 2 * 3 * 3)
        journal = self.journal()
        self.assertEqual(len(journal.of("attempt_rejected")), 18)
        self.assertEqual(len(list((self.folder / "run/attempts").glob("*/*/stdout.jsonl"))), 18 + 6)
        self.assertTrue(all("raw_sha256" in r and r["reason"] for r in journal.of("attempt_rejected")))
        results = campaign.Results(path, self.rules, allow_test=True)
        self.assertFalse(results.complete)
        self.assertIsNone(results.triple("one", "A"))

    def test_retry_then_success(self):
        failures = iter([True])
        self.start(lambda r: dict(reason="GLOBAL_DEADLINE") if next(failures, False) else {}).run()
        self.assertEqual(len(self.worker.calls), 13)
        self.assertEqual([r["attempt"] for r in self.journal().of("attempt_qualified")].count(2), 1)

    def test_real_limits_are_never_retried(self):
        self.start(lambda r: dict(proven=False, final=119.98)).run()
        self.assertEqual(len(self.worker.calls), 12)
        self.assertFalse(self.journal().of("attempt_rejected"))

    def test_bad_evidence_stops_the_campaign_for_good(self):
        run = self.start(lambda r: dict(change=dict(UB=0)))
        with self.assertRaises(ProtocolError):
            run.run()
        self.assertEqual(len(self.worker.calls), 1)
        with self.assertRaisesRegex(ProtocolError, "blocked"):
            self.start().run()

    def test_objective_conflict(self):
        self.instances["one"] = support.make_instance(support.HARD, 3, "one")
        better = support.optimum(support.HARD, 3)
        orders = {support.ktns(support.HARD, 3, order): list(order)
                  for order in itertools.permutations(range(5))}

        def behave(request):
            if request["instance"]["instance_id"] != "one":
                return {}
            rule = {}
            if "branching_policy" in request:
                rule["change"] = dict(UB=better, valid_LB=better, optimal_objective=better, witness=orders[better])
            return rule
        self.assertLess(better, support.ktns(support.HARD, 3, range(5)))
        with self.assertRaisesRegex(ProtocolError, "disagree"):
            self.start(behave).run()

    def test_model_change_during_the_run(self):
        def behave(request):
            self.model_file.write_bytes(b"changed")
            return {}
        with self.assertRaisesRegex(ProtocolError, "Model file changed"):
            self.start(behave).run()

    def test_changed_instance_file_is_refused(self):
        entries = [dict(self.plan["instances"][0], canonical_sha256="0" * 64)]
        plan = schedule.build("final", entries, self.plan["configurations"], self.rules, evidence=self.plan["evidence"])
        with self.assertRaisesRegex(ProtocolError, "Instance file changed"):
            self.start(plan=plan).run()
        self.assertEqual(self.worker.calls, [])

    def test_resume_after_interruption(self):
        calls = iter(range(100))

        def behave(request):
            if next(calls) == 4:
                raise KeyboardInterrupt
            return {}
        with self.assertRaises(KeyboardInterrupt):
            self.start(behave).run()
        with (self.folder / "run/journal.jsonl").open("ab") as stream:
            stream.write(b'{"torn')
        path = self.start().run()
        self.assertEqual(len(self.worker.calls), 8)
        self.assertTrue(campaign.Results(path, self.rules, allow_test=True).complete)
        self.assertTrue(list((self.folder / "run").glob("journal.jsonl.torn-*")))
        self.start().run()
        self.assertEqual(self.worker.calls, [])

    def test_changed_identity_is_refused(self):
        self.start().run()
        with self.assertRaisesRegex(ValueError, "different frozen file"):
            self.start(sha256="d" * 64).run()
        with patch.object(campaign, "environment", return_value=dict(host="other")), self.assertRaises(ValueError):
            self.start().run()
        with patch.object(campaign, "source_digests", return_value={}), self.assertRaises(ValueError):
            self.start().run()
        other = schedule.build("final", self.plan["instances"][:1], self.plan["configurations"], self.rules,
                               evidence=self.plan["evidence"])
        with self.assertRaises(ValueError):
            self.start(plan=other).run()
        self.model_file.write_bytes(b"other model")
        with self.assertRaisesRegex(ValueError, "Model file changed"):
            self.start()

    def test_tampering_is_found(self):
        path = self.start().run()
        journal = self.folder / "run/journal.jsonl"
        original = journal.read_bytes()
        lines = original.splitlines(keepends=True)
        qualified = next(i for i, line in enumerate(lines) if b"attempt_qualified" in line)
        for name, data in {"edit": original.replace(b'"rep":1', b'"rep":2', 1), "delete": b"".join(lines[:3] + lines[4:]),
                           "duplicate": b"".join([*lines[:qualified + 1], *lines[qualified:]]),
                           "truncate": b"".join(lines[:-3])}.items():
            journal.write_bytes(data)
            with self.subTest(name), self.assertRaises(ValueError):
                campaign.Results(path, self.rules, allow_test=True)
        journal.write_bytes(original)
        raw = next((self.folder / "run/attempts").glob("*/1/stdout.jsonl"))
        raw.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Raw attempt"):
            campaign.Results(path, self.rules, allow_test=True)
        with self.assertRaisesRegex(ValueError, "Raw attempt"):
            self.start().run()

    def test_duplicate_record_with_a_valid_chain(self):
        self.start().run()
        journal = self.journal()
        entry = next(e for e in journal.entries if e["kind"] == "attempt_qualified")
        journal.append("attempt_qualified", entry["data"])
        with self.assertRaisesRegex(ValueError, "twice"):
            campaign.State(self.journal(), self.plan)

    def test_lock_and_memory_refusal(self):
        run = self.start()
        with exclusive(campaign.HOST_LOCK), self.assertRaisesRegex(ValueError, "lock"):
            run.run()

        def refuse():
            raise Refused("not enough memory")
        self.worker.preflight = refuse
        with self.assertRaises(Refused):
            run.run()
        self.assertEqual((self.worker.calls, self.journal().of("attempt_started")), ([], []))


class MatchedTests(CampaignFixture):
    mode = "matched"

    def test_one_snapshot_per_repetition_and_one_pe_arm(self):
        path = self.start().run()
        preprocess = [c for c in self.worker.calls if c["mode"] == "preprocess"]
        arms = [c for c in self.worker.calls if c["mode"] == "solve"]
        self.assertEqual((len(preprocess), len(arms)), (2 * 3, 2 * 3 * 3))
        self.assertEqual(sum(c["algorithm"] == "PE" for c in arms), 2 * 3)
        results = campaign.Results(path, self.rules, allow_test=True)
        for name in self.instances:
            for rep in (1, 2, 3):
                used = {results.state.qualified[name, rep, c["config_id"]]["snapshot_id"] for c in self.plan["configurations"]}
                self.assertEqual(used, {results.state.qualified[name, rep, "snapshot"]["snapshot_id"]})
        self.assertTrue(results.complete)
        order = [(c["mode"], c["instance"]["instance_id"]) for c in self.worker.calls]
        self.assertTrue(all(order[k][0] == "preprocess" for k in range(0, 24, 4)))

    def test_no_final_arm_without_a_routable_snapshot(self):
        none = dict(status="ERROR", termination_reason="NO_VERIFIED_PREPROCESS_INCUMBENT", UB=None, LB=0, witness=[],
                    stages={}, stage_seconds=1.)
        path = self.start(lambda r: dict(preproven=True) if r["instance"]["instance_id"] == "one"
                          else dict(state=copy.deepcopy(none), prep=1.)).run()
        self.assertEqual(len(self.worker.calls), 6)
        self.assertEqual({s["reason"] for s in self.journal().of("arm_skipped")},
                         {"PREPROCESS_PROVEN", "NO_VERIFIED_PREPROCESS_INCUMBENT"})
        self.assertTrue(campaign.Results(path, self.rules, allow_test=True).complete)


class WatchdogTests(unittest.TestCase):
    """A sleeping dummy process stands in for the solver."""

    def worker(self, code, **changes):
        folder = support.temporary(self)
        (folder / "dummy.bin").write_bytes(b"x")
        (folder / BUILD_FILE).write_bytes(dumps(support.BUILD))
        rules = protocol.for_tests(worker_memory_bytes=256 * 1024**2, **changes)
        worker = NativeWorker(folder / "dummy.bin", rules)
        worker.command = [sys.executable, "-c", code]
        return worker, folder / "attempt"

    def test_kill_leaves_no_process_and_keeps_flushed_events(self):
        code = ("import os,time; print('{\"event\":\"accepted\",\"pid\":%d}' % os.getpid(), flush=True); "
                "print('{\"torn', end='', flush=True); time.sleep(60)")
        worker, folder = self.worker(code)
        run = worker.run(dict(mode="direct"), folder, 1.5)
        self.assertEqual((run.reason, len(run.events), len(run.arrivals)), ("STAGE_TIME_LIMIT", 1, 1))
        self.assertTrue(run.began < run.arrivals[0] < run.ended)
        self.assertLess(run.wall, 2.5)
        self.assertFalse(psutil.pid_exists(run.events[0]["pid"]))
        self.assertEqual(worker.memory.active, {})
        run.seal()
        self.assertEqual(set(run.raw), {"request.json", "stdout.jsonl", "stderr.txt"})

    def test_crash_and_refused_memory(self):
        worker, folder = self.worker("raise SystemExit(7)")
        self.assertEqual(worker.run({}, folder, 5.).reason, "PROCESS_ERROR")
        worker.memory.limit = 1
        with self.assertRaises(Refused):
            worker.preflight()
        with self.assertRaises(Refused):
            worker.run({}, folder.with_name("second"), 5.)

    def test_debug_build_is_refused(self):
        worker, folder = self.worker("")
        (folder.parent / BUILD_FILE).write_bytes(dumps(dict(build_type="Debug")))
        with self.assertRaisesRegex(ValueError, "Release"):
            NativeWorker(worker.path, worker.protocol)


class JournalTests(unittest.TestCase):
    def test_partial_line_is_kept_aside(self):
        path = support.temporary(self) / "j.jsonl"
        journal = Journal(path)
        journal.append("a", dict(x=1))
        committed = path.read_bytes()
        path.write_bytes(committed + b'{"seq":1')
        torn = Journal(path)
        with self.assertRaises(ValueError):
            torn.append("b", {})
        torn.repair()
        torn.append("b", {})
        self.assertEqual([e["kind"] for e in Journal(path).entries], ["a", "b"])
        path.write_bytes(committed[:-1] + b" \n")
        self.assertEqual(len(Journal(path).entries), 1)
        path.write_bytes(b"garbage\n" + committed)
        with self.assertRaises(ValueError):
            Journal(path)

    def test_admission_needs_the_full_allowance(self):
        from campaign_resources import AdmissionError
        from experiments.r2_r5_r8.worker import full_grant_memory
        memory = full_grant_memory(1024**2)
        token = object()
        self.assertEqual(memory.acquire(token, 1024**2), 1024**2)
        memory.release(token)
        with self.assertRaises(AdmissionError):
            memory.acquire(object(), 10**18)


if __name__ == "__main__":
    unittest.main()
