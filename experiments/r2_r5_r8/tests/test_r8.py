"""R8: configurations, threshold selection, release gate, contrasts and command line."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import copy
import io
import json
import unittest
from unittest.mock import patch

from experiments.r2_r5_r8 import cli, configs, external, plans, protocol, release, rosters, selection, summary
from experiments.r2_r5_r8.common import RESULTS, Blocked, dumps, read, sha
from experiments.r2_r5_r8.tests import support

ORDER = (4, 0, 1, 2, 3, 5, 6, 7, 8, "always_pi", "always_pe")


class ConfigurationTests(unittest.TestCase):
    models = {p: dict(method=p, sha256=c * 64) for p, c in (("mlp", "a"), ("xgboost", "b"))}

    def test_the_four_configurations(self):
        chosen = dict(classical=2, mlp="always_pe", xgboost=7)
        found = {c["config_id"]: c for c in configs.final_configs(self.models, chosen)}
        self.assertEqual({k: (c["policy"], c["threshold"], c["model_sha256"]) for k, c in found.items()}, {
            "r8:A": ("classical", 4, None), "r8:C": ("classical", 2, None),
            "r8:B/mlp": ("mlp", 4, "a" * 64), "r8:D/mlp": ("mlp", "always_pe", "a" * 64),
            "r8:B/xgboost": ("xgboost", 4, "b" * 64), "r8:D/xgboost": ("xgboost", 7, "b" * 64)})
        self.assertEqual({tuple(sorted(c)) for c in found.values()},
                         {("config_id", "model_sha256", "policy", "threshold")})  # no other setting can differ

    def test_routing(self):
        for upper, threshold, expected in ((7, 4, "PE"), (8, 4, "PI"), (1, 0, "PE"), (3, 0, "PE"), (4, 0, "PI"),
                                           (0, "always_pi", "PI"), (99, "always_pe", "PE")):
            with self.subTest(upper=upper, threshold=threshold):  # m - C = 3
                self.assertEqual(configs.route(upper, 8, 5, threshold), expected)
        for bad in ("4", None, True, 4.0):
            with self.assertRaises(ValueError):
                configs.route(5, 8, 5, bad)

    def test_validation_and_matched_arms(self):
        names = [c["config_id"] for c in configs.validation_configs(self.models, ORDER)]
        self.assertEqual((len(names), len(set(names))), (33, 33))
        arms = configs.matched_configs(self.models)
        self.assertEqual([a["algorithm"] for a in arms].count("PE"), 1)
        self.assertEqual([a["model_sha256"] for a in arms], [None, None, "a" * 64, "b" * 64])

    def test_model_manifest(self):
        folder = support.temporary(self)
        path = support.model_manifest(folder)
        self.assertEqual(list(configs.load_models(path, allow_test=True, root=folder)[1]), ["mock-mlp"])
        with self.assertRaisesRegex(ValueError, "test-only"):
            configs.load_models(path, root=folder)
        for name, change in {"hash": dict(sha256="0" * 64), "schema": dict(feature_schema_sha256="0" * 64),
                             "method": dict(method="forest"), "name": dict(policy="classical"), "training": dict(training={}),
                             "path": dict(path="../x")}.items():
            with self.subTest(name), self.assertRaises(ValueError):
                configs.load_models(support.model_manifest(folder, **change), allow_test=True, root=folder)
        empty = folder / "empty.json"
        empty.write_bytes(dumps(dict(schema_version=1, kind="frozen_models", models=[])))
        with self.assertRaises(Blocked):
            configs.load_models(empty)


class ChoiceTests(unittest.TestCase):
    def pick(self, **changes):
        scores = {t: (5, 100) for t in ORDER}
        scores.update({(int(k[1:]) if k[1:].isdigit() else k): v for k, v in changes.items()})
        return selection.choose(scores, ORDER)

    def test_order_of_rules(self):
        self.assertEqual(self.pick(), 4)                                 # full tie
        self.assertEqual(self.pick(t2=(6, 9999)), 2)                     # more proofs beat less time
        self.assertEqual(self.pick(t2=(5, 99), t0=(4, 1)), 2)            # then less time
        self.assertEqual(self.pick(t4=(4, 1)), 0)                        # next in the fixed order, not the smallest
        self.assertEqual(self.pick(t7=(5, 50), always_pi=(5, 50)), 7)
        self.assertEqual(self.pick(always_pe=(6, 1)), "always_pe")

    def test_incomplete_grid(self):
        with self.assertRaises(ValueError):
            selection.choose({4: (1, 1)}, ORDER)

    def test_mean_charged_time_is_scored(self):
        records = [dict(proof=True, charged_seconds=s) for s in (1., 2., 9.)]
        self.assertEqual(selection.score([records, records]), (6, 8))


class PipelineFixture(support.Fixture):
    """The whole chain on mock workers: validation, selection, release, final runs, summary.

    The roster uses catalog entries for their static identity only. No solver sees them.
    """

    @classmethod
    def setUpClass(cls):
        cls.index = rosters.classical_index()
        cls.guard = rosters.ExternalGuard.frozen()
        groups = {}
        for row in cls.index.values():
            groups.setdefault(row["group_id"], []).append(row)
        singles = sorted((rows[0] for rows in groups.values() if len(rows) == 1),
                         key=lambda r: (r["n_jobs"], r["n_tools"], r["instance_id"]))
        cls.rows = [r for r in singles if r["n_tools"] > r["capacity"] + 1][:4]

    def setUp(self):
        super().setUp()
        roles = ("validation", "validation", rosters.CLASSICAL_FINAL, "train")
        self.roster = self.save("roster.json", support.roster(
            [support.catalog_entry(r, role) for r, role in zip(self.rows, roles)]))
        self.model_path = support.model_manifest(self.folder)
        self.sources = plans.Sources(index=self.index, guard=self.guard, external=support.external_fixture(),
                                     model_root=self.folder, allow_test=True, hashes=dict(classical_catalog_sha256="1" * 64,
                                                                  external_manifest_sha256="2" * 64,
                                                                  structure_groups_sha256="3" * 64))
        self.worker_file = self.folder / "worker.bin"
        self.worker_file.write_bytes(b"TEST_ONLY worker")
        self.behave = lambda request: {}

    def save(self, name, value):
        path = self.folder / name
        path.write_bytes(dumps(value))
        return path

    def named(self, path):
        return dict(path=str(path), sha256=sha(path))

    def plan(self, mode, models=None):
        value = plans.build(mode, self.roster, models or self.model_path, self.rules, self.sources)
        return value, self.save(f"plan-{mode}.json", value)

    def make_worker(self, path, rules):
        self.worker = support.MockWorker(self.clock, lambda r: self.behave(r), sha256=sha(path))
        return self.worker

    def make_meter(self, rules, worker):
        load = lambda entry: support.make_instance(support.JOBS, 3, entry["instance_id"])
        return support.meter(rules, worker, self.clock, load), nullcontext

    def document(self, kind, plan, models=None):
        facts = release.facts(plan, self.rules, support.MockWorker(self.clock, sha256=sha(self.worker_file)))
        approval = self.save("approval.json", dict(note="TEST_ONLY"))
        phases = {n: self.named(self.save(f"phase-{n}.json", dict(phase=n, status="complete"))) for n in "234"}
        return dict(facts, schema_version=1, kind=kind, test_only=True, scope=plan["mode"], approval=support.APPROVAL,
                    approval_artifact=self.named(approval), worker=self.named(self.worker_file),
                    rosters=self.named(self.roster), models=self.named(models or self.model_path),
                    completed_phases=phases)

    def start(self, kind, plan_path, document, modes):
        return release._start(plan_path, self.save("document.json", document), kind, modes, self.rules, self.sources,
                              self.make_worker, self.make_meter, self.folder / "campaigns")

    def validate(self):
        plan, path = self.plan("validation")
        return self.start("validation_authorization", path, self.document("validation_authorization", plan),
                          ("validation",))

    def select(self, index):
        path = self.save("selection.json", selection.select(index, self.rules, allow_test=True))
        return support.model_manifest(self.folder, selection=dict(self.named(path), result_index=str(index)))

    @staticmethod
    def optima(request):
        """Classical is best at 2. The learned policy is best at always_pe."""
        best = "always_pe" if "branching_policy" in request else 2
        return dict(final=10. if request.get("threshold") == best else 30.)


class PipelineTests(PipelineFixture):
    def test_full_chain_with_mock_release(self):
        self.behave = self.optima
        index = self.validate()
        self.assertEqual(len(self.worker.calls), 2 * 2 * 11 * 3)
        validation_ids = {r["instance_id"] for r in self.rows[:2]}
        self.assertEqual({c["instance"]["instance_id"] for c in self.worker.calls}, validation_ids)
        models = self.select(index)
        chosen = read(self.folder / "selection.json")
        self.assertEqual(chosen["selected"], {"classical": 2, "mock-mlp": "always_pe"})
        self.assertEqual((len(chosen["candidates"]), chosen["threshold_order"]), (22, list(ORDER)))
        self.assertTrue(all(c["repetitions"] == 6 for c in chosen["candidates"]))
        plan, path = self.plan("final", models)
        self.assertEqual({e["role"] for e in plan["instances"]}, {"classical_final_test", "external_final_test"})
        final = self.start("final_release", path, self.document("final_release", plan, models), ("final", "matched"))
        self.assertEqual(len(self.worker.calls), 3 * 4 * 3)
        value = summary.summarize(final, self.rules, allow_test=True)
        self.assertTrue(value["complete"] and value["test_only"])
        self.assertIn("not been established", value["caveat"])
        rows = {(c["contrast"], c["group"]): c for c in value["contrasts"]}
        self.assertEqual({g for _, g in rows}, {"classical/classical_final_test/fixture", "external/all",
                                                "external/nontrivial"})
        self.assertEqual({c for c, _ in rows}, {"A->B/mock-mlp", "A->D/mock-mlp", "C->D/mock-mlp", "A->C/mock-mlp",
                                                "B->D/mock-mlp"})
        everything = rows["A->C/mock-mlp", "external/all"]
        self.assertEqual((everything["originals"], rows["A->C/mock-mlp", "external/nontrivial"]["originals"]), (2, 1))
        self.assertAlmostEqual(everything["runtime_reduction_percent"], 100 * (1 - 31 / 51))
        self.assertIn("thresholds differ", rows["C->D/mock-mlp", "external/all"]["meaning"])
        plan, path = self.plan("matched", models)
        matched = self.start("final_release", path, self.document("final_release", plan, models), ("final", "matched"))
        value = summary.summarize(matched, self.rules, allow_test=True)
        self.assertIn("not end-to-end", value["measurement"])
        self.assertEqual({c["level"] for c in value["contrasts"]}, {"conditional diagnostic"})
        with self.assertRaisesRegex(ValueError, "direct validation"):
            selection.select(matched, self.rules, allow_test=True)
        with self.assertRaisesRegex(ValueError, "direct validation"):
            selection.select(final, self.rules, allow_test=True)

        # Any changed fact in the release must be refused before a worker starts.
        plan, path = self.plan("final", models)
        good = self.document("final_release", plan, models)
        changes = {key: "0" * 64 for key in release.FINAL_APPROVED if key != "model_files"}
        changes.update(model_files={"mock-mlp": "0" * 64}, scope="matched", kind="validation_authorization", approval={},
                       completed_phases={k: v for k, v in good["completed_phases"].items() if k != "4"},
                       approval_artifact=None, worker=dict(good["worker"], sha256="0" * 64),
                       rosters=dict(good["rosters"], sha256="0" * 64), models=self.named(self.model_path),
                       test_only=None)
        for key, wrong in changes.items():
            self.worker = None
            with self.subTest(key), self.assertRaises(ValueError):
                self.start("final_release", path, dict(good, **{key: wrong}), ("final", "matched"))
            self.assertFalse(self.worker and self.worker.calls)
        unfinished = dict(good["completed_phases"], **{"3": self.named(self.save("p3.json", dict(phase="3", status="open")))})
        with self.assertRaises(Blocked):
            self.start("final_release", path, dict(good, completed_phases=unfinished), ("final",))
        with self.assertRaisesRegex(ValueError, "cannot run"):
            self.start("validation_authorization", path, good, ("validation",))
        changed = copy.deepcopy(plan)
        changed["configurations"][0]["threshold"] = 1
        with self.assertRaises(ValueError):
            self.start("final_release", self.save("changed.json", changed), good, ("final",))

        # Production entry points refuse every test artifact.
        for call in (lambda: release.run_final(path, self.save("r.json", good)),
                     lambda: selection.select(index, protocol.load()), lambda: summary.summarize(final, protocol.load()),
                     lambda: plans.build("final", self.roster, models, protocol.load())):
            with self.assertRaises(ValueError):
                call()

        # A changed selection file or validation record breaks the final plan.
        stored = self.folder / "selection.json"
        original = stored.read_bytes()
        forged = json.loads(original)
        forged["selected"]["classical"] = 4
        stored.write_bytes(dumps(forged))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.plan("final", models)
        resigned = support.model_manifest(self.folder, selection=dict(self.named(stored), result_index=str(index)))
        with self.assertRaisesRegex(ValueError, "does not match its validation"):
            self.plan("final", resigned)

    def test_exact_tie_prefers_the_published_threshold(self):
        value = selection.select(self.validate(), self.rules, allow_test=True)
        self.assertEqual(value["selected"], {"classical": 4, "mock-mlp": 4})
        plan = dict(mode="final", evidence=dict(models={"mock-mlp": {}}, selection=dict(selected=value["selected"])))
        self.assertIn(("same tuned threshold/mock-mlp", "r8:C", "r8:D/mock-mlp",
                       "learned branching at one shared tuned threshold", "diagnostic"), list(summary.pairs(plan)))

    def test_proofs_outrank_time(self):
        def behave(request):
            if request["threshold"] == 6:
                return dict(final=90.)
            return dict(proven=False, final=119.98) if request["threshold"] == 3 else (
                dict(proven=False, final=119.98) if request["instance"]["instance_id"] == self.rows[0]["instance_id"]
                else dict(final=1.))
        self.behave = behave
        value = selection.select(self.validate(), self.rules, allow_test=True)
        self.assertEqual(set(value["selected"].values()), {6})

    def test_incomplete_validation_is_refused(self):
        self.behave = lambda r: dict(sleep=5.) if r["threshold"] == 8 else {}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            selection.select(self.validate(), self.rules, allow_test=True)

    def test_partial_grid_or_wrong_role_is_refused(self):
        real = plans.r8.validation_configs
        with patch.object(plans.r8, "validation_configs", lambda m, t: real(m, t[:-1])):
            index = self.validate()
        with self.assertRaisesRegex(ValueError, "exact threshold grid"):
            selection.select(index, self.rules, allow_test=True)
        with patch.object(selection, "Results") as results:
            results.return_value.plan = dict(mode="validation", evidence={}, instances=[dict(role="external_final_test")])
            with self.assertRaisesRegex(ValueError, "only see validation"):
                selection.select(index, self.rules, allow_test=True)

    def test_final_plan_needs_a_selection_and_a_corrected_roster(self):
        with self.assertRaisesRegex(Blocked, "no frozen threshold selection"):
            self.plan("final")
        with self.assertRaises(Blocked):
            plans.build("validation", self.folder / "missing.json", self.model_path, self.rules, self.sources)

    def test_validation_cannot_contain_external_data(self):
        row = next(iter(self.guard.buckets.values()))[0]
        entry = dict(support.catalog_entry(self.rows[0], "validation"), group_id=row["group_id"])
        path = self.save("bad.json", support.roster([entry]))
        with self.assertRaisesRegex(ValueError, "cannot be used"):
            plans.build("validation", path, self.model_path, self.rules, self.sources)


class ContrastTests(unittest.TestCase):
    def cell(self, charged, proofs=3, wall=None):
        return dict(complete=True, mean_charged_seconds=charged, mean_wall_seconds=wall or charged, proof_count=proofs,
                    proof_fraction=proofs / 3)

    def test_direction_and_pairing(self):
        cells = {("x", "A"): self.cell(100.), ("x", "B"): self.cell(50.), ("y", "A"): self.cell(300., 1),
                 ("y", "B"): self.cell(250., 3)}
        row = summary.contrast("A", "B", ["x", "y"], cells)
        self.assertEqual(row["runtime_reduction_percent"], 25)  # ratio of sums, not a mean of ratios
        self.assertAlmostEqual(summary.contrast("B", "A", ["x", "y"], cells)["runtime_reduction_percent"], -100 / 3)
        self.assertEqual((row["originals"], row["proved_repetitions_from"], row["proved_repetitions_to"],
                          row["more_proofs_from"], row["more_proofs_to"], row["equal_proofs"]), (2, 4, 6, 0, 1, 1))
        self.assertEqual((row["joint_proof_originals"], row["joint_proof_wall_ratio"]), (1, 2))

    def test_missing_evidence_gives_no_percentage(self):
        cells = {("x", "A"): self.cell(100.), ("x", "B"): dict(complete=False, qualified_repetitions=2)}
        row = summary.contrast("A", "B", ["x"], cells)
        self.assertEqual((row["runtime_reduction_percent"], row["complete_originals"]), (None, 0))
        self.assertIsNone(summary.contrast("A", "B", [], cells)["runtime_reduction_percent"])


class CommandTests(unittest.TestCase):
    def run_cli(self, *arguments):
        with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
            try:
                return cli.main(list(map(str, arguments))), out.getvalue()
            except SystemExit as error:
                return error.code, out.getvalue()

    def test_names_and_missing_inputs(self):
        self.assertEqual(self.run_cli("--help")[0], 0)
        self.assertEqual(self.run_cli("verify-rosters")[0], 3)
        self.assertEqual(self.run_cli("verify-rosters", "--rosters", "missing.json")[0], 3)
        self.assertEqual(self.run_cli("run-final", "--plan", "x", "--release", "missing.json")[0], 3)
        self.assertEqual(self.run_cli("run-validation", "--plan", "x", "--authorization", "missing.json")[0], 3)
        self.assertEqual(self.run_cli("prepare-external", "--archive", "missing.zip")[0], 3)
        self.assertEqual(self.run_cli("prepare-external", "--archive", __file__)[0], 2)
        for command in ("select-thresholds", "summarize", "plan"):
            self.assertNotEqual(self.run_cli(command)[0], 0)
        self.assertNotEqual(self.run_cli("run-final", "--plan", "x", "--release", "y", "--force")[0], 0)
        self.assertFalse((RESULTS / "campaigns").exists())

    def test_help_shows_no_bypass(self):
        text = "".join(self.run_cli(c, "--help")[1] for c in ("run-final", "run-validation", "plan", "select-thresholds"))
        for word in ("force", "test", "skip", "bypass"):
            self.assertNotIn(f"--{word}", text)

    def test_old_rosters_are_not_accepted(self):
        path = external.ROOT / "results/deployment_aware_pi_v1/manifests/rosters-v1.json"
        self.assertEqual(self.run_cli("verify-rosters", "--rosters", path)[0], 2)


if __name__ == "__main__":
    unittest.main()
