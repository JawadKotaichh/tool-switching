"""Hand-calculated checks of the metrics, intervals, verdicts, verification and the report."""
from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from experiments.phase4_hard_literature_v1 import analyze, journal, manifest, run
from experiments.phase4_hard_literature_v1.tests import support
from experiments.phase4_hard_literature_v1.tests.support import PROTOCOL, Study, result
from experiments.r2_r5_r8.common import csv_bytes, csv_rows, dumps, read


def rows(*pairs, base="C1", candidate="C2"):
    return [{base: result(i, base, **a), candidate: result(i, candidate, **b)} for i, (a, b) in enumerate(pairs)]


HAND = rows((dict(t=100.), dict(t=50.)),                                   # both prove, 50 s saved
            (dict(proven=False, UB=30, LB=20), dict(t=200., UB=25)),       # gained proof, 1000 s saved
            (dict(t=300.), dict(proven=False)),                            # lost proof, 900 s lost
            (dict(proven=False, UB=30, LB=20), dict(proven=False, UB=28, LB=21)),  # gap 10 -> 7
            (dict(proven=False, UB=None, LB=None, nodes=None), dict(proven=False)))  # missing gap


class MetricTests(unittest.TestCase):
    def test_paired_numbers_by_hand(self):
        c = analyze.compare(HAND, "C1", "C2")
        self.assertEqual([c[k] for k in ("pairs", "both_proved", "only_base", "only_candidate", "neither", "net_proofs")], [5, 1, 1, 1, 2, 0])
        self.assertEqual((c["base_seconds"], c["candidate_seconds"], c["saving_seconds"]), (100 + 1200 + 300 + 1200 + 1200, 50 + 200 + 1200 * 3, 150))
        self.assertAlmostEqual(c["saving_percent"], 100 * 150 / 4000)
        self.assertEqual((c["base_par2"], c["candidate_par2"]), (100 + 300 + 3 * 2400, 50 + 200 + 3 * 2400))
        self.assertEqual((c["faster"], c["slower"], c["tied"], c["materially_faster"], c["materially_slower"]), (2, 1, 2, 2, 1))
        self.assertEqual((c["gross_gain_seconds"], c["saving_without_top1"], c["saving_without_top3"]), (1050, -850, -900))
        self.assertAlmostEqual(c["top1_gain_share"], 1000 / 1050)
        self.assertEqual((c["joint_unproved"], c["gap_pairs"], c["gap_missing"], c["gap_change_sum"], c["ub_change_sum"], c["lb_change_sum"]), (2, 1, 1, -3, -2, 1))
        self.assertAlmostEqual(c["joint_proof_time_ratio_geomean"], .5)
        self.assertEqual((c["joint_proof_ratios"], c["pi_joint_proofs"]), (1, 1))

    def test_material_change_needs_both_limits(self):
        c = analyze.compare(rows((dict(t=.5), dict(t=.45)), (dict(t=100.), dict(t=99.5)), (dict(t=5.), dict(t=4.8))), "C1", "C2")
        self.assertEqual((c["faster"], c["materially_faster"]), (3, 1))

    def test_failures_are_charged_but_kept_apart(self):
        c = analyze.compare(rows((dict(t=100.), dict(proven=False, status="ERROR")), (dict(t=100.), dict(t=90.))), "C1", "C2")
        self.assertEqual((c["candidate_failures"], c["saving_seconds"], c["pairs_without_failures"], c["saving_without_failures"]), (1, -1090, 1, 10))
        self.assertEqual(analyze.difficulty(result(proven=False, status="ERROR")), "error or resource")
        s = analyze.summarize([{"C2": result(0, "C2", proven=False, status="RESOURCE_LIMIT")}], "C2")
        self.assertEqual((s["RESOURCE_LIMIT"], s["TIME_LIMIT_FINAL"], s["proofs"]), (1, 0, 0))

    def test_nodes_only_from_joint_pi_proofs(self):
        c = analyze.compare(rows((dict(t=10., nodes=100), dict(t=12., nodes=50)), (dict(proven=False, nodes=1000), dict(proven=False, nodes=10)),
                                 (dict(t=5., nodes=7, route="PE"), dict(t=5., nodes=7, route="PE"))), "C1", "C2")
        self.assertEqual((c["pi_pairs"], c["pi_joint_proofs"], c["base_nodes"], c["candidate_nodes"], c["fewer_nodes_but_slower"]), (2, 1, 100, 50, 1))
        self.assertEqual((c["base_observed_nodes_all_pi"], c["candidate_observed_nodes_all_pi"]), (1100, 60))

    def test_missing_partners_are_left_out(self):
        partial = [*HAND, {"C1": result(9, "C1")}]
        self.assertEqual(analyze.compare(partial, "C1", "C2")["pairs"], 5)
        self.assertEqual(analyze.compare([{"C1": result(9, "C1")}], "C1", "C2"), dict(base="C1", candidate="C2", pairs=0))

    def test_difficulty_bins(self):
        found = [analyze.difficulty(result(t=t)) for t in (.5, 1., 10., 60., 1200.)] + [analyze.difficulty(result(proven=False))]
        self.assertEqual(found, [analyze.BINS[i] for i in (0, 1, 2, 3, 3, 4)])

    def test_exact_test_and_holm(self):
        self.assertEqual(analyze.mcnemar(0, 0), 1.)
        self.assertAlmostEqual(analyze.mcnemar(0, 5), 2 / 32)
        self.assertAlmostEqual(analyze.mcnemar(1, 7), 2 * 9 / 256)
        self.assertEqual(analyze.mcnemar(3, 3), 1.)
        for got, want in zip(analyze.holm([.01, .04, .03, .5]), [.04, .09, .09, .5]):
            self.assertAlmostEqual(got, want)

    def test_bootstrap_is_fixed_and_keeps_cell_sizes(self):
        settings = PROTOCOL["bootstrap"]
        values, cells = [(1., 0), (3., 1), (10., 0), (10., 0)], ["a", "a", "b", "b"]
        first, second = analyze.bootstrap(values, cells, settings), analyze.bootstrap(values, cells, settings)
        self.assertTrue((first == second).all())
        self.assertEqual((first[0][0], first[1][0]), (22., 26.))  # cell b always adds 20; cell a adds 2 to 6

    def test_interaction_and_correlation(self):
        data = [{"C1": result(0, "C1", t=100.), "C4": result(0, "C4", t=90.), "C2": result(0, "C2", proven=False), "C5": result(0, "C5", t=50.),
                 "C3": result(0, "C3", t=100.), "C6": result(0, "C6", t=90.)}]
        old, m3 = analyze.interaction(data, PROTOCOL)
        self.assertEqual((old["proofs"], old["seconds"]), (1, (50 - 1200) - (90 - 100)))
        self.assertEqual((m3["proofs"], m3["seconds"]), (0, 0))
        self.assertAlmostEqual(analyze.spearman([1, 2, 3], [10, 20, 30]), 1.)
        self.assertIsNone(analyze.spearman([1, 1, 1], [1, 2, 3]))


class VerdictTests(unittest.TestCase):
    def of(self, *pairs):
        return analyze.direction(analyze.compare(rows(*pairs), "C1", "C2"))

    def test_direction_rule(self):
        proven, open_ = lambda t: dict(t=t), dict(proven=False)
        self.assertEqual(self.of((open_, proven(100.))), "supported")
        self.assertEqual(self.of((proven(100.), open_)), "not supported")
        self.assertEqual(self.of((proven(100.), proven(50.))), "supported")
        self.assertEqual(self.of((proven(50.), proven(100.))), "not supported")
        self.assertEqual(self.of((open_, proven(1190.)), (proven(10.), proven(900.))), "mixed")
        self.assertEqual(self.of((proven(100.), proven(50.)), (dict(proven=False, UB=20, LB=10), dict(proven=False, UB=22, LB=10))), "mixed")
        self.assertEqual(self.of((open_, open_)), "not supported")
        self.assertEqual(analyze.direction(dict(pairs=0)), "unassessable")

    def test_search_verdict_needs_fewer_nodes(self):
        good = analyze.compare(rows((dict(t=100., nodes=100), dict(t=50., nodes=40))), "C1", "C2")
        bad = analyze.compare(rows((dict(t=100., nodes=100), dict(t=50., nodes=140))), "C1", "C2")
        self.assertEqual((analyze.search_verdict(good), analyze.search_verdict(bad)), ("supported", "mixed"))

    def test_no_verdict_before_the_primary_cases_finish(self):
        data = {"i0": {c: result(0, c) for c in analyze.CONFIGS}}
        found, full, _ = analyze.verdicts(data, PROTOCOL)
        self.assertFalse(full)
        self.assertEqual(set(found.values()), {"unassessable"})
        self.assertNotIn("mcnemar_p", {k for r in analyze.analysis(data, PROTOCOL)["paired"] for k in r})

    def test_full_primary_set_gives_verdicts_and_four_tests(self):
        data = {}
        for i in range(80):
            data[f"i{i}"] = {c: result(i, c, cohort="CR30" if i % 2 else "CA30", C=(15, 17, 20, 25)[i % 4], proven=i < (20 if c in ("C1", "C4") else 30),
                                       t=100. if c in ("C1", "C4") else 60., nodes=100 if c in ("C1", "C4") else 60) for c in analyze.CONFIGS}
        found = analyze.analysis(data, PROTOCOL)
        self.assertTrue(found["full"])
        self.assertEqual((found["verdicts"]["H1a"], found["verdicts"]["H1b"], found["verdicts"]["H3"], found["verdicts"]["H2"]),
                         ("supported", "supported", "supported", "not supported"))
        tested = [r for r in found["paired"] if "holm_p" in r]
        self.assertEqual({(r["base"], r["candidate"]) for r in tested}, set(analyze.PRACTICAL))
        self.assertAlmostEqual(tested[0]["mcnemar_p"], 2 / 2**10)
        self.assertEqual(len([r for r in found["paired"] if r["scope"] == "primary 80"]), 15)


class ReportTests(unittest.TestCase):
    def finished(self, stop=False):
        study = Study(self, 2)
        for name, value in (("instances.csv", csv_bytes(list(study.entries[0]), study.entries)),
                            ("models.json", dumps({k: dict(v, name=k) for k, v in support.MODELS.items()})),
                            ("exposure.csv", csv_bytes([*support.exposure(study.entries)[0], "cohort", "training_pool_not_fitted"],
                                                       [dict(r, cohort="CR30", training_pool_not_fitted=False) for r in support.exposure(study.entries)])),
                            ("environment.json", dumps(dict(signature=dict(worker_sha256="w"))))):
            journal.write(study.root / "manifest" / name, value)
        journal.write(study.root / "preflight/fidelity.md", b"# Fidelity\n\n- text\n")
        journal.write(study.root / "preflight/verification.json",
                      dict(status="PASS", frozen_sha256=manifest.frozen_digest(study.root), revision=dict(head="abc")))
        if stop:
            seen = []

            def play(request):
                seen.append(1)
                if len(seen) == 9:
                    journal.write(study.root / "campaign/stop.json", dict(mode="after-arm"))
                return {}
            study.worker.script = play
        study.campaign().run()
        return study

    def patches(self, study):
        return (patch.object(manifest, "check_frozen", lambda root, protocol: None), patch.object(manifest, "roster", lambda: study.entries),
                patch.object(manifest, "load_instance", lambda e: study.instances[e["instance_id"]]))

    def verified(self, study):
        a, b, c = self.patches(study)
        with a, b, c:
            data, found = analyze.write_summary(study.root, PROTOCOL)
            return data, found, analyze.verify(study.root, PROTOCOL)

    def test_verification_recomputes_and_finds_changes(self):
        study = self.finished()
        _, _, value = self.verified(study)
        # The mocked plan is smaller than 130 instances. That must be the only problem.
        self.assertEqual([p.split(":")[0] for p in value["problems"]], ["frozen inputs"], value["problems"])
        path = study.root / "summary/groups.csv"
        path.write_text(path.read_text(encoding="utf-8").replace("all 130,C1,2,2", "all 130,C1,2,1"), encoding="utf-8")
        a, b, c = self.patches(study)
        with a, b, c:
            self.assertTrue(any(p.startswith("summary tables") for p in analyze.verify(study.root, PROTOCOL)["problems"]))

    def test_partial_report_makes_no_claims(self):
        study = self.finished(stop=True)
        data, found, value = self.verified(study)
        a, b, c = self.patches(study)
        with a, b, c:
            analyze.plots(data, PROTOCOL, study.root / "summary/plots")
            text = analyze.report(study.root, PROTOCOL, data, found, dict(value, status="PARTIAL"))
        self.assertIn("interim report", text)
        self.assertIn("Finished instances: 1 of 2", text)
        self.assertNotIn("| supported |", text)
        self.assertNotIn("Holm-adjusted", text)
        self.assertEqual(len(list((study.root / "summary/plots").glob("*.svg"))), 8)
        self.assertEqual(len(data["fixture-1"]), 1)

    def test_every_figure_and_table_works_with_all_kinds_of_results(self):
        folder = support.temporary(self)
        data = {}
        for i, status in enumerate(("PROVEN", "PREPROCESS_PROVEN", "TIME_LIMIT_FINAL", "TIME_LIMIT_PREPROCESS", "ERROR", "RESOURCE_LIMIT")):
            shared = status in ("PREPROCESS_PROVEN", "TIME_LIMIT_PREPROCESS")
            data[f"i{i}"] = {c: result(i, c, status=status, proven="PROVEN" in status, route=None if shared else "PI", executed=not shared,
                                       cohort=("CR30", "YA20")[i % 2]) for c in analyze.CONFIGS}
        analyze.plots(data, PROTOCOL, folder)
        found = analyze.analysis(data, PROTOCOL)
        self.assertGreater(len(analyze.table(found["paired"])), 1000)

    def test_flat_rows_have_every_agreed_column(self):
        study = self.finished()
        table = csv_rows(study.root / "summary/runs.csv")
        self.assertEqual(len(table), 12)
        self.assertEqual(tuple(table[0]), analyze.RUN_COLUMNS)
        for name in ("p", "f", "charged_seconds", "snapshot_sha256", "exposure_old", "incompatibility", "session", "attempt", "payload_sha256"):
            self.assertTrue(all(r[name] != "" for r in table), name)
        self.assertEqual(json.loads(json.dumps(read(study.root / "campaign/progress.json")))["state"], "COMPLETE")
        self.assertEqual(run.COMPLETE, 0)


if __name__ == "__main__":
    unittest.main()
