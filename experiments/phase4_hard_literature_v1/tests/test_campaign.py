"""Mocked checks of the inputs, the shared time budget, failures, checkpoints and resuming."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

from experiments.phase4_hard_literature_v1 import adapter, analyze, journal, manifest, run
from experiments.phase4_hard_literature_v1.adapter import Blocker, StopSignals
from experiments.phase4_hard_literature_v1.tests import support
from experiments.phase4_hard_literature_v1.tests.support import PROTOCOL, Study, script
from experiments.r2_r5_r8.common import CATALOG, ProtocolError, loads, read


class InputTests(unittest.TestCase):
    def test_roster_equals_the_appendix_and_its_fixed_order(self):
        rows = manifest.roster()
        self.assertEqual(len(rows), 130)
        self.assertEqual([sum(r["cohort"] == c for r in rows) for c in ("CR30", "CA30", "YA20", "YA25")], [40, 40, 40, 10])
        for cohort in manifest.PRIMARY:
            self.assertEqual([sum(r["cohort"] == cohort and r["C"] == c for r in rows) for c in (15, 17, 20, 25)], [10] * 4)
        self.assertEqual(rows[0]["instance_id"], "Crama__Tabela1__s3n001")
        self.assertEqual(rows[11]["instance_id"], "Catanzaro__Tabela1__datC10")
        self.assertEqual(rows[129]["instance_id"], "Yanasse__Tabela4__L21-9")

    def test_a_missing_or_changed_catalog_row_blocks(self):
        folder = support.temporary(self)
        text = CATALOG.read_text(encoding="utf-8")
        line = next(x for x in text.splitlines() if x.startswith("Crama__Tabela1__s3n001,"))
        for bad in (text.replace(line + "\n", ""), text.replace(line, line.replace("eb160dc6", "eb160dc7")), text.replace(line, line + "\n" + line)):
            (folder / "catalog.csv").write_text(bad, encoding="utf-8")
            with self.assertRaises(ProtocolError):
                manifest.roster(folder / "catalog.csv")

    def test_published_constants_and_six_configurations(self):
        self.assertEqual((PROTOCOL["total_seconds"], PROTOCOL["threshold"], PROTOCOL["short_stage_seconds"]), (1200., 4, .001))
        self.assertEqual(PROTOCOL["hgs"], dict(seed=42, population=20, offspring_batch=40, elite=10, closest=3, no_improvement=0))
        self.assertEqual([(c["id"], c["policy"], c["routing"]) for c in PROTOCOL["configurations"]],
                         [("C1", "classical", "published"), ("C2", "old", "published"), ("C3", "m3", "published"),
                          ("C4", "classical", "always_pi"), ("C5", "old", "always_pi"), ("C6", "m3", "always_pi")])
        for statistic, expected in ((3, "PE"), (4, "PE"), (5, "PI")):
            for config in PROTOCOL["configurations"]:
                route, published = run.choose_route(config, dict(route_statistic=statistic))
                self.assertEqual(published, expected)
                self.assertEqual(route, "PI" if config["routing"] == "always_pi" else expected)

    def test_models_resolve_and_a_wrong_hash_blocks(self):
        found = manifest.models(PROTOCOL)
        self.assertEqual({k: v["sha256"][:8] for k, v in found.items()}, dict(old="ca6d1b8c", m3="7a99fa97"))
        self.assertEqual(len(found["old"]["features"]), 31)
        self.assertEqual(found["old"]["features"], found["m3"]["features"])
        self.assertEqual(set(found["m3"]["timing_records"]), {"m3-s42-k2@4", "m3-s42-k2@always_pi"})
        wrong = json.loads(json.dumps(PROTOCOL))
        wrong["models"]["old"]["sha256"] = "0" * 64
        with self.assertRaises(ProtocolError):
            manifest.models(wrong)
        wrong = json.loads(json.dumps(PROTOCOL))
        wrong["models"]["m3"]["fit"] = "m3-s42-k3"
        with self.assertRaises(ProtocolError):
            manifest.models(wrong)

    def test_order_rotates_and_covers_every_configuration(self):
        self.assertEqual(manifest.arm_order(0), ["C1", "C2", "C3", "C4", "C5", "C6"])
        self.assertEqual(manifest.arm_order(7), ["C2", "C3", "C4", "C5", "C6", "C1"])
        plan = manifest.run_plan([dict(roster_index=i, instance_id=str(i), cohort="x") for i in range(130)])
        self.assertEqual(len({(r["instance_id"], r["config"]) for r in plan}), 780)

    def test_structure_by_hand(self):
        value = manifest.structure([[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]], 3)
        self.assertAlmostEqual(value["density"], .5)
        self.assertAlmostEqual(value["utilization"], 2 / 3)
        self.assertAlmostEqual(value["incompatibility"], 1 / 3)
        self.assertAlmostEqual(value["mean_jaccard"], (1 / 3 + 0 + 1 / 3) / 3)

    def test_code_never_reads_the_reserved_data(self):
        for path in manifest.PACKAGE.glob("*.py"):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("hadj_salem", text)
            self.assertNotIn("EXTERNAL", text)
            self.assertNotIn("load_classical", text)


class BudgetTests(unittest.TestCase):
    def study(self, pre=None, final=None, count=1):
        study = Study(self, count, script(pre, final), refresh=False)
        self.code = study.campaign().run()
        return study

    def test_the_whole_remaining_allowance_is_passed_on(self):
        for seconds in (0., 60., 95., 700.):
            with self.subTest(seconds=seconds):
                study = self.study(dict(seconds=seconds))
                p = study.record(0, "C1")["p"]
                self.assertAlmostEqual(p, seconds + .11, places=6)
                for call in study.finals():
                    self.assertAlmostEqual(call["cap"], 1200. - p, places=6)
                    self.assertAlmostEqual(call["native_final_seconds"], 1200. - p - min(.25, .1 * (1200. - p)), places=6)
                    self.assertEqual(call["final_cap"], call["native_final_seconds"])
                self.assertAlmostEqual(study.worker.calls[0]["cap"], 1200.)
                self.assertAlmostEqual(study.worker.calls[0]["native_preprocess_seconds"], 1199.75)

    def test_sixty_seconds_leaves_1140(self):
        study = self.study(dict(seconds=59.89))
        self.assertAlmostEqual(study.record(0, "C4")["final_allowance"], 1140., places=6)

    def test_a_quarter_second_is_still_used(self):
        study = self.study(dict(seconds=1199.64), dict(seconds=.05, launch=.01))
        record = study.record(0, "C4")
        self.assertAlmostEqual(record["final_allowance"], .25, places=6)
        self.assertTrue(record["executed_final"])

    def test_nothing_left_means_no_final_search(self):
        study = self.study(dict(seconds=1199.89))
        self.assertEqual(study.finals(), [])
        for c in analyze.CONFIGS:
            record = study.record(0, c)
            self.assertEqual((record["status"], record["charged_seconds"], record["executed_final"]), ("TIME_LIMIT_PREPROCESS", 1200., False))

    def test_preprocessing_proof_gives_six_shared_results(self):
        study = self.study(dict(proven=True, seconds=5.))
        self.assertEqual(self.code, run.COMPLETE)
        self.assertEqual(len(study.worker.calls), 1)
        rows = [study.record(0, c) for c in analyze.CONFIGS]
        self.assertEqual({r["status"] for r in rows}, {"PREPROCESS_PROVEN"})
        self.assertEqual(len({r["charged_seconds"] for r in rows}), 1)
        self.assertTrue(all(r["shared_preprocess"] and not r["executed_final"] and r["learned_decisions"] == 0 and r["model_load_seconds"] == 0
                            and r["model_sha256"] is None for r in rows))

    def test_killed_preprocessing_keeps_only_verified_evidence(self):
        study = self.study(dict(killed=True))
        record = study.record(0, "C2")
        self.assertEqual((record["status"], record["UB"], record["gap_absolute"], record["valid_witness"]), ("TIME_LIMIT_PREPROCESS", None, None, False))
        self.assertFalse((study.root / "instances/fixture-0/preprocess/snapshot.json").exists())
        instance = study.instances["fixture-0"]
        partial = support.preprocessing(instance)
        study = self.study(dict(killed=True, partial=[("PE_short", partial)]))
        record = study.record(0, "C2")
        self.assertEqual((record["status"], record["UB"], record["LB"]), ("TIME_LIMIT_PREPROCESS", partial["UB"], partial["LB"]))
        self.assertEqual(study.finals(), [])

    def test_late_preprocessing_proof_does_not_count(self):
        study = self.study(dict(proven=True, seconds=1200.5))
        record = study.record(0, "C1")
        self.assertEqual((record["status"], record["optimality_proven"], record["LB"]), ("TIME_LIMIT_PREPROCESS", False, None))

    def test_proof_at_and_after_the_deadline(self):
        # p = 10.11, so the final search has 1189.89 s. The mock adds 0.11 s for launch and shutdown.
        inside = self.study(dict(seconds=10.), dict(seconds=1189.7)).record(0, "C4")
        self.assertEqual((inside["status"], inside["optimality_proven"]), ("PROVEN", True))
        self.assertAlmostEqual(inside["charged_seconds"], 1199.92, places=6)
        late = self.study(dict(seconds=10.), dict(seconds=1190.)).record(0, "C4")
        self.assertEqual((late["status"], late["optimality_proven"], late["late_response"], late["charged_seconds"]), ("TIME_LIMIT_FINAL", False, True, 1200.))
        self.assertGreater(late["observed_seconds"], 1200.)
        self.assertLess(late["LB"], late["UB"])

    def test_final_timeout_native_and_killed(self):
        native = self.study(None, dict(proven=False, seconds=1198.7, native=dict(status="TIME_LIMIT"))).record(0, "C5")
        self.assertEqual((native["status"], native["charged_seconds"], native["par2_seconds"], native["nodes_final"]), ("TIME_LIMIT_FINAL", 1200., 2400., 11))
        self.assertLess(native["observed_seconds"], 1200.)
        killed = self.study(None, dict(killed=True)).record(0, "C5")
        self.assertEqual((killed["status"], killed["charged_seconds"], killed["nodes_final"], killed["bound_evidence"]),
                         ("TIME_LIMIT_FINAL", 1200., None, "preprocessing snapshot"))

    def test_same_snapshot_same_charge_and_fresh_runs(self):
        study = self.study(dict(seconds=30.))
        rows = {c: study.record(0, c) for c in analyze.CONFIGS}
        self.assertEqual(len({r["snapshot_sha256"] for r in rows.values()}), 1)
        self.assertEqual(len({r["p"] for r in rows.values()}), 1)
        self.assertEqual(len(study.finals()), 6)  # C1 to C3 repeat even when they run the same search
        for r in rows.values():
            self.assertAlmostEqual(r["observed_seconds"], r["p"] + r["f"])
            self.assertEqual(r["charged_seconds"], r["observed_seconds"])
        for call in study.finals():
            self.assertEqual("model_path" in call, "branching_policy" in call)
            self.assertFalse(call["algorithm"] == "PE" and "model_path" in call)

    def test_learning_is_used_only_in_final_pi(self):
        study = self.study()  # fixture: UB - (m - C) <= 4, so the published route is PE
        policies = {c: study.record(0, c) for c in analyze.CONFIGS}
        self.assertEqual({c: r["route"] for c, r in policies.items()}, dict(C1="PE", C2="PE", C3="PE", C4="PI", C5="PI", C6="PI"))
        self.assertEqual({c: r["effective_policy"] for c, r in policies.items()},
                         dict(C1="classical", C2="classical", C3="classical", C4="classical", C5="old", C6="m3"))
        self.assertEqual([policies[c]["learned_decisions"] for c in analyze.CONFIGS], [0, 0, 0, 0, 4, 4])
        self.assertEqual(policies["C3"]["model_load_seconds"], 0)
        self.assertGreater(policies["C6"]["model_load_seconds"], 0)
        self.assertEqual(policies["C6"]["model_sha256"], support.MODELS["m3"]["sha256"])
        self.assertNotIn("model_path", study.worker.calls[0])


class FailureTests(unittest.TestCase):
    def outcome(self, final, pre=None):
        study = Study(self, 1, script(pre, final), refresh=False)
        return study, study.campaign().run()

    def once(self, rule):
        """Apply a fault to the first final run only."""
        state = dict(left=1)

        def play(request):
            if request["mode"] == "solve" and state["left"]:
                state["left"] -= 1
                return rule
            return {}
        study = Study(self, 1, play, refresh=False)
        return study, study.campaign().run()

    def test_one_transient_fault_is_retried_and_kept(self):
        for rule in (dict(crash=True, reason="PROCESS_ERROR", exit_code=3221225477), dict(well_formed=False), dict(**{"raise": OSError("disk")})):
            with self.subTest(rule=rule):
                study, code = self.once(rule)
                self.assertEqual(code, run.COMPLETE)
                folder = study.root / "instances/fixture-0/C1/attempts"
                self.assertEqual(read(folder / "attempt-001/result.json")["status"], "ERROR")
                self.assertFalse(read(folder / "attempt-001/result.json")["terminal"])
                self.assertEqual(study.record(0, "C1")["attempt"], "attempt-002")
                self.assertTrue(study.record(0, "C1")["optimality_proven"])

    def test_second_transient_fault_is_a_final_error_and_others_continue(self):
        study, code = self.outcome(dict(crash=True, reason="PROCESS_ERROR", exit_code=1))
        self.assertEqual(code, run.COMPLETE)
        for c in analyze.CONFIGS:
            record = study.record(0, c)
            self.assertEqual((record["status"], record["charged_seconds"], record["nodes_final"], record["optimality_proven"]), ("ERROR", 1200., None, False))
        self.assertEqual(len(study.finals()), 12)

    def test_model_failure_never_falls_back(self):
        def play(request):
            if "model_path" in request:
                return dict(crash=True, partial=[("result", dict(status="ERROR", termination_reason="Nonfinite model score"))], exit_code=2)
            return {}
        study = Study(self, 1, play, refresh=False)
        self.assertEqual(study.campaign().run(), run.COMPLETE)
        self.assertEqual([study.record(0, c)["status"] for c in ("C4", "C5", "C6")], ["PROVEN", "ERROR", "ERROR"])

    def test_memory_is_its_own_class_without_retry(self):
        for rule in (dict(killed=True, reason="MEMORY_LIMIT"), dict(proven=False, native=dict(status="MEMORY_LIMIT"))):
            study, code = self.outcome(rule)
            self.assertEqual(code, run.COMPLETE)
            self.assertEqual((study.record(0, "C4")["status"], study.record(0, "C4")["charged_seconds"]), ("RESOURCE_LIMIT", 1200.))
            self.assertEqual(len(study.finals()), 6)

    def test_preprocessing_failures_reach_all_six(self):
        for rule, status, calls in ((dict(killed=True, reason="MEMORY_LIMIT"), "RESOURCE_LIMIT", 1), (dict(crash=True, reason="PROCESS_ERROR", exit_code=1), "ERROR", 2)):
            study, code = self.outcome(None, rule)
            self.assertEqual(code, run.COMPLETE)
            self.assertEqual({study.record(0, c)["status"] for c in analyze.CONFIGS}, {status})
            self.assertEqual(len(study.worker.calls), calls)

    def test_wrong_evidence_blocks_the_campaign(self):
        for native in (dict(witness=[0, 0, 1, 2, 3]), dict(UB=0), dict(snapshot_sha256="x"), dict(valid_LB=0), dict(learned_fallback_count=1, branching_policy="mlp")):
            with self.subTest(native=native):
                study, code = self.outcome(dict(native=native))
                self.assertEqual(code, run.BLOCKED)
                self.assertTrue((study.root / "campaign/blocked.json").exists())
                self.assertIsNone(study.record(0, "C1"))

    def test_different_optima_block(self):
        rows = [support.result(0, "C1", UB=20), support.result(0, "C2", UB=21)]
        with self.assertRaises(Blocker):
            run.check_family(rows)
        with self.assertRaises(Blocker):
            run.check_family([support.result(0, "C1", UB=20), support.result(0, "C2", proven=False, UB=25, LB=21)])

    def test_nonexact_pih_bound_is_never_promoted(self):
        instance = support.entry()[1]
        state = support.preprocessing(instance)
        state["stages"]["PIH_short"].update(certified_LB=state["UB"], nonexact_prunes=3)
        state["LB"] = state["UB"] - 1
        study, code = self.outcome(None, dict(native=dict(stages=state["stages"], LB=state["LB"])))
        self.assertEqual(code, run.BLOCKED)

    def test_premature_time_limit_is_not_a_timeout(self):
        study, _ = self.once(dict(proven=False, seconds=3., native=dict(status="TIME_LIMIT")))
        self.assertEqual(study.record(0, "C1")["attempt"], "attempt-002")

    def test_sleeping_host_is_an_interruption_and_reruns(self):
        study, code = self.once(dict(asleep=True, seconds=100.))
        self.assertEqual(code, run.COMPLETE)
        folder = study.root / "instances/fixture-0/C1/attempts/attempt-001"
        self.assertIn("HOST_SUSPENDED", read(folder / "interrupted.json")["reason"])
        self.assertFalse((folder / "result.json").exists())
        self.assertLess(study.record(0, "C1")["observed_seconds"], 10)


class CheckpointTests(unittest.TestCase):
    def stop_after(self, study, finals, mode="after-arm"):
        """Request a stop while the given final run is active."""
        state = dict(count=0)

        def play(request):
            if request["mode"] == "solve":
                state["count"] += 1
                if state["count"] == finals:
                    journal.write(study.root / "campaign/stop.json", dict(mode=mode))
            return {}
        study.worker.script = play

    def resume(self, study):
        (study.root / "campaign/stop.json").unlink(missing_ok=True)
        study.worker.script = lambda request: {}
        return study.campaign("two").run()

    def snapshot_files(self, root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in (root / "instances").rglob("*") if p.is_file()}

    def test_stop_after_arm_one_and_five_then_resume(self):
        for finals in (1, 5):
            with self.subTest(finals=finals):
                study = Study(self, 2, refresh=False)
                self.stop_after(study, finals)
                self.assertEqual(study.campaign().run(), run.STOPPED)
                self.assertEqual(len(study.finals()), finals)
                before = self.snapshot_files(study.root)
                self.assertEqual(self.resume(study), run.COMPLETE)
                self.assertEqual(len(study.finals()), 12)
                self.assertEqual(sum(c["mode"] == "preprocess" for c in study.worker.calls), 2)
                after = self.snapshot_files(study.root)
                self.assertTrue(all(after[k] == v for k, v in before.items()))

    def test_stop_after_instance(self):
        study = Study(self, 2, refresh=False)
        self.stop_after(study, 2, "after-instance")
        self.assertEqual(study.campaign().run(), run.STOPPED)
        self.assertEqual(len(study.finals()), 6)
        self.assertTrue((study.root / "instances/fixture-0/instance_complete.json").exists())
        self.assertFalse((study.root / "instances/fixture-1").exists())
        self.assertEqual(self.resume(study), run.COMPLETE)

    def test_crash_after_six_arms_before_the_instance_record(self):
        study = Study(self, 1, refresh=False)
        self.assertEqual(study.campaign().run(), run.COMPLETE)
        path = study.root / "instances/fixture-0/instance_complete.json"
        content = path.read_bytes()
        path.unlink()
        self.assertEqual(self.resume(study), run.COMPLETE)
        self.assertEqual(path.read_bytes(), content)
        self.assertEqual(len(study.worker.calls), 7)

    def test_crash_between_result_and_pointer_is_salvaged(self):
        for name, calls in (("preprocess", 7), ("C3", 7)):
            with self.subTest(name=name):
                study = Study(self, 1, refresh=False)
                study.campaign().run()
                (study.root / "instances/fixture-0/instance_complete.json").unlink()
                (study.root / f"instances/fixture-0/{name}/complete.json").unlink()
                self.assertEqual(self.resume(study), run.COMPLETE)
                self.assertEqual(len(study.worker.calls), calls)

    def test_snapshot_without_a_result_is_not_reused(self):
        study = Study(self, 1, refresh=False)
        folder = study.root / "instances/fixture-0/preprocess"
        journal.write(folder / "snapshot.json", dict(torn=True))
        (folder / "attempts/attempt-001").mkdir(parents=True)
        self.assertEqual(study.campaign().run(), run.COMPLETE)
        self.assertEqual(study.record(0, "preprocess")["attempt"], "attempt-002")
        self.assertEqual(len(list(folder.glob("snapshot.quarantined-*.json"))), 1)
        self.assertEqual(read(folder / "attempts/attempt-001/interrupted.json")["status"], "INTERRUPTED")

    def test_hard_crash_in_the_middle_of_a_run(self):
        study = Study(self, 1, refresh=False)

        def play(request):
            if request.get("algorithm") == "PI":
                raise SystemExit("power loss")
            return {}
        study.worker.script = play
        with self.assertRaises(SystemExit):
            study.campaign().run()
        self.assertEqual(len(study.finals()), 4)
        self.assertEqual(self.resume(study), run.COMPLETE)
        self.assertEqual(len(study.finals()), 7)
        self.assertEqual(study.record(0, "C4")["attempt"], "attempt-002")
        self.assertTrue((study.root / "instances/fixture-0/C4/attempts/attempt-001/interrupted.json").exists())

    def test_torn_files_are_kept_apart(self):
        study = Study(self, 1, refresh=False)
        attempt = study.root / "instances/fixture-0/C1/attempts/attempt-001"
        attempt.mkdir(parents=True)
        (attempt / "result.json").write_bytes(b'{"half":')
        (attempt.parent.parent / ".complete.json.abc.tmp").write_bytes(b"{")
        self.assertEqual(study.campaign().run(), run.COMPLETE)
        self.assertEqual(study.record(0, "C1")["attempt"], "attempt-002")
        self.assertEqual((attempt / "result.json").read_bytes(), b'{"half":')

    def test_a_damaged_committed_record_stops_everything(self):
        for name in ("C2/complete.json", "C2/attempts/attempt-001/result.json", "C2/attempts/attempt-001/stdout.log", "preprocess/snapshot.json"):
            with self.subTest(name=name):
                study = Study(self, 2, refresh=False)
                self.stop_after(study, 8)
                study.campaign().run()
                path = study.root / "instances/fixture-0" / name
                bad = path.read_bytes() + b" x"
                path.write_bytes(bad)
                calls = len(study.worker.calls)
                self.assertEqual(self.resume(study), run.BLOCKED)
                self.assertEqual(path.read_bytes(), bad)
                self.assertEqual(len(study.worker.calls), calls)

    def test_committed_files_cannot_be_overwritten(self):
        folder = support.temporary(self)
        journal.write_once(folder / "a.json", dict(x=1))
        with self.assertRaises(journal.Corrupt):
            journal.write_once(folder / "a.json", dict(x=2))
        self.assertEqual(read(folder / "a.json"), dict(x=1))

    def test_failed_rename_leaves_the_old_file(self):
        folder = support.temporary(self)
        journal.write(folder / "a.json", dict(x=1))
        with patch.object(journal, "replace", side_effect=OSError("disk")), self.assertRaises(OSError):
            journal.write(folder / "a.json", dict(x=2))
        self.assertEqual(read(folder / "a.json"), dict(x=1))
        self.assertEqual(len(list(folder.iterdir())), 1)

    def test_signals(self):
        signals = StopSignals()
        self.assertIsNone(signals.mode)
        signals.interrupt()
        self.assertEqual(signals.mode, "after-arm")
        signals.interrupt()
        self.assertEqual(signals.mode, "immediate")
        other = StopSignals()
        other.terminate()
        self.assertEqual(other.mode, "immediate")
        study = Study(self, 1, refresh=False)
        first = StopSignals()
        study.worker.script = lambda request: first.interrupt() or {} if request["mode"] == "solve" and not first.count else {}
        self.assertEqual(study.campaign(signals=first).run(), run.STOPPED)
        self.assertEqual(len(study.finals()), 1)

    def test_immediate_stop_during_a_run(self):
        study = Study(self, 1, refresh=False)

        def play(request):
            if request.get("algorithm") == "PI":
                journal.write(study.root / "campaign/stop.json", dict(mode="immediate"))
                return {"raise": adapter.Interrupted("IMMEDIATE_STOP")}
            return {}
        study.worker.script = play
        self.assertEqual(study.campaign().run(), run.STOPPED)
        self.assertIsNone(study.record(0, "C4"))
        self.assertIsNotNone(study.record(0, "C3"))
        self.assertEqual(self.resume(study), run.COMPLETE)

    def test_low_disk_stops_before_the_next_run(self):
        study = Study(self, 1, refresh=False, free_disk=lambda: 2**30)
        self.assertEqual(study.campaign().run(), run.STOPPED)
        self.assertEqual(study.worker.calls, [])

    def test_a_locked_summary_file_does_not_stop_the_work(self):
        study = Study(self, 1)
        with patch.object(analyze, "write_live", side_effect=PermissionError("open in another program")):
            self.assertEqual(study.campaign().run(), run.COMPLETE)
        self.assertIn("REFRESH_FAILED", (study.root / "campaign/events.jsonl").read_text(encoding="utf-8"))

    def test_a_disk_error_stops_and_resume_continues(self):
        study = Study(self, 1, refresh=False)
        with patch.object(journal.Slot, "store", side_effect=OSError("disk full")):
            self.assertEqual(study.campaign().run(), run.STOPPED)
        self.assertFalse((study.root / "campaign/blocked.json").exists())
        self.assertEqual(self.resume(study), run.COMPLETE)

    def test_progress_is_rebuilt_from_the_results(self):
        study = Study(self, 2)
        self.stop_after(study, 8)
        study.campaign().run()
        path = study.root / "campaign/progress.json"
        first = read(path)
        self.assertEqual((first["completed_configurations"], first["completed_instances"], first["planned_configurations"], first["state"]), (8, 1, 12, "STOPPED"))
        self.assertEqual(first["remaining_charge_upper_bound_seconds"], 4800.)
        self.assertEqual(first["pending"], dict(instance="fixture-1", config="C4"))
        path.unlink()
        analyze._cache.clear()
        again = run.progress(study.root, study.protocol, study.entries)
        for key in ("completed_configurations", "completed_instances", "statuses", "pending", "charged_seconds", "physical_final_runs"):
            self.assertEqual(again[key], first[key])
        rows = (study.root / "summary/runs.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 9)

    def test_lock_excludes_a_second_controller_and_survives_a_dead_one(self):
        folder = support.temporary(self)
        lock = folder / "campaign/lock"
        code = ("import sys,time; from pathlib import Path; from experiments.r2_r5_r8.journal import exclusive\n"
                "with exclusive(Path(sys.argv[1])):\n print('held', flush=True); time.sleep(60)")
        child = subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE, text=True, cwd=manifest.ROOT,
                                 env=dict(os.environ, PYTHONPATH=str(manifest.ROOT)))
        try:
            self.assertEqual(child.stdout.readline().strip(), "held")
            self.assertTrue(run.is_running(folder))
        finally:
            child.kill()
            child.wait()
            child.stdout.close()
        until = time.monotonic() + 5
        while run.is_running(folder) and time.monotonic() < until:
            time.sleep(.05)
        self.assertFalse(run.is_running(folder))
        self.assertTrue(lock.exists())

    def test_command_line_has_no_research_options(self):
        for arguments in (["run", "--timeout", "5"], ["run", "--seed", "1"], ["stop"], ["stop", "--mode", "later"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                run.main(arguments)


class SupervisorTests(unittest.TestCase):
    """The real process supervisor with small Python children."""

    def start(self, code, cap=5., stop=lambda: False):
        folder = support.temporary(self)
        worker = adapter.Worker(manifest.WORKER, PROTOCOL)
        worker.command = [sys.executable, "-c", code]
        log = adapter.EventLog(folder / "events.jsonl", 1.)
        try:
            return worker.run(dict(x=1), folder, cap, stop=stop, log=log), folder
        finally:
            log.close()

    def test_watchdog_kills_and_keeps_output(self):
        import psutil
        done, folder = self.start("import os,time; print('{\"event\":\"a\",\"pid\":%d}' % os.getpid(), flush=True); time.sleep(60)", cap=2.5)
        self.assertEqual(done.reason, "STAGE_TIME_LIMIT")
        self.assertLess(done.wall, 4.)
        time.sleep(.5)
        self.assertFalse(psutil.pid_exists(done.events[0]["pid"]))
        self.assertEqual(done.memory_bytes, 16_000_000_000)
        rows = [loads(x) for x in (folder / "events.jsonl").read_bytes().splitlines()]
        self.assertTrue(any(r["event"] == "sample" for r in rows))

    def test_immediate_stop_kills_only_the_child(self):
        began = time.monotonic()
        with self.assertRaises(adapter.Interrupted):
            self.start("import time; time.sleep(60)", cap=30., stop=lambda: time.monotonic() - began > 1)
        self.assertLess(time.monotonic() - began, 5)

    def test_memory_ceiling_is_enforced_without_a_free_memory_demand(self):
        memory = adapter.shared_memory(PROTOCOL["worker_memory_bytes"])
        token = object()
        self.assertEqual(memory.acquire(token, 16_000_000_000), 16_000_000_000)
        with self.assertRaises(OSError):
            memory.acquire(object(), 1)
        memory.release(token)

    def test_children_ignore_console_interrupts_and_the_controller_does_not(self):
        if os.name != "nt":
            self.skipTest("Windows console behaviour")
        import signal
        before = signal.getsignal(signal.SIGINT)
        with adapter.child_ignores_ctrl_c():
            pass
        self.assertIs(signal.getsignal(signal.SIGINT), before)


if __name__ == "__main__":
    unittest.main()
