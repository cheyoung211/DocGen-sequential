"""I1: the LangGraph controller execution mode (src/core/controller_mode.py).

Design: docs/av_stage4_i1_controller_design.md. The controller decides what
to check and repair; the store, checker, constraint set, routing and repair
execution are the legacy path's own. These tests pin that the controller
mode keeps every repair decision the user made for the legacy path
(re-declaration in extract mode, one citing block for a missing citation,
no repair for an order violation, the per-block budget), that the two modes
reach the same verdicts on the same input with each check counted once, and
that a cut-short episode leaves its dependency unresolved for the next one.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from test.test_calc_extraction import _SUM, _answer, _extract_harness, _extraction, _saved, _spec
from test.test_dependency_runtime import _CITED, _SRC, _UNCITED, _benchmark_item, _harness, _obligation, _report
from test.test_math_mvp_scenarios import _SUM_TEXT, _Harness, _block, _claim_reply, _response, _sum_claim
from src.core.controller_mode import DOCUMENT_ARTIFACT_ID, ControllerModeRunner
from src.core.schemas import ArtifactKind, CheckCall
from src.dataset.schemas import DependencyRelation


def _mirror(h, *sections: str) -> None:
    """What the pipeline does in controller mode while drafting: draft and
    mirror only -- no check, no repair."""
    for section in sections:
        h.draft(section)
        h.runtime.sync_section(section, new_section_version=True)


def _check_calls(runtime):
    return [e.call for e in runtime.store.log.tool_calls if isinstance(e.call, CheckCall)]


class MathRepairTest(unittest.TestCase):
    def test_a_wrong_sum_is_checked_routed_repaired_rechecked_and_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(36)])),
                               _claim_reply(_sum_claim(35))], {"sec": ["b1"]})
            _mirror(h, "sec")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.history, ["check:b1@1", "patch:b1@1", "finish:resolved"])
            self.assertEqual((report.registered_checks, report.checks_with_live_verdict), (1, 1))
            summary = h.runtime.summary()
            self.assertEqual((summary.claims_pass, summary.claims_fail), (1, 0))
            self.assertEqual((summary.repairs_attempted, summary.repairs_applied, summary.repairs_succeeded), (1, 1, 1))
            # one ledger: every CHECK the episode ran (its own and the repair's re-check) is counted once
            self.assertEqual(summary.checks_executed, len(_check_calls(h.runtime)))
            self.assertTrue(summary.verified)
            # the repaired block got exactly one new version (mirror + repair executor never both write it)
            self.assertEqual(h.runtime.store.latest("b1").ref.version, 2)
            self.assertEqual(h.runtime.store.latest(DOCUMENT_ARTIFACT_ID).ref.kind, ArtifactKind.DOCUMENT)

    def test_extract_mode_misreading_is_rechecked_and_the_text_never_changes(self) -> None:
        """The 2026-12-02 recheck holds in controller mode too."""
        growth = "Revenue rose from 100 to 120, a growth of 20 percent."
        misread = _spec(growth, "percentage", ["100", "120"], "20")
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [_response(_block("b1", growth)), _extraction(_answer("b1", [misread])),
                 json.dumps({"expression": "(n2 - n1) / n1 * 100"})],
            )
            _mirror(h, "sec")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.finish_reason, "resolved")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], growth)
            self.assertTrue(saved["math_claims"][0]["operation"].startswith("expr:"))

    def test_a_confirmed_text_error_is_fixed_and_the_episode_resolves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [_response(_block("b1", _SUM)), _extraction(_answer("b1", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                 json.dumps({"expression": "n1 + n2 + n3"})],
            )
            _mirror(h, "sec")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.finish_reason, "resolved")
            self.assertEqual(_saved(tmp)["b1"]["content"], "The parts 12 + 15 + 8 add up to 35 in total.")
            self.assertTrue(h.runtime.summary().verified)

    def test_disagreeing_readings_stay_failed_and_the_episode_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [_response(_block("b1", _SUM)), _extraction(_answer("b1", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                 json.dumps({"expression": "n1 + n2"}), json.dumps({"expression": "n1 + n2"})],
            )
            _mirror(h, "sec")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.finish_reason, "unresolved_remaining")
            self.assertIn("b1", report.unresolved_artifact_ids)
            self.assertEqual(_saved(tmp)["b1"]["content"], _SUM)
            summary = h.runtime.summary()
            self.assertEqual(summary.claims_fail, 1)
            self.assertIn("repair_budget_exhausted", {u.kind for u in summary.unresolved})
            # the budget bounds the attempts exactly as on the legacy path
            self.assertEqual(summary.repairs_attempted, 2)

    def test_a_block_whose_repair_budget_is_spent_is_not_patched_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(36)])),
                               _claim_reply(_sum_claim(37)), _claim_reply(_sum_claim(38))], {"sec": ["b1"]})
            _mirror(h, "sec")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.actions.get("patch"), 2)  # max_repair_rounds, then it stops
            self.assertEqual(report.finish_reason, "unresolved_remaining")
            self.assertEqual(h.llm.calls, 3)


class DependencyRepairTest(unittest.TestCase):
    def test_a_missing_citation_patches_one_block_of_the_target_not_the_whole_section(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)),
                 _response(_block("t1", _UNCITED), _block("t2", "Unrelated closing remark.")),
                 _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1", "t2"]},
                _report(_obligation()),
            )
            _mirror(h, "src", "tgt")
            before_t2 = h.runtime.store.latest("t2").ref.version
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.finish_reason, "resolved")
            self.assertIn("patch:t1@1", report.history)  # the citing block, routed
            self.assertNotIn("patch:tgt", " ".join(report.history))  # never a section regeneration
            self.assertEqual(h.runtime.store.latest("t2").ref.version, before_t2)  # untouched block kept
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.reference_pass, summary.repairs_succeeded), (1, 1))
            self.assertEqual(summary.checks_executed, len([c for c in _check_calls(h.runtime) if c.artifact.artifact_id == "tgt"]))

    def test_an_order_violation_is_unresolved_and_never_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation(), _obligation("src_first", relation=DependencyRelation.MUST_PRECEDE, order_hint=(1, 0))),
            )
            _mirror(h, "src", "tgt")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertNotIn("patch", report.actions)
            self.assertEqual(report.finish_reason, "unresolved_remaining")
            self.assertEqual(h.llm.calls, 2)
            summary = h.runtime.dependency_summary()
            self.assertEqual((summary.order_fail, summary.repairs_attempted), (1, 0))


class StaleDependentTest(unittest.TestCase):
    def test_a_section_that_read_a_repaired_source_is_redrafted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)])),
                 _response(_block("t1", "It builds on the total above.")),
                 _claim_reply(_sum_claim(35)),
                 _response(_block("t1", "It builds on the corrected total above."))],
                {"src": ["s1"], "tgt": ["t1"]},
                dependencies={"tgt": ["src"]}, record_snapshots=True,
            )
            _mirror(h, "src", "tgt")
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertIn("patch:s1@1", report.history)
            self.assertTrue(any(h_.startswith("patch:tgt@") for h_ in report.history))  # stale dependent -> redraft
            self.assertEqual(report.finish_reason, "resolved")
            self.assertFalse(h.runtime.store.is_stale("tgt"))
            self.assertEqual(h.llm.calls, 4)


class CutShortEpisodeTest(unittest.TestCase):
    """C4 remainder: a budget cut leaves the dependency unresolved, and the
    next episode over the same store picks it up without reusing a verdict
    about an older version."""

    def test_a_cut_short_episode_reports_the_dependency_and_the_next_one_resolves_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [_response(_block("s1", _SRC)), _response(_block("t1", _UNCITED)), _response(_block("t1", _CITED))],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(_obligation()),
            )
            _mirror(h, "src", "tgt")
            first = ControllerModeRunner(h.runtime, max_actions=1).run_episode("cut short")
            self.assertEqual(first.finish_reason, "budget_exhausted")
            self.assertIn("tgt", first.unresolved_artifact_ids)
            self.assertIn("reference_fail", {u.kind for u in h.runtime.dependency_summary().unresolved})

            second = ControllerModeRunner(h.runtime).run_episode("continued")
            self.assertEqual(second.finish_reason, "resolved")
            # the repaired target was checked again at its NEW version -- the old FAIL was not reused as-is
            checks = [c for c in _check_calls(h.runtime) if c.artifact.artifact_id == "tgt"]
            self.assertEqual([c.artifact.version for c in checks], [1, 2])
            self.assertTrue(h.runtime.dependency_summary().verified)


class TwoModesTest(unittest.TestCase):
    """The same scripted input through DocGenPipeline.run in both modes:
    same verdicts, same repairs, each check counted once, and the run log
    says which mode decided."""

    def _run(self, tmp: str, mode: str, responses, sections, *, dependency: bool, benchmark=None):
        from test.test_math_pilot import _pipeline

        pipeline = _pipeline(tmp, responses, sections)
        pipeline.dependency_verification_enabled = dependency
        pipeline.execution_mode = mode
        captured = {}

        def assemble(request_id, graph, output_dir="", event_logger=None):
            captured["text"] = " ".join(
                b["content"] for sid in graph.nodes
                for b in json.loads((Path(output_dir) / request_id / "sections" / f"{sid}.blocks.json").read_text())["blocks"]
            )

        pipeline.assembler.assemble = assemble
        pipeline.run("write it", "run1", iterations=1, benchmark_item=benchmark)
        pipeline.assembled_text = captured.get("text", "")
        return pipeline, json.loads((Path(tmp) / "run1" / "run_result.json").read_text())["additional_verifier_metadata"]

    def test_a_wrong_calculation_is_repaired_before_assembly_in_both_modes(self) -> None:
        results = {}
        for mode in ("legacy", "controller"):
            with tempfile.TemporaryDirectory() as tmp:
                pipeline, metadata = self._run(
                    tmp, mode,
                    [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)])), _claim_reply(_sum_claim(35))],
                    {"src": ["s1"]}, dependency=False,
                )
                results[mode] = (pipeline, metadata)
        for mode, (pipeline, metadata) in results.items():
            with self.subTest(mode=mode):
                self.assertEqual(metadata["execution_mode"], mode)
                self.assertIn("add up to 35", pipeline.assembled_text)  # repaired BEFORE assembly
        legacy, controller = (results[m][1]["math_verification_summary"] for m in ("legacy", "controller"))
        for key in ("claims_declared", "claims_pass", "claims_fail", "repairs_attempted", "repairs_applied",
                    "repairs_succeeded", "checks_executed", "verified"):
            self.assertEqual(legacy[key], controller[key], key)
        self.assertIsNone(results["legacy"][1]["controller_episodes"])
        [episode] = results["controller"][1]["controller_episodes"]
        self.assertEqual((episode["label"], episode["finish_reason"]), ("after drafting", "resolved"))
        # the checking happened IN the episode (drafting only mirrored), so nothing ran twice
        self.assertEqual(episode["history"][:2], ["check:s1@1", "patch:s1@1"])

    def test_a_missing_citation_is_repaired_the_same_way_in_both_modes(self) -> None:
        responses = [
            _response(_block("d1", "The total is derived here.")),
            _response(_block("m1", "In short, the total is fixed.")),
            _response(_block("m1", "In short, the total derived in \\Cref{sec:derivation} is fixed.")),
        ]
        summaries = {}
        for mode in ("legacy", "controller"):
            with tempfile.TemporaryDirectory() as tmp:
                pipeline, metadata = self._run(
                    tmp, mode, list(responses), {"derivation": ["d1"], "summary": ["m1"]},
                    dependency=True, benchmark=_benchmark_item(),
                )
                self.assertEqual(pipeline.llm.calls, 3, mode)
                summaries[mode] = metadata["dependency_verification_summary"]
        legacy, controller = summaries["legacy"], summaries["controller"]
        for key in ("reference_obligations", "reference_pass", "order_obligations", "order_pass",
                    "unmapped_obligations", "repairs_attempted", "repairs_applied", "repairs_succeeded", "verified"):
            self.assertEqual(legacy[key], controller[key], key)
        self.assertEqual([u["kind"] for u in controller["unresolved"]], ["dependency_unmapped"])


class CheckThatCannotRunTest(unittest.TestCase):
    def test_it_is_not_retried_forever_and_is_reported_not_executed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(35)]))], {"sec": ["b1"]})
            _mirror(h, "sec")

            def broken(ref, constraints, context):
                raise RuntimeError("checker crashed")

            h.runtime.verifier.check = broken
            report = ControllerModeRunner(h.runtime).run_episode("after drafting")
            self.assertEqual(report.history, ["check:b1@1", "finish:unresolved_remaining"])
            self.assertEqual((report.registered_checks, report.checks_with_live_verdict), (1, 0))
            summary = h.runtime.summary()
            self.assertIn("check_not_executed", {u.kind for u in summary.unresolved})
            self.assertFalse(summary.verified)


class DefaultModeTest(unittest.TestCase):
    """Controller mode is the default (user decision 2026-11-27)."""

    def test_the_pipeline_defaults_to_the_rule_controller(self) -> None:
        import inspect

        from scripts.run_full_pipeline import DocGenPipeline

        parameters = inspect.signature(DocGenPipeline.__init__).parameters
        self.assertEqual(parameters["execution_mode"].default, "controller")
        self.assertEqual(parameters["controller_policy"].default, "rule")
        # a pipeline built without __init__ (as the tests do) gets the same
        self.assertEqual((DocGenPipeline.execution_mode, DocGenPipeline.controller_policy), ("controller", "rule"))

    def test_a_crashing_episode_does_not_abort_generation_and_reads_as_unverified(self) -> None:
        from test.test_math_pilot import _pipeline

        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)]))], {"src": ["s1"]})
            assembled = []
            pipeline.assembler.assemble = lambda *a, **k: assembled.append(True)

            def boom(self, label):
                raise RuntimeError("injected controller bug")

            original = ControllerModeRunner.run_episode
            ControllerModeRunner.run_episode = boom
            try:
                pipeline.run("write it", "run1", iterations=1)
            finally:
                ControllerModeRunner.run_episode = original
            self.assertEqual(assembled, [True])  # generation still completed
            metadata = json.loads((Path(tmp) / "run1" / "run_result.json").read_text())["additional_verifier_metadata"]
            self.assertEqual(metadata["execution_mode"], "controller")
            summary = metadata["math_verification_summary"]
            self.assertFalse(summary["verified"])
            self.assertIn("check_not_executed", {u["kind"] for u in summary["unresolved"]})


if __name__ == "__main__":
    unittest.main()
