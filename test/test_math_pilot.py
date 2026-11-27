"""B5: ``scripts/run_math_pilot.py`` -- the part of the pilot that can be
tested without a model: what it reads out of a finished run, what its
source-change experiment concludes, and how it assembles the report.

These tests run the REAL ``DocGenPipeline.run()`` (only planner, assembler and
compiler stubbed, scripted LLM). They show the harness measures correctly; they
are not the pilot -- that needs a real model."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_full_pipeline  # noqa: E402
import run_math_pilot as pilot  # noqa: E402
from run_full_pipeline import DocGenPipeline  # noqa: E402
from src.agents.text_agent import TextAgent  # noqa: E402
from src.common.schemas import PlannerOutput  # noqa: E402
from test.test_math_mvp_scenarios import (  # noqa: E402
    _DEFINE_N,
    _SUM_TEXT,
    _USE_N,
    RecordingLLM,
    _block,
    _claim_reply,
    _consistency_report,
    _graph,
    _response,
    _sum_claim,
)


class _Planner:
    def __init__(self, sections: Dict[str, List[str]], dependencies: Optional[Dict[str, List[str]]] = None) -> None:
        self.enabled_validators: Dict[str, bool] = {}
        self._sections = sections
        self._dependencies = dependencies or {}

    def generate_plan(self, planner_in, event_logger=None, usage_sink=None):
        graph = _graph(self._sections, self._dependencies)
        return PlannerOutput(
            request_id=planner_in.request_id,
            nodes_to_create=[
                {"id": sid, "type": "SECTION", "title": sid, "dependencies": list(self._dependencies.get(sid, []))}
                for sid in self._sections
            ],
            hierarchy_edges=[],
            global_context="ctx",
            blueprint=graph.blueprint,
        )


class _Assembler:
    enabled_validators: Dict[str, bool] = {}

    def assemble(self, request_id, graph, output_dir="", event_logger=None):
        return None


class _Compiler:
    engine = "fake"

    def compile_pdf(self, request_id, output_dir="", event_logger=None):
        return True


def _pipeline(tmp: str, responses: List[str], sections, dependencies=None, *, enabled: bool = True) -> DocGenPipeline:
    pipeline = DocGenPipeline.__new__(DocGenPipeline)
    pipeline.images_enabled = False
    pipeline.planner_model = pipeline.text_model = pipeline.image_model = pipeline.integrator_model = "fake"
    pipeline.seed = None
    pipeline.planner = _Planner(sections, dependencies)
    pipeline.llm = RecordingLLM(responses)
    pipeline.text_agent = TextAgent(llm_client=pipeline.llm)
    pipeline.image_agent = None
    pipeline.assembler = _Assembler()
    pipeline.compiler = _Compiler()
    pipeline.output_base = Path(tmp)
    pipeline.max_compile_repair_attempts = 0
    pipeline.math_verification_enabled = enabled
    # B4/B5 scope: the math family only (the dependency family has its own tests).
    pipeline.dependency_verification_enabled = False
    pipeline.max_math_repair_rounds = 2
    pipeline.math_time_budget_s = None
    pipeline.last_run = None
    return pipeline


_SECTIONS = {"src": ["s1"], "tgt": ["t1"], "other": ["o1"]}
_DEPENDENCIES = {"tgt": ["src"]}


_O1 = _SUM_TEXT + " Plus 7 and 9 give 16."


def _responses(*o1_attempts: float, mode: str = "controller") -> List[str]:
    """Scripted replies in the ORDER THE PIPELINE ASKS for them: ``src``,
    then ``other`` (no dependency, so it is drafted before ``tgt``, which
    waits for ``src``), then ``tgt``. ``other``'s attempts are the totals it
    states in turn (the first is its draft, the rest are claim-level repairs):
    in controller mode (the default) the repairs come after every draft, in
    legacy mode right after ``other``'s own draft."""
    attempts = o1_attempts or (35,)
    drafts = [
        _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
        _response(_block("o1", _O1, math_claims=[_sum_claim(attempts[0])])),
        _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[_USE_N])),
    ]
    repairs = [_claim_reply(_sum_claim(total)) for total in attempts[1:]]
    if mode == "legacy":
        return drafts[:2] + repairs + drafts[2:]
    return drafts + repairs


class AnalyzeRunTest(unittest.TestCase):
    def test_declarations_coverage_rejections_and_the_verification_summary_are_read_from_the_run(self) -> None:
        bad_then_good = [
            _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
            # first attempt at o1 never places an operand -> the render is rejected and retried
            _response(_block("o1", "The total is [[calc:tot]].", math_claims=[_sum_claim(35)])),
            _response(_block("o1", _O1, math_claims=[_sum_claim(35)])),
            _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[_USE_N])),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, bad_then_good, _SECTIONS, _DEPENDENCIES)
            pipeline.run("write it", "run1", iterations=1)
            record = pilot.analyze_run(Path(tmp) / "run1")

            self.assertEqual(record["status"], "success")
            declaration = record["declaration"]
            self.assertEqual((declaration["sections"], declaration["blocks"]), (3, 3))
            self.assertEqual((declaration["blocks_with_claims"], declaration["claims"]), (1, 1))
            self.assertEqual(declaration["claims_by_operation"], {"sum": 1})
            self.assertEqual(declaration["shared_value_declarations"], {"define": 1, "use": 1})
            self.assertEqual((declaration["render_passes"], declaration["render_rejected"]), (2, 1))
            self.assertEqual(declaration["render_rejection_reasons"], {"operand_never_placed": 3})
            numbers = record["numbers"]
            # standalone = both ends confirmed: n = 10 (x2), "8" and "35" of the declared sum
            # (12 and 15 are followed by "+", so they are not standalone), and 7, 9, 16.
            self.assertEqual(numbers["standalone_literals"], 7)
            self.assertEqual(numbers["covered_by_a_declared_calculation"], 2)
            self.assertAlmostEqual(numbers["coverage"], 2 / 7)
            # the crude bound sees every digit run: 10, 10, 12 15 8 35, 7 9 16 -> 9; four were placed by the declaration
            self.assertEqual((numbers["digit_runs"], numbers["declared_numbers_placed"]), (9, 4))
            self.assertEqual(record["verification"]["claims_pass"], 1)
            self.assertTrue(record["math_verifier_enabled"])
            self.assertEqual(record["llm_calls"], None)  # the scripted LLM records no token usage: reported as absent

    def test_a_directory_with_nothing_in_it_reads_as_nothing_not_as_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            record = pilot.analyze_run(Path(tmp))
            self.assertIsNone(record["status"])
            self.assertEqual(record["declaration"]["blocks"], 0)
            self.assertIsNone(record["numbers"]["coverage"])
            self.assertIsNone(record["verification"])

    def test_the_spot_check_sheet_lists_claims_with_verdicts_and_a_seeded_sample_of_undeclared_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # the draft and both repairs state a wrong total: it stays FAIL
            pipeline = _pipeline(tmp, _responses(36, 37, 38), _SECTIONS, _DEPENDENCIES)
            pipeline.run("write it", "run2", iterations=1)
            sheet = pilot.spot_check_sheet(Path(tmp) / "run2", k=2, seed=1)
            self.assertEqual([c["verdict"] for c in sheet["claims"]], ["fail"])  # never fixed -> still FAIL, shown as such
            self.assertGreaterEqual(sheet["uncovered_total"], 3)
            self.assertEqual(len(sheet["uncovered_sample"]), 2)
            self.assertEqual(sheet, pilot.spot_check_sheet(Path(tmp) / "run2", k=2, seed=1))  # reproducible


class SourceChangeExperimentTest(unittest.TestCase):
    def _run(self, tmp: str):
        pipeline = _pipeline(tmp, _responses(), _SECTIONS, _DEPENDENCIES)
        pipeline.run("write it", "run3", iterations=1)
        return pipeline

    def test_an_injected_pair_shows_the_old_pass_invalidated_and_unrelated_artifacts_untouched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = self._run(tmp)
            before = (Path(tmp) / "run3" / "sections" / "src.blocks.json").read_text(encoding="utf-8")

            result = pilot.run_source_change_experiment(pipeline, repair=False, inject="always")

            self.assertTrue(result["exercised"])
            self.assertTrue(result["injected"])  # labelled: not a natural failure
            self.assertEqual((result["source"], result["target"]), ("src", "tgt"))
            self.assertTrue(all(result["baseline_reproduces_the_run"].values()))  # re-verifying the final artifacts agrees with the run
            invalidation = result["invalidation"]
            self.assertFalse(invalidation["vacuous"])
            self.assertTrue(invalidation["old_pass_invalidated"])
            unrelated = result["unrelated"]
            self.assertEqual(unrelated["sections"], ["other"])
            self.assertFalse(unrelated["vacuous"])
            self.assertTrue(unrelated["versions_preserved"])
            self.assertTrue(unrelated["live_verdicts_preserved_through_the_change"])
            self.assertTrue(unrelated["live_verdicts_preserved_through_reverification"])
            self.assertEqual(unrelated["check_calls_added"], 0)  # not re-checked, not re-billed
            self.assertEqual(result["reverification"]["llm_calls"], 0)  # repair=False never calls the model
            self.assertFalse(result["reverification"]["verified_after"])  # the target now disagrees
            # the summary only says "unverified"; the re-check itself must have FAILed on the changed value
            self.assertTrue(result["reverification"]["mismatch_detected"])
            self.assertTrue(result["reverification"]["obligation_rechecks"])
            # the finished run itself was not touched
            self.assertEqual((Path(tmp) / "run3" / "sections" / "src.blocks.json").read_text(encoding="utf-8"), before)
            self.assertTrue((Path(tmp) / "run3" / "source_change_experiment").is_dir())

    def test_inject_never_with_no_declared_pair_reports_not_exercised_instead_of_a_vacuous_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(
                tmp,
                [_response(_block("s1", "Plain.")), _response(_block("o1", "Plain.")), _response(_block("t1", "Plain."))],
                _SECTIONS, _DEPENDENCIES,
            )
            pipeline.run("write it", "run4", iterations=1)
            result = pilot.run_source_change_experiment(pipeline, inject="never")
            self.assertFalse(result["exercised"])
            self.assertIn("no shared-value pair", result["reason"])

    def test_a_natural_pair_is_used_when_the_model_declared_one(self) -> None:
        report = _consistency_report()
        original = run_full_pipeline.build_dependency_mapping_report
        run_full_pipeline.build_dependency_mapping_report = lambda item, graph: report
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pipeline = self._run(tmp)
                pipeline.last_run["benchmark_item"] = object()  # any non-None item: the (patched) builder ignores it
                result = pilot.run_source_change_experiment(pipeline, repair=False, inject="auto")
                self.assertTrue(result["exercised"])
                self.assertFalse(result["injected"])
                self.assertEqual(result["change"]["symbol"], "n")
                self.assertEqual((result["change"]["old"], result["change"]["new"]), (10.0, 11.0))
                self.assertTrue(result["invalidation"]["old_pass_invalidated"])
                self.assertTrue(result["unrelated"]["versions_preserved"])
        finally:
            run_full_pipeline.build_dependency_mapping_report = original

    def test_injection_skips_a_read_edge_whose_end_has_no_paragraph(self) -> None:
        # Real pilot 2026-11-26: the first read edge's target held only a
        # case_study block, and injection gave up instead of trying another pair.
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = self._run(tmp)
            tgt = Path(tmp) / "run3" / "sections" / "tgt.blocks.json"
            data = json.loads(tgt.read_text(encoding="utf-8"))
            for block in data["blocks"]:
                block["type"] = "case_study"
            tgt.write_text(json.dumps(data), encoding="utf-8")

            result = pilot.run_source_change_experiment(pipeline, repair=False, inject="always")

            self.assertTrue(result["exercised"])
            self.assertTrue(result["injected"])
            self.assertNotIn("tgt", (result["source"], result["target"]))
            copy_dir = Path(tmp) / "run3" / "source_change_experiment" / "run3" / "sections"
            self.assertNotIn("Kpilot", (copy_dir / "tgt.blocks.json").read_text(encoding="utf-8"))  # nothing half-written
            self.assertTrue(result["invalidation"]["old_pass_invalidated"])
            self.assertTrue(result["reverification"]["mismatch_detected"])

    def test_a_natural_pair_without_a_live_pass_falls_back_to_injection(self) -> None:
        # Real pilot 2026-11-26: auto mode took a declared pair with no PASS to
        # invalidate and ended "not exercised" instead of injecting.
        report = _consistency_report()
        original = run_full_pipeline.build_dependency_mapping_report
        run_full_pipeline.build_dependency_mapping_report = lambda item, graph: report
        try:
            with tempfile.TemporaryDirectory() as tmp:
                pipeline = self._run(tmp)
                pipeline.last_run["benchmark_item"] = object()
                tgt = Path(tmp) / "run3" / "sections" / "tgt.blocks.json"
                tgt.write_text(tgt.read_text(encoding="utf-8").replace("n = 10", "n = 12"), encoding="utf-8")
                result = pilot.run_source_change_experiment(pipeline, repair=False, inject="auto")
                self.assertTrue(result["exercised"])
                self.assertTrue(result["injected"])
                self.assertEqual(result["symbol"], "Kpilot")
                skipped = result["natural_pairs_skipped"]
                self.assertEqual([s["reason"] for s in skipped], ["no live PASS on the target"])
                self.assertEqual(skipped[0]["live"], ["fail"])
                self.assertTrue(result["invalidation"]["old_pass_invalidated"])
                self.assertTrue(result["reverification"]["mismatch_detected"])
        finally:
            run_full_pipeline.build_dependency_mapping_report = original

    def test_with_the_verifier_off_there_is_nothing_to_experiment_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, _responses(), _SECTIONS, _DEPENDENCIES, enabled=False)
            pipeline.run("write it", "run5", iterations=1)
            self.assertFalse(pilot.run_source_change_experiment(pipeline)["exercised"])


class OrchestrationTest(unittest.TestCase):
    def test_run_pilot_runs_both_arms_and_writes_the_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            made: Dict[str, DocGenPipeline] = {}

            def make_pipeline(arm: str) -> DocGenPipeline:
                # verifier arm: draft states 36, the repair states 35; control arm: only the draft is asked for
                scripted = _responses(36, 35) if arm == "verifier" else _responses(36)
                pipeline = _pipeline(str(Path(tmp) / arm), scripted, _SECTIONS, _DEPENDENCIES, enabled=(arm == "verifier"))
                made[arm] = pipeline
                return pipeline

            item = {"sample_id": "toy", "natural_language_instruction": "write a toy document"}
            config: Dict[str, Any] = {"planner_model": "fake", "text_model": "fake", "sample_ids": ["toy"]}
            report = pilot.run_pilot(
                make_pipeline=make_pipeline, items=[item], out_dir=Path(tmp) / "report", arms=("verifier", "no_trigger"),
                iterations=1, source_change=True, repair_in_experiment=False, inject="always", config=config,
            )

            arms = report["arms"]
            self.assertEqual(arms["verifier"]["runs"], 1)
            self.assertEqual(arms["verifier"]["verification"]["repairs_succeeded"], 1)
            self.assertEqual(arms["verifier"]["verified_runs"], 1)  # no benchmark item -> no obligations; the repaired claim passes
            self.assertIsNone(arms["no_trigger"]["verification"])  # the control ran no checks
            self.assertEqual(made["no_trigger"].llm.calls, 3)  # ... so the wrong total was NOT repaired
            self.assertEqual(made["verifier"].llm.calls, 4)
            self.assertIn("verifier_minus_no_trigger", arms)
            self.assertIn("sampling noise", arms["verifier_minus_no_trigger"]["note"])
            self.assertIsNone(arms["verifier"]["dependency"])  # this helper runs the math family only
            self.assertEqual(len(report["source_change"]), 1)  # only the verifier arm gets the experiment
            self.assertTrue(report["source_change"][0]["exercised"])
            on_disk = json.loads((Path(tmp) / "report" / "pilot_report.json").read_text(encoding="utf-8"))
            self.assertEqual(on_disk["config"]["sample_ids"], ["toy"])
            markdown = (Path(tmp) / "report" / "pilot_report.md").read_text(encoding="utf-8")
            self.assertIn("Spot-check sheet", markdown)
            self.assertIn("Source-change experiment", markdown)

    def test_a_crashing_run_is_a_result_not_an_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = _pipeline(tmp, [], _SECTIONS, _DEPENDENCIES)  # the scripted LLM has no responses at all
            record = pilot.run_one(pipeline, {"sample_id": "toy", "natural_language_instruction": "x"}, arm="verifier", iterations=1)
            self.assertIsNotNone(record["crashed"])
            self.assertNotEqual(record["status"], "success")

    def test_declaration_errors_are_classified_by_what_went_wrong(self) -> None:
        cases = {
            "unsupported operation 'sqrt'; supported: ['sum']": "unsupported_operation",
            "operand 0 is never placed in the text -- write ...": "operand_never_placed",
            "the result is never placed in the text -- write ...": "result_never_placed",
            "the rendered result '35' is not a standalone numeric literal here": "result_not_standalone",
            "placeholder '[[calc:x]]' names a claim that was not declared in math_claims": "undeclared_placeholder",
            "something nobody anticipated": "other",
        }
        for message, expected in cases.items():
            self.assertEqual(pilot.classify_declaration_error(message), expected, message)


class MarkdownMeasurementTest(unittest.TestCase):
    """I2: the pilot records Fix A too -- detection and conversion while
    generating, the composer's residual check, rejections for an ambiguous
    span, and (independently of the detector) raw markers left in the .tex."""

    def test_every_fix_a_stage_is_counted_from_the_runs_own_records(self) -> None:
        import json as _json
        from run_math_pilot import analyze_markdown

        with tempfile.TemporaryDirectory() as tmp:
            sections = Path(tmp)

            def record(n, phase, safe, ambiguous, converted):
                (sections / f"s.markdown_emphasis_conversion_{n}.json").write_text(_json.dumps({
                    "phase": phase, "safe_match_count": safe, "ambiguous_match_count": ambiguous,
                    "converted_content": converted, "transform_latency_s": 0.5,
                }))

            record(1, "generation", 2, 0, "converted text")
            record(2, "generation", 0, 1, None)          # ambiguous: left for repair
            record(3, "generation", 0, 0, None)          # nothing found
            record(4, "assembler_residual_check", 0, 0, None)
            record(5, "assembler_figure_caption_check", 1, 0, None)
            (sections / "s.failed_attempt_1.json").write_text(_json.dumps({
                "error_message": "2 block(s) failed validation: [b1:markdown_emphasis] ...; [b2:table_shape] ..."}))
            (sections / "s.tex").write_text("plain line\nleft **bold** here\n$x^{**}$\n")
            (sections / "s.draft.tex").write_text("**not final**\n")

            m = analyze_markdown(sections)
        self.assertEqual(
            {k: m[k] for k in ("generation_passes", "generation_blocks_with_matches", "generation_safe_matches",
                               "generation_ambiguous_matches", "generation_blocks_converted", "generation_rejections",
                               "assembler_passes", "assembler_residual_matches", "final_tex_files", "final_tex_raw_markers")},
            {"generation_passes": 3, "generation_blocks_with_matches": 2, "generation_safe_matches": 2,
             "generation_ambiguous_matches": 1, "generation_blocks_converted": 1, "generation_rejections": 1,
             "assembler_passes": 2, "assembler_residual_matches": 1, "final_tex_files": 1, "final_tex_raw_markers": 3},
        )
        self.assertEqual(m["final_tex_marker_lines"], ["s.tex:2: left **bold** here", "s.tex:3: $x^{**}$"])
        self.assertAlmostEqual(m["transform_latency_s"], 2.5)


if __name__ == "__main__":
    unittest.main()
