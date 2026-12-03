"""Writing and declaring as separate steps (user decision 2026-11-27).

The writer writes plain text. The extractor is shown each block with its
number literals tagged (``[n3=1000000]``) and answers, per calculation, the
operation and the refs of its operands and result -- it never copies or
edits text. ``accept_indexed_calculations`` builds each claim from the
literals themselves and checks it with the existing anchor rules.

Why refs and not a re-typed annotated copy: the first real extract-mode
pilot (2026-11-27, ``outputs/math_pilot_e_r1``) returned re-typed texts with
line breaks as backslash-n and placeholder names that did not match the
declared claims -- 0 of 79 claims accepted.

The first writer text below is the real pilot block the inline protocol
rejected 6 times (``math_pilot_d_r4`` no_trigger, ``rg_hypothetical_example``:
the model typed every number itself), rewritten only to the extract-mode
number format (no thousands separators, "percent").
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from test.test_math_mvp_scenarios import _Harness, _block, _claim_reply, _response
from src.agents.text_agent import (
    CALC_EXTRACTION_SYSTEM_PROMPT,
    CALC_RECHECK_GUIDE,
    EXTRACT_MODE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TextAgent,
)
from src.core.math_declarations import (
    accept_indexed_calculations,
    number_candidates,
    tagged_text,
    verify_declared_anchors,
)


def _ref(text: str, literal: str, occurrence: int = 0) -> str:
    """The ref the candidate finder gives the ``occurrence``-th literal ``literal``."""
    return [c.ref for c in number_candidates(text) if c.text == literal][occurrence]


def _spec(text: str, operation: str, operands, result) -> dict:
    """An extractor claim naming literals of ``text`` (each as literal or (literal, occurrence))."""
    def ref(x):
        return _ref(text, *x) if isinstance(x, tuple) else _ref(text, x)
    return {"operation": operation, "operands": [ref(o) for o in operands], "result": ref(result)}


def _accept(text: str, *specs: dict):
    return accept_indexed_calculations(text, number_candidates(text), list(specs))


_TEXT = "Revenue rose from 100 to 120, an increase of 20, or 20 percent."
_SUM = "The parts 12 + 15 + 8 add up to 36 in total."


class CandidatesAndAcceptanceTest(unittest.TestCase):
    def test_claims_are_built_from_the_literals_and_anchored_in_the_unchanged_text(self) -> None:
        result = _accept(
            _TEXT,
            _spec(_TEXT, "difference", ["120", "100"], ("20", 0)),
            _spec(_TEXT, "percentage_change", ["100", "120"], ("20", 1)),
        )
        self.assertEqual(result.rejected, {})
        diff, growth = result.claims
        self.assertEqual((diff.operation, diff.operands, diff.result, diff.decimals), ("difference", [120.0, 100.0], 20.0, 0))
        self.assertEqual(verify_declared_anchors(_TEXT, result.claims), [])
        self.assertEqual(growth.operand_anchors[0], diff.operand_anchors[1])  # one literal, two claims

    def test_wrong_arithmetic_in_the_text_is_accepted_for_the_verifier_to_fail(self) -> None:
        result = _accept(_SUM, _spec(_SUM, "sum", ["12", "15", "8"], "36"))
        self.assertEqual([(c.operation, c.result) for c in result.claims], [("sum", 36.0)])

    def test_the_results_decimals_are_the_digits_it_is_written_with(self) -> None:
        text = "The margin is 400000 / 1000000 = 0.40 of revenue."
        [claim] = _accept(text, _spec(text, "ratio", ["400000", "1000000"], "0.40")).claims
        self.assertEqual((claim.result, claim.decimals), (0.4, 2))

    def test_numbers_with_thousands_separators_are_not_candidates(self) -> None:
        self.assertEqual([c.text for c in number_candidates("From 1,000,000 to 1200000.")], ["1200000"])
        # pilot math_pilot_f_r4: the regex backtracked and offered "40" out of
        # "$400,000"; a repair rewrote it and the page read "$4000000,000"
        self.assertEqual(number_candidates("COGS was $400,000 and revenue $1,100,000."), [])
        self.assertEqual([c.text for c in number_candidates("from 50 to 55, then -0.10")], ["50", "55", "-0.10"])

    def test_tagging_shows_refs_without_changing_what_is_stored(self) -> None:
        self.assertEqual(
            tagged_text(_TEXT, number_candidates(_TEXT)),
            "Revenue rose from [n1=100] to [n2=120], an increase of [n3=20], or [n4=20] percent.",
        )

    def test_each_refused_claim_says_why_and_does_not_block_the_others(self) -> None:
        text = "Growth was 25\\% from 100 to 125; the margin 0.40 of 1000 is 400."
        result = accept_indexed_calculations(
            text, number_candidates(text),
            [
                {"operation": "percentage_change", "operands": [_ref(text, "100"), _ref(text, "125")], "result": _ref(text, "25")},
                {"operation": "sum", "operands": ["n99"], "result": _ref(text, "400")},
                {"operation": "ratio", "operands": [_ref(text, "400")], "result": _ref(text, "400")},
                {"operation": "ratio", "operands": [_ref(text, "100")], "result": _ref(text, "125")},
                {"operation": "product", "operands": [_ref(text, "0.40"), _ref(text, "1000")], "result": _ref(text, "400")},
                {"operation": "difference", "operands": [_ref(text, "125"), _ref(text, "100")], "result": _ref(text, "25")},
            ],
        )
        self.assertIn("standalone numeric literal", result.rejected[0])  # 25\% -- existing render rule
        self.assertIn("unknown number ref(s) ['n99']", result.rejected[1])
        self.assertIn("cannot also be one of its operands", result.rejected[2])
        self.assertIn("needs exactly 2 operand(s)", result.rejected[3])
        self.assertIn("written '0.40'", result.rejected[4])
        self.assertIn("standalone numeric literal", result.rejected[5])
        self.assertEqual(result.claims, [])

    def test_a_malformed_claim_is_refused_not_raised(self) -> None:
        result = accept_indexed_calculations(_TEXT, number_candidates(_TEXT), ["x", {"operation": "sum", "operands": "n1", "result": "n2"}])
        self.assertEqual(sorted(result.rejected), [0, 1])


# ---------------------------------------------------------------------------
# TextAgent wiring
# ---------------------------------------------------------------------------

#: the real pilot block (see module docstring), in extract-mode number format
_PILOT_TEXT = (
    "Consider a hypothetical technology firm, TechNova Inc., which reported annual revenues of $\\$5000000$ in "
    "Year 1 and $\\$6250000$ in Year 2. Calculating the numerator gives a difference of $\\$1250000$. Thus, "
    "TechNova Inc. experienced a revenue growth of 25 percent from Year 1 to Year 2."
)
_PILOT_SPECS = [
    _spec(_PILOT_TEXT, "difference", ["6250000", "5000000"], "1250000"),
    _spec(_PILOT_TEXT, "percentage_change", ["5000000", "6250000"], "25"),
]


def _answer(block_id: str, claims) -> dict:
    return {"block_id": block_id, "claims": claims}


def _extraction(*answers: dict) -> str:
    return json.dumps({"blocks": list(answers)})


class _SystemPrompts:
    """Wraps the scripted LLM to also record which system prompt each call used."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.model_name = inner.model_name
        self.systems: list = []

    def generate(self, system_prompt, user_prompt, **kwargs):
        self.systems.append(system_prompt)
        return self.inner.generate(system_prompt, user_prompt, **kwargs)

    def extract_json_block(self, text: str) -> str:
        return self.inner.extract_json_block(text)


def _extract_harness(tmp: str, responses, sections=None) -> _Harness:
    h = _Harness(tmp, responses, sections or {"sec": ["b1"]})
    h.text_agent.calc_declaration_mode = "extract"
    h.text_agent.llm = _SystemPrompts(h.llm)
    return h


def _saved(tmp: str, section: str = "sec") -> dict:
    data = json.loads((Path(tmp) / "req" / "sections" / f"{section}.blocks.json").read_text(encoding="utf-8"))
    return {b["block_id"]: b for b in data["blocks"]}


class ExtractModeTextAgentTest(unittest.TestCase):
    def test_the_writer_gets_no_declaration_protocol_and_the_extractor_never_touches_the_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(tmp, [_response(_block("b1", _PILOT_TEXT)), _extraction(_answer("b1", _PILOT_SPECS))])
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], _PILOT_TEXT)
            self.assertEqual(
                [(c["operation"], c["operands"], c["result"]) for c in saved["math_claims"]],
                [("difference", [6250000.0, 5000000.0], 1250000.0), ("percentage_change", [5000000.0, 6250000.0], 25.0)],
            )
            self.assertEqual(saved["metadata"]["math_extraction"]["status"], "ok")
            self.assertEqual(h.text_agent.llm.systems, [EXTRACT_MODE_SYSTEM_PROMPT, CALC_EXTRACTION_SYSTEM_PROMPT])
            self.assertIn("[n1=5000000]", h.llm.prompts[1])  # the extractor reads tagged numbers
            self.assertNotIn("[[calc:", EXTRACT_MODE_SYSTEM_PROMPT)
            self.assertNotIn("math_claims", EXTRACT_MODE_SYSTEM_PROMPT)
            self.assertIn("[[calc:", SYSTEM_PROMPT)  # inline mode unchanged

    def test_with_extraction_off_the_writer_runs_alone(self) -> None:
        """2026-12-03: the math verifier off (no-verifier condition) also
        skips the extraction call -- its claims are that verifier's input."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(tmp, [_response(_block("b1", _PILOT_TEXT))])
            h.text_agent.extract_calculations = False
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], _PILOT_TEXT)
            self.assertEqual(saved["math_claims"], [])
            self.assertNotIn("math_extraction", saved["metadata"])
            self.assertEqual(h.text_agent.llm.systems, [EXTRACT_MODE_SYSTEM_PROMPT])

    def test_the_pipeline_ties_extraction_to_the_math_verifier(self) -> None:
        import run_full_pipeline as rfp

        for enabled in (True, False):
            pipeline = rfp.DocGenPipeline(
                planner_model="qwen3.6-35b-a3b", text_model="qwen3.6-35b-a3b", image_model="none",
                integrator_model="qwen3.6-35b-a3b", output_dir=tempfile.gettempdir(),
                math_verification_enabled=enabled,
            )
            self.assertEqual(pipeline.text_agent.extract_calculations, enabled)

    def test_a_refused_answer_is_fed_back_and_the_corrected_one_accepted(self) -> None:
        wrong = [_PILOT_SPECS[0], dict(_PILOT_SPECS[1], operands=[_PILOT_SPECS[1]["operands"][0]])]
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT)),
                    _extraction(_answer("b1", wrong)),
                    _extraction(_answer("b1", _PILOT_SPECS)),
                ],
            )
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(len(saved["math_claims"]), 2)
            self.assertEqual(saved["metadata"]["math_extraction"]["chosen_attempt"], 2)
            self.assertIn("previous answer was refused", h.llm.prompts[2])
            self.assertIn("needs exactly 2 operand(s)", h.llm.prompts[2])
            self.assertNotIn("math_claims_dropped", saved["metadata"])

    def test_a_worse_retry_does_not_replace_the_better_first_answer(self) -> None:
        partly = [_PILOT_SPECS[0], dict(_PILOT_SPECS[1], result="n99")]  # 1 of 2 accepted
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT)),
                    _extraction(_answer("b1", partly)),
                    _extraction(_answer("b1", [dict(s, result="n99") for s in _PILOT_SPECS])),  # 0 accepted
                ],
            )
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual([c["operation"] for c in saved["math_claims"]], ["difference"])
            self.assertEqual(saved["metadata"]["math_extraction"]["chosen_attempt"], 1)
            self.assertEqual(saved["metadata"]["math_claims_dropped"]["claims"], [partly[1]])

    def test_claims_still_refused_after_the_last_attempt_are_reported_as_dropped(self) -> None:
        bad = [_PILOT_SPECS[0], dict(_PILOT_SPECS[1], result="n99")]
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [_response(_block("b1", _PILOT_TEXT)), _extraction(_answer("b1", bad)), _extraction(_answer("b1", bad))],
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            dropped = _saved(tmp)["b1"]["metadata"]["math_claims_dropped"]
            self.assertTrue(dropped["reason"].startswith("extraction: "))
            summary = h.runtime.summary()
            self.assertEqual((summary.claims_pass, summary.claims_dropped), (1, 1))
            # 2026-12-02: a claim that could not be anchored is out of scope --
            # listed, not unresolved; the one checked claim passed
            self.assertEqual(summary.unresolved, [])
            self.assertEqual([u.kind for u in summary.out_of_scope], ["claims_not_checkable"])
            self.assertTrue(summary.verified)

    def test_no_usable_answer_is_a_failed_extraction_and_never_reads_as_no_calculation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(tmp, [_response(_block("b1", _PILOT_TEXT)), "not json", "{\"blocks\": []}"])
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["math_claims"], [])
            self.assertEqual(saved["metadata"]["math_extraction"]["status"], "failed")
            summary = h.runtime.summary()
            self.assertEqual(summary.blocks_extraction_failed, 1)
            self.assertEqual([u.kind for u in summary.unresolved], ["math_extraction_failed"])
            self.assertFalse(summary.verified)

    def test_an_answer_with_no_calculation_is_a_clean_ok(self) -> None:
        text = "Model error is measured on 1000 new samples."
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(tmp, [_response(_block("b1", text)), _extraction(_answer("b1", []))])
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["math_claims"], [])
            self.assertEqual(saved["metadata"]["math_extraction"]["status"], "ok")

    def test_a_block_without_numbers_costs_no_extraction_call(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(tmp, [_response(_block("b1", "Growth is the change over the previous year."))])
            h.draft("sec")
            self.assertEqual(h.llm.calls, 1)
            self.assertNotIn("math_extraction", _saved(tmp)["b1"]["metadata"])

    def test_claims_or_placeholders_from_the_writer_are_not_used(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    # the writer falls back to the old protocol: a placeholder cannot be rendered
                    _response(_block("b1", "The parts 12 + 15 + 8 add up to [[calc:tot]] in total.", math_claims=[
                        {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": 35}])),
                    _response(_block("b1", "The parts 12 + 15 + 8 add up to 35 in total.")),
                    _extraction(_answer("b1", [{"operation": "sum", "operands": ["n1", "n2", "n3"], "result": "n4"}])),
                ],
            )
            h.draft("sec")
            self.assertIn("Do not write [[calc:...]] placeholders", h.llm.prompts[1])
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], "The parts 12 + 15 + 8 add up to 35 in total.")
            self.assertEqual(saved["metadata"]["math_extraction"]["accepted"], 1)

    def test_an_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            TextAgent(llm_client=object(), calc_declaration_mode="both")


class ExtractModeRuntimeTest(unittest.TestCase):
    # 2026-12-02 decision (real calculation errors must be fixed): a FAILing
    # claim's result is re-read independently as an expression over the
    # tagged numbers; the text changes only when both readings agree on the
    # same value and it is not the one the text shows

    _GROWTH = "Revenue rose from 100 to 120, a growth of 20 percent."
    _DROP = "The price fell from 40 to 35, a 12.5 percent drop."
    _CHAIN = "Revenue of 500 minus costs of 300 leaves a profit of 250, a margin of 50 percent."

    def _run(self, tmp, responses, text):
        h = _extract_harness(tmp, [_response(_block("b1", text))] + responses)
        h.draft("sec")
        h.runtime.verify_and_repair_section("sec")
        return h, h.runtime.finalize()

    @staticmethod
    def _records(tmp):
        paths = sorted((Path(tmp) / "req" / "sections").glob("sec.math_declaration_pass_*.json"),
                       key=lambda p: int(p.stem.rsplit("_", 1)[1]))
        return [r for r in (json.loads(p.read_text()) for p in paths) if r["phase"] == "claim_recheck"]

    def test_an_extractor_misreading_becomes_the_expression_and_the_text_is_untouched(self) -> None:
        misread = _spec(self._GROWTH, "percentage", ["100", "120"], "20")  # 100/120*100 = 83.3
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", [misread])), json.dumps({"expression": "(n2 - n1) / n1 * 100"})],
                self._GROWTH,
            )
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], self._GROWTH)
            self.assertEqual(saved["math_claims"][0]["operation"], "expr:(x1 - x0) / x0 * 100")  # text order
            self.assertEqual(saved["math_claims"][0]["operands"], [100.0, 120.0])
            self.assertEqual((summary.claims_pass, summary.claims_fail, summary.repairs_succeeded), (1, 0, 1))
            self.assertEqual(summary.claim_recheck_outcomes, {"misread": 1})
            self.assertTrue(summary.verified)

    def test_the_recheck_is_independent_of_the_failed_verdict(self) -> None:
        misread = _spec(self._GROWTH, "percentage", ["100", "120"], "20")
        with tempfile.TemporaryDirectory() as tmp:
            h, _ = self._run(
                tmp,
                [_extraction(_answer("b1", [misread])), json.dumps({"expression": "(n2 - n1) / n1 * 100"})],
                self._GROWTH,
            )
            prompt = h.llm.prompts[2]
            self.assertIn("[n1=100]", prompt)
            self.assertIn("Look at [n3=20]", prompt)
            self.assertIn(CALC_RECHECK_GUIDE, prompt)
            # not told that a check failed, what it expected, or what was declared
            for leak in ("83.3", "verifier", "Verifier", "percentage(", '"operation"', "does not match"):
                self.assertNotIn(leak, prompt)

    def test_a_text_error_both_readings_agree_on_is_fixed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                 json.dumps({"expression": "n1 + n2 + n3"})],
                _SUM,
            )
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], "The parts 12 + 15 + 8 add up to 35 in total.")  # only the result
            self.assertEqual((summary.claims_pass, summary.claims_fail), (1, 0))
            self.assertEqual(summary.claim_recheck_outcomes, {"text_error_fixed": 1})
            self.assertTrue(summary.verified)
            [record] = self._records(tmp)
            self.assertTrue(record["errors"][0]["message"].startswith("[text_error_fixed]"))
            self.assertEqual(record["original_content"], _SUM)
            self.assertEqual(record["rendered_content"], saved["content"])

    def test_disagreeing_readings_leave_the_fail_and_the_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                 json.dumps({"expression": "n1 + n2"}), json.dumps({"expression": "n1 + n2"})],
                _SUM,
            )
            self.assertEqual(_saved(tmp)["b1"]["content"], _SUM)
            self.assertEqual((summary.claims_pass, summary.claims_fail), (0, 1))
            self.assertIn("math_fail", {u.kind for u in summary.unresolved})
            self.assertEqual(summary.status, "unresolved")
            self.assertTrue(all(r["errors"][0]["message"].startswith("[disagreement]") for r in self._records(tmp)))

    def test_not_a_calculation_is_out_of_scope_and_the_text_is_untouched(self) -> None:
        misread = _spec(self._GROWTH, "percentage", ["100", "120"], "20")
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp, [_extraction(_answer("b1", [misread])), json.dumps({"expression": None})], self._GROWTH,
            )
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], self._GROWTH)
            self.assertEqual(saved["math_claims"], [])
            self.assertEqual(summary.unresolved, [])
            self.assertEqual([u.kind for u in summary.out_of_scope], ["claim_out_of_scope"])
            self.assertEqual(summary.claims_out_of_scope, 1)
            self.assertFalse(summary.verified)  # nothing was decided: not a vacuous pass
            self.assertEqual(summary.status, "nothing_checked")

    def test_a_size_stated_with_the_direction_in_words_is_out_of_scope(self) -> None:
        drop = _spec(self._DROP, "percentage_change", ["40", "35"], "12.5")  # gives -12.5
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp, [_extraction(_answer("b1", [drop])), json.dumps({"expression": "(n2 - n1) / n1 * 100"})],
                self._DROP,
            )
            self.assertEqual(_saved(tmp)["b1"]["content"], self._DROP)  # never "-12.5 percent drop"
            self.assertEqual(summary.claim_recheck_outcomes, {"sign_in_words": 1})
            self.assertEqual(summary.unresolved, [])

    def test_a_fix_that_would_flip_the_sign_is_refused(self) -> None:
        # "a loss of 7": both readings give 10 - 15 = -5, but "a loss of -5"
        # would be wrong -- the direction is in the words
        text = "Sales of 10 against costs of 15 leave a loss of 7."
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", [_spec(text, "difference", ["10", "15"], "7")])),
                 json.dumps({"expression": "n1 - n2"}), json.dumps({"expression": "n1 - n2"})],
                text,
            )
            self.assertEqual(_saved(tmp)["b1"]["content"], text)
            self.assertEqual(summary.claims_fail, 1)
            self.assertIn("flip its sign", self._records(tmp)[0]["errors"][0]["message"])

    def test_every_failing_calculation_of_a_block_gets_its_own_recheck(self) -> None:
        # the repair budget was per block (2 rounds): a third wrong sum in the
        # same block stayed unchecked. A claim-level recheck is budgeted per claim.
        text = "First 12 + 15 = 28, then 5 + 6 = 12, and finally 2 + 2 = 5."
        specs = [_spec(text, "sum", ["12", "15"], "28"), _spec(text, "sum", ["5", "6"], ("12", 1)),
                 _spec(text, "sum", [("2", 0), ("2", 1)], ("5", 1))]
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", specs)), json.dumps({"expression": "n1 + n2"}),
                 json.dumps({"expression": "n4 + n5"}), json.dumps({"expression": "n7 + n8"})],
                text,
            )
            self.assertEqual(_saved(tmp)["b1"]["content"], "First 12 + 15 = 27, then 5 + 6 = 11, and finally 2 + 2 = 4.")
            self.assertEqual((summary.claims_pass, summary.claims_fail), (3, 0))
            self.assertEqual(summary.claim_recheck_outcomes, {"text_error_fixed": 3})

    def test_agreeing_readings_in_symbolic_text_never_rewrite_it(self) -> None:
        # the first real pilot (2026-12-02): both readings took the numerators
        # of 1/n - 1/(n+1) as "1 - 1 = 0" and the text became \frac{0}{n(n+1)}
        text = r"So $\left| \frac{1}{n} - \frac{1}{n+1} \right| = \frac{1}{n(n+1)}$ tends to zero."
        refs = [c.ref for c in number_candidates(text) if c.text == "1"]
        spec = {"operation": "difference", "operands": refs[:2], "result": refs[3]}
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp, [_extraction(_answer("b1", [spec])), json.dumps({"expression": f"{refs[0]} - {refs[1]}"})], text,
            )
            self.assertEqual(_saved(tmp)["b1"]["content"], text)
            self.assertEqual(summary.claim_recheck_outcomes, {"symbolic_context": 1})
            self.assertEqual([u.kind for u in summary.out_of_scope], ["claim_out_of_scope"])
            self.assertEqual(summary.unresolved, [])

    def test_a_malformed_recheck_is_fed_back_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                 json.dumps({"expression": "n1 * 0 + 36"}), json.dumps({"expression": "n1 + n2 + n3"})],
                _SUM,
            )
            self.assertIn("previous answer was refused", h.llm.prompts[3])
            self.assertIn("n1 does not change the value", h.llm.prompts[3])
            self.assertIn('answer {"expression": null}', h.llm.prompts[3].split("previous answer was refused")[1])
            self.assertEqual(_saved(tmp)["b1"]["content"], "The parts 12 + 15 + 8 add up to 35 in total.")

    def test_a_fixed_result_flows_into_the_calculation_that_reads_it(self) -> None:
        # c1: 500 - 300 = 250 (wrong, 200); c2: 250 / 500 * 100 = 50 reads c1's
        # literal. Fixing c1 hands c2 the new number; c2 then fails (200/500 is
        # 40) and is fixed the same way -- two rechecks, within the block's budget.
        specs = [
            _spec(self._CHAIN, "difference", ["500", "300"], "250"),
            _spec(self._CHAIN, "percentage", ["250", "500"], "50"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            h, summary = self._run(
                tmp,
                [_extraction(_answer("b1", specs)),
                 json.dumps({"expression": "n1 - n2"}), json.dumps({"expression": "n3 / n1 * 100"})],
                self._CHAIN,
            )
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], "Revenue of 500 minus costs of 300 leaves a profit of 200, a margin of 40 percent.")
            self.assertEqual((summary.claims_pass, summary.claims_fail), (2, 0))
            self.assertEqual(summary.claim_recheck_outcomes, {"text_error_fixed": 2})
            self.assertTrue(summary.verified)

    def test_a_regenerated_block_is_extracted_again_and_only_it(self) -> None:
        second = "The parts 10 + 15 + 8 add up to 33 in total."
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT), _block("b2", _SUM)),
                    _extraction(_answer("b1", _PILOT_SPECS), _answer("b2", [_spec(_SUM, "sum", ["12", "15", "8"], "36")])),
                    _response(_block("b2", second)),
                    _extraction(_answer("b2", [_spec(second, "sum", ["10", "15", "8"], "33")])),
                ],
                sections={"sec": ["b1", "b2"]},
            )
            h.draft("sec")
            h.text_agent.regenerate_blocks("sec", "b2", "rewrite it", h.graph, "req", output_dir=tmp)
            self.assertIn("<<<BLOCK b2>>>", h.llm.prompts[3])
            self.assertNotIn("<<<BLOCK b1>>>", h.llm.prompts[3])
            saved = _saved(tmp)
            self.assertEqual(saved["b2"]["math_claims"][0]["operands"], [10.0, 15.0, 8.0])
            self.assertEqual(len(saved["b1"]["math_claims"]), 2)  # kept from the first draft


class PromptGuidanceTest(unittest.TestCase):
    """2026-11-27 user decisions after pilot g: amounts that need a symbol are
    written in words (twice a bare "$0.40" in prose broke the compile and
    compile repair could not fix it), and the extractor and the
    re-declaration see the misreadings the pilots showed."""

    def test_both_writer_prompts_ask_for_amounts_in_words(self) -> None:
        for prompt in (SYSTEM_PROMPT, EXTRACT_MODE_SYSTEM_PROMPT):
            self.assertIn('"400000\n  dollars"', prompt)
            self.assertIn('never "$400000"', prompt)

    def test_the_extraction_prompt_lists_the_pilot_misreadings(self) -> None:
        from src.agents.text_agent import CALC_EXTRACTION_PITFALLS

        prompt = TextAgent._calc_extraction_prompt([], {})
        self.assertIn(CALC_EXTRACTION_PITFALLS, prompt)
        for case in ("`Revenue_{t-1}`", '"Year 1"', "percentage_change of [100, 120]", "12.5 percent drop"):
            self.assertIn(case, CALC_EXTRACTION_PITFALLS)

    def test_the_recheck_prompt_names_subscripts_and_labels(self) -> None:
        for case in ("`Revenue_{t-1}`", '"Year 1"', "An exponent written on a number", '{"expression": null}'):
            self.assertIn(case, CALC_RECHECK_GUIDE)


if __name__ == "__main__":
    unittest.main()
