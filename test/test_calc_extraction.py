"""Writing and declaring as separate steps (user decision 2026-11-27).

The writer writes plain text; a separate extraction call returns the same
text with placeholders plus the claims; ``accept_extracted_calculations``
accepts a claim only if the annotation reproduces the text exactly. Tests
cover the deterministic acceptance, the TextAgent wiring (prompts, retry,
failure, metadata), and the path through the math runtime (FAIL -> claim
repair -> PASS) in extract mode.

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

from test.test_math_mvp_scenarios import _SUM_TEXT, _Harness, _block, _claim_reply, _response
from src.agents.text_agent import (
    CALC_EXTRACTION_SYSTEM_PROMPT,
    EXTRACT_MODE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    TextAgent,
)
from src.common.schemas import DeclaredCalculation
from src.core.math_declarations import accept_extracted_calculations, verify_declared_anchors


def _d(**kw) -> DeclaredCalculation:
    return DeclaredCalculation.model_validate(kw)


_TEXT = "Revenue rose from 100 to 120, an increase of 20, or 20 percent."
_ANNOTATED = (
    "Revenue rose from [[calc:diff#1]] to [[calc:diff#0]], an increase of [[calc:diff]], or [[calc:g]] percent."
)
_DIFF = dict(claim_id="diff", operation="difference", operands=[120, 100], result=20)
_G = dict(claim_id="g", operation="percentage_change", operands=[100, 120], result=20)


class AcceptExtractedCalculationsTest(unittest.TestCase):
    def test_a_faithful_annotation_is_accepted_and_anchored_in_the_unchanged_text(self) -> None:
        result = accept_extracted_calculations(_TEXT, _ANNOTATED, [_d(**_DIFF), _d(**_G)])
        self.assertEqual([c.claim_id for c in result.claims], ["diff", "g"])
        self.assertEqual(result.rejected, {})
        self.assertEqual(verify_declared_anchors(_TEXT, result.claims), [])
        # g's operands are anchored on the numbers diff shows (shared operand)
        self.assertEqual(result.claims[1].operand_anchors[0], result.claims[0].operand_anchors[1])

    def test_an_annotation_that_changes_any_other_character_accepts_nothing(self) -> None:
        result = accept_extracted_calculations(_TEXT, _ANNOTATED.replace("rose", "grew"), [_d(**_DIFF), _d(**_G)])
        self.assertEqual(result.claims, [])
        self.assertIn("changes the text", result.error)

    def test_a_wrong_declared_value_rejects_only_that_claim(self) -> None:
        # the extractor declared 25 where the text shows 20; diff is unaffected
        result = accept_extracted_calculations(_TEXT, _ANNOTATED, [_d(**_DIFF), _d(**dict(_G, result=25))])
        self.assertEqual([c.claim_id for c in result.claims], ["diff"])
        self.assertIn("[[calc:g]] is declared as 25 but the text shows 20", result.rejected["g"])

    def test_wrong_arithmetic_in_the_text_is_accepted_for_the_verifier_to_fail(self) -> None:
        text = "The parts 12 + 15 + 8 add up to 36 in total."
        result = accept_extracted_calculations(
            text, _SUM_TEXT, [_d(claim_id="tot", operation="sum", operands=[12, 15, 8], result=36)]
        )
        self.assertEqual([(c.claim_id, c.result) for c in result.claims], [("tot", 36.0)])

    def test_a_placeholder_must_cover_a_plain_number(self) -> None:
        thousands = accept_extracted_calculations(
            "From 1,000 to 1,200.", "From [[calc:g#0]] to [[calc:g#1]].",
            [_d(claim_id="g", operation="difference", operands=[1200, 1000], result=200)],
        )
        self.assertEqual(thousands.claims, [])
        self.assertIn("changes the text", thousands.error)
        word = accept_extracted_calculations(
            "From one to 120.", "From [[calc:g#0]] to [[calc:g#1]].",
            [_d(claim_id="g", operation="difference", operands=[120, 1], result=119)],
        )
        self.assertIn("no plain number", word.error)

    def test_placeholders_of_an_undeclared_claim_reject_the_annotation(self) -> None:
        result = accept_extracted_calculations(_TEXT, _ANNOTATED, [_d(**_DIFF)])
        self.assertEqual(result.claims, [])
        self.assertIn("undeclared claim(s) ['g']", result.error)

    def test_a_result_directly_before_a_backslash_command_is_rejected_by_the_render_rules(self) -> None:
        text = "Growth was 25\\% from 100 to 125."
        result = accept_extracted_calculations(
            text, "Growth was [[calc:g]]\\% from [[calc:g#0]] to [[calc:g#1]].",
            [_d(claim_id="g", operation="percentage_change", operands=[100, 125], result=25)],
        )
        self.assertEqual(result.claims, [])
        self.assertIn("not a standalone numeric literal", result.rejected["g"])

    def test_no_claims_and_no_placeholders_is_a_clean_empty_answer(self) -> None:
        result = accept_extracted_calculations(_TEXT, _TEXT, [])
        self.assertEqual((result.claims, result.rejected, result.error), ([], {}, None))


# ---------------------------------------------------------------------------
# TextAgent wiring
# ---------------------------------------------------------------------------

#: the real pilot block (see module docstring), in extract-mode number format
_PILOT_TEXT = (
    "Consider a hypothetical technology firm, TechNova Inc., which reported annual revenues of $\\$5000000$ in "
    "Year 1 and $\\$6250000$ in Year 2. Calculating the numerator gives a difference of $\\$1250000$. Thus, "
    "TechNova Inc. experienced a revenue growth of 25 percent from Year 1 to Year 2."
)
_PILOT_ANNOTATED = (
    "Consider a hypothetical technology firm, TechNova Inc., which reported annual revenues of "
    "$\\$[[calc:rev_diff#1]]$ in Year 1 and $\\$[[calc:rev_diff#0]]$ in Year 2. Calculating the numerator gives "
    "a difference of $\\$[[calc:rev_diff]]$. Thus, TechNova Inc. experienced a revenue growth of "
    "[[calc:growth]] percent from Year 1 to Year 2."
)
_PILOT_CLAIMS = [
    {"claim_id": "rev_diff", "operation": "difference", "operands": [6250000, 5000000], "result": 1250000},
    {"claim_id": "growth", "operation": "percentage_change", "operands": [5000000, 6250000], "result": 25},
]


def _extraction(*blocks: dict) -> str:
    return json.dumps({"blocks": list(blocks)})


def _answer(block_id: str, annotated, claims) -> dict:
    return {"block_id": block_id, "annotated_content": annotated, "math_claims": claims}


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
    def test_the_writer_gets_no_declaration_protocol_and_the_extractor_declares_without_touching_the_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [_response(_block("b1", _PILOT_TEXT)), _extraction(_answer("b1", _PILOT_ANNOTATED, _PILOT_CLAIMS))],
            )
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], _PILOT_TEXT)  # not one character changed
            self.assertEqual([c["claim_id"] for c in saved["math_claims"]], ["rev_diff", "growth"])
            self.assertEqual(saved["metadata"]["math_extraction"]["status"], "ok")
            self.assertEqual(h.text_agent.llm.systems, [EXTRACT_MODE_SYSTEM_PROMPT, CALC_EXTRACTION_SYSTEM_PROMPT])
            self.assertNotIn("[[calc:", EXTRACT_MODE_SYSTEM_PROMPT)
            self.assertNotIn("math_claims", EXTRACT_MODE_SYSTEM_PROMPT)
            self.assertIn("[[calc:", SYSTEM_PROMPT)  # inline mode unchanged

    def test_a_refused_answer_is_fed_back_and_the_corrected_one_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT)),
                    # first answer rewrites a word of the text
                    _extraction(_answer("b1", _PILOT_ANNOTATED.replace("Thus", "So"), _PILOT_CLAIMS)),
                    _extraction(_answer("b1", _PILOT_ANNOTATED, _PILOT_CLAIMS)),
                ],
            )
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual(len(saved["math_claims"]), 2)
            self.assertEqual(saved["metadata"]["math_extraction"]["chosen_attempt"], 2)
            self.assertIn("previous answer was refused", h.llm.prompts[2])
            self.assertIn("changes the text", h.llm.prompts[2])

    def test_claims_still_refused_after_the_last_attempt_are_reported_as_dropped(self) -> None:
        bad = [_PILOT_CLAIMS[0], dict(_PILOT_CLAIMS[1], result=26)]  # text shows 25
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT)),
                    _extraction(_answer("b1", _PILOT_ANNOTATED, bad)),
                    _extraction(_answer("b1", _PILOT_ANNOTATED, bad)),
                ],
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual([c["claim_id"] for c in saved["math_claims"]], ["rev_diff"])
            dropped = saved["metadata"]["math_claims_dropped"]
            self.assertTrue(dropped["reason"].startswith("extraction: "))
            self.assertEqual([c["claim_id"] for c in dropped["claims"]], ["growth"])
            summary = h.runtime.summary()
            self.assertEqual((summary.claims_pass, summary.claims_dropped), (1, 1))
            self.assertIn("math_claims_dropped", {u.kind for u in summary.unresolved})
            self.assertFalse(summary.verified)

    def test_a_worse_retry_does_not_replace_the_better_first_answer(self) -> None:
        partly = [_PILOT_CLAIMS[0], dict(_PILOT_CLAIMS[1], result=26)]  # 1 of 2 accepted
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT)),
                    _extraction(_answer("b1", _PILOT_ANNOTATED, partly)),
                    _extraction(_answer("b1", _PILOT_ANNOTATED.replace("Thus", "So"), _PILOT_CLAIMS)),  # 0 accepted
                ],
            )
            h.draft("sec")
            saved = _saved(tmp)["b1"]
            self.assertEqual([c["claim_id"] for c in saved["math_claims"]], ["rev_diff"])
            self.assertEqual(saved["metadata"]["math_extraction"]["chosen_attempt"], 1)
            self.assertEqual([c["claim_id"] for c in saved["metadata"]["math_claims_dropped"]["claims"]], ["growth"])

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

    def test_a_block_without_digits_costs_no_extraction_call(self) -> None:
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
                    _response(_block("b1", _SUM_TEXT, math_claims=[{"claim_id": "tot", "operation": "sum",
                                                                    "operands": [12, 15, 8], "result": 35}])),
                    _response(_block("b1", "The parts 12 + 15 + 8 add up to 35 in total.")),
                    _extraction(_answer("b1", _SUM_TEXT, [{"claim_id": "tot", "operation": "sum",
                                                          "operands": [12, 15, 8], "result": 35}])),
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
    def test_wrong_arithmetic_in_the_written_text_fails_and_is_repaired_at_claim_level(self) -> None:
        wrong = "The parts 12 + 15 + 8 add up to 36 in total."
        claim = {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": 36}
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", wrong)),
                    _extraction(_answer("b1", _SUM_TEXT, [claim])),
                    _claim_reply(dict(claim, result=35)),
                ],
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            saved = _saved(tmp)["b1"]
            self.assertEqual(saved["content"], "The parts 12 + 15 + 8 add up to 35 in total.")
            self.assertEqual((summary.claims_pass, summary.claims_fail), (1, 0))
            self.assertEqual(summary.repairs_succeeded, 1)
            self.assertTrue(summary.verified)

    def test_a_regenerated_block_is_extracted_again_and_only_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _extract_harness(
                tmp,
                [
                    _response(_block("b1", _PILOT_TEXT), _block("b2", "The parts 12 + 15 + 8 add up to 35 in total.")),
                    _extraction(
                        _answer("b1", _PILOT_ANNOTATED, _PILOT_CLAIMS),
                        _answer("b2", _SUM_TEXT, [{"claim_id": "tot", "operation": "sum",
                                                   "operands": [12, 15, 8], "result": 35}]),
                    ),
                    _response(_block("b2", "The parts 10 + 15 + 8 add up to 33 in total.")),
                    _extraction(_answer("b2", _SUM_TEXT, [{"claim_id": "tot", "operation": "sum",
                                                          "operands": [10, 15, 8], "result": 33}])),
                ],
                sections={"sec": ["b1", "b2"]},
            )
            h.draft("sec")
            h.text_agent.regenerate_blocks("sec", "b2", "rewrite it", h.graph, "req", output_dir=tmp)
            last_extraction_prompt = h.llm.prompts[3]
            self.assertIn('"block_id": "b2"', last_extraction_prompt)
            self.assertNotIn('"block_id": "b1"', last_extraction_prompt)
            saved = _saved(tmp)
            self.assertEqual(saved["b2"]["math_claims"][0]["operands"], [10.0, 15.0, 8.0])
            self.assertEqual(len(saved["b1"]["math_claims"]), 2)  # kept from the first draft


if __name__ == "__main__":
    unittest.main()
