"""The four changes the user decided after the real-model pilot
(2026-11-26, ``docs/av_stage4_pilot_results.md`` §6):

1. a block whose declarations still cannot be rendered on the last drafting
   attempt keeps its text, drops its claims, and the document continues --
   reported as ``math_claims_dropped`` (unverified), never as verified;
2. one placeholder may serve several claims' operands (exact same rendered
   text);
3. a declared-calculation FAIL is repaired at claim level: the model returns
   one corrected claim and only the numbers at its anchors change;
4. ``repairs_succeeded`` counts a repair only when the next verdict on the
   constraint that triggered it is PASS (``repairs_applied`` keeps the old
   "a new version was produced" count).

Each case that reproduces a pilot observation says which one. Everything
goes through the real TextAgent -> MathVerificationRuntime -> ToolExecutor
-> MathVerifier -> checker path with a scripted LLM (not a pilot)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from test.test_dependency_runtime import _CITED, _UNCITED, _SRC, _draft, _harness, _obligation, _report  # noqa: E402
from test.test_math_mvp_scenarios import (  # noqa: E402
    _SUM_TEXT,
    _Harness,
    _block,
    _claim_reply,
    _response,
    _sum_claim,
)
from src.common.schemas import DeclaredCalculation  # noqa: E402
from src.core.math_declarations import (  # noqa: E402
    drop_declarations,
    operations_reproducing,
    patch_claim,
    render_declared_calculations,
    verify_declared_anchors,
)
from src.core.schemas import CheckOutcome  # noqa: E402
from src.dataset.schemas import DependencyRelation  # noqa: E402


def _claims(*raw: dict):
    return [DeclaredCalculation.model_validate(c) for c in raw]


def _blocks(tmp: str, section_id: str) -> dict:
    path = Path(tmp) / "req" / "sections" / f"{section_id}.blocks.json"
    return {b["block_id"]: b for b in json.loads(path.read_text(encoding="utf-8"))["blocks"]}


# ---------------------------------------------------------------------------
# 2. shared operand placeholders
# ---------------------------------------------------------------------------

_DIFF = {"claim_id": "diff", "operation": "difference", "operands": [120, 100], "result": 20}
_GROWTH = {"claim_id": "g", "operation": "percentage_change", "operands": [100, 120], "result": 20}
_SHARED_TEXT = (
    "Revenue rose from [[calc:diff#1]] to [[calc:diff#0]], an increase of [[calc:diff]], "
    "or [[calc:g]] percent."
)


class SharedOperandTest(unittest.TestCase):
    def test_an_operand_shown_by_another_claims_placeholder_is_placed_and_anchored_there(self) -> None:
        result = render_declared_calculations(_SHARED_TEXT, _claims(_DIFF, _GROWTH))
        self.assertTrue(result.rendered, result.errors)
        self.assertEqual(result.content, "Revenue rose from 100 to 120, an increase of 20, or 20 percent.")
        diff, growth = result.claims
        # g's operands sit exactly where diff's operands were rendered
        self.assertEqual(growth.operand_anchors[0], diff.operand_anchors[1])
        self.assertEqual(growth.operand_anchors[1], diff.operand_anchors[0])
        self.assertEqual(verify_declared_anchors(result.content, result.claims), [])

    def test_the_shared_text_must_be_identical_not_merely_numerically_equal(self) -> None:
        # diff shows its result with one decimal ("20.0"); h's operand 20 renders as "20"
        diff = dict(_DIFF, decimals=1)
        half = {"claim_id": "h", "operation": "ratio", "operands": [20, 2], "result": 10}
        text = "The gap is [[calc:diff#0]] - [[calc:diff#1]] = [[calc:diff]], half of it [[calc:h#1]] parts give [[calc:h]]."
        result = render_declared_calculations(text, _claims(diff, half))
        self.assertFalse(result.rendered)
        self.assertTrue(any("operand 0 is never placed" in e.message and e.claim_id == "h" for e in result.errors))

    def test_a_result_still_needs_its_own_placeholder(self) -> None:
        # g's result (20) equals diff's result, which IS shown -- not enough
        text = "Revenue rose from [[calc:diff#1]] to [[calc:diff#0]], an increase of [[calc:diff]]."
        result = render_declared_calculations(text, _claims(_DIFF, _GROWTH))
        self.assertFalse(result.rendered)
        self.assertTrue(any("result is never placed" in e.message and e.claim_id == "g" for e in result.errors))

    def test_pilot_r1_attempt_5_now_reaches_the_verifier_and_is_failed_there(self) -> None:
        """r1 finance, attempt 5: the model placed rev_diff's operands only;
        rev_growth (operands 100, 120) was rejected 'operand never placed'.
        With shared operands it renders -- and its wrong operation
        (percentage([100, 120]) = 20) is now a verifier FAIL instead of a
        render rejection that ended the document."""
        text = (
            "Revenues were $[[calc:rev_diff#0]]$ million in year $t$ and $[[calc:rev_diff#1]]$ million in year "
            "$t-1$, an increase of $[[calc:rev_diff]]$ million, or $[[calc:rev_growth]]$ percent."
        )
        claims = [
            {"claim_id": "rev_diff", "operation": "difference", "operands": [120, 100], "result": 20},
            {"claim_id": "rev_growth", "operation": "percentage", "operands": [100, 120], "result": 20},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("b1", text, math_claims=claims))], {"sec": ["b1"]})
            h.draft("sec")
            h.runtime.sync_section("sec", new_section_version=True)
            outcomes = {e.constraint_id.rsplit("::", 1)[1]: e.outcome for e in h.runtime._check_section_math("sec")}
            self.assertEqual(outcomes, {"rev_diff": CheckOutcome.PASS, "rev_growth": CheckOutcome.FAIL})


# ---------------------------------------------------------------------------
# 1. dropping unrenderable declarations instead of aborting
# ---------------------------------------------------------------------------

# the dominant pilot failure: operands typed as literals instead of placeholders
_UNPLACED = "The parts 12 + 15 + 8 add up to [[calc:tot]] in total."


class DropDeclarationsTest(unittest.TestCase):
    def test_on_the_last_attempt_the_text_is_kept_and_the_claims_are_dropped_and_reported(self) -> None:
        bad = _response(_block("b1", _UNPLACED, math_claims=[_sum_claim(35)]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [bad, bad, bad], {"sec": ["b1"]})
            output = h.draft("sec")  # used to end ERROR -> the whole document aborted

            block = output.blocks[0]
            self.assertEqual(block.content, "The parts 12 + 15 + 8 add up to 35 in total.")
            self.assertEqual(block.math_claims, [])
            dropped = block.metadata["math_claims_dropped"]
            self.assertEqual([c["claim_id"] for c in dropped["claims"]], ["tot"])
            self.assertIn("operand 0 is never placed", dropped["reason"])
            self.assertEqual(h.llm.calls, 3)  # the first two attempts were real retries

            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual((summary.blocks_with_dropped_claims, summary.claims_dropped), (1, 1))
            self.assertEqual(summary.claims_declared, 0)
            # user decision 2026-12-02: a dropped claim is out of scope, not
            # unresolved -- and never a PASS: nothing was decided
            self.assertEqual(summary.unresolved, [])
            self.assertEqual([u.kind for u in summary.out_of_scope], ["claims_not_checkable"])
            self.assertEqual(summary.claims_out_of_scope, 1)
            self.assertFalse(summary.verified)
            self.assertEqual(summary.status, "nothing_checked")

    def test_an_earlier_attempt_never_drops(self) -> None:
        bad = _response(_block("b1", _UNPLACED, math_claims=[_sum_claim(35)]))
        good = _response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(35)]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [bad, good], {"sec": ["b1"]})
            block = h.draft("sec").blocks[0]
            self.assertEqual([c.claim_id for c in block.math_claims], ["tot"])
            self.assertNotIn("math_claims_dropped", block.metadata)

    def test_a_placeholder_with_no_declared_number_cannot_be_dropped_and_the_section_still_fails(self) -> None:
        bad = _response(_block("b1", "We get [[calc:ghost]] in total.", math_claims=[]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [bad, bad, bad], {"sec": ["b1"]})
            output = h.text_agent.process_node("sec", h.graph, "req", output_dir=tmp)
            self.assertIsNone(output)
            self.assertIn("could not be dropped either", h.graph.nodes["sec"].last_error)

    def test_dropping_does_not_excuse_the_blocks_other_errors(self) -> None:
        # a table is still forbidden in a paragraph block (an itemize list is
        # allowed there since 2026-11-29, so it no longer serves as "another error")
        bad = _response(_block("b1", _UNPLACED + "\n\\begin{tabular}{l}x\\end{tabular}", math_claims=[_sum_claim(35)]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [bad, bad, bad], {"sec": ["b1"]})
            self.assertIsNone(h.text_agent.process_node("sec", h.graph, "req", output_dir=tmp))
            self.assertIn("tabular", h.graph.nodes["sec"].last_error)

    def test_a_repair_regeneration_never_drops(self) -> None:
        """A dependency (citation) repair regenerates a block; if the new
        block's claims cannot be rendered the repair fails -- dropping them
        would make the block 'pass' with its claims silently gone."""
        uncited = _response(_block("t1", _UNCITED))
        broken = _response(_block("t1", "See \\Cref{sec:src}. " + _UNPLACED, math_claims=[_sum_claim(35)]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(tmp, [_response(_block("s1", _SRC)), uncited] + [broken] * 4,
                         {"src": ["s1"], "tgt": ["t1"]}, _report(_obligation()))
            _draft(h, "src", "tgt")
            persisted = _blocks(tmp, "tgt")["t1"]
            self.assertEqual(persisted["content"], "As derived earlier, the total is fixed.")  # untouched
            self.assertNotIn("math_claims_dropped", persisted["metadata"])
            self.assertIn("repair_not_carried_out", {u.kind for u in h.runtime.dependency_summary().unresolved})

    def test_drop_declarations_substitutes_every_declared_placeholder(self) -> None:
        dropped = drop_declarations(_SHARED_TEXT, _claims(_DIFF, _GROWTH))
        self.assertTrue(dropped.dropped)
        self.assertEqual(dropped.content, "Revenue rose from 100 to 120, an increase of 20, or 20 percent.")
        self.assertFalse(drop_declarations("x [[calc:diff#5]]", _claims(_DIFF)).dropped)


# ---------------------------------------------------------------------------
# 3. claim-level repair
# ---------------------------------------------------------------------------

# r3 finance: the text is right (10 percent growth), the declared operation is wrong
_GROWTH_TEXT = (
    "Revenue went from $[[calc:g#0]]$ to $[[calc:g#1]]$, a growth rate of $[[calc:g]]$ percent. "
    "The rate itself moved from $[[calc:pp#0]]$ to $[[calc:pp#1]]$ percent, a $[[calc:pp]]$ point change."
)
_WRONG_OP = {"claim_id": "g", "operation": "percentage", "operands": [100, 110], "result": 10}
_PP = {"claim_id": "pp", "operation": "difference", "operands": [7, 5], "result": 2}


class ClaimLevelRepairTest(unittest.TestCase):
    def test_pilot_r3_wrong_operation_is_fixed_without_touching_the_text_or_the_sibling_claim(self) -> None:
        """r3 finance: two block regenerations kept the wrong operation and
        lost two PASS claims and the word 'percent'. At claim level the
        model only changes the operation; the text and the other claim are
        byte-for-byte what they were."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", _GROWTH_TEXT, math_claims=[_WRONG_OP, _PP])),
                    _claim_reply(dict(_WRONG_OP, operation="percentage_change")),
                ],
                {"sec": ["b1"]},
            )
            before = h.draft("sec").blocks[0]
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            after = _blocks(tmp, "sec")["b1"]
            self.assertEqual(after["content"], before.content)  # nothing in the text changed
            self.assertEqual([c["operation"] for c in after["math_claims"]], ["percentage_change", "difference"])
            self.assertEqual(after["math_claims"][1], before.math_claims[1].model_dump())  # sibling claim untouched
            self.assertEqual(h.llm.calls, 2)
            prompt = h.llm.prompts[1]
            self.assertIn("<<10>>", prompt)  # the model is shown where the claim's numbers are
            self.assertIn("percentage_change", prompt)
            self.assertEqual((summary.claims_pass, summary.claims_fail), (2, 0))
            self.assertEqual((summary.repairs_attempted, summary.repairs_applied, summary.repairs_succeeded), (1, 1, 1))
            self.assertTrue(summary.verified)

    def test_an_identical_proposal_is_refused_and_the_model_asked_again(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", _SUM_TEXT, math_claims=[_sum_claim(36)])),
                    _claim_reply(_sum_claim(36)),
                    _claim_reply(_sum_claim(35)),
                ],
                {"sec": ["b1"]},
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            self.assertEqual(h.llm.calls, 3)
            self.assertIn("identical to the one that failed", h.llm.prompts[2])
            self.assertEqual(h.runtime.summary().claims_pass, 1)

    def test_a_proposal_that_changes_the_texts_other_claim_is_refused(self) -> None:
        rendered = render_declared_calculations(_SHARED_TEXT, _claims(_DIFF, dict(_GROWTH, result=25)))
        self.assertTrue(rendered.rendered)
        # changing g's operand 0 would change diff's operand 1 (they share one position)
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation(
            claim_id="g", operation="percentage_change", operands=[96, 120], result=25,
        ))
        self.assertFalse(patched.patched)
        # the refusal names the other claim and tells the model to keep the value (the
        # final anchor re-check would also refuse, but with a message that does not say why)
        self.assertTrue(any("'diff' operand 1" in e and "keep this value" in e for e in patched.errors))
        self.assertEqual(patched.content, rendered.content)

    def test_pilot_decision_r3_reordering_shared_operands_is_accepted_without_touching_the_text(self) -> None:
        """Decision pilot r3 finance (2026-11-26): ``percentage([500000,
        200000]) = 40`` should be ``percentage([200000, 500000])``. Both
        positions are also gross_profit's numbers, so the first patch_claim
        (operand i pinned to position i) refused the correct fix six times.
        A reorder now moves the anchors and leaves every character as is."""
        text = (
            "Revenue is $[[calc:gp#0]]$ and COGS $[[calc:gp#1]]$, so gross profit is $[[calc:gp]]$ "
            "and the margin is $[[calc:gm]]$ percent."
        )
        gp = {"claim_id": "gp", "operation": "difference", "operands": [500000, 300000], "result": 200000}
        gm = {"claim_id": "gm", "operation": "percentage", "operands": [500000, 200000], "result": 40}
        rendered = render_declared_calculations(text, _claims(gp, gm))
        self.assertTrue(rendered.rendered, rendered.errors)  # gm's operands are shared (decision 2)
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation(
            claim_id="gm", operation="percentage", operands=[200000, 500000], result=40,
        ))
        self.assertTrue(patched.patched, patched.errors)
        self.assertEqual(patched.content, rendered.content)
        gp_new, gm_new = patched.claims
        self.assertEqual(gm_new.operand_anchors[0], gp_new.result_anchors)  # 200000 is where gp's result is
        self.assertEqual(gm_new.operand_anchors[1], gp_new.operand_anchors[0])  # 500000 is gp's operand 0
        self.assertEqual(gp_new.model_dump(), rendered.claims[0].model_dump())
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", text, math_claims=[gp, gm])),
                 _claim_reply(dict(gm, operands=[200000, 500000]))],
                {"sec": ["b1"]},
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual((summary.claims_pass, summary.claims_fail, summary.repairs_succeeded), (2, 0, 1))

    def test_a_proposal_with_another_operand_count_is_refused(self) -> None:
        rendered = render_declared_calculations(_SUM_TEXT, _claims(_sum_claim(36)))
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation(
            claim_id="tot", operation="sum", operands=[12, 15], result=27,
        ))
        self.assertFalse(patched.patched)
        self.assertTrue(any("keep exactly 3 operand" in e for e in patched.errors))

    def test_a_longer_number_shifts_the_later_claims_anchors(self) -> None:
        text = "Total [[calc:a#0]] + [[calc:a#1]] = [[calc:a]]; and [[calc:b#0]] * [[calc:b#1]] = [[calc:b]]."
        claims = _claims(
            {"claim_id": "a", "operation": "sum", "operands": [40, 60], "result": 9},
            {"claim_id": "b", "operation": "product", "operands": [3, 4], "result": 12},
        )
        rendered = render_declared_calculations(text, claims)
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation(
            claim_id="a", operation="sum", operands=[40, 60], result=100,
        ))
        self.assertTrue(patched.patched, patched.errors)
        self.assertEqual(patched.content, "Total 40 + 60 = 100; and 3 * 4 = 12.")
        self.assertEqual(verify_declared_anchors(patched.content, patched.claims), [])
        b_old, b_new = rendered.claims[1], patched.claims[1]
        self.assertEqual(b_new.result_anchors[0].offset, b_old.result_anchors[0].offset + 2)


# ---------------------------------------------------------------------------
# 4. repairs_succeeded = the problem was solved
# ---------------------------------------------------------------------------


class RepairSucceededMeansSolvedTest(unittest.TestCase):
    def test_a_citation_repair_whose_block_still_does_not_cite_is_applied_but_not_succeeded(self) -> None:
        uncited = _response(_block("t1", _UNCITED))
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(tmp, [_response(_block("s1", _SRC)), uncited, uncited, uncited],
                         {"src": ["s1"], "tgt": ["t1"]}, _report(_obligation()))
            _draft(h, "src", "tgt")
            dependency = h.runtime.dependency_summary()
            self.assertEqual(
                (dependency.repairs_attempted, dependency.repairs_applied, dependency.repairs_succeeded), (2, 2, 0)
            )
            self.assertEqual(dependency.reference_fail, 1)


# ---------------------------------------------------------------------------
# 2026-11-27 decision (b): no result change when another operation gives the shown result
# ---------------------------------------------------------------------------

_GM = {"claim_id": "gm", "operation": "ratio", "operands": [400000, 1100000], "result": 36.36, "decimals": 2}
_GM_TEXT = (
    "Gross Margin Percentage: $\\frac{[[calc:gm#0]]}{[[calc:gm#1]]} \\times 100 = [[calc:gm]]$ percent."
)


class ResultChangeGuardTest(unittest.TestCase):
    def test_pilot_r2_result_change_is_refused_and_names_the_reproducing_operation(self) -> None:
        """r2 finance: ratio([400000, 1100000]) = 36.36 FAILed and the model
        'repaired' it by changing the result to 0.36 ("0.36 percent"), which
        PASSed. percentage gives exactly 36.36, so that change is refused."""
        rendered = render_declared_calculations(_GM_TEXT, _claims(_GM))
        self.assertTrue(rendered.rendered, rendered.errors)
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation.model_validate(dict(_GM, result=0.36)))
        self.assertFalse(patched.patched)
        self.assertEqual(patched.content, rendered.content)
        self.assertTrue(any("do not change the result" in e and "percentage(" in e and "36.36" in e for e in patched.errors))

    def test_changing_the_operation_instead_is_accepted(self) -> None:
        rendered = render_declared_calculations(_GM_TEXT, _claims(_GM))
        patched = patch_claim(
            rendered.content, rendered.claims, DeclaredCalculation.model_validate(dict(_GM, operation="percentage"))
        )
        self.assertTrue(patched.patched, patched.errors)
        self.assertEqual(patched.content, rendered.content)

    def test_a_result_that_no_operation_reproduces_may_still_be_corrected(self) -> None:
        rendered = render_declared_calculations(_SUM_TEXT, _claims(_sum_claim(36)))
        self.assertEqual(operations_reproducing(rendered.claims[0]), [])
        patched = patch_claim(rendered.content, rendered.claims, DeclaredCalculation.model_validate(_sum_claim(35)))
        self.assertTrue(patched.patched, patched.errors)
        self.assertIn("add up to 35 in total", patched.content)

    def test_reproducing_readings_include_the_swapped_order_and_skip_division_by_zero(self) -> None:
        swapped = DeclaredCalculation(claim_id="p", operation="percentage", operands=[500000, 200000], result=40)
        self.assertEqual(operations_reproducing(swapped), [("percentage", [200000.0, 500000.0])])
        zero = DeclaredCalculation(claim_id="z", operation="ratio", operands=[0, 5], result=7)
        self.assertEqual(operations_reproducing(zero), [])  # 5/0 is skipped, nothing gives 7

    def test_through_the_runtime_the_refusal_reaches_the_model_and_the_operation_fix_lands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", _GM_TEXT, math_claims=[_GM])),
                    _claim_reply(dict(_GM, result=0.36)),
                    _claim_reply(dict(_GM, operation="percentage")),
                ],
                {"sec": ["b1"]},
            )
            before = h.draft("sec").blocks[0]
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            after = _blocks(tmp, "sec")["b1"]
            self.assertEqual(after["content"], before.content)
            self.assertIn("36.36$ percent", after["content"])
            self.assertEqual(after["math_claims"][0]["operation"], "percentage")
            self.assertEqual(h.llm.calls, 3)
            self.assertIn("do not change the result", h.llm.prompts[2])
            self.assertEqual((summary.claims_pass, summary.claims_fail), (1, 0))
            self.assertEqual(summary.repairs_succeeded, 1)


# ---------------------------------------------------------------------------
# 2026-11-27 decision: a must_reuse target takes its source's verified state
# ---------------------------------------------------------------------------

_REUSE = DependencyRelation.MUST_REUSE


def _reuse_run(tmp: str, source_responses, obligations):
    # the target is drafted first, so a source repair can only use the replies scripted for it
    h = _harness(
        tmp, [_response(_block("t1", _CITED))] + list(source_responses), {"src": ["s1"], "tgt": ["t1"]},
        _report(*obligations),
    )
    _draft(h, "tgt", "src")
    h.runtime.finalize()
    return h.runtime.summary()


class ReuseInheritsSourceStateTest(unittest.TestCase):
    def test_a_verified_source_makes_the_reuse_verified_and_says_it_is_inherited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = _reuse_run(
                tmp, [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)]))],
                [_obligation("reuse_def", relation=_REUSE)],
            )
            self.assertEqual(summary.unresolved, [])
            self.assertTrue(summary.verified)
            [inherited] = summary.reuse_inherited
            self.assertEqual(
                (inherited.constraint_id, inherited.source_section_id, inherited.target_section_id,
                 inherited.source_claims_pass),
                ("reuse_def::tgt", "src", "tgt", 1),
            )
            self.assertIn("not checked", inherited.note)  # the target's reuse itself is not claimed

    def test_a_failed_source_makes_the_reuse_unresolved_with_the_sources_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # the source's sum is wrong (36) and the repair cannot be carried out
            summary = _reuse_run(
                tmp, [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)]))],
                [_obligation("reuse_def", relation=_REUSE)],
            )
            [item] = [u for u in summary.unresolved if u.kind == "reuse_source_unverified"]
            self.assertEqual((item.artifact_id, item.constraint_id), ("tgt", "reuse_def::tgt"))
            self.assertIn("math_fail", item.detail)
            self.assertEqual(summary.reuse_inherited, [])
            self.assertFalse(summary.verified)

    def test_a_source_with_no_checked_calculation_is_out_of_scope_not_inherited(self) -> None:
        # user decision 2026-12-02: non-numeric reused material is out of the
        # math verifier's scope -- not unresolved, and not inherited as verified
        with tempfile.TemporaryDirectory() as tmp:
            summary = _reuse_run(tmp, [_response(_block("s1", _SRC))], [_obligation("reuse_def", relation=_REUSE)])
            self.assertEqual(summary.unresolved, [])
            [item] = [u for u in summary.out_of_scope if u.kind == "reuse_not_numeric"]
            self.assertEqual((item.artifact_id, item.constraint_id), ("tgt", "reuse_def::tgt"))
            self.assertIn("no declared calculation in the source was checked and passed", item.detail)
            self.assertEqual(summary.reuse_inherited, [])
            self.assertFalse(summary.verified)  # nothing was decided at all
            self.assertEqual(summary.status, "nothing_checked")

    def test_a_source_repaired_to_pass_is_inherited_from_its_latest_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = _reuse_run(
                tmp,
                [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(36)])), _claim_reply(_sum_claim(35))],
                [_obligation("reuse_def", relation=_REUSE)],
            )
            self.assertEqual(len(summary.reuse_inherited), 1)
            self.assertNotIn("reuse_source_unverified", {u.kind for u in summary.unresolved})

    def test_consistency_obligations_are_not_inherited(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = _reuse_run(
                tmp, [_response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)]))],
                [_obligation("consistent", relation=DependencyRelation.MUST_BE_CONSISTENT_WITH)],
            )
            # 2026-12-02: no comparable declaration -> out of scope, not unresolved
            self.assertEqual(summary.unresolved, [])
            self.assertEqual([u.kind for u in summary.out_of_scope], ["shared_value_not_checked"])
            self.assertEqual(summary.reuse_inherited, [])
            self.assertTrue(summary.verified)  # the source's sum was decided and passed

    def test_an_unverified_source_upstream_propagates_along_a_reuse_chain(self) -> None:
        # top (wrong sum, repair not carried out) -> src (PASS) -> tgt: src's
        # own reuse of top is not verified, so neither is tgt's reuse of src.
        # top is drafted last so its failed repair has no scripted reply.
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)])),
                    _response(_block("t1", _CITED)),
                    _response(_block("p1", _SUM_TEXT, math_claims=[_sum_claim(36)])),
                ],
                {"top": ["p1"], "src": ["s1"], "tgt": ["t1"]},
                _report(
                    _obligation("reuse_top", relation=_REUSE, source="top", target="src"),
                    _obligation("reuse_src", relation=_REUSE, source="src", target="tgt"),
                ),
            )
            _draft(h, "src", "tgt", "top")
            h.runtime.finalize()
            summary = h.runtime.summary()
            by_target = {u.artifact_id: u for u in summary.unresolved if u.kind == "reuse_source_unverified"}
            self.assertEqual(set(by_target), {"src", "tgt"})
            self.assertIn("math_fail", by_target["src"].detail)
            self.assertIn("'src' reuses 'top', which is not verified", by_target["tgt"].detail)
            self.assertEqual(summary.reuse_inherited, [])

    def test_a_non_numeric_upstream_does_not_block_a_reuse_chain(self) -> None:
        # top (no calculation) -> src (PASS) -> tgt (2026-12-02): top's reuse is
        # out of scope, and src -- verified, nothing open -- passes it on
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("p1", _SRC)),
                    _response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)])),
                    _response(_block("t1", _CITED)),
                ],
                {"top": ["p1"], "src": ["s1"], "tgt": ["t1"]},
                _report(
                    _obligation("reuse_top", relation=_REUSE, source="top", target="src"),
                    _obligation("reuse_src", relation=_REUSE, source="src", target="tgt"),
                ),
            )
            _draft(h, "top", "src", "tgt")
            h.runtime.finalize()
            summary = h.runtime.summary()
            self.assertEqual(summary.unresolved, [])
            self.assertEqual([(u.kind, u.artifact_id) for u in summary.out_of_scope], [("reuse_not_numeric", "src")])
            self.assertEqual([i.constraint_id for i in summary.reuse_inherited], ["reuse_src::tgt"])
            self.assertTrue(summary.verified)
            self.assertEqual(summary.status, "verified")

    def test_a_reuse_cycle_is_not_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _harness(
                tmp,
                [
                    _response(_block("s1", _SUM_TEXT, math_claims=[_sum_claim(35)])),
                    _response(_block("t1", _SUM_TEXT, math_claims=[_sum_claim(35)])),
                ],
                {"src": ["s1"], "tgt": ["t1"]},
                _report(
                    _obligation("a", relation=_REUSE, source="src", target="tgt"),
                    _obligation("b", relation=_REUSE, source="tgt", target="src"),
                ),
            )
            _draft(h, "src", "tgt")
            h.runtime.finalize()
            summary = h.runtime.summary()
            self.assertEqual(summary.reuse_inherited, [])
            self.assertTrue(all("circular" in u.detail for u in summary.unresolved if u.kind == "reuse_source_unverified"))
            self.assertFalse(summary.verified)


if __name__ == "__main__":
    unittest.main()
