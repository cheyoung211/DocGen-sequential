"""Fix B / B5: the MVP acceptance scenarios, run through the real stack.

Notion "Revision (Additional verifiers)" B5 lists what the MVP must be shown
to do:

    틀린 합계·비율 / 본문과 표의 값 차이 / inline 계산 / 같은 계수의 섹션 간
    불일치 / 다른 scope의 정상 값 / 추출 누락·미지원·timeout / source 변경 후
    과거 PASS 무효화와 무관한 artifact 보존

This file is organised by that list. Every test goes through the REAL
``TextAgent`` (driven by a scripted LLM) -> ``MathVerificationRuntime`` ->
``ToolExecutor`` -> ``MathVerifier`` -> ``BasicConstraintChecker`` (the
legacy execution path), or through ``MathVerifier`` + the real
``ArtifactGraphStore`` where a scenario needs structured source data that
the legacy pipeline has no producer for (``SOURCE_DATA`` artifacts).
Scripted LLMs are NOT a pilot: ``scripts/run_math_pilot.py`` is what runs
the same machinery against a real model.

Three of these scenarios found defects in the B4 wiring when they were
first run; the tests that pin the fixes say so in their docstrings."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_full_pipeline import _redraft_stale_dependents_until_settled  # noqa: E402
from scripts.llm_client import LLMClient  # noqa: E402
from src.agents.text_agent import TextAgent  # noqa: E402
from src.common.schemas import (  # noqa: E402
    ContentBlock,
    DeclaredCalculation,
    SemanticBlockType,
)
from src.common.state import (  # noqa: E402
    DocumentBlueprint,
    DocumentGraph,
    DocumentKind,
    DocumentNode,
    DocumentSpec,
    LayoutBlock,
    LayoutBlockKind,
    NodeType,
    SectionLayout,
)
from src.core.artifact_graph import ArtifactGraphStore  # noqa: E402
from src.core.constraint_checks import BasicConstraintChecker  # noqa: E402
from src.core.dependency_mapping import (  # noqa: E402
    CrossSectionObligation,
    DependencyMappingReport,
    MappingStatus,
)
from src.core.math_declarations import render_declared_calculations  # noqa: E402
from src.core.math_runtime import MathVerificationRuntime  # noqa: E402
from src.core.math_verifier import MathConstraintProvider, MathVerifier  # noqa: E402
from src.core.schemas import (  # noqa: E402
    ArtifactKind,
    Budget,
    CheckCall,
    CheckOutcome,
    Constraint,
    ConstraintKind,
    UnknownReason,
)
from src.core.tool_executor import ToolExecutor  # noqa: E402
from src.dataset.schemas import DependencyRelation  # noqa: E402


# ---------------------------------------------------------------------------
# harness (self-contained, like the other test modules)
# ---------------------------------------------------------------------------


class RecordingLLM:
    def __init__(self, responses: List[str]) -> None:
        self._responses = list(responses)
        self.model_name = "fake-model"
        self.prompts: List[str] = []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def generate(self, system_prompt, user_prompt, temperature=0.3, max_new_tokens=None, usage_sink=None):
        self.prompts.append(user_prompt)
        if len(self.prompts) > len(self._responses):
            raise RuntimeError("scripted LLM ran out of responses")
        return self._responses[len(self.prompts) - 1]

    @staticmethod
    def extract_json_block(text: str) -> str:
        return LLMClient.extract_json_block(text)


def _response(*blocks: Dict[str, Any]) -> str:
    return json.dumps({"content_blocks": list(blocks), "tool_requests": []})


def _block(block_id: str, content: str, block_type: str = "paragraph", **extra: Any) -> Dict[str, Any]:
    return {"block_id": block_id, "type": block_type, "content": content, **extra}


def _claim_reply(claim: Dict[str, Any]) -> str:
    """A claim-level math repair reply (``TextAgent.repair_claim``, 2026-11-26):
    the corrected declaration only; the block text is not regenerated."""
    return json.dumps({"claim": claim})


_KINDS = {"paragraph": LayoutBlockKind.PARAGRAPH, "table": LayoutBlockKind.TABLE}

BlockSpec = Union[str, Tuple[str, str]]  # block id, or (block id, "table")


def _graph(sections: Dict[str, Sequence[BlockSpec]], dependencies: Optional[Dict[str, List[str]]] = None) -> DocumentGraph:
    layouts = []
    for section_id, specs in sections.items():
        blocks = []
        for spec in specs:
            block_id, kind = (spec, "paragraph") if isinstance(spec, str) else spec
            blocks.append(LayoutBlock(id=block_id, kind=_KINDS[kind]))
        layouts.append(SectionLayout(section_id=section_id, title=section_id, blocks=blocks))
    blueprint = DocumentBlueprint(
        document=DocumentSpec(kind=DocumentKind.ARTICLE, title="MVP scenarios"),
        document_class="article",
        sections=layouts,
    )
    graph = DocumentGraph()
    for section_id in sections:
        graph.add_node(
            DocumentNode(
                id=section_id, type=NodeType.SECTION, title=section_id,
                dependencies=list((dependencies or {}).get(section_id, [])),
            )
        )
    graph.set_blueprint(blueprint)
    return graph


def _consistency_report(relation: DependencyRelation = DependencyRelation.MUST_BE_CONSISTENT_WITH) -> DependencyMappingReport:
    obligation = CrossSectionObligation(
        dependency_id="keep_n", relation=relation, description="the target keeps n",
        source_section_id="src", target_section_id="tgt", status=MappingStatus.MATCHED,
        matched_source_section_id="src", matched_target_section_id="tgt",
    )
    return DependencyMappingReport(
        section_mappings=[], component_mappings=[],
        cross_section_obligations=[obligation], component_dependency_obligations=[],
    )


class _Harness:
    """A real TextAgent wired to a real MathVerificationRuntime, with the
    pipeline's own stale-dependent redraft as the redraft hook."""

    def __init__(self, tmp: str, responses: List[str], sections, dependencies=None, report=None,
                 record_snapshots: bool = False, time_budget_s: Optional[float] = None):
        self.tmp = tmp
        self.record_snapshots = record_snapshots
        self.llm = RecordingLLM(responses)
        self.text_agent = TextAgent(llm_client=self.llm)
        self.graph = _graph(sections, dependencies)
        self.redraft_calls: List[str] = []

        def pipeline_like_redraft(changed_section: str) -> Tuple[bool, List[str]]:
            self.redraft_calls.append(changed_section)
            redrafted: List[str] = []

            def _redraft(node_id: str) -> None:
                self.text_agent.process_node(node_id, self.graph, "req", output_dir=self.tmp)
                self._snapshot(node_id)
                redrafted.append(node_id)

            return _redraft_stale_dependents_until_settled(self.graph, _redraft), redrafted

        self.runtime = MathVerificationRuntime(
            graph=self.graph, text_agent=self.text_agent, request_id="req", output_dir=tmp,
            dependency_report=report, redraft_dependents=pipeline_like_redraft, max_repair_rounds=2,
            time_budget_s=time_budget_s,
        )

    def _snapshot(self, section_id: str) -> None:
        """What TextAgent._build_dependency_context records when the planner
        wired notes for this section's dependencies (this harness has no
        planner, so it records the same shape directly)."""
        if not self.record_snapshots:
            return
        node = self.graph.nodes[section_id]
        node.spec["dependency_versions_used"] = [
            {
                "depends_on": source_id,
                "attempt_count": self.graph.nodes[source_id].attempt_count,
                "last_updated": self.graph.nodes[source_id].last_updated.isoformat(),
            }
            for source_id in node.dependencies
        ]

    def draft(self, section_id: str):
        output = self.text_agent.process_node(section_id, self.graph, "req", output_dir=self.tmp)
        assert output is not None, f"{section_id} did not draft"
        self._snapshot(section_id)
        if self.record_snapshots:
            self.runtime.sync_section(section_id, new_section_version=True)
        return output

    def check_calls_on(self, *artifact_ids: str) -> int:
        wanted = set(artifact_ids)
        return sum(
            1 for entry in self.runtime.store.log.tool_calls
            if getattr(entry.call, "artifact", None) is not None and entry.call.artifact.artifact_id in wanted
        )


_SUM_TEXT = "The parts [[calc:tot#0]] + [[calc:tot#1]] + [[calc:tot#2]] add up to [[calc:tot]] in total."
_TABLE_TEXT = (
    "| Item | Amount |\n|---|---|\n| A | [[calc:tot#0]] |\n| B | [[calc:tot#1]] |\n"
    "| C | [[calc:tot#2]] |\n| Total | [[calc:tot]] |"
)


def _sum_claim(result: float, claim_id: str = "tot") -> Dict[str, Any]:
    return {"claim_id": claim_id, "operation": "sum", "operands": [12, 15, 8], "result": result}


# ---------------------------------------------------------------------------
# 1. 틀린 합계·비율: every supported operation, right and wrong
# ---------------------------------------------------------------------------

#: (operation, operands, correct result). Results are exact in floating point
#: or declared with ``decimals`` so the comparison is the verifier's, not luck.
_OPERATION_CASES = [
    ("sum", [12.0, 15.0, 8.0], 35.0, None),
    ("mean", [2.0, 4.0, 9.0], 5.0, None),
    ("product", [2.0, 3.0, 4.0], 24.0, None),
    ("difference", [10.0, 3.0, 2.0], 5.0, None),
    ("ratio", [1.0, 4.0], 0.25, None),
    ("percentage", [1.0, 4.0], 25.0, None),
    ("percentage_change", [50.0, 60.0], 20.0, None),
    ("power", [0.998, 999.0], 0.1353, 4),  # Gold Labeling sample_001
]


def _single_claim_store(operation, operands, result, decimals) -> Tuple[ArtifactGraphStore, Any]:
    claim = DeclaredCalculation(
        claim_id="c", operation=operation, operands=operands, result=result, decimals=decimals
    )
    placeholders = " ; ".join(f"[[calc:c#{i}]]" for i in range(len(operands)))
    rendered = render_declared_calculations(f"Inputs {placeholders} give [[calc:c]] here.", [claim])
    assert rendered.rendered, [e.message for e in rendered.errors]
    block = ContentBlock(
        block_id="b1", type=SemanticBlockType.PARAGRAPH, text=rendered.content, math_claims=rendered.claims
    )
    store = ArtifactGraphStore()
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    return store, ref


def _verify(store: ArtifactGraphStore, ref) -> Any:
    provider = MathConstraintProvider(store)
    executor = ToolExecutor(store, MathVerifier(store), budget=Budget(cap=1000), max_actions=50)
    observation = executor.execute(CheckCall(artifact=ref, constraints=provider(ref), context=provider.context_for(ref)))
    assert observation.ok is True
    return observation.output.evidence


@pytest.mark.parametrize("operation,operands,result,decimals", _OPERATION_CASES)
def test_every_operation_passes_when_right_and_fails_when_wrong(operation, operands, result, decimals):
    store, ref = _single_claim_store(operation, operands, result, decimals)
    assert [e.outcome for e in _verify(store, ref)] == [CheckOutcome.PASS]

    wrong = result * 1.1 + 1.0
    store, ref = _single_claim_store(operation, operands, round(wrong, decimals) if decimals else wrong, decimals)
    evidence = _verify(store, ref)
    assert [e.outcome for e in evidence] == [CheckOutcome.FAIL]
    assert "expected" in evidence[0].detail  # the model is told what the recompute gave
    assert [f.role for f in evidence[0].findings] == ["claim_result"]


class WrongTotalAndRatioInTheRealPipelineTest(unittest.TestCase):
    def test_a_wrong_ratio_is_repaired_at_its_own_block_and_the_sibling_is_left_alone(self) -> None:
        ratio = lambda r: {"claim_id": "r", "operation": "ratio", "operands": [3, 8], "result": r}  # noqa: E731
        text = "The ratio [[calc:r#0]] / [[calc:r#1]] equals [[calc:r]] here."
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", text, math_claims=[ratio(0.5)]), _block("b2", _SUM_TEXT, math_claims=[_sum_claim(35)])),
                    _claim_reply(ratio(0.375)),
                ],
                {"sec": ["b1", "b2"]},
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 2)
            self.assertIn("expected=0.375", h.llm.prompts[1])
            self.assertEqual(h.runtime.store.latest("b2").ref.version, 1)  # the correct sibling was not rewritten
            self.assertEqual((summary.claims_pass, summary.claims_fail), (2, 0))
            self.assertTrue(summary.verified)

    def test_a_wrong_percentage_that_is_never_fixed_ends_unresolved_not_verified(self) -> None:
        text = "Of [[calc:p#1]] units, [[calc:p#0]] is [[calc:p]] percent."
        wrong = _response(_block("b1", text, math_claims=[
            {"claim_id": "p", "operation": "percentage", "operands": [1, 4], "result": 40}
        ]))
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [wrong, wrong, wrong], {"sec": ["b1"]})
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual(summary.claims_fail, 1)
            self.assertFalse(summary.verified)
            self.assertIn("math_fail", {i.kind for i in summary.unresolved})


# ---------------------------------------------------------------------------
# 2. 본문과 표의 값 차이
# ---------------------------------------------------------------------------


class BodyVersusTableTest(unittest.TestCase):
    def test_a_table_total_that_is_not_the_sum_of_its_cells_is_repaired_in_the_table_block(self) -> None:
        """B5 finding #1. A declared result could not be placed in a table
        cell at all: ``| [[calc:tot]] |`` was rejected as "not a standalone
        numeric literal" because neither ``|`` nor ``&``/``\\\\`` ended a
        number on the terminator whitelist, so the model was told to fix
        something that was not wrong and a table total could never be
        verified. The cell boundary is structural and now ends the number."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(
                        _block("p1", "The table below lists three amounts."),
                        _block("t1", _TABLE_TEXT, "table", math_claims=[_sum_claim(36)]),
                    ),
                    _claim_reply(_sum_claim(35)),
                ],
                {"sec": ["p1", ("t1", "table")]},
            )
            first = h.draft("sec")
            self.assertIn("| Total | 36 |", first.blocks[1].content)  # the cell was rendered, not rejected

            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 2)
            self.assertIn("of block 't1'", h.llm.prompts[1])  # the TABLE block is the one patched
            self.assertIn("| Total | 35 |", h.runtime.store.latest("t1").content)
            self.assertEqual(h.runtime.store.latest("p1").ref.version, 1)
            self.assertEqual((summary.claims_pass, summary.claims_fail), (1, 0))
            self.assertTrue(summary.verified)

    def test_a_latex_tabular_cell_and_row_end_are_accepted_the_same_way(self) -> None:
        tabular = (
            "\\begin{tabular}{lr}\nA & [[calc:tot#0]] \\\\\nB & [[calc:tot#1]] \\\\\n"
            "C & [[calc:tot#2]] \\\\\nTotal & [[calc:tot]] \\\\\n\\end{tabular}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("t1", tabular, "table", math_claims=[_sum_claim(35)]))],
                         {"sec": [("t1", "table")]})
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual((summary.claims_pass, summary.claims_fail, h.llm.calls), (1, 0, 1))

    def _source_store(self, observing_text: str):
        store = ArtifactGraphStore()
        store.add_version("checked", ArtifactKind.BLOCK, content=observing_text)
        source = store.add_version("data_1", ArtifactKind.SOURCE_DATA, content="[12, 15, 8]").ref
        return store, store.latest("checked").ref, source

    def _recompute(self, text: str, observed: float, line: int):
        store, checked, source = self._source_store(text)
        constraint = Constraint(constraint_id="r1", kind=ConstraintKind.RECOMPUTE, description="total")
        return BasicConstraintChecker(store).check(
            checked, [constraint],
            context={"recompute": {"r1": {
                "source_ref": source, "operation": "sum", "observed": observed, "observed_anchor": {"line": line},
            }}},
        )[0]

    def test_stored_source_data_against_the_body_and_against_a_table_cell(self) -> None:
        """The structured-source mode: expected comes from the stored
        numbers, the observed value is whatever the document states, in
        prose or in a table cell. A wrong total fails in both places; the
        right one passes in both."""
        body = "In total the amounts come to {} units."
        table = "| Item | Amount |\n|---|---|\n| Total | {} |"
        self.assertEqual(self._recompute(body.format(35), 35.0, 1).outcome, CheckOutcome.PASS)
        self.assertEqual(self._recompute(body.format(36), 36.0, 1).outcome, CheckOutcome.FAIL)
        self.assertEqual(self._recompute(table.format(35), 35.0, 3).outcome, CheckOutcome.PASS)
        self.assertEqual(self._recompute(table.format(36), 36.0, 3).outcome, CheckOutcome.FAIL)

    def test_a_claimed_observed_value_that_the_table_cell_does_not_actually_hold_is_unknown(self) -> None:
        """The anchor gate: metadata saying 35 while the cell says 99 must
        not PASS (the round-11 hole), table or prose."""
        evidence = self._recompute("| Total | 99 |", 35.0, 1)
        self.assertEqual(evidence.outcome, CheckOutcome.UNKNOWN)


# ---------------------------------------------------------------------------
# 3. inline 계산
# ---------------------------------------------------------------------------

_POWER = {"claim_id": "p", "operation": "power", "operands": [0.998, 999], "result": 0.1353, "decimals": 4}


@pytest.mark.parametrize(
    "wrapper",
    [
        "so $([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]$ holds",
        "so \\(([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]\\) holds",
        "so $$([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]$$ holds",
        "so \\[ ([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]] \\] holds",
        "so \\begin{equation} ([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]] \\end{equation} holds",
        "so ([[calc:p#0]])^{[[calc:p#1]]} is about [[calc:p]]. Next sentence",
    ],
)
def test_an_inline_or_display_calculation_renders_and_is_verified_in_every_math_delimiter(wrapper):
    """B5 finding #1 again: only ``$...$`` and bare prose used to survive the
    render gate; ``\\(..\\)``, ``\\[..\\]`` and ``\\begin{equation}`` closers
    were not on the terminator whitelist."""
    rendered = render_declared_calculations(wrapper, [DeclaredCalculation(**_POWER)])
    assert rendered.rendered, [e.message for e in rendered.errors]
    block = ContentBlock(block_id="b1", type=SemanticBlockType.PARAGRAPH, text=rendered.content, math_claims=rendered.claims)
    store = ArtifactGraphStore()
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    assert [e.outcome for e in _verify(store, ref)] == [CheckOutcome.PASS]


class InlineCalculationInTheRealPipelineTest(unittest.TestCase):
    def test_the_sample_001_power_miscalculation_is_caught_and_repaired_end_to_end(self) -> None:
        text = "Therefore $([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]$ after 999 rounds."
        wrong = dict(_POWER, result=0.3679)
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", text, math_claims=[wrong])), _claim_reply(_POWER)],
                {"sec": ["b1"]},
            )
            first = h.draft("sec")
            self.assertIn("0.3679", first.blocks[0].content)
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertIn("0.1353", h.runtime.store.latest("b1").content)
            self.assertIn("expected=0.1353", h.llm.prompts[1])
            self.assertEqual((summary.claims_pass, summary.repairs_succeeded), (1, 1))
            self.assertTrue(summary.verified)


# ---------------------------------------------------------------------------
# 4. 같은 계수의 섹션 간 불일치
# ---------------------------------------------------------------------------

_DEFINE_N = {"symbol": "n", "role": "define"}
_USE_N = {"symbol": "n", "role": "use"}


class CoefficientAcrossSectionsTest(unittest.TestCase):
    def test_a_coefficient_restated_differently_inside_a_table_cell_is_caught_and_repaired(self) -> None:
        """B5 finding #1: ``| n = 12 |`` ended in a pipe, which was not a
        confirmed terminator, so the restatement was never even read and the
        mismatch came back UNKNOWN -- a silent miss, not a detection."""
        table_bad = "| Parameter | Meaning |\n|---|---|\n| n = 12 | sample size |"
        table_ok = "| Parameter | Meaning |\n|---|---|\n| n = 10 | sample size |"
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
                    _response(_block("t1", table_bad, "table", shared_values=[_USE_N])),
                    _response(_block("t1", table_ok, "table", shared_values=[_USE_N])),
                ],
                {"src": ["s1"], "tgt": [("t1", "table")]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize()
            self.assertEqual(h.llm.calls, 3)
            self.assertIn("Block 't1'", h.llm.prompts[2])
            self.assertIn("n = 10", h.llm.prompts[2])  # the authoritative definition was handed over
            self.assertEqual((summary.shared_value_pass, summary.shared_value_fail), (1, 0))
            self.assertTrue(summary.verified)

    def test_a_decimal_coefficient_with_a_unit_is_compared_and_a_one_digit_drift_fails(self) -> None:
        define = {"symbol": "g", "role": "define", "unit": "m/s^2"}
        use = {"symbol": "g", "role": "use", "unit": "m/s^2"}
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Take $g = 9.81$ throughout.", shared_values=[define])),
                    _response(_block("t1", "With $g = 9.18$ the fall takes longer.", shared_values=[use])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize(repair=False)
            self.assertEqual((summary.shared_value_pass, summary.shared_value_fail), (0, 1))
            self.assertFalse(summary.verified)
            self.assertEqual(h.llm.calls, 2)  # repair=False never calls the model


# ---------------------------------------------------------------------------
# 5. 다른 scope의 정상 값
# ---------------------------------------------------------------------------


class DifferentScopeTest(unittest.TestCase):
    def _run(self, source_decl: Dict[str, Any], target_decl: Dict[str, Any], target_text: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h = _Harness(
            tmp.name,
            [
                _response(_block("s1", "Let $n = 10$ samples.", shared_values=[source_decl])),
                _response(_block("t1", target_text, shared_values=[target_decl])),
            ],
            {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
        )
        h.draft("src")
        h.draft("tgt")
        return h, h.runtime.finalize()

    def test_a_use_in_another_declared_scope_is_not_flagged_and_does_not_trigger_a_repair(self) -> None:
        """B5 finding #2. B4 forwarded the two scopes to the registry, which
        reports a scope difference as a FAIL -- so the plan's own legitimate
        case ("다른 예제의 n 값은 다를 수 있다") came back FAIL and sent a
        correct block to repair."""
        h, summary = self._run(
            _DEFINE_N, {"symbol": "n", "role": "use", "scope": "worked_example_2"}, "In this example $n = 12$."
        )
        self.assertEqual(summary.shared_value_fail, 0)
        self.assertEqual(h.llm.calls, 2)  # nothing was sent back to the model
        self.assertEqual(h.runtime.store.latest("t1").ref.version, 1)
        # ... and it is not counted as satisfied either: it is listed as not checked, with the reason.
        self.assertFalse(summary.verified)
        self.assertEqual(summary.shared_value_pass, 0)
        # 2026-12-02: listed as out of scope, not unresolved
        self.assertNotIn("shared_value_not_checked", {i.kind for i in summary.unresolved})
        not_checked = [i for i in summary.out_of_scope if i.kind == "shared_value_not_checked"]
        self.assertEqual(len(not_checked), 1)
        self.assertIn("declared scope differs", not_checked[0].detail)
        self.assertIn("worked_example_2", not_checked[0].detail)
        self.assertEqual(
            summary.declarations_not_compared["keep_n::tgt"].keys(), {"n"}
        )

    def test_the_same_scope_with_a_different_value_is_still_a_failure(self) -> None:
        """The scope rule must not swallow a real mismatch."""
        h, summary = self._run(_DEFINE_N, _USE_N, "With $n = 12$ we go on.")
        self.assertEqual(summary.shared_value_fail, 1)

    def test_a_target_that_defines_its_own_symbol_is_not_compared_with_the_source(self) -> None:
        h, summary = self._run(_DEFINE_N, {"symbol": "n", "role": "define"}, "In this example let $n = 12$.")
        self.assertEqual(summary.shared_value_fail, 0)
        self.assertEqual(h.llm.calls, 2)
        self.assertIn("shared_value_not_checked", {i.kind for i in summary.out_of_scope})
        self.assertNotIn("shared_value_not_checked", {i.kind for i in summary.unresolved})

    def test_a_target_that_declares_nothing_and_reuses_the_letter_is_not_compared(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h = _Harness(
            tmp.name,
            [
                _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
                _response(_block("t1", "In this example $n = 12$.")),
            ],
            {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
        )
        h.draft("src")
        h.draft("tgt")
        summary = h.runtime.finalize()
        self.assertEqual((summary.shared_value_fail, h.llm.calls), (0, 2))
        self.assertEqual(summary.shared_value_obligations_without_declarations, 1)

    def test_one_symbol_in_another_scope_does_not_hide_a_real_mismatch_of_the_other(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        define_m = {"symbol": "m", "role": "define"}
        h = _Harness(
            tmp.name,
            [
                _response(_block("s1", "Let $n = 10$ and $m = 4$.", shared_values=[_DEFINE_N, define_m])),
                _response(_block(
                    "t1", "Here $n = 12$ locally, but $m = 5$ is used.",
                    shared_values=[{"symbol": "n", "role": "use", "scope": "example"}, {"symbol": "m", "role": "use"}],
                )),
            ],
            {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
        )
        h.draft("src")
        h.draft("tgt")
        # n is in another scope (left out); m is shared and drifted (compared, fails).
        # The two symbols have different contexts, so the registry's single scope per side
        # would be ambiguous -- the resolver still compares m on its own.
        summary = h.runtime.finalize(repair=False)
        self.assertEqual(summary.shared_value_fail, 1)
        self.assertEqual(set(summary.declarations_not_compared["keep_n::tgt"]), {"n"})


# ---------------------------------------------------------------------------
# 6. 추출 누락 · 미지원 · timeout
# ---------------------------------------------------------------------------


class OmissionUnsupportedAndTimeoutTest(unittest.TestCase):
    def test_numbers_nobody_declared_are_reported_as_uncovered_and_never_as_verified(self) -> None:
        """The model computed 12 + 15 + 8 = 36 in prose without declaring it.
        Nothing can be said about that arithmetic -- and the summary must say
        so rather than look clean."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp, [_response(_block("b1", "The parts 12, 15 and 8 add up to 36 in total."))], {"sec": ["b1"]}
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual((summary.claims_declared, summary.claims_fail), (0, 0))  # the error is NOT found
            self.assertEqual(summary.uncovered_numeric_literals, 4)  # ... but its numbers are listed
            self.assertEqual(summary.blocks_without_declared_claims, 1)
            self.assertFalse(summary.verified)
            self.assertEqual(summary.checks_executed, 0)
            self.assertEqual(h.llm.calls, 1)

    def test_a_partly_declared_block_still_lists_the_numbers_it_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", _SUM_TEXT + " Separately, 7 and 9 give 17.", math_claims=[_sum_claim(35)]))],
                {"sec": ["b1"]},
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual((summary.claims_declared, summary.claims_pass), (1, 1))
            self.assertEqual(summary.uncovered_numeric_literals, 3)  # 7, 9 and 17: the wrong 17 is not claimed checked

    def test_an_unsupported_operation_is_sent_back_with_the_supported_list_not_silently_dropped(self) -> None:
        sqrt = {"claim_id": "r", "operation": "sqrt", "operands": [16], "result": 4}
        text = "The root of [[calc:r#0]] is [[calc:r]] exactly."
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", text, math_claims=[sqrt])),
                    _response(_block("b1", "The root of 16 is 4 exactly.")),  # the model gives up declaring it
                ],
                {"sec": ["b1"]},
            )
            h.draft("sec")
            self.assertEqual(h.llm.calls, 2)
            self.assertIn("unsupported operation 'sqrt'", h.llm.prompts[1])
            self.assertIn("percentage_change", h.llm.prompts[1])  # the supported list
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual(summary.claims_declared, 0)  # not verified, and it says so
            self.assertFalse(summary.verified)

    def test_a_check_that_runs_out_of_time_is_unknown_solver_timeout_and_never_a_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", _SUM_TEXT + " And [[calc:q#0]] of [[calc:q#1]] is [[calc:q]] percent.", math_claims=[
                    _sum_claim(35),
                    {"claim_id": "q", "operation": "percentage", "operands": [1, 4], "result": 25},
                ]))],
                {"sec": ["b1"]},
                time_budget_s=1.0,
            )
            ticks = iter(i * 0.6 for i in range(10_000))
            h.runtime.verifier._clock = lambda: next(ticks)  # test-only: a deterministic clock
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            self.assertEqual((summary.claims_pass, summary.claims_unknown, summary.claims_fail), (1, 1, 0))
            unknown = [i for i in summary.unresolved if i.kind == "math_unknown"]
            self.assertEqual(len(unknown), 1)
            self.assertIn("not checked", unknown[0].detail)
            live = {e.constraint_id: e for e in h.runtime.store.live_evidence("b1")}
            timed_out = [e for e in live.values() if e.unknown_reason == UnknownReason.SOLVER_TIMEOUT]
            self.assertEqual(len(timed_out), 1)
            self.assertIsNone(timed_out[0].latency_s)  # unreached = not measured, not 0.0
            self.assertFalse(summary.verified)
            self.assertEqual(h.llm.calls, 1)  # UNKNOWN is reported, not "repaired"


# ---------------------------------------------------------------------------
# 7. source 변경 후 과거 PASS 무효화, 무관한 artifact 보존
# ---------------------------------------------------------------------------


class SourceChangeTest(unittest.TestCase):
    def test_a_changed_source_invalidates_the_targets_old_pass_and_leaves_unrelated_sections_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),   # 1 src
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[_USE_N])),   # 2 tgt
                    _response(_block("o1", _SUM_TEXT, math_claims=[_sum_claim(35)])),               # 3 unrelated
                    _response(_block("s1", "Let $n = 11$ samples.", shared_values=[_DEFINE_N])),   # 4 src revised
                    _response(_block("t1", "With $n = 11$ we proceed.", shared_values=[_USE_N])),   # 5 tgt repaired
                ],
                {"src": ["s1"], "tgt": ["t1"], "other": ["o1"]}, {"tgt": ["src"]}, _consistency_report(),
                record_snapshots=True,
            )
            for section in ("src", "tgt", "other"):
                h.draft(section)
                h.runtime.verify_and_repair_section(section)
            before = h.runtime.finalize()
            self.assertTrue(before.verified)
            self.assertEqual((before.claims_pass, before.shared_value_pass), (1, 1))
            store = h.runtime.store
            old_target_verdict = store.live_evidence("tgt")[0]
            self.assertEqual(old_target_verdict.outcome, CheckOutcome.PASS)
            other_versions = {a: store.latest(a).ref.version for a in ("o1", "other")}
            other_evidence = [(e.constraint_id, e.outcome, e.checked_artifact.version) for e in store.live_evidence("o1")]
            other_checks = h.check_calls_on("o1", "other")
            self.assertEqual(h.llm.calls, 3)

            # --- the source changes ---------------------------------------
            h.draft("src")  # scripted response 4: n is now 11
            self.assertEqual(store.latest("s1").ref.version, 2)

            # The old PASS was about n = 10; it is no longer live for anything.
            self.assertEqual(store.live_evidence("tgt"), [])
            # The unrelated section is untouched: same versions, same live verdicts.
            self.assertEqual({a: store.latest(a).ref.version for a in ("o1", "other")}, other_versions)
            self.assertEqual(
                [(e.constraint_id, e.outcome, e.checked_artifact.version) for e in store.live_evidence("o1")],
                other_evidence,
            )
            self.assertEqual(h.llm.calls, 4)

            # --- re-verification of the latest versions --------------------
            after = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 5)  # exactly one more call: the target block, never `other`
            self.assertIn("Block 't1'", h.llm.prompts[4])
            self.assertNotIn("Block 'o1'", "\n".join(h.llm.prompts[3:]))
            self.assertEqual(h.check_calls_on("o1", "other"), other_checks)  # not re-checked, not re-billed
            self.assertEqual({a: store.latest(a).ref.version for a in ("o1", "other")}, other_versions)
            new_verdict = store.live_evidence("tgt")[0]
            self.assertEqual(new_verdict.outcome, CheckOutcome.PASS)
            self.assertNotEqual(new_verdict.checked_artifact.version, old_target_verdict.checked_artifact.version)
            self.assertIn(
                ("src", store.latest("src").ref.version), [(r.artifact_id, r.version) for r in new_verdict.input_versions]
            )
            self.assertEqual((after.claims_pass, after.shared_value_pass, after.shared_value_fail), (1, 1, 0))
            self.assertTrue(after.verified)

    def test_without_repair_the_changed_source_leaves_the_target_unverified_and_the_old_pass_is_not_reused(self) -> None:
        """The target was written from n = 10; the source now says 11. With
        repairs off the target is neither re-passed nor silently kept: it is
        stale, so no verdict about it is live (``latest_version_unverified``)
        until it is regenerated. The re-check DID run and found the
        mismatch -- that FAIL stays in the evidence log (and is what routes
        the repair when repairs are on)."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[_DEFINE_N])),
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[_USE_N])),
                    _response(_block("s1", "Let $n = 11$ samples.", shared_values=[_DEFINE_N])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(), record_snapshots=True,
            )
            h.draft("src")
            h.draft("tgt")
            self.assertTrue(h.runtime.finalize().verified)
            h.draft("src")

            summary = h.runtime.finalize(repair=False)

            self.assertEqual((summary.shared_value_pass, summary.shared_value_fail, summary.shared_value_unknown), (0, 0, 1))
            self.assertFalse(summary.verified)
            self.assertIn("latest_version_unverified", {i.kind for i in summary.unresolved})
            self.assertEqual(h.llm.calls, 3)  # repair=False never calls the model
            logged = [e for e in h.runtime.store.save_checkpoint().evidence if e.constraint_id == "keep_n::tgt"]
            outcomes = [e.outcome for e in logged]
            self.assertEqual(outcomes[0], CheckOutcome.PASS)  # the original verdict, kept as history
            self.assertGreaterEqual(len(outcomes), 2)
            self.assertTrue(all(o == CheckOutcome.FAIL for o in outcomes[1:]))  # the re-check found n = 10 vs 11


if __name__ == "__main__":
    unittest.main()
