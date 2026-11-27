"""Fix B / B4 on the legacy execution path: the REAL ``TextAgent``
(``process_node`` / ``regenerate_blocks``, driven by a scripted LLM) feeding
the REAL ``MathVerificationRuntime`` -> ``ToolExecutor`` -> ``MathVerifier``
-> ``BasicConstraintChecker``, plus ``DocGenPipeline.run()`` itself with
only the planner/assembler/compiler stubbed.

What each test pins is named in its docstring; none of them replaces the
unit coverage in ``test/core/test_math_verifier.py``."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_full_pipeline import DocGenPipeline, _redraft_stale_dependents_until_settled  # noqa: E402
from scripts.llm_client import LLMClient  # noqa: E402
from src.agents.text_agent import TextAgent  # noqa: E402
from src.common.schemas import PlannerOutput  # noqa: E402
from src.common.state import (  # noqa: E402
    DocumentBlueprint,
    DocumentGraph,
    DocumentKind,
    DocumentNode,
    DocumentSpec,
    LayoutBlock,
    LayoutBlockKind,
    NodeStatus,
    NodeType,
    SectionLayout,
)
from src.core.dependency_mapping import CrossSectionObligation, DependencyMappingReport, MappingStatus  # noqa: E402
from src.core.math_runtime import MathVerificationRuntime  # noqa: E402
from src.core.schemas import CheckOutcome  # noqa: E402
from src.dataset.schemas import DependencyRelation  # noqa: E402


class RecordingLLM:
    """Scripted responses, and every user prompt kept so a test can assert
    what feedback the model was actually shown."""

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


def _block(block_id: str, content: str, **extra: Any) -> Dict[str, Any]:
    return {"block_id": block_id, "type": "paragraph", "content": content, **extra}


_SUM_CONTENT = "The parts [[calc:tot#0]] + [[calc:tot#1]] + [[calc:tot#2]] add up to [[calc:tot]] in total."


def _sum_claim(result: float) -> Dict[str, Any]:
    return {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": result}


def _claim_fix(result: float, **changes: Any) -> str:
    """A claim-level repair reply (``TextAgent.repair_claim``): the corrected
    declaration only, never block text."""
    return json.dumps({"claim": {**_sum_claim(result), **changes}})


def _graph(sections: Dict[str, List[str]], dependencies: Optional[Dict[str, List[str]]] = None) -> DocumentGraph:
    layouts = [
        SectionLayout(
            section_id=section_id,
            title=section_id,
            blocks=[LayoutBlock(id=block_id, kind=LayoutBlockKind.PARAGRAPH) for block_id in block_ids],
        )
        for section_id, block_ids in sections.items()
    ]
    blueprint = DocumentBlueprint(
        document=DocumentSpec(kind=DocumentKind.ARTICLE, title="Math runtime test"),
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


def _consistency_report() -> DependencyMappingReport:
    obligation = CrossSectionObligation(
        dependency_id="keep_n", relation=DependencyRelation.MUST_BE_CONSISTENT_WITH,
        description="the target keeps n", source_section_id="src", target_section_id="tgt",
        status=MappingStatus.MATCHED, matched_source_section_id="src", matched_target_section_id="tgt",
    )
    return DependencyMappingReport(
        section_mappings=[], component_mappings=[],
        cross_section_obligations=[obligation], component_dependency_obligations=[],
    )


class _Harness:
    """Wires a real TextAgent to a real MathVerificationRuntime. The
    ``redraft_dependents`` hook is the pipeline's own: the REAL
    ``_redraft_stale_dependents_until_settled`` over the harness graph,
    redrafting through the same TextAgent (so a redraft consumes a scripted
    LLM response exactly like it would a real call)."""

    def __init__(
        self, tmp: str, responses: List[str], sections, dependencies=None, report=None, record_snapshots: bool = False
    ):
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
                redrafted.append(node_id)

            return _redraft_stale_dependents_until_settled(self.graph, _redraft), redrafted

        self.runtime = MathVerificationRuntime(
            graph=self.graph, text_agent=self.text_agent, request_id="req", output_dir=tmp,
            dependency_report=report, redraft_dependents=pipeline_like_redraft, max_repair_rounds=2,
        )

    def draft(self, section_id: str):
        output = self.text_agent.process_node(section_id, self.graph, "req", output_dir=self.tmp)
        assert output is not None, f"{section_id} did not draft"
        if self.record_snapshots:
            self._record_snapshot(section_id)
        return output

    def _record_snapshot(self, section_id: str) -> None:
        """What TextAgent._build_dependency_context records when the
        planner wired notes for this section's dependencies (this harness
        has no planner, so it records the same shape directly)."""
        node = self.graph.nodes[section_id]
        node.spec["dependency_versions_used"] = [
            {
                "depends_on": source_id,
                "attempt_count": self.graph.nodes[source_id].attempt_count,
                "last_updated": self.graph.nodes[source_id].last_updated.isoformat(),
            }
            for source_id in node.dependencies
        ]
        self.runtime.sync_section(section_id, new_section_version=True)


class LocalCheckAndRepairTest(unittest.TestCase):
    def test_wrong_declared_total_is_caught_patched_at_the_block_and_reverified(self) -> None:
        """Local check -> FAIL -> block repair -> re-check of the LATEST
        version. The model is shown the evidence (what the recompute gave),
        and the page ends up stating the corrected number."""
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)])),
                    _claim_fix(35),
                ],
                {"sec": ["b1"]},
            )
            first = h.draft("sec")
            self.assertIn("36", first.blocks[0].content)

            changed = h.runtime.verify_and_repair_section("sec")

            self.assertTrue(changed)
            self.assertEqual(h.llm.calls, 2)
            self.assertIn("expected=35.0", h.llm.prompts[1])  # the evidence reached the model
            self.assertIn("recomputed", h.llm.prompts[1])
            self.assertEqual(h.graph.nodes["sec"].status, NodeStatus.DRAFTED)
            self.assertEqual(h.runtime.store.latest("b1").ref.version, 2)
            self.assertIn("35", h.runtime.store.latest("b1").content)
            # claim-level: only the number at the claim's result anchor changed
            persisted = json.loads((Path(tmp) / "req" / "sections" / "sec.blocks.json").read_text(encoding="utf-8"))
            self.assertEqual(persisted["blocks"][0]["content"], "The parts 12 + 15 + 8 add up to 35 in total.")
            summary = h.runtime.finalize()
            self.assertEqual((summary.claims_declared, summary.claims_pass, summary.claims_fail), (1, 1, 0))
            self.assertEqual((summary.repairs_attempted, summary.repairs_applied, summary.repairs_succeeded), (1, 1, 1))
            self.assertTrue(summary.verified)
            self.assertEqual(summary.unresolved, [])

    def test_a_claim_the_model_never_fixes_is_reported_unresolved_not_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wrong = _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)]))
            # each repair is accepted (a different claim) but still does not recompute
            h = _Harness(tmp, [wrong, _claim_fix(37), _claim_fix(38)], {"sec": ["b1"]})
            h.draft("sec")

            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 3)  # 1 draft + exactly max_repair_rounds=2 repairs
            self.assertEqual(summary.claims_fail, 1)
            # applied twice, solved never: "succeeded" means the problem went away
            self.assertEqual((summary.repairs_attempted, summary.repairs_applied, summary.repairs_succeeded), (2, 2, 0))
            self.assertFalse(summary.verified)
            kinds = {item.kind for item in summary.unresolved}
            self.assertIn("math_fail", kinds)
            self.assertEqual(h.graph.nodes["sec"].status, NodeStatus.DRAFTED)  # the run is not aborted

    def test_a_repair_that_cannot_be_carried_out_restores_the_section_and_is_listed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wrong = _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)]))
            h = _Harness(tmp, [wrong, "not json", "still not json"], {"sec": ["b1"]})
            before = h.draft("sec")

            h.runtime.verify_and_repair_section("sec")

            node = h.graph.nodes["sec"]
            self.assertEqual(node.status, NodeStatus.DRAFTED)  # not left ERROR -> would abort the pipeline
            self.assertIn("36", node.content)
            persisted = (Path(tmp) / "req" / "sections" / "sec.blocks.json").read_text(encoding="utf-8")
            self.assertIn("36", persisted)  # the last good blocks.json was not clobbered
            self.assertEqual(h.runtime.store.latest("b1").ref.version, 1)  # nothing new was mirrored
            self.assertEqual(
                json.loads(persisted)["blocks"][0]["content"], before.blocks[0].content
            )  # byte-for-byte the pre-repair block
            summary = h.runtime.summary()
            self.assertIn("repair_not_carried_out", {i.kind for i in summary.unresolved})
            self.assertFalse(summary.verified)

    def test_a_failed_repair_is_retried_while_budget_remains_and_history_does_not_poison_the_result(self) -> None:
        """Attempt 1's repair cannot be carried out (the model returns junk
        twice); the loop must still spend the block's second round, and once
        that fixes it the earlier failure is history, not a reason to call
        the run unverified."""
        with tempfile.TemporaryDirectory() as tmp:
            wrong = _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)]))
            fixed = _claim_fix(35)
            h = _Harness(tmp, [wrong, "junk", "junk", fixed], {"sec": ["b1"]})
            h.draft("sec")

            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 4)
            self.assertEqual((summary.repairs_attempted, summary.repairs_applied, summary.repairs_succeeded), (2, 1, 1))
            self.assertEqual(summary.claims_pass, 1)
            self.assertEqual(summary.unresolved, [])
            self.assertTrue(summary.verified)

    def test_no_declared_claim_is_reported_as_zero_never_as_verified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(tmp, [_response(_block("b1", "We found 12 apples and 15 pears."))], {"sec": ["b1"]})
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            summary = h.runtime.finalize()
            self.assertEqual(summary.claims_declared, 0)
            self.assertFalse(summary.verified)
            self.assertEqual(summary.uncovered_numeric_literals, 2)
            self.assertEqual(summary.checks_executed, 0)

    def test_untouched_blocks_keep_their_verdict_when_a_sibling_is_repaired(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            other = "So [[calc:q#0]] of [[calc:q#1]] is [[calc:q]] percent."
            q = {"claim_id": "q", "operation": "percentage", "operands": [1, 4], "result": 25}
            h = _Harness(
                tmp,
                [
                    _response(
                        _block("b1", other, math_claims=[q]),
                        _block("b2", _SUM_CONTENT, math_claims=[_sum_claim(36)]),
                    ),
                    _claim_fix(35),
                ],
                {"sec": ["b1", "b2"]},
            )
            h.draft("sec")
            h.runtime.verify_and_repair_section("sec")
            self.assertEqual(h.runtime.store.latest("b1").ref.version, 1)  # never rewritten
            self.assertEqual(h.runtime.store.latest("b2").ref.version, 2)
            self.assertEqual([e.outcome for e in h.runtime.store.live_evidence("b1")], [CheckOutcome.PASS])


class DeclarationRenderingInTextAgentTest(unittest.TestCase):
    def test_a_declaration_that_cannot_render_is_retried_with_the_specific_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = _response(_block("b1", "The total is [[calc:tot]].", math_claims=[_sum_claim(35)]))
            good = _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(35)]))
            h = _Harness(tmp, [bad, good], {"sec": ["b1"]})
            output = h.draft("sec")
            self.assertEqual(h.llm.calls, 2)
            self.assertIn("operand 0 is never placed in the text", h.llm.prompts[1])
            self.assertIn("math_claims", h.llm.prompts[1])
            self.assertNotIn("[[calc:", output.blocks[0].content)
            records = sorted((Path(tmp) / "req" / "sections").glob("sec.math_declaration_pass_*.json"))
            self.assertEqual(len(records), 2)  # the rejected pass is recorded too
            self.assertFalse(json.loads(records[0].read_text(encoding="utf-8"))["rendered"])
            self.assertTrue(json.loads(records[1].read_text(encoding="utf-8"))["rendered"])

    def test_a_result_that_cannot_be_anchored_is_rejected_with_the_percent_instruction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            glued = "Terms [[calc:tot#0]], [[calc:tot#1]], [[calc:tot#2]] give [[calc:tot]]\\% overall."
            good = "Terms [[calc:tot#0]], [[calc:tot#1]], [[calc:tot#2]] give [[calc:tot]] percent overall."
            h = _Harness(
                tmp,
                [
                    _response(_block("b1", glued, math_claims=[_sum_claim(35)])),
                    _response(_block("b1", good, math_claims=[_sum_claim(35)])),
                ],
                {"sec": ["b1"]},
            )
            h.draft("sec")
            self.assertEqual(h.llm.calls, 2)
            self.assertIn("percent", h.llm.prompts[1])

    def test_a_placeholder_in_a_title_or_caption_is_rejected_because_it_would_reach_the_pdf_verbatim(self) -> None:
        from src.common.schemas import ContentBlock, SemanticBlockType

        agent = TextAgent(llm_client=RecordingLLM([]))
        layout = LayoutBlock(id="b1", kind=LayoutBlockKind.PARAGRAPH)
        block = ContentBlock(block_id="b1", type=SemanticBlockType.PARAGRAPH, text="Plain.", title="Total [[calc:tot]]")
        errors = agent._validate_one_block(block, layout)
        self.assertEqual([e.code for e in errors], ["math_claim"])
        self.assertIn("title contains a [[calc:...]] placeholder", str(errors[0]))

    def test_anchors_are_persisted_and_a_block_with_no_declaration_is_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(35)]), _block("b2", "Plain text, 7 items."))],
                {"sec": ["b1", "b2"]},
            )
            output = h.draft("sec")
            claim = output.blocks[0].math_claims[0]
            self.assertEqual(len(claim.result_anchors), 1)
            self.assertEqual(output.blocks[0].content[claim.result_anchors[0].offset :][:2], "35")
            self.assertEqual(output.blocks[1].math_claims, [])
            records = list((Path(tmp) / "req" / "sections").glob("sec.math_declaration_pass_*.json"))
            self.assertEqual(len(records), 1)  # only b1 was looked at

    def test_disabling_the_math_claim_gate_skips_only_the_pure_consistency_check(self) -> None:
        agent = TextAgent(llm_client=RecordingLLM([]), enabled_validators={"math_claim": False})
        layout = LayoutBlock(id="b1", kind=LayoutBlockKind.PARAGRAPH)
        from src.common.schemas import ContentBlock, SemanticBlockType
        from src.core.math_declarations import render_declared_calculations
        from src.common.schemas import DeclaredCalculation

        rendered = render_declared_calculations(
            _SUM_CONTENT, [DeclaredCalculation(claim_id="tot", operation="sum", operands=[12, 15, 8], result=35)]
        )
        block = ContentBlock(
            block_id="b1", type=SemanticBlockType.PARAGRAPH,
            text=rendered.content.replace("35", "99"), math_claims=rendered.claims,
        )
        self.assertEqual(agent._validate_one_block(block, layout), [])  # gate off: tampering not flagged here
        strict = TextAgent(llm_client=RecordingLLM([]))
        self.assertEqual([e.code for e in strict._validate_one_block(block, layout)], ["math_claim"])


class SharedValueFinalConsistencyTest(unittest.TestCase):
    def _sections(self):
        return {"src": ["s1"], "tgt": ["t1"]}

    def test_target_restating_a_different_value_is_repaired_at_the_target_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            define = {"symbol": "n", "role": "define"}
            use = {"symbol": "n", "role": "use"}
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[define])),
                    _response(_block("t1", "With $n = 12$ we proceed.", shared_values=[use])),
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[use])),
                ],
                self._sections(), {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.runtime.verify_and_repair_section("src")
            h.draft("tgt")
            h.runtime.verify_and_repair_section("tgt")
            self.assertEqual(h.llm.calls, 2)  # the math phase has nothing to repair

            summary = h.runtime.finalize()

            self.assertEqual(h.llm.calls, 3)
            self.assertIn("n = 10", h.llm.prompts[2])  # the authoritative definition was handed to the model
            self.assertIn("src", h.llm.prompts[2])
            self.assertEqual((summary.shared_value_pass, summary.shared_value_fail), (1, 0))
            self.assertEqual(summary.repairs_routed_upstream, 0)
            self.assertTrue(summary.verified)

    def test_a_contradiction_inside_the_source_patches_the_odd_one_out_block_upstream(self) -> None:
        """src states n = 10 (s1), n = 11 (s2), n = 10 (s3): the contradiction
        is in the SOURCE, so the target is not touched; the block holding
        the value stated less often is the one repaired, the model is shown
        every conflicting statement, and the pipeline's redraft hook is told
        the source changed."""
        with tempfile.TemporaryDirectory() as tmp:
            define = {"symbol": "n", "role": "define"}
            use = {"symbol": "n", "role": "use"}
            h = _Harness(
                tmp,
                [
                    _response(
                        _block("s1", "Let $n = 10$ samples.", shared_values=[define]),
                        _block("s2", "Later we fix $n = 11$ instead.", shared_values=[define]),
                        _block("s3", "Recall $n = 10$ throughout.", shared_values=[define]),
                    ),
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[use])),
                    _response(_block("s2", "Later we keep $n = 10$ as defined.", shared_values=[define])),
                ],
                {"src": ["s1", "s2", "s3"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")

            summary = h.runtime.finalize()

            # 2 drafts + 1 repair of the odd-one-out source block. The target recorded no
            # snapshot of the source (it read none of its content), so the legacy graph does
            # not call it stale and it is NOT redrafted: it is simply re-verified against the
            # source's new version and passes.
            self.assertEqual(h.llm.calls, 3)
            prompt = h.llm.prompts[2]
            self.assertIn("Block 's2'", prompt)
            self.assertIn("block 's1' states n = 10", prompt)
            self.assertIn("block 's2' states n = 11", prompt)
            self.assertEqual(h.redraft_calls, ["src"])
            self.assertEqual(summary.repairs_routed_upstream, 1)
            self.assertNotIn("Block 't1'", h.llm.prompts[2])  # the target was not the patched block
            self.assertEqual(h.runtime.store.latest("t1").ref.version, 1)  # and was never rewritten
            self.assertEqual((summary.shared_value_pass, summary.shared_value_fail), (1, 0))
            self.assertTrue(summary.verified)

    def test_on_a_two_way_tie_the_later_block_is_the_one_patched(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            define = {"symbol": "n", "role": "define"}
            use = {"symbol": "n", "role": "use"}
            h = _Harness(
                tmp,
                [
                    _response(
                        _block("s1", "Let $n = 10$ samples.", shared_values=[define]),
                        _block("s2", "Later we fix $n = 11$ instead.", shared_values=[define]),
                    ),
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[use])),
                    _response(_block("s2", "Later we keep $n = 10$.", shared_values=[define])),
                ],
                {"src": ["s1", "s2"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            h.runtime.finalize()
            self.assertIn("Block 's2'", h.llm.prompts[2])

    def test_a_target_is_never_patched_to_agree_with_a_source_whose_own_claim_fails(self) -> None:
        """The source's own declared calculation is wrong; the target
        disagrees with the source's (wrong) restated value. Making the
        target match the source would propagate the error, so the router
        sends the repair to the source's failing block."""
        with tempfile.TemporaryDirectory() as tmp:
            define = {"symbol": "n", "role": "define"}
            use = {"symbol": "n", "role": "use"}
            src_text = "Let $n = 10$ samples. " + _SUM_CONTENT
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", src_text, shared_values=[define], math_claims=[_sum_claim(36)])),
                    _response(_block("t1", "With $n = 12$ we proceed.", shared_values=[use])),
                    _claim_fix(35),
                    _response(_block("t1", "With $n = 10$ we proceed.", shared_values=[use])),
                ],
                {"src": ["s1"], "tgt": ["t1"]}, {"tgt": ["src"]}, _consistency_report(), record_snapshots=True,
            )
            h.draft("src")
            # Deliberately NOT verify_and_repair_section("src"): finalize()
            # must still find the source's live failure when it routes the
            # target's shared-value FAIL.
            h.runtime.sync_section("src", new_section_version=True)
            h.runtime._check_section_math("src")
            h.draft("tgt")

            summary = h.runtime.finalize()

            self.assertIn("of block 's1'", h.llm.prompts[2])  # source repaired FIRST (claim level)
            self.assertNotIn("block 't1'", h.llm.prompts[2])
            self.assertEqual(summary.repairs_routed_upstream, 1)
            # 2 drafts + source block repair + the dependent's redraft (the target DID record a
            # snapshot of the source, so the legacy stale-dependent logic redrafts it).
            self.assertEqual(h.llm.calls, 4)
            self.assertEqual(h.runtime.store.latest("t1").ref.version, 2)
            self.assertEqual((summary.claims_pass, summary.shared_value_pass), (1, 1))
            self.assertTrue(summary.verified)

    def test_finalize_without_repair_reports_and_never_calls_the_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            define = {"symbol": "n", "role": "define"}
            use = {"symbol": "n", "role": "use"}
            h = _Harness(
                tmp,
                [
                    _response(_block("s1", "Let $n = 10$ samples.", shared_values=[define])),
                    _response(_block("t1", "With $n = 12$ we proceed.", shared_values=[use])),
                ],
                self._sections(), {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize(repair=False)
            self.assertEqual(h.llm.calls, 2)
            self.assertEqual(summary.shared_value_fail, 1)
            self.assertIn("shared_value_fail", {i.kind for i in summary.unresolved})
            self.assertFalse(summary.verified)

    def test_obligations_without_declarations_are_counted_not_treated_as_satisfied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = _Harness(
                tmp,
                [_response(_block("s1", "Let $n = 10$ samples.")), _response(_block("t1", "Here $n = 12$ in an example."))],
                self._sections(), {"tgt": ["src"]}, _consistency_report(),
            )
            h.draft("src")
            h.draft("tgt")
            summary = h.runtime.finalize()
            self.assertEqual(summary.shared_value_obligations_without_declarations, 1)
            self.assertEqual(summary.shared_value_obligations_checked, 0)
            self.assertFalse(summary.verified)
            self.assertEqual(h.llm.calls, 2)  # an undeclared reuse of the letter is never "repaired"


class PipelineRunTest(unittest.TestCase):
    """``DocGenPipeline.run()`` end to end with ONLY the planner, assembler
    and compiler stubbed: hook order, repair, the closing summary, and what
    reaches ``run_result.json`` / ``math_verification.json``."""

    class _Planner:
        def __init__(self, sections: Dict[str, List[str]]) -> None:
            self.enabled_validators: Dict[str, bool] = {}
            self._sections = sections

        def generate_plan(self, planner_in, event_logger=None, usage_sink=None):
            graph = _graph(self._sections)
            return PlannerOutput(
                request_id=planner_in.request_id,
                nodes_to_create=[
                    {"id": sid, "type": "SECTION", "title": sid} for sid in self._sections
                ],
                hierarchy_edges=[],
                global_context="ctx",
                blueprint=graph.blueprint,
            )

    class _Assembler:
        enabled_validators: Dict[str, bool] = {}

        def __init__(self) -> None:
            self.assembled_with: List[str] = []

        def assemble(self, request_id, graph, output_dir="", event_logger=None):
            self.assembled_with = [
                json.loads((Path(output_dir) / request_id / "sections" / f"{sid}.blocks.json").read_text())["blocks"][0]["content"]
                for sid in graph.nodes
            ]

    class _Compiler:
        engine = "fake"

        def compile_pdf(self, request_id, output_dir="", event_logger=None):
            return True

    def _pipeline(self, tmp: str, llm: RecordingLLM, *, enabled: bool = True) -> Tuple[DocGenPipeline, Any]:
        pipeline = DocGenPipeline.__new__(DocGenPipeline)
        pipeline.images_enabled = False
        pipeline.planner_model = pipeline.text_model = pipeline.image_model = pipeline.integrator_model = "fake"
        pipeline.seed = None
        pipeline.planner = self._Planner({"sec": ["b1"]})
        pipeline.text_agent = TextAgent(llm_client=llm)
        pipeline.image_agent = None
        assembler = self._Assembler()
        pipeline.assembler = assembler
        pipeline.compiler = self._Compiler()
        pipeline.output_base = Path(tmp)
        pipeline.max_compile_repair_attempts = 0
        pipeline.math_verification_enabled = enabled
        # B4/B5 scope: the math family only (the dependency family has its own tests).
        pipeline.dependency_verification_enabled = False
        pipeline.max_math_repair_rounds = 2
        pipeline.math_time_budget_s = None
        # B4 pins the legacy loops (verify_and_repair_section after each
        # draft, a run log of CHECK calls only); controller mode, the default
        # since 2026-11-27, has its own tests in test_controller_mode.py
        pipeline.execution_mode = "legacy"
        return pipeline, assembler

    def test_run_repairs_a_wrong_calculation_before_assembly_and_logs_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = RecordingLLM(
                [
                    _response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)])),
                    _claim_fix(35),
                ]
            )
            pipeline, assembler = self._pipeline(tmp, llm)

            pipeline.run("write it", "run1", iterations=1)

            self.assertEqual(llm.calls, 2)
            self.assertEqual(len(assembler.assembled_with), 1)
            self.assertIn("35", assembler.assembled_with[0])  # the REPAIRED text is what gets assembled
            self.assertNotIn("36", assembler.assembled_with[0])

            result = json.loads((Path(tmp) / "run1" / "run_result.json").read_text(encoding="utf-8"))
            metadata = result["additional_verifier_metadata"]
            self.assertTrue(metadata["math_verifier_enabled"])
            self.assertEqual(metadata["math_verification_summary"]["claims_pass"], 1)
            self.assertTrue(metadata["math_verification_summary"]["verified"])
            report = json.loads((Path(tmp) / "run1" / "math_verification.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["repairs_succeeded"], 1)
            outcomes = [e["outcome"] for e in report["evidence"]]
            self.assertEqual(outcomes, ["fail", "pass"])  # the failed check is logged, not overwritten
            self.assertTrue(all(e["latency_s"] is not None for e in report["evidence"]))
            tool_stages = [c["observation"]["cost"]["stage"] for c in report["tool_calls"]]
            self.assertTrue(all(stage == "tool_executor:check" for stage in tool_stages))

    def test_run_with_the_verifier_disabled_checks_nothing_but_still_renders_declared_numbers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = RecordingLLM([_response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(36)]))])
            pipeline, assembler = self._pipeline(tmp, llm, enabled=False)

            pipeline.run("write it", "run2", iterations=1)

            self.assertEqual(llm.calls, 1)  # no repair: the wrong total is NOT caught with the trigger off
            self.assertIn("36", assembler.assembled_with[0])
            self.assertNotIn("[[calc:", assembler.assembled_with[0])  # but the number was still rendered
            result = json.loads((Path(tmp) / "run2" / "run_result.json").read_text(encoding="utf-8"))
            metadata = result["additional_verifier_metadata"]
            self.assertFalse(metadata["math_verifier_enabled"])
            self.assertIsNone(metadata["math_verification_summary"])
            self.assertFalse((Path(tmp) / "run2" / "math_verification.json").exists())

    def test_a_bug_in_the_verifier_does_not_abort_generation_and_reads_as_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm = RecordingLLM([_response(_block("b1", _SUM_CONTENT, math_claims=[_sum_claim(35)]))])
            pipeline, assembler = self._pipeline(tmp, llm)

            def boom(self, node_id, **kwargs):
                raise RuntimeError("injected verifier bug")

            original = MathVerificationRuntime.verify_and_repair_section
            MathVerificationRuntime.verify_and_repair_section = boom
            try:
                pipeline.run("write it", "run3", iterations=1)
            finally:
                MathVerificationRuntime.verify_and_repair_section = original

            self.assertEqual(len(assembler.assembled_with), 1)  # generation still completed
            result = json.loads((Path(tmp) / "run3" / "run_result.json").read_text(encoding="utf-8"))
            summary = result["additional_verifier_metadata"]["math_verification_summary"]
            self.assertFalse(summary["verified"])
            self.assertIn("check_not_executed", {u["kind"] for u in summary["unresolved"]})


if __name__ == "__main__":
    unittest.main()
