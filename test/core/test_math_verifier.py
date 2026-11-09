"""Fix B / B4: ``MathVerifier`` + ``MathConstraintProvider`` +
``SharedValueDeclarationResolver`` driven through the REAL
``ToolExecutor`` / ``ArtifactGraphStore`` / ``RuleBasedController`` /
``ControllerRuntime`` -- not a disconnected unit test of the arithmetic
(that already lives in ``test_constraint_checks.py``)."""

from __future__ import annotations

import shutil
from typing import List, Optional

import pytest

from src.common.schemas import (
    ContentBlock,
    DeclaredCalculation,
    DeclaredSharedValue,
    SemanticBlockType,
    TextAgentOutput,
)
from src.core.artifact_graph import ArtifactGraphStore
from src.core.constraint_checks import BasicConstraintChecker
from src.core.controller import ControllerRuntime, RuleBasedController
from src.core.dependency_constraint_provider import DependencyConstraintProvider
from src.core.dependency_mapping import CrossSectionObligation, DependencyMappingReport, MappingStatus
from src.core.document_text import locate_block_for_line, section_text
from src.core.math_declarations import render_declared_calculations
from src.core.math_verifier import (
    CompositeConstraintProvider,
    MathConstraintProvider,
    MathVerifier,
    SharedValueDeclarationResolver,
    math_constraint_id,
    parse_math_constraint_id,
)
from src.core.schemas import (
    ArtifactKind,
    ArtifactRef,
    Budget,
    CheckCall,
    CheckOutcome,
    Constraint,
    ConstraintKind,
    ProductionResult,
    ProductionStatus,
    UnknownReason,
)
from src.core.tool_executor import ToolExecutor
from src.dataset.schemas import DependencyRelation


def _rendered_block(block_id: str, content: str, claims: List[DeclaredCalculation], shared=None) -> ContentBlock:
    result = render_declared_calculations(content, claims)
    assert result.rendered, [e.message for e in result.errors]
    return ContentBlock(
        block_id=block_id,
        type=SemanticBlockType.PARAGRAPH,
        text=result.content,
        math_claims=result.claims,
        shared_values=shared or [],
    )


def _section_json(section_id: str, blocks: List[ContentBlock]) -> str:
    return TextAgentOutput(request_id="r", section_id=section_id, blocks=blocks).model_dump_json()


def _sum_claim(result: float = 35.0, claim_id: str = "tot") -> DeclaredCalculation:
    return DeclaredCalculation(claim_id=claim_id, operation="sum", operands=[12, 15, 8], result=result)


_SUM_TEXT = "The parts [[calc:tot#0]] + [[calc:tot#1]] + [[calc:tot#2]] add up to [[calc:tot]] in total."


def _executor(store: ArtifactGraphStore, verifier=None) -> ToolExecutor:
    return ToolExecutor(store, verifier or MathVerifier(store), budget=Budget(cap=1000), max_actions=50)


def _check_block(store: ArtifactGraphStore, ref: ArtifactRef, verifier: Optional[MathVerifier] = None):
    provider = MathConstraintProvider(store)
    executor = _executor(store, verifier)
    observation = executor.execute(
        CheckCall(artifact=ref, constraints=provider(ref), context=provider.context_for(ref))
    )
    assert observation.ok is True
    return observation


# --------------------------------------------------------------------------
# constraint ids
# --------------------------------------------------------------------------


def test_math_constraint_id_round_trips_and_rejects_foreign_ids():
    cid = math_constraint_id("sec_a", "b1", "tot")
    assert parse_math_constraint_id(cid) == ("sec_a", "b1", "tot")
    assert parse_math_constraint_id(math_constraint_id("sec_a", None, "tot")) == ("sec_a", None, "tot")
    assert parse_math_constraint_id("reference_key_result::summary") is None


# --------------------------------------------------------------------------
# provider
# --------------------------------------------------------------------------


def test_provider_builds_inputs_from_the_claims_stored_in_the_artifact():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref

    provider = MathConstraintProvider(store)
    constraints = provider(ref)
    assert [c.kind for c in constraints] == [ConstraintKind.RECOMPUTE]
    assert constraints[0].constraint_id == math_constraint_id("b1", "b1", "tot")

    entry = provider.context_for(ref)["recompute"][constraints[0].constraint_id]
    assert entry["operation"] == "sum" and entry["operands"] == [12.0, 15.0, 8.0]
    assert entry["observed"] == 35.0 and entry["anchor_block_id"] == "b1"
    assert entry["observed_anchor"] == {"line": 1, "offset": block.content.index("35")}
    # verifier-side policy, never the model's: a claim cannot carry its own tolerance
    assert entry["tolerance"] == 1e-9 and entry["tolerance_mode"] == "relative"


def test_provider_yields_nothing_for_a_block_that_declares_nothing_and_for_non_envelope_content():
    store = ArtifactGraphStore()
    plain = ContentBlock(block_id="b1", type=SemanticBlockType.PARAGRAPH, text="Total is 35.")
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=plain.model_dump_json()).ref
    raw_ref = store.add_version("raw", ArtifactKind.SECTION, content="just text, total 35").ref
    provider = MathConstraintProvider(store)
    assert provider(ref) == [] and provider.context_for(ref) == {"recompute": {}}
    assert provider(raw_ref) == []


def test_section_ref_collects_every_blocks_claims_with_per_block_anchor_ids():
    store = ArtifactGraphStore()
    b1 = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    b2 = _rendered_block(
        "b2", "So [[calc:r#0]] of [[calc:r#1]] is [[calc:r]] percent.",
        [DeclaredCalculation(claim_id="r", operation="percentage", operands=[1, 4], result=25.0)],
    )
    ref = store.add_version("sec", ArtifactKind.SECTION, content=_section_json("sec", [b1, b2])).ref
    ids = [c.constraint_id for c in MathConstraintProvider(store)(ref)]
    assert ids == [math_constraint_id("sec", "b1", "tot"), math_constraint_id("sec", "b2", "r")]
    context = MathConstraintProvider(store).context_for(ref)["recompute"]
    assert context[ids[0]]["anchor_block_id"] == "b1" and context[ids[1]]["anchor_block_id"] == "b2"


# --------------------------------------------------------------------------
# verifier: verdicts, anchors, coverage
# --------------------------------------------------------------------------


def test_correct_claim_passes_with_latency_and_a_claim_result_finding():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    verifier = MathVerifier(store)

    evidence = _check_block(store, ref, verifier).output.evidence

    assert [e.outcome for e in evidence] == [CheckOutcome.PASS]
    assert evidence[0].latency_s is not None and evidence[0].latency_s >= 0
    assert evidence[0].findings[0].role == "claim_result" and evidence[0].findings[0].block_id == "b1"
    report = verifier.last_report
    assert report.coverage.pass_count == 1 and report.coverage.total_claims == 1
    assert report.claims[0].expected_value == 35.0 and report.claims[0].operands == [12.0, 15.0, 8.0]
    assert report.uncovered_literal_count == 0
    # not an "externally asserted" fact -- it carries its own operands
    assert report.coverage.externally_sourced_count == 0


def test_wrong_declared_result_fails_and_names_the_expected_value():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim(result=36.0)])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref

    evidence = _check_block(store, ref).output.evidence

    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "expected=35.0" in evidence[0].detail and "observed=36.0" in evidence[0].detail
    assert "36" in block.content and "35" not in block.content.split("total")[0].split("up to")[-1]


def test_gold_labeling_sample_001_power_miscalculation_is_caught():
    """0.998^999 is ~0.135; the Gold Labeling sample stated a different
    number. Rendered from the declaration, the page shows exactly the wrong
    claim, and the independent recompute disagrees."""
    store = ArtifactGraphStore()
    claim = DeclaredCalculation(
        claim_id="p", operation="power", operands=[0.998, 999], result=0.368, decimals=3
    )
    block = _rendered_block("b1", "Hence $([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]$.", [claim])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref

    evidence = _check_block(store, ref).output.evidence

    assert evidence[0].outcome == CheckOutcome.FAIL
    assert "expected=0.135" in evidence[0].detail and "observed=0.368" in evidence[0].detail

    right = DeclaredCalculation(
        claim_id="p", operation="power", operands=[0.998, 999], result=0.998 ** 999, decimals=3
    )
    good = _rendered_block("b2", "Hence $([[calc:p#0]])^{[[calc:p#1]]} \\approx [[calc:p]]$.", [right])
    good_ref = store.add_version("b2", ArtifactKind.BLOCK, content=good.model_dump_json()).ref
    assert _check_block(store, good_ref).output.evidence[0].outcome == CheckOutcome.PASS


def test_a_claim_that_was_never_rendered_has_no_anchor_so_no_verdict_is_issued():
    store = ArtifactGraphStore()
    unrendered = ContentBlock(
        block_id="b1", type=SemanticBlockType.PARAGRAPH, text="The total is 35.", math_claims=[_sum_claim()]
    )
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=unrendered.model_dump_json()).ref

    evidence = _check_block(store, ref).output.evidence

    assert evidence[0].outcome == CheckOutcome.UNKNOWN
    assert evidence[0].unknown_reason == UnknownReason.NOT_CHECKED
    assert "not anchored" in evidence[0].detail


def test_text_edited_after_rendering_withholds_the_verdict_instead_of_passing_metadata():
    """The B3-review hole (99 in the document, 35.5 in the metadata): if the
    page no longer states the declared result at the anchor, the claim must
    come back UNKNOWN even though the declared numbers are internally right."""
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    edited = block.model_copy(update={"content": block.content.replace("35", "99")})
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=edited.model_dump_json()).ref

    evidence = _check_block(store, ref).output.evidence

    assert evidence[0].outcome == CheckOutcome.UNKNOWN
    assert "no standalone number equal to observed=35.0" in evidence[0].detail


def test_zero_declared_claims_is_reported_as_zero_never_as_verified():
    store = ArtifactGraphStore()
    plain = ContentBlock(
        block_id="b1", type=SemanticBlockType.PARAGRAPH, text="We found 12 apples and 15 pears, 27 in all."
    )
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=plain.model_dump_json()).ref
    verifier = MathVerifier(store)

    evidence = verifier.check(ref, MathConstraintProvider(store)(ref), MathConstraintProvider(store).context_for(ref))

    assert evidence == []  # no PASS manufactured from nothing
    report = verifier.last_report
    assert report.coverage.total_claims == 0 and report.coverage.pass_count == 0
    assert report.blocks_without_declared_claims == ["b1"]
    assert report.uncovered_literal_count == 3  # 12, 15, 27 -- candidates only, no verdict


def test_uncovered_literals_exclude_those_rendered_from_a_claim():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT + " Separately there were 7 other items.", [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    verifier = MathVerifier(store)
    _check_block(store, ref, verifier)
    assert [(u.raw) for u in verifier.last_report.uncovered_literals] == ["7"]


def test_verdict_stops_being_live_once_the_checked_block_gets_a_new_version():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    _check_block(store, ref)
    assert len(store.live_evidence("b1")) == 1

    store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json())  # regenerated
    assert store.live_evidence("b1") == []  # the old PASS is not reused for the new version


# --------------------------------------------------------------------------
# cost / timeout
# --------------------------------------------------------------------------


def test_time_budget_leaves_unreached_constraints_unknown_solver_timeout_not_pass():
    store = ArtifactGraphStore()
    block = _rendered_block(
        "b1",
        _SUM_TEXT + " And [[calc:q]] percent of [[calc:q#1]] is [[calc:q#0]].",
        [
            _sum_claim(),
            DeclaredCalculation(claim_id="q", operation="percentage", operands=[1, 4], result=25.0),
        ],
    )
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref

    ticks = iter(i * 0.6 for i in range(1000))
    verifier = MathVerifier(store, time_budget_s=1.0, clock=lambda: next(ticks))
    provider = MathConstraintProvider(store)
    evidence = verifier.check(ref, provider(ref), provider.context_for(ref))

    assert [e.outcome for e in evidence] == [CheckOutcome.PASS, CheckOutcome.UNKNOWN]
    assert evidence[1].unknown_reason == UnknownReason.SOLVER_TIMEOUT
    assert "not checked" in evidence[1].detail
    assert evidence[0].latency_s is not None and evidence[1].latency_s is None  # unreached = not measured
    assert verifier.last_report.timed_out_constraint_ids == [evidence[1].constraint_id]


def test_cost_is_charged_once_by_the_executor_and_latency_is_only_a_breakdown():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    observation = _check_block(store, ref)

    assert observation.cost is not None and observation.cost.stage == "tool_executor:check"
    assert observation.cost.total_tokens == 0
    # The ledger got exactly one record for the whole CheckCall: MathVerifier never
    # calls store.record_cost itself, so its per-claim latency cannot double count.
    check_costs = [c for c in store.save_checkpoint().costs if c.stage == "tool_executor:check"]
    assert len(check_costs) == 1
    assert observation.output.evidence[0].latency_s <= check_costs[0].latency_s


# --------------------------------------------------------------------------
# composite provider
# --------------------------------------------------------------------------


def test_composite_provider_merges_dependency_and_math_context_and_rejects_duplicates():
    store = ArtifactGraphStore()
    block = _rendered_block("b1", _SUM_TEXT, [_sum_claim()])
    ref = store.add_version("b1", ArtifactKind.BLOCK, content=block.model_dump_json()).ref
    math = MathConstraintProvider(store)

    class _Other:
        def __call__(self, r):
            return [Constraint(constraint_id="dep::x", kind=ConstraintKind.DEPENDENCY, description="d")]

        def context_for(self, r):
            return {"dependency": {"dep::x": {"relation": "must_precede"}}}

    composite = CompositeConstraintProvider(math, _Other())
    assert {c.constraint_id for c in composite(ref)} == {math_constraint_id("b1", "b1", "tot"), "dep::x"}
    assert set(composite.context_for(ref)) == {"recompute", "dependency"}

    with pytest.raises(ValueError, match="duplicate constraint_id"):
        CompositeConstraintProvider(math, math)(ref)


# --------------------------------------------------------------------------
# shared values through the dependency checker (envelope contents)
# --------------------------------------------------------------------------


def _consistency_obligation() -> CrossSectionObligation:
    return CrossSectionObligation(
        dependency_id="keep_n", relation=DependencyRelation.MUST_BE_CONSISTENT_WITH,
        description="worked example keeps n", source_section_id="src", target_section_id="tgt",
        status=MappingStatus.MATCHED, matched_source_section_id="src", matched_target_section_id="tgt",
    )


def _shared_store(source_blocks: List[ContentBlock], target_blocks: List[ContentBlock]):
    store = ArtifactGraphStore()
    store.add_version("src", ArtifactKind.SECTION, content=_section_json("src", source_blocks))
    tgt = store.add_version("tgt", ArtifactKind.SECTION, content=_section_json("tgt", target_blocks)).ref
    report = DependencyMappingReport(
        section_mappings=[], component_mappings=[],
        cross_section_obligations=[_consistency_obligation()], component_dependency_obligations=[],
    )
    resolver = SharedValueDeclarationResolver(store)
    provider = DependencyConstraintProvider(report, store, extra_context_resolver=resolver)
    return store, tgt, provider, resolver


def _define_n(block_id="s1", text="Let $n = 10$ samples.") -> ContentBlock:
    return ContentBlock(
        block_id=block_id, type=SemanticBlockType.PARAGRAPH, text=text,
        shared_values=[DeclaredSharedValue(symbol="n", role="define")],
    )


def _use_n(block_id="t1", text="With $n = 10$ we get the bound.", declare=True) -> ContentBlock:
    return ContentBlock(
        block_id=block_id, type=SemanticBlockType.PARAGRAPH, text=text,
        shared_values=[DeclaredSharedValue(symbol="n", role="use")] if declare else [],
    )


def test_declared_shared_value_that_agrees_passes_through_envelope_contents():
    store, tgt, provider, _ = _shared_store([_define_n()], [_use_n()])
    evidence = BasicConstraintChecker(store).check(tgt, provider(tgt), provider.context_for(tgt))
    assert evidence[0].outcome == CheckOutcome.PASS


def test_declared_shared_value_mismatch_fails_and_locates_the_offending_target_block():
    store, tgt, provider, _ = _shared_store(
        [_define_n()],
        [_use_n("t0", "An unrelated opening paragraph."), _use_n("t1", "Then $n = 12$ is used here.")],
    )
    evidence = BasicConstraintChecker(store).check(tgt, provider(tgt), provider.context_for(tgt))[0]
    assert evidence.outcome == CheckOutcome.FAIL
    usage = [f for f in evidence.findings if f.role == "target_usage"]
    assert len(usage) == 1 and usage[0].value == 12.0
    assert locate_block_for_line(section_text(store.latest("tgt").content), usage[0].line) == "t1"
    assert [f.role for f in evidence.findings if f.role == "source_definition"] == ["source_definition"]


def test_an_undeclared_reuse_of_the_same_letter_is_never_compared():
    """The worked-example case the plan names ('다른 예제의 n 값은 다를 수
    있다'): the target does not declare it uses the shared n, so a different
    n = 12 there is not flagged."""
    store, tgt, provider, _ = _shared_store([_define_n()], [_use_n(text="In this example $n = 12$.", declare=False)])
    context = provider.context_for(tgt)["dependency"]["keep_n::tgt"]
    assert context["relevant_symbols"] == []
    evidence = BasicConstraintChecker(store).check(tgt, provider(tgt), provider.context_for(tgt))[0]
    assert evidence.outcome == CheckOutcome.UNKNOWN


def test_contradiction_inside_the_source_is_unknown_with_located_ambiguity_not_a_target_fail():
    store, tgt, provider, _ = _shared_store(
        [_define_n("s1", "Let $n = 10$ samples."), _define_n("s2", "Later we fix $n = 11$ instead.")],
        [_use_n()],
    )
    evidence = BasicConstraintChecker(store).check(tgt, provider(tgt), provider.context_for(tgt))[0]
    assert evidence.outcome == CheckOutcome.UNKNOWN
    ambiguity = [f for f in evidence.findings if f.role == "source_ambiguity"]
    assert sorted(f.value for f in ambiguity) == [10.0, 11.0]
    owners = {locate_block_for_line(section_text(store.latest("src").content), f.line) for f in ambiguity}
    assert owners == {"s1", "s2"}


def test_declarations_that_disagree_on_unit_leave_the_obligation_unknown_not_guessed():
    mixed = ContentBlock(
        block_id="s1", type=SemanticBlockType.PARAGRAPH, text="Let $n = 10$ and $g = 9.8$.",
        shared_values=[
            DeclaredSharedValue(symbol="n", role="define"),
            DeclaredSharedValue(symbol="g", role="define", unit="m/s^2"),
        ],
    )
    use = ContentBlock(
        block_id="t1", type=SemanticBlockType.PARAGRAPH, text="Using $n = 10$ and $g = 9.8$.",
        shared_values=[DeclaredSharedValue(symbol="n", role="use"), DeclaredSharedValue(symbol="g", role="use")],
    )
    store, tgt, provider, resolver = _shared_store([mixed], [use])
    context = provider.context_for(tgt)["dependency"]["keep_n::tgt"]
    assert context["relevant_symbols"] == []
    assert "disagree" in resolver.conflicts["keep_n::tgt"]
    assert BasicConstraintChecker(store).check(tgt, provider(tgt), provider.context_for(tgt))[0].outcome == (
        CheckOutcome.UNKNOWN
    )


def test_source_change_invalidates_the_target_shared_value_verdict():
    store, tgt, provider, _ = _shared_store([_define_n()], [_use_n()])
    _executor(store).execute(CheckCall(artifact=tgt, constraints=provider(tgt), context=provider.context_for(tgt)))
    assert [e.outcome for e in store.live_evidence("tgt")] == [CheckOutcome.PASS]

    store.add_version("src", ArtifactKind.SECTION, content=_section_json("src", [_define_n(text="Let $n = 99$ now.")]))
    assert store.live_evidence("tgt") == []  # the old PASS is not carried over to the new source


# --------------------------------------------------------------------------
# the real controller episode
# --------------------------------------------------------------------------


class _SectionRegenerator:
    """Stands in for TextAgentProducer: the repaired section states the
    right total (a real producer would re-render the corrected claim)."""

    def __init__(self, repaired_json: str) -> None:
        self._repaired_json = repaired_json
        self.calls: List[str] = []

    def produce(self, artifact_id: str, context) -> ProductionResult:
        self.calls.append(artifact_id)
        return ProductionResult(
            status=ProductionStatus.SUCCESS,
            artifact=ArtifactRef(artifact_id=artifact_id, kind=ArtifactKind.SECTION),
            content=self._repaired_json,
            read_input_versions=context.get("read_input_versions"),
        )


@pytest.mark.skipif(shutil.which("tectonic") is None, reason="needs a real LaTeX engine for COMPILE")
def test_controller_episode_math_fail_then_repair_then_recheck_pass_then_resolved(tmp_path):
    request_id = "req_math"
    project = tmp_path / request_id
    project.mkdir()
    (project / "main.tex").write_text("\\documentclass{article}\\begin{document}Hi\\end{document}\n", encoding="utf-8")

    wrong = _rendered_block("b1", _SUM_TEXT, [_sum_claim(result=36.0)])
    right = _rendered_block("b1", _SUM_TEXT, [_sum_claim(result=35.0)])
    store = ArtifactGraphStore(branch_id="episode")
    section_ref = store.add_version("sec", ArtifactKind.SECTION, content=_section_json("sec", [wrong])).ref

    provider = CompositeConstraintProvider(MathConstraintProvider(store))
    producer = _SectionRegenerator(_section_json("sec", [right]))
    runtime = ControllerRuntime(
        store,
        RuleBasedController(section_ref, provider, request_id=request_id, output_dir=str(tmp_path)),
        MathVerifier(store),
        {ArtifactKind.SECTION: producer},
        provider,
        document_ref=section_ref,
        budget=Budget(cap=1000.0),
        max_steps=20,
    )

    final = runtime.run(thread_id="t")

    summaries = [h.call_summary for h in final.history]
    assert summaries[0] == "check:sec@1"
    assert summaries[1].startswith("replan:sec@1") or summaries[1].startswith("patch:sec@1")
    assert summaries[-1] == "finish:resolved"
    assert producer.calls == ["sec"]
    live = store.live_evidence("sec")
    assert live and all(e.outcome == CheckOutcome.PASS for e in live)
    assert store.latest("sec").ref.version == 2
