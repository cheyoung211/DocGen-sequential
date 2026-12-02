"""Fix B / B4: the math verifier on the REAL execution path
(``scripts/run_full_pipeline.py``'s ``DocGenPipeline``), through the SAME
checker, provider, and ``ToolExecutor`` the controller mode uses.

The plan separates two things the earlier stages kept apart: whether a new
check runs from the existing CLI, and whether the LangGraph controller
reads its observation. This module is the first; ``test/core/
test_math_verifier.py`` exercises the second with the identical
``MathVerifier``/provider. Both end in ``constraint_checks.
BasicConstraintChecker`` -- neither duplicates a decision.

How the legacy pipeline reaches that checker: ``DocGenPipeline`` keeps its
state in a ``DocumentGraph`` plus per-section files and has no
``ArtifactGraphStore`` (the two stacks were never connected). This
runtime keeps a *mirror* of the drafted sections in an
``ArtifactGraphStore``: BLOCK artifacts (one per layout block, content =
``ContentBlock`` JSON, the shape ``adapters.BlockPatchProducer`` already
produces) and SECTION artifacts (content = ``TextAgentOutput`` JSON, the
shape ``adapters.TextAgentProducer`` produces). A version is appended only
when content actually changed, so a block that was not touched keeps its
verdict, and the store's existing rules decide "is this verdict about the
latest version": a regenerated block's old PASS is not live; a source
section's new version invalidates a target's shared-value verdict. This is
the minimal mirror B4 needs, not the full I1 connection (artifact storage
for every producer; the LangGraph mode inside the CLI).

Phases, matching the plan's "local 검사, 최종 일관성 검사, 수정 후 재검사":

1. ``verify_and_repair_section`` -- right after a section is drafted:
   recompute every declared calculation; a FAIL patches exactly the block
   that holds it, then the *latest* versions are re-verified, bounded by
   ``max_repair_rounds`` per block.
2. ``finalize`` -- before assembly: shared-value consistency across
   sections (both sides must have declared the symbol), each non-PASS
   routed by ``route_failure``; then a closing sweep re-verifies anything
   whose latest version has no live verdict.
3. The returned ``MathVerificationSummary``: a FAIL that exhausted its
   repairs, an UNKNOWN, a repair that could not be carried out, a latest
   version with no live verdict -- each is listed as unresolved and none is
   ever counted as verified ("예산 소진으로 종료할 수는 있으나 이를 검증
   완료로 표시하지 않는다"). The runtime never raises into the pipeline
   over an unresolved item; the run completes and the report says it was
   not fully verified.

Repair EXECUTION differs per mode, on purpose, and is not claimed to be
shared: here a block patch is ``TextAgent.regenerate_blocks`` called
directly (the way ``DocGenPipeline._repair_and_recompile`` already repairs
compile errors), and dependents already drafted from a changed section are
redrafted by the pipeline's own ``_redraft_stale_dependents_until_settled``
(injected as ``redraft_dependents``). The controller mode executes repairs
through ``RepairOperationExecutor``. What the two modes share is the
checker, the input provider, and ``route_failure``.

Fix C / C4-C5 (2026-11-11): the same runtime also runs the
``must_reference``/``must_precede`` checks on this path
(``dependency_checks_enabled``). Until then the legacy CLI never checked
them at all -- ``DependencyConstraintProvider`` and the checker existed,
but only the controller-mode tests called them. They go through the SAME
mirror, ``ToolExecutor`` and ``BasicConstraintChecker._check_dependency``
as everything else here, so version binding and invalidation are the
store's (a target's old PASS stops being live when the target or its source
gets a new version). Routing (``route_reference_failure``): a missing
required citation patches ONE prose block of the target section; a
``must_precede`` violation is a blueprint-order fact no block patch can
change and the legacy pipeline has no replan step, so it is listed
unresolved and never "repaired". The two families report separately
(``summary()`` for math, ``dependency_summary()`` for references, order and
mapping) and each keeps its own repair budget and counters, so neither can
make the other read as verified.

Repair routing (``route_failure``, the plan's "FAIL은 관련 block 복구에,
source의 오류·모순은 필요한 상류 복구에"):

- a math FAIL -> the block holding the claim;
- a shared-value FAIL -> the target block holding the disagreeing
  restatement -- UNLESS the source section itself has a live FAIL (its own
  claim is wrong) or states two values for the symbol: then the source's
  block is repaired first, because making the target agree with a source
  that is itself wrong would propagate the error. The router never decides
  which of two disagreeing values is "right" from the values alone, and
  returns ``None`` (the item is listed unresolved) when the evidence names
  no block it can act on.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from src.common.schemas import ContentBlock, SemanticBlockType, TextAgentOutput
from src.common.state import DocumentGraph, NodeStatus, NodeType
from src.core.artifact_graph import ArtifactGraphStore
from src.core.dependency_constraint_provider import DependencyConstraintProvider
from src.core.dependency_mapping import CrossSectionObligation, DependencyMappingReport, MappingStatus
from src.core.document_text import locate_block_for_line, parse_content_blocks, section_text
from src.core.math_verifier import (
    MathConstraintProvider,
    MathVerificationReport,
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
    Evidence,
)
from src.core.tool_executor import ToolExecutor
from src.dataset.schemas import DependencyRelation

_SHARED_VALUE_RELATIONS = (DependencyRelation.MUST_REUSE, DependencyRelation.MUST_BE_CONSISTENT_WITH)
#: Relations the dependency family checks on this path (C4/C5). The two
#: shared-value relations are checked by the math family (B3/B4) and
#: reported in ``summary()``, never counted twice.
_REFERENCE_RELATIONS = (DependencyRelation.MUST_REFERENCE, DependencyRelation.MUST_PRECEDE)

#: Block kinds that hold prose a ``\\Cref`` can sit in. A missing citation is
#: never routed into an equation/table/figure/notation block -- regenerating
#: one of those to add a sentence would damage a block that is not wrong.
_CITING_BLOCK_TYPES = frozenset({
    SemanticBlockType.PARAGRAPH, SemanticBlockType.KEY_TAKEAWAY, SemanticBlockType.DEFINITION,
    SemanticBlockType.WARNING, SemanticBlockType.CASE_STUDY, SemanticBlockType.COMPARISON,
    SemanticBlockType.LIST, SemanticBlockType.THEOREM, SemanticBlockType.PROOF_SKETCH,
})

#: Event kinds that describe a REPAIR and therefore only matter while the
#: block they concern is still unresolved (see ``MathVerificationRuntime.summary``).
_STATE_BOUND_EVENT_KINDS = frozenset({"repair_not_carried_out", "repair_budget_exhausted"})

#: ``UnresolvedItem.family`` values. ``"all"`` is a failure of the checking
#: machinery itself (an internal error, an unreadable blocks.json) that may
#: have hidden a verdict of either family, so it is listed in both summaries.
FAMILY_MATH = "math"
FAMILY_DEPENDENCY = "dependency"
FAMILY_ALL = "all"

#: ``(settled, redrafted_section_ids)`` -- what the pipeline's redraft hook
#: reports after redrafting every already-drafted dependent whose source
#: content changed.
RedraftDependents = Callable[[str], Tuple[bool, List[str]]]


class RepairRoute(BaseModel):
    """Where a non-PASS verdict should be repaired. ``direction`` is
    ``"target"`` (the block that carries the wrong statement) or
    ``"upstream"`` (a source whose own content is wrong or
    self-contradictory)."""

    section_id: str
    block_id: str
    direction: str
    reason: str
    feedback: str
    error_code: str
    #: Which verifier family asked for this repair; each family has its own
    #: per-block repair budget and its own counters.
    family: str = FAMILY_MATH
    #: The constraint whose non-PASS verdict triggered the repair, and the
    #: artifact that verdict is about. A repair counts as SUCCEEDED only if
    #: the next verdict for this constraint on this artifact is PASS (user
    #: decision 2026-11-26: success = the problem is solved, not "the
    #: regeneration returned something").
    constraint_id: Optional[str] = None
    checked_artifact_id: Optional[str] = None
    #: Set for a declared-calculation FAIL: the claim to repair at claim
    #: level (``TextAgent.repair_claim``) instead of regenerating the block.
    claim_id: Optional[str] = None


class UnresolvedItem(BaseModel):
    """One thing the run could not close. ``kind`` is one of
    ``math_fail``, ``math_unknown``, ``shared_value_fail``,
    ``shared_value_unknown``, ``shared_value_declaration_conflict``,
    ``repair_not_carried_out``, ``repair_budget_exhausted``,
    ``check_not_executed``, ``latest_version_unverified``,
    ``math_extraction_failed``, ``reuse_source_unverified`` (math family),
    and ``reference_fail``, ``reference_unknown``, ``order_fail``,
    ``order_unknown``, ``dependency_unmapped``, ``shared_value_not_checked``
    (dependency family, when the math family is off). Since 2026-12-02 the
    math summary lists dropped claims, non-numeric reuse and undeclared
    shared values as ``OutOfScopeItem`` instead."""

    kind: str
    artifact_id: str
    constraint_id: Optional[str] = None
    detail: str = ""
    family: str = FAMILY_MATH


class OutOfScopeItem(UnresolvedItem):
    """Something the math verifier does not check -- listed so it stays
    visible, but not unresolved (user decision 2026-12-02: "미해결 claim과
    검사 범위 밖을 분리해서 검사 범위 밖은 통과하도록"). ``kind`` is one of
    ``claims_not_checkable`` (the extractor named calculations that could
    not be anchored as numeric claims: symbols as operands, a result that
    is one of its own operands, a notation the checker does not read),
    ``claim_out_of_scope`` (an independent re-read of a failing claim found
    no calculation of tagged numbers, or the sign stated in words),
    ``shared_value_not_checked`` (a must_reuse/must_be_consistent_with
    obligation with no comparable numeric declaration) and
    ``reuse_not_numeric`` (a must_reuse whose source has nothing numeric
    and nothing unresolved). Being out of scope is NOT a PASS: nothing was
    verified about it, and it never counts toward ``verified``."""


class MathVerificationSummary(BaseModel):
    """The closing report written into the run log. Every count is derived
    from what the verifier actually returned. ``verified`` is True only
    when nothing is unresolved AND at least one declared claim or
    shared-value obligation was actually decided -- "nothing was declared"
    is ``verified=False`` with zero claims, never a vacuous pass.

    ``status`` (2026-12-02): ``"verified"``, ``"unresolved"`` (something in
    scope is open), or ``"nothing_checked"`` (nothing unresolved, but no
    verdict was decided either -- e.g. everything was out of scope).
    Out-of-scope items are in ``out_of_scope``, never in ``unresolved``."""

    enabled: bool = True
    claims_declared: int = 0
    claims_pass: int = 0
    claims_fail: int = 0
    claims_unknown: int = 0
    shared_value_obligations_checked: int = 0
    shared_value_obligations_without_declarations: int = 0
    shared_value_pass: int = 0
    shared_value_fail: int = 0
    shared_value_unknown: int = 0
    uncovered_numeric_literals: int = 0
    blocks_without_declared_claims: int = 0
    #: blocks whose declarations could not be rendered on the last drafting
    #: attempt and were dropped so the document could be generated; their
    #: numbers are unverified (``math_claims_dropped`` in ``unresolved``)
    blocks_with_dropped_claims: int = 0
    claims_dropped: int = 0
    #: extract mode: blocks the calculation extractor never answered usably
    #: (``math_extraction_failed`` in ``unresolved``)
    blocks_extraction_failed: int = 0
    repairs_attempted: int = 0
    #: repairs whose next verdict on the triggering constraint was PASS
    repairs_succeeded: int = 0
    #: repairs that produced a new version (whatever the next verdict) --
    #: what ``repairs_succeeded`` counted before 2026-11-26
    repairs_applied: int = 0
    repairs_routed_upstream: int = 0
    checks_executed: int = 0
    check_latency_s_total: float = 0.0
    unresolved: List[UnresolvedItem] = Field(default_factory=list)
    #: claims the extractor named that could not be checked (dropped at
    #: extraction) plus failing claims an independent re-read put out of
    #: scope (``TextAgent._recheck_claim``)
    claims_out_of_scope: int = 0
    out_of_scope: List[OutOfScopeItem] = Field(default_factory=list)
    #: outcome -> count of the independent rechecks of failing claims
    #: (``misread``, ``text_error_fixed``, ``not_a_calculation``,
    #: ``sign_in_words``, ``symbolic_context``; a ``disagreement`` leaves no trace on the block and
    #: is visible as the FAIL that stays)
    claim_recheck_outcomes: Dict[str, int] = Field(default_factory=dict)
    declaration_conflicts: Dict[str, str] = Field(default_factory=dict)
    #: obligation key -> {symbol: why it was not compared} (B5: declared scopes differ)
    declarations_not_compared: Dict[str, Dict[str, str]] = Field(default_factory=dict)
    #: must_reuse obligations that took the verified state of the section
    #: they reuse (user decision 2026-11-27) -- the reused material is
    #: verified; whether the target really reuses it is NOT checked
    reuse_inherited: List["ReuseInheritance"] = Field(default_factory=list)
    verified: bool = False
    status: str = "nothing_checked"


class ReuseInheritance(BaseModel):
    """One ``must_reuse`` obligation whose target inherited its source
    section's verified state (``MathVerificationRuntime._settle_reused_sources``)."""

    constraint_id: str
    target_section_id: str
    source_section_id: str
    #: PASS claims of the source at its latest version
    source_claims_pass: int = 0
    note: str = "inherited from the source; the target's reuse itself is not checked"


MathVerificationSummary.model_rebuild()


class DependencyVerificationSummary(BaseModel):
    """Fix C / C4-C5: what the dependency family established on the real
    execution path. Covers ``must_reference``, ``must_precede`` and every
    obligation that did not map to real sections (any relation). The
    shared-value relations (``must_reuse``/``must_be_consistent_with``) are
    checked by the math family and appear in ``MathVerificationSummary``;
    ``shared_value_obligations_in_math_summary`` says how many, so a reader
    knows they exist and where they are. When the math family is off they
    are listed here as ``shared_value_not_checked`` instead -- never
    dropped. ``verified`` is about THIS summary's scope only (see ``scope``):
    nothing unresolved AND at least one reference/order verdict decided."""

    enabled: bool = True
    scope: str = (
        "must_reference, must_precede, unmapped obligations of every relation; "
        "must_reuse/must_be_consistent_with are in math_verification_summary"
    )
    obligations_total: int = 0
    unmapped_obligations: int = 0
    reference_obligations: int = 0
    reference_pass: int = 0
    reference_fail: int = 0
    reference_unknown: int = 0
    order_obligations: int = 0
    order_pass: int = 0
    order_fail: int = 0
    order_unknown: int = 0
    shared_value_obligations_in_math_summary: int = 0
    repairs_attempted: int = 0
    #: repairs whose next verdict on the triggering obligation was PASS
    repairs_succeeded: int = 0
    #: repairs that produced a new version (whatever the next verdict)
    repairs_applied: int = 0
    checks_executed: int = 0
    check_latency_s_total: float = 0.0
    unresolved: List[UnresolvedItem] = Field(default_factory=list)
    verified: bool = False


def _claim_level(route: "RepairRoute") -> bool:
    """A declared-calculation FAIL, repaired claim by claim."""
    return route.error_code == "math_recompute" and route.claim_id is not None


def _budget_key(route: "RepairRoute") -> Tuple[str, str, str, str]:
    claim = (route.claim_id or "") if _claim_level(route) else ""
    return (route.family, route.section_id, route.block_id, claim)


def _content(store: ArtifactGraphStore, artifact_id: str) -> Optional[str]:
    stored = store.latest(artifact_id)
    return stored.content if stored is not None else None


def _live_math_fail_block(store: ArtifactGraphStore, section_id: str) -> Optional[Tuple[str, str]]:
    """``(block_id, claim_id)`` of a LIVE math FAIL in ``section_id``, if any."""
    for block in (parse_content_blocks(_content(store, section_id)) or []):
        if block.block_id is None:
            continue
        for evidence in store.live_evidence(block.block_id):
            parsed = parse_math_constraint_id(evidence.constraint_id) if evidence.outcome == CheckOutcome.FAIL else None
            if parsed:
                return block.block_id, parsed[2]
    return None


def route_failure(
    evidence: Evidence, store: ArtifactGraphStore, block_section: Dict[str, str]
) -> Optional[RepairRoute]:
    """Decide where to repair ``evidence`` (a FAIL, or an UNKNOWN that
    carries a ``source_ambiguity`` finding). ``block_section`` maps a block
    id to the section that owns it. ``None`` means the evidence names no
    location the router can act on -- the caller lists it unresolved rather
    than guessing a block."""
    feedback = f"[{evidence.constraint_id}] {evidence.detail}"
    trigger = {"constraint_id": evidence.constraint_id, "checked_artifact_id": evidence.checked_artifact.artifact_id}

    parsed = parse_math_constraint_id(evidence.constraint_id)
    if parsed is not None:
        artifact_id, block_id, claim_id = parsed
        located = next((f.block_id for f in evidence.findings if f.role == "claim_result"), None)
        block = located or block_id or artifact_id
        section = block_section.get(block)
        if section is None:
            return None
        return RepairRoute(
            section_id=section,
            block_id=block,
            direction="target",
            reason="a declared calculation in this block does not recompute to its stated result",
            feedback=feedback,
            error_code="math_recompute",
            claim_id=claim_id,
            **trigger,
        )

    target_section = evidence.checked_artifact.artifact_id

    ambiguity = [f for f in evidence.findings if f.role == "source_ambiguity" and f.line is not None]
    if ambiguity:
        source_section = ambiguity[0].artifact_id
        text = section_text(_content(store, source_section)) or ""
        located = [
            (f, block) for f, block in ((f, locate_block_for_line(text, f.line)) for f in ambiguity) if block is not None
        ]
        if not located:
            return None
        # Which of the conflicting blocks to repair. Not a claim about which
        # value is TRUE (nothing here can know): a value stated fewer times
        # than another is the odd one out within this section, so its block
        # is patched to agree with the rest; on a tie (the common two-block
        # case) the LATER block is patched, because a restatement that
        # conflicts with an earlier definition is the natural reading of
        # "define first, restate later". The chosen rule is named in
        # ``reason``, and the feedback lists every conflicting statement so
        # the model can see the others.
        counts: Dict[float, int] = {}
        for f, _ in located:
            counts[round(f.value or 0.0, 9)] = counts.get(round(f.value or 0.0, 9), 0) + 1
        top = max(counts.values())
        minority = [(f, b) for f, b in located if counts[round(f.value or 0.0, 9)] < top]
        pool, rule = (
            (minority, "a value stated less often than another within the section")
            if minority else (located, "the later of equally many conflicting statements")
        )
        chosen_f, chosen_block = max(pool, key=lambda pair: pair[0].line or 0)
        listing = "; ".join(f"block {b!r} states {f.semantic_id} = {f.value:g}" for f, b in located)
        return RepairRoute(
            section_id=source_section,
            block_id=chosen_block,
            direction="upstream",
            reason=f"the source section states different values for the same shared symbol; patching {rule}",
            feedback=(
                f"{feedback} This section contradicts itself: {listing}. Make block {chosen_block!r} state the "
                "same value as the section's other statements."
            ),
            error_code="math_source_contradiction",
            **trigger,
        )

    for source_section in sorted({f.artifact_id for f in evidence.findings if f.role == "source_definition"}):
        found = _live_math_fail_block(store, source_section)
        if found is not None:
            failing, failing_claim = found
            return RepairRoute(
                section_id=source_section,
                block_id=failing,
                direction="upstream",
                reason=(
                    "the source section has its own failing declared calculation; it is repaired "
                    "before any target is made to agree with it"
                ),
                feedback=f"{feedback} (block {failing!r} of the source fails its own recomputation)",
                error_code="math_recompute",
                claim_id=failing_claim,
                **trigger,
            )

    usages = [f for f in evidence.findings if f.role == "target_usage" and f.line is not None]
    text = section_text(_content(store, target_section)) or ""
    blocks = [b for b in (locate_block_for_line(text, f.line) for f in usages) if b is not None]
    if not blocks:
        return None
    definitions = ", ".join(
        f"{f.semantic_id} = {f.value:g} (defined in section {f.artifact_id!r})"
        for f in evidence.findings
        if f.role == "source_definition"
    )
    return RepairRoute(
        section_id=target_section,
        block_id=blocks[0],
        direction="target",
        reason="this block restates a shared value differently from its source section",
        feedback=f"{feedback} Authoritative definition(s): {definitions}.",
        error_code="math_inconsistent_value",
        **trigger,
    )


_WORD = re.compile(r"[^\W\d_]{3,}", re.UNICODE)
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "its", "are", "was", "were", "has", "have", "into",
    "section", "must", "should", "use", "uses", "used", "using", "same",
})


def _words(text: str) -> Set[str]:
    return {w.lower() for w in _WORD.findall(text or "")} - _STOPWORDS


def choose_citing_block(
    blocks: List[ContentBlock], obligation: CrossSectionObligation, source_title: str = ""
) -> Tuple[Optional[str], str]:
    """Which block of the target section should carry a missing required
    citation. Returns ``(block_id, rule)``; ``(None, why)`` when the section
    has no prose block to put a citation in.

    Not a verdict -- the citation check itself runs again on the new
    version and decides. The rule only picks WHERE to add a sentence, and
    is deterministic and named so the choice can be audited: among prose
    blocks (``_CITING_BLOCK_TYPES``), the one sharing the most words with
    the dependency's description and the source section's title (the
    sentence most likely to be about the source); on a tie, the earliest
    such block (a citation to earlier material reads naturally where the
    section first relies on it)."""
    candidates = [b for b in blocks if b.block_id is not None and b.type in _CITING_BLOCK_TYPES]
    if not candidates:
        return None, "the target section has no prose block that can carry a citation"
    wanted = _words(obligation.description) | _words(source_title)
    scored = [(len(wanted & (_words(b.content) | _words(b.title or ""))), -i, b) for i, b in enumerate(candidates)]
    best_score, _, best = max(scored, key=lambda t: (t[0], t[1]))
    if best_score > 0:
        return best.block_id, (
            f"the prose block sharing the most words ({best_score}) with the dependency description and source "
            "title; earliest on a tie"
        )
    return best.block_id, "no prose block shares words with the dependency description; the first prose block"


def route_reference_failure(
    evidence: Evidence,
    obligation: CrossSectionObligation,
    store: ArtifactGraphStore,
    *,
    source_title: str = "",
) -> Optional[RepairRoute]:
    """Fix C / C4: where a non-PASS dependency verdict is repaired.

    - ``must_reference`` FAIL (no real reference command in the target
      cites any allowed label) -> one prose block of the TARGET section
      (``choose_citing_block``). The source is never touched: a missing
      citation is the citing side's defect.
    - ``must_precede`` FAIL -> ``None``. The verdict is about the
      blueprint's section order; regenerating any block's text cannot
      change it, and this pipeline assembles in blueprint order with no
      replan step. The caller lists it unresolved.
    - anything else (UNKNOWN, PASS) -> ``None``."""
    if evidence.outcome != CheckOutcome.FAIL or obligation.relation != DependencyRelation.MUST_REFERENCE:
        return None
    target_section = evidence.checked_artifact.artifact_id
    blocks = parse_content_blocks(_content(store, target_section)) or []
    block_id, rule = choose_citing_block(blocks, obligation, source_title)
    if block_id is None:
        return None
    labels = ", ".join(f"\\Cref{{{label}}}" for label in obligation.allowed_labels)
    source = obligation.matched_source_section_id
    return RepairRoute(
        section_id=target_section,
        block_id=block_id,
        direction="target",
        reason=f"required citation of section {source!r} is missing; patching {rule}",
        feedback=(
            f"[{evidence.constraint_id}] {evidence.detail} Requirement: {obligation.description} "
            f"Keep this block's existing content and meaning, and add a sentence (or clause) that cites the "
            f"source with a real reference command, using exactly one of: {labels}. Writing the section's "
            "name or number in prose does not count as a citation."
        ),
        error_code="dependency_missing_reference",
        family=FAMILY_DEPENDENCY,
        constraint_id=evidence.constraint_id,
        checked_artifact_id=target_section,
    )


class MathVerificationRuntime:
    """See the module docstring. Constructed once per ``DocGenPipeline.run``
    when math verification is enabled; ``verify_and_repair_section`` is
    called after each section is drafted, ``finalize`` once before
    assembly."""

    def __init__(
        self,
        *,
        graph: DocumentGraph,
        text_agent,
        request_id: str,
        output_dir: str,
        dependency_report: Optional[DependencyMappingReport] = None,
        event_logger=None,
        usage_sink: Optional[list] = None,
        redraft_dependents: Optional[RedraftDependents] = None,
        max_repair_rounds: int = 2,
        time_budget_s: Optional[float] = None,
        log: Callable[[str], None] = lambda _message: None,
        math_checks_enabled: bool = True,
        dependency_checks_enabled: bool = False,
    ) -> None:
        """``math_checks_enabled``/``dependency_checks_enabled`` are the two
        families' triggers (``--disable-math-verifier`` /
        ``--disable-dependency-verifier``). The pipeline builds this runtime
        when either is on; a family that is off runs no check, no repair,
        and its summary is not reported as a result. ``dependency_checks_
        enabled`` defaults to False so a caller that only wanted the B4
        math runtime gets exactly that."""
        self.math_checks_enabled = math_checks_enabled
        self.dependency_checks_enabled = dependency_checks_enabled
        self._graph = graph
        self._text_agent = text_agent
        self._request_id = request_id
        self._sections_dir = Path(output_dir) / request_id / "sections"
        self._output_dir = output_dir
        self._event_logger = event_logger
        self._usage_sink = usage_sink
        self._redraft_dependents = redraft_dependents
        self._max_repair_rounds = max_repair_rounds
        self._log = log

        self.store = ArtifactGraphStore(branch_id=request_id)
        self.verifier = MathVerifier(self.store, time_budget_s=time_budget_s)
        # Deterministic checks cost wall-clock time only; no token budget
        # applies, so the admission cap is unbounded -- the ToolExecutor is
        # used for what it uniquely provides here: one observation shape,
        # one cost record per call, and the tool-call/evidence log.
        self.executor = ToolExecutor(
            self.store, self.verifier, budget=Budget(cap=float("inf")), max_actions=10**9
        )
        self.math_provider = MathConstraintProvider(self.store, kinds=(ArtifactKind.BLOCK,))
        self.resolver = SharedValueDeclarationResolver(self.store)
        self.dependency_report = dependency_report
        self.dependency_provider = (
            DependencyConstraintProvider(dependency_report, self.store, extra_context_resolver=self.resolver)
            if dependency_report is not None
            else None
        )

        self._block_section: Dict[str, str] = {}
        #: (family, section, block) -> repair rounds spent. Per family: a
        #: block patched once for a citation has not used up its budget
        #: for a wrong calculation, and vice versa.
        #: repairs spent per (family, section, block, claim) -- claim is "" for a
        #: block-level repair; a claim-level recheck has its own budget per claim
        #: (2026-12-02: a block with several failing calculations had all but
        #: two left unchecked when the budget was per block)
        self._repairs_per_block: Dict[Tuple[str, str, str, str], int] = {}
        self._coverage_by_section: Dict[str, MathVerificationReport] = {}
        self._events: List[UnresolvedItem] = []
        self._repairs_attempted: Dict[str, int] = {FAMILY_MATH: 0, FAMILY_DEPENDENCY: 0}
        self._repairs_applied: Dict[str, int] = {FAMILY_MATH: 0, FAMILY_DEPENDENCY: 0}
        #: one entry per applied repair: (family, checked artifact, constraint,
        #: evidence-log length when the repair was applied) -- see
        #: ``_repairs_succeeded``
        self._applied_repairs: List[Tuple[str, Optional[str], Optional[str], int]] = []
        self._repairs_upstream = 0
        self._checks_executed: Dict[str, int] = {FAMILY_MATH: 0, FAMILY_DEPENDENCY: 0}
        self._check_latency_s: Dict[str, float] = {FAMILY_MATH: 0.0, FAMILY_DEPENDENCY: 0.0}

    # ------------------------------------------------------------------
    # mirror
    # ------------------------------------------------------------------

    def sync_section(
        self, node_id: str, *, new_section_version: bool = False, mirror_blocks: bool = True,
        mirror_section: bool = True,
    ) -> bool:
        """Mirror the section's persisted blocks into the store. A BLOCK
        version is written only when its content changed (an untouched
        block keeps its verdict). The SECTION version is written when its
        content changed, or when ``new_section_version`` says the section
        was just (re)drafted -- a redraft that happens to produce identical
        text is still a new production built from the CURRENT sources, and
        must clear the staleness a changed source put on it. Returns
        ``False`` when there is nothing persisted to mirror.

        ``mirror_blocks``/``mirror_section`` (controller mode, I1): a repair
        executed by the controller's repair executor writes the repaired
        artifact's version itself, so the producer mirrors only the OTHER
        level -- the owning section after a block repair, the blocks after a
        section redraft -- and every change is still written exactly once."""
        path = self._sections_dir / f"{node_id}.blocks.json"
        if not path.is_file():
            return False
        try:
            output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001 -- an unreadable mirror input is reported, not fatal
            self._add_event(
                UnresolvedItem(
                    kind="check_not_executed", artifact_id=node_id, detail=f"cannot read blocks.json: {exc}",
                    family=FAMILY_ALL,
                )
            )
            return False

        for block in output.blocks:
            if block.block_id is None:
                continue
            self._block_section[block.block_id] = node_id
            if not mirror_blocks:
                continue
            content = block.model_dump_json()
            latest = self.store.latest(block.block_id)
            if latest is None or latest.content != content:
                self.store.add_version(block.block_id, ArtifactKind.BLOCK, content=content, produced_by="mirror")

        # The section's read inputs are the sources the TextAgent RECORDED
        # having read (``spec["dependency_versions_used"]``, written by
        # ``_build_dependency_context``) -- not merely ``node.dependencies``.
        # The legacy graph's own staleness rule (``find_stale_dependents``,
        # which decides what the pipeline redrafts) looks at exactly that
        # record; deriving the mirror's edges from anything else lets the two
        # disagree about whether a section is stale, and a section the store
        # calls stale but the pipeline never redrafts would stay "unverified"
        # forever. A section that read nothing from a source gets no edge to
        # it (its shared-value verdict is still invalidated by the source's
        # change through ``Evidence.input_versions``, which is independent).
        source_refs = self.section_source_refs(node_id)

        section_content = output.model_dump_json()
        latest_section = self.store.latest(node_id)
        if mirror_section and (
            latest_section is None or latest_section.content != section_content or new_section_version
        ):
            self.store.add_version(
                node_id, ArtifactKind.SECTION, content=section_content,
                read_input_versions=source_refs, produced_by="mirror",
            )
        section = self.store.latest(node_id)
        if section is not None and self.math_checks_enabled:
            # Coverage (declared vs uncovered numeric literals) for the
            # CURRENT version; a check with no constraints produces no
            # verdict, only the report.
            self.verifier.check(section.ref, [], {})
            if self.verifier.last_report is not None:
                self._coverage_by_section[node_id] = self.verifier.last_report
        return True

    def section_source_refs(self, node_id: str) -> List[ArtifactRef]:
        """The latest versions of the sections ``node_id`` recorded having
        read (``spec["dependency_versions_used"]``) -- the inputs its
        SECTION version is bound to."""
        node = self._graph.nodes.get(node_id)
        recorded = (node.spec.get("dependency_versions_used") if node is not None else None) or []
        source_refs: List[ArtifactRef] = []
        for entry in recorded:
            source = self.store.latest(str(entry.get("depends_on")))
            if source is not None and source.ref.kind == ArtifactKind.SECTION:
                source_refs.append(source.ref)
        return source_refs

    # ------------------------------------------------------------------
    # checks (all through the one ToolExecutor/MathVerifier)
    # ------------------------------------------------------------------

    def _run_check(
        self, ref: ArtifactRef, constraints: List[Constraint], context: Dict, *, family: str = FAMILY_MATH
    ) -> List[Evidence]:
        if not constraints:
            return []
        observation = self.executor.execute(CheckCall(artifact=ref, constraints=constraints, context=context))
        self._checks_executed[family] += 1
        if observation.cost is not None:
            self._check_latency_s[family] += observation.cost.latency_s
        if not observation.ok or observation.output is None:
            message = observation.error.message if observation.error is not None else "no output"
            self._events.append(
                UnresolvedItem(
                    kind="check_not_executed", artifact_id=ref.artifact_id,
                    detail=f"CheckCall was not carried out: {message}", family=family,
                )
            )
            return []
        return list(observation.output.evidence)

    def _section_blocks(self, node_id: str) -> List[ContentBlock]:
        return parse_content_blocks(_content(self.store, node_id)) or []

    def _check_section_math(self, node_id: str) -> List[Evidence]:
        """Live verdict for every declared claim of the section's blocks:
        a block whose latest version already has a live verdict is not
        re-checked ("재검증 없이 이전 PASS를 재사용하지 않는다" is about a
        verdict that is no longer live -- a live one is, by the store's
        definition, still about the latest version and its inputs)."""
        collected: List[Evidence] = []
        if not self.math_checks_enabled:
            return collected
        for block in self._section_blocks(node_id):
            if block.block_id is None:
                continue
            stored = self.store.latest(block.block_id)
            if stored is None:
                continue
            live = {e.constraint_id: e for e in self.store.live_evidence(block.block_id)}
            constraints = self.math_provider(stored.ref)
            pending = [c for c in constraints if c.constraint_id not in live]
            fresh = self._run_check(
                stored.ref, pending, self.math_provider.context_for(stored.ref)
            ) if pending else []
            by_id = {**live, **{e.constraint_id: e for e in fresh}}
            collected.extend(by_id[c.constraint_id] for c in constraints if c.constraint_id in by_id)
        return collected

    def _declared_shared_value_obligations(
        self,
    ) -> Tuple[List[CrossSectionObligation], List[CrossSectionObligation]]:
        """MATCHED must_reuse/must_be_consistent_with obligations whose
        source AND target both declared the symbol (and whose declared
        scopes agree), and -- separately -- the ones that cannot be
        compared. The second list is never treated as satisfied: the
        summary lists each one as ``shared_value_not_checked``."""
        if self.dependency_report is None:
            return [], []
        declared: List[CrossSectionObligation] = []
        without: List[CrossSectionObligation] = []
        for obligation in self.dependency_report.cross_section_obligations:
            if obligation.status != MappingStatus.MATCHED or obligation.relation not in _SHARED_VALUE_RELATIONS:
                continue
            if self.resolver(obligation).get("relevant_symbols"):
                declared.append(obligation)
            else:
                without.append(obligation)
        return declared, without

    def _check_shared_values(self) -> List[Evidence]:
        provider = self.dependency_provider
        if provider is None or not self.math_checks_enabled:
            return []
        declared, _ = self._declared_shared_value_obligations()
        wanted: Dict[str, Set[str]] = {}
        for obligation in declared:
            wanted.setdefault(obligation.matched_target_section_id or "", set()).add(
                f"{obligation.dependency_id}::{obligation.target_section_id}"
            )
        collected: List[Evidence] = []
        for target_id, constraint_ids in sorted(wanted.items()):
            stored = self.store.latest(target_id)
            if stored is None:
                continue
            live = {e.constraint_id: e for e in self.store.live_evidence(target_id)}
            constraints = [c for c in provider(stored.ref) if c.constraint_id in constraint_ids]
            pending = [c for c in constraints if c.constraint_id not in live]
            fresh = self._run_check(stored.ref, pending, provider.context_for(stored.ref)) if pending else []
            by_id = {**live, **{e.constraint_id: e for e in fresh}}
            collected.extend(by_id[c.constraint_id] for c in constraints if c.constraint_id in by_id)
        return collected

    @staticmethod
    def _obligation_key(obligation: CrossSectionObligation) -> str:
        # The same id ``DependencyConstraintProvider`` gives the constraint.
        return f"{obligation.dependency_id}::{obligation.target_section_id}"

    def _reference_obligations(self, target_id: Optional[str] = None) -> List[CrossSectionObligation]:
        """MATCHED must_reference/must_precede obligations, optionally only
        those whose matched target is ``target_id``."""
        if self.dependency_report is None:
            return []
        return [
            o for o in self.dependency_report.cross_section_obligations
            if o.status == MappingStatus.MATCHED and o.relation in _REFERENCE_RELATIONS
            and (target_id is None or o.matched_target_section_id == target_id)
        ]

    def _check_section_dependencies(self, node_id: str) -> List[Evidence]:
        """Live verdict for every must_reference/must_precede obligation
        whose target is ``node_id``, through the same provider/executor/
        checker the controller mode uses. A verdict that is still live (the
        target and its source are at the versions it was checked against) is
        not re-checked; one that is not live is."""
        provider = self.dependency_provider
        if not self.dependency_checks_enabled or provider is None:
            return []
        wanted = {self._obligation_key(o) for o in self._reference_obligations(node_id)}
        stored = self.store.latest(node_id)
        if not wanted or stored is None:
            return []
        live = {e.constraint_id: e for e in self.store.live_evidence(node_id)}
        constraints = [c for c in provider(stored.ref) if c.constraint_id in wanted]
        pending = [c for c in constraints if c.constraint_id not in live]
        fresh = (
            self._run_check(stored.ref, pending, provider.context_for(stored.ref), family=FAMILY_DEPENDENCY)
            if pending else []
        )
        by_id = {**live, **{e.constraint_id: e for e in fresh}}
        return [by_id[c.constraint_id] for c in constraints if c.constraint_id in by_id]

    def _verify_and_repair_dependencies(self, node_id: str, *, repair: bool = True) -> bool:
        """Check the section's reference/order obligations; route each
        must_reference FAIL to one target block (``route_reference_failure``)
        and re-check the latest version, bounded per block by
        ``max_repair_rounds``. Returns True if a repair changed the
        section."""
        if not self.dependency_checks_enabled:
            return False
        obligations = {self._obligation_key(o): o for o in self._reference_obligations(node_id)}

        def route_for(item: Evidence) -> Optional[RepairRoute]:
            obligation = obligations[item.constraint_id]
            source = self._graph.nodes.get(obligation.matched_source_section_id or "")
            return route_reference_failure(
                item, obligation, self.store, source_title=source.title if source is not None else ""
            )

        changed = False
        for round_index in range(self._max_repair_rounds + 1):
            evidence = self._check_section_dependencies(node_id)
            failing = [e for e in evidence if e.outcome == CheckOutcome.FAIL and e.constraint_id in obligations]
            if repair and failing and round_index == self._max_repair_rounds:
                for item in failing:
                    self._note_if_budget_spent(route_for(item))
            if not repair or not failing or round_index == self._max_repair_rounds:
                break
            attempted = False
            seen_blocks: Set[str] = set()
            for item in failing:
                route = route_for(item)
                if route is None or route.block_id in seen_blocks:
                    continue
                seen_blocks.add(route.block_id)
                result = self._apply_route(route)
                attempted |= result != "skipped"
                changed |= result == "repaired"
            if not attempted:
                break
        return changed

    # ------------------------------------------------------------------
    # repair
    # ------------------------------------------------------------------

    def _note_if_budget_spent(self, route: Optional[RepairRoute]) -> None:
        """A repair loop that ends on its round limit with a FAIL still
        standing records WHY it stopped -- the same ``repair_budget_
        exhausted`` event a skipped attempt would. Without it the FAIL is
        still listed, but nothing says that repair stopped because the budget
        ran out (as opposed to there being no place to repair)."""
        if route is None:
            return
        if self._repairs_per_block.get(_budget_key(route), 0) >= self._max_repair_rounds:
            self._add_event(
                UnresolvedItem(
                    kind="repair_budget_exhausted", artifact_id=route.block_id, constraint_id=route.constraint_id,
                    detail=(
                        f"{self._max_repair_rounds} {route.family} repair round(s) already spent on this "
                        + (f"claim ({route.claim_id})" if _claim_level(route) else "block")
                    ),
                    family=route.family,
                )
            )

    def _add_event(self, item: UnresolvedItem) -> None:
        """Append unless an identical event is already recorded (a skipped
        repair is re-attempted on every pass of a loop; one record, not one
        per pass)."""
        if not any(
            e.kind == item.kind and e.artifact_id == item.artifact_id and e.detail == item.detail
            for e in self._events
        ):
            self._events.append(item)

    def _apply_route(self, route: RepairRoute) -> str:
        """``"repaired"``, ``"failed"`` (attempted, nothing changed) or
        ``"skipped"`` (not attempted: this block's repair budget is spent).
        The distinction matters to the callers' loops: a FAILED repair is a
        spent attempt, not a reason to stop trying while budget remains, and
        a SKIPPED one is the only reason to stop.

        Legacy mode: the repair itself (``carry_out_route``), then the
        mirror of the changed section and the redraft of its dependents --
        the two follow-ups the controller mode leaves to the controller."""
        result = self.carry_out_route(route)
        if result == "repaired":
            self.sync_section(route.section_id, new_section_version=True)
            self._redraft_and_reverify_dependents(route.section_id)
        return result

    def carry_out_route(self, route: RepairRoute) -> str:
        """The repair a route names, through the TextAgent call both modes
        share (claim-level ``repair_claim`` for a declared-calculation FAIL
        -- a re-declaration in extract mode --, ``regenerate_blocks`` with
        the route's error code otherwise), with the per-(family, block)
        repair budget, the counters, and the unresolved events. Writes
        nothing to the store: the legacy path mirrors afterwards, the
        controller mode's producer and repair executor do. Same return
        values as ``_apply_route``."""
        key = _budget_key(route)
        if self._repairs_per_block.get(key, 0) >= self._max_repair_rounds:
            self._note_if_budget_spent(route)
            return "skipped"
        self._repairs_per_block[key] = self._repairs_per_block.get(key, 0) + 1
        self._repairs_attempted[route.family] += 1

        node = self._graph.nodes.get(route.section_id)
        if node is None:
            return "failed"
        previous_status, previous_content = node.status, node.content
        self._log(
            f"{route.family} repair ({route.direction}): section '{route.section_id}' block '{route.block_id}' "
            f"-- {route.reason}"
        )
        # A declared-calculation FAIL is repaired at claim level (user
        # decision 2026-11-26): only that claim's declaration and the numbers
        # at its anchors change, never the rest of the block.
        claim_level = _claim_level(route)
        try:
            if claim_level:
                output = self._text_agent.repair_claim(
                    route.section_id, route.block_id, route.claim_id, route.feedback, self._graph,
                    self._request_id, output_dir=self._output_dir, event_logger=self._event_logger,
                    usage_sink=self._usage_sink,
                )
            else:
                output = self._text_agent.regenerate_blocks(
                    route.section_id, route.block_id, route.feedback, self._graph, self._request_id,
                    output_dir=self._output_dir, event_logger=self._event_logger,
                    usage_sink=self._usage_sink, error_code=route.error_code,
                )
        except Exception as exc:  # noqa: BLE001
            output = None
            failure = f"{type(exc).__name__}: {exc}"
        else:
            failure = "repair_claim refused every proposed claim" if claim_level else "regenerate_blocks exhausted its attempts"

        if output is None:
            # regenerate_blocks marks the node ERROR on exhaustion but
            # leaves the last GOOD blocks.json untouched on disk. A failed
            # math repair must not turn a drafted section into an
            # unfinished node that aborts the whole run, so the previous
            # state is restored and the failure is reported as unresolved.
            self._graph.update_node_status(route.section_id, previous_status, content=previous_content)
            self._add_event(
                UnresolvedItem(
                    kind="repair_not_carried_out", artifact_id=route.block_id,
                    constraint_id=route.constraint_id, detail=f"{route.direction} repair failed: {failure}",
                    family=route.family,
                )
            )
            return "failed"

        self._repairs_applied[route.family] += 1
        self._applied_repairs.append(
            (route.family, route.checked_artifact_id, route.constraint_id, len(self.store.log.evidence))
        )
        if route.direction == "upstream":
            self._repairs_upstream += 1
        return "repaired"

    # ------------------------------------------------------------------
    # controller mode (I1): the controller decides what to check and repair,
    # the runtime supplies the same constraint set, routing and repair
    # execution the legacy path uses
    # ------------------------------------------------------------------

    def checked_constraints(self, ref: ArtifactRef) -> List[Constraint]:
        """Exactly the constraints the legacy path checks for ``ref``: a
        BLOCK's declared calculations (math family on); a SECTION's
        must_reference/must_precede obligations (dependency family on) and
        its must_reuse/must_be_consistent_with obligations whose two sides
        declared the value (math family on). Undeclared shared-value
        obligations are not checked in either mode (the summary lists or
        inherits them)."""
        if ref.kind == ArtifactKind.BLOCK:
            return list(self.math_provider(ref)) if self.math_checks_enabled else []
        if ref.kind != ArtifactKind.SECTION or self.dependency_provider is None:
            return []
        wanted: Set[str] = set()
        if self.dependency_checks_enabled:
            wanted |= {self._obligation_key(o) for o in self._reference_obligations(ref.artifact_id)}
        if self.math_checks_enabled:
            declared, _ = self._declared_shared_value_obligations()
            wanted |= {
                self._obligation_key(o) for o in declared if o.matched_target_section_id == ref.artifact_id
            }
        return [c for c in self.dependency_provider(ref) if c.constraint_id in wanted]

    def checked_context(self, ref: ArtifactRef) -> Dict[str, Any]:
        if ref.kind == ArtifactKind.BLOCK:
            return self.math_provider.context_for(ref)
        if ref.kind == ArtifactKind.SECTION and self.dependency_provider is not None:
            return self.dependency_provider.context_for(ref)
        return {}

    def constraint_family(self, constraint_id: str) -> str:
        """``math`` for a declared calculation or a shared-value obligation,
        ``dependency`` for a reference/order obligation -- the family whose
        counters and summary a check belongs to, in both modes."""
        if parse_math_constraint_id(constraint_id) is not None:
            return FAMILY_MATH
        if constraint_id in {self._obligation_key(o) for o in self._reference_obligations()}:
            return FAMILY_DEPENDENCY
        return FAMILY_MATH

    def route_for(self, evidence: Evidence) -> Optional[RepairRoute]:
        """The legacy routing for one live verdict, or ``None`` when it is
        not actionable (PASS, a plain UNKNOWN, a must_precede FAIL, or no
        block the router can name)."""
        reference = {self._obligation_key(o): o for o in self._reference_obligations()}
        obligation = reference.get(evidence.constraint_id)
        if obligation is not None:
            source = self._graph.nodes.get(obligation.matched_source_section_id or "")
            return route_reference_failure(
                evidence, obligation, self.store, source_title=source.title if source is not None else ""
            )
        actionable = evidence.outcome == CheckOutcome.FAIL or (
            evidence.outcome == CheckOutcome.UNKNOWN and any(f.role == "source_ambiguity" for f in evidence.findings)
        )
        return route_failure(evidence, self.store, self._block_section) if actionable else None

    def repair_budget_left(self, route: RepairRoute) -> bool:
        return self._repairs_per_block.get(_budget_key(route), 0) < self._max_repair_rounds

    def repairs_spent(self, route: RepairRoute) -> int:
        """Repairs already spent on this route's (family, block[, claim])."""
        return self._repairs_per_block.get(_budget_key(route), 0)

    @property
    def max_repair_rounds(self) -> int:
        return self._max_repair_rounds

    def note_repair_budget_spent(self, route: RepairRoute) -> None:
        self._note_if_budget_spent(route)

    def block_content(self, block_id: str) -> Optional[str]:
        """The block's persisted content, serialized exactly as the mirror
        stores it."""
        section_id = self._block_section.get(block_id)
        if section_id is None:
            return None
        path = self._sections_dir / f"{section_id}.blocks.json"
        try:
            output = TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        block = next((b for b in output.blocks if b.block_id == block_id), None)
        return block.model_dump_json() if block is not None else None

    def section_content(self, section_id: str) -> Optional[str]:
        path = self._sections_dir / f"{section_id}.blocks.json"
        try:
            return TextAgentOutput.model_validate_json(path.read_text(encoding="utf-8")).model_dump_json()
        except Exception:  # noqa: BLE001
            return None

    def redraft_section(self, section_id: str) -> bool:
        """Redraft a section whose source changed after it was drafted (the
        controller's counterpart of the legacy ``redraft_dependents``).
        A failed redraft keeps the previous drafted state and is reported
        unresolved, exactly like a failed repair."""
        node = self._graph.nodes.get(section_id)
        if node is None:
            return False
        previous_status, previous_content = node.status, node.content
        try:
            output = self._text_agent.process_node(
                section_id, self._graph, self._request_id, output_dir=self._output_dir,
                event_logger=self._event_logger, usage_sink=self._usage_sink,
            )
        except Exception as exc:  # noqa: BLE001
            output, failure = None, f"{type(exc).__name__}: {exc}"
        else:
            failure = "process_node exhausted its attempts"
        if output is None:
            self._graph.update_node_status(section_id, previous_status, content=previous_content)
            self._add_event(
                UnresolvedItem(
                    kind="repair_not_carried_out", artifact_id=section_id,
                    detail=f"redraft after a source change failed: {failure}", family=FAMILY_ALL,
                )
            )
            return False
        return True

    def absorb_tool_log(self, start: int) -> None:
        """Count the CHECK calls logged since ``start`` (the controller's
        own, and its repair executor's cascade re-checks) into the same
        per-family counters the legacy path keeps in ``_run_check``: one
        ledger, one definition of "a check was executed". A call whose
        constraints span both families counts once in each."""
        for entry in self.store.log.tool_calls[start:]:
            call = entry.call
            if not isinstance(call, CheckCall) or not call.constraints:
                continue
            families = {self.constraint_family(c.constraint_id) for c in call.constraints}
            for family in families:
                if not entry.observation.ok:
                    self._events.append(
                        UnresolvedItem(
                            kind="check_not_executed", artifact_id=call.artifact.artifact_id,
                            detail="CheckCall was not carried out: "
                            + (entry.observation.error.message if entry.observation.error else "no output"),
                            family=family,
                        )
                    )
                    continue
                self._checks_executed[family] += 1
                if entry.observation.cost is not None:
                    self._check_latency_s[family] += entry.observation.cost.latency_s

    def _repairs_succeeded(self, family: str) -> int:
        """Applied repairs of ``family`` whose NEXT verdict on the
        triggering constraint (same artifact, first evidence logged after
        the repair) is PASS. A repair after which that constraint was never
        decided again, or decided FAIL/UNKNOWN, did not succeed -- even if a
        later repair of the same constraint did (that one counts itself)."""
        log = self.store.log.evidence
        succeeded = 0
        for repair_family, artifact_id, constraint_id, start in self._applied_repairs:
            if repair_family != family or artifact_id is None or constraint_id is None:
                continue
            following = next(
                (e for e in log[start:] if e.constraint_id == constraint_id and e.checked_artifact.artifact_id == artifact_id),
                None,
            )
            if following is not None and following.outcome == CheckOutcome.PASS:
                succeeded += 1
        return succeeded

    def _redraft_and_reverify_dependents(self, changed_section: str) -> None:
        """Sections already drafted from ``changed_section``'s old content
        are redrafted by the pipeline's own stale-dependent logic, then
        mirrored and verified themselves. A no-op during first drafting
        (nothing is drafted from it yet)."""
        if self._redraft_dependents is None:
            return
        settled, redrafted = self._redraft_dependents(changed_section)
        if not settled:
            self._add_event(
                UnresolvedItem(
                    kind="repair_not_carried_out", artifact_id=changed_section,
                    detail="dependents drafted from the old content could not all be redrafted",
                    family=FAMILY_ALL,
                )
            )
        for dependent in redrafted:
            self.sync_section(dependent, new_section_version=True)
            self.verify_and_repair_section(dependent, _mirrored=True)

    # ------------------------------------------------------------------
    # phases
    # ------------------------------------------------------------------

    def verify_and_repair_section(self, node_id: str, *, _mirrored: bool = False) -> bool:
        """Local check right after drafting: the section's declared
        calculations (math family), then its must_reference/must_precede
        obligations (dependency family). Either family's repair regenerates
        a block, which can undo the other's work (a math patch can drop a
        citation; a citation patch rewrites a block that may hold a claim),
        so after a dependency repair the math check runs again, and after
        that math pass changed something the dependency check runs again --
        bounded by two extra passes and by each family's per-block budget.
        Returns True if a repair changed the section."""
        if not _mirrored and not self.sync_section(node_id, new_section_version=True):
            return False
        changed = self._verify_and_repair_math(node_id)
        for _ in range(2):
            if not self._verify_and_repair_dependencies(node_id):
                break
            changed = True
            if not self._verify_and_repair_math(node_id):
                break
        return changed

    #: safety cap on check-and-repair rounds per section; the real bound is
    #: the per-(block | claim) repair budget, which every attempt spends
    _MAX_SECTION_REPAIR_ROUNDS = 50

    def _verify_and_repair_math(self, node_id: str) -> bool:
        """Check the section, repair one failing route per block, check again
        -- until nothing fails or no failing route has budget left. Since
        2026-12-02 a claim-level recheck is budgeted per claim, so a block
        with several failing calculations gets a recheck for each (before,
        the loop stopped after ``max_repair_rounds`` rounds per section)."""
        changed = False
        for _ in range(self._MAX_SECTION_REPAIR_ROUNDS):
            evidence = self._check_section_math(node_id)
            failing = [e for e in evidence if e.outcome == CheckOutcome.FAIL]
            if not failing:
                break
            seen_blocks: Set[str] = set()
            attempted = False
            for item in failing:
                route = route_failure(item, self.store, self._block_section)
                if route is None or route.block_id in seen_blocks or not self.repair_budget_left(route):
                    continue
                seen_blocks.add(route.block_id)
                result = self._apply_route(route)
                attempted |= result != "skipped"
                changed |= result == "repaired"
            if not attempted:
                for item in failing:
                    self._note_if_budget_spent(route_failure(item, self.store, self._block_section))
                break
        return changed

    def record_internal_error(self, label: str, exc: BaseException) -> None:
        """A step of this runtime itself failed (a bug, not a verdict). It
        is listed as unresolved so the summary cannot read as verified over
        a step that did not run."""
        self._events.append(
            UnresolvedItem(
                kind="check_not_executed", artifact_id=label,
                detail=f"internal error in '{label}': {type(exc).__name__}: {exc}", family=FAMILY_ALL,
            )
        )

    def finalize(self, *, repair: bool = True) -> MathVerificationSummary:
        """Final consistency check + closing sweep, then the summary.
        ``repair=False`` re-verifies and reports only -- used after the
        document is already assembled, when a change would desync the PDF
        from the verified content."""
        for node in self._graph.nodes.values():
            if node.type in (NodeType.SECTION, NodeType.SUBSECTION) and node.status == NodeStatus.DRAFTED:
                if self.store.latest(node.id) is None:
                    self.sync_section(node.id)

        for round_index in range(self._max_repair_rounds + 1):
            evidence = self._check_shared_values()
            actionable = [
                e for e in evidence
                if e.outcome == CheckOutcome.FAIL
                or (e.outcome == CheckOutcome.UNKNOWN and any(f.role == "source_ambiguity" for f in e.findings))
            ]
            if repair and actionable and round_index == self._max_repair_rounds:
                for item in actionable:
                    self._note_if_budget_spent(route_failure(item, self.store, self._block_section))
            if not repair or not actionable or round_index == self._max_repair_rounds:
                break
            attempted = False
            handled: Set[Tuple[str, str]] = set()
            for item in actionable:
                route = route_failure(item, self.store, self._block_section)
                if route is None or (route.section_id, route.block_id) in handled:
                    continue
                handled.add((route.section_id, route.block_id))
                result = self._apply_route(route)
                attempted |= result != "skipped"
                if result == "repaired":
                    self.verify_and_repair_section(route.section_id, _mirrored=True)
            if not attempted:
                break

        # Dependency family, document-wide. Needed here and not only in the
        # local phase: a forward reference's source did not exist when its
        # target was drafted (the verdict was UNKNOWN/missing source, and
        # stops being live the moment the source is stored), and an upstream
        # repair above gives a source a new version, which un-lives every
        # verdict bound to the old one. Only sections with a reference/order
        # obligation are visited; a citation repair also re-runs that
        # section's math (``verify_and_repair_section``).
        targets = sorted({o.matched_target_section_id for o in self._reference_obligations() if o.matched_target_section_id})
        for target_id in targets:
            if self.store.latest(target_id) is None:
                continue
            if repair:
                self.verify_and_repair_section(target_id, _mirrored=True)
            else:
                self._check_section_dependencies(target_id)

        # Closing sweep: any latest version still without a live verdict.
        for node in self._graph.nodes.values():
            if node.type in (NodeType.SECTION, NodeType.SUBSECTION) and self.store.latest(node.id) is not None:
                self._check_section_math(node.id)
                self._check_section_dependencies(node.id)
        self._check_shared_values()
        return self.summary()

    # ------------------------------------------------------------------
    # report
    # ------------------------------------------------------------------

    def summary(self) -> MathVerificationSummary:
        """Built only from LIVE verdicts about the LATEST versions. With the
        math family off this is an empty ``enabled=False`` record -- no
        counts that would read as a (failed) result."""
        if not self.math_checks_enabled:
            return MathVerificationSummary(enabled=False)
        out = MathVerificationSummary(
            enabled=self.math_checks_enabled,
            repairs_attempted=self._repairs_attempted[FAMILY_MATH],
            repairs_succeeded=self._repairs_succeeded(FAMILY_MATH),
            repairs_applied=self._repairs_applied[FAMILY_MATH],
            repairs_routed_upstream=self._repairs_upstream,
            checks_executed=self._checks_executed[FAMILY_MATH],
            check_latency_s_total=self._check_latency_s[FAMILY_MATH],
            declaration_conflicts=dict(self.resolver.conflicts),
        )
        # History vs. state. ``_events`` is a log of things that went wrong
        # along the way. A failed or exhausted REPAIR is only still a
        # problem while the block it was about is still not PASS -- a
        # first attempt that failed and a second that fixed it must not
        # leave the run permanently "unverified". Failures of the checking
        # machinery itself (``check_not_executed``: a CheckCall that was not
        # carried out, an unreadable blocks.json, an internal error) are
        # sticky on purpose: a step that did not run may have hidden
        # anything, and the summary must not read as verified over it.
        unresolved: List[UnresolvedItem] = []
        events = [e for e in self._events if e.family in (FAMILY_MATH, FAMILY_ALL)]
        sticky_events = [e for e in events if e.kind not in _STATE_BOUND_EVENT_KINDS]
        state_bound_events = [e for e in events if e.kind in _STATE_BOUND_EVENT_KINDS]
        unresolved.extend(sticky_events)
        not_pass_artifacts: Set[str] = set()
        section_blocks: Dict[str, Set[str]] = {}
        section_pass: Dict[str, int] = {}

        for node_id, report in self._coverage_by_section.items():
            out.uncovered_numeric_literals += report.uncovered_literal_count
            out.blocks_without_declared_claims += len(report.blocks_without_declared_claims)

        for node in self._graph.nodes.values():
            if node.type not in (NodeType.SECTION, NodeType.SUBSECTION):
                continue
            for block in self._section_blocks(node.id):
                if block.block_id is None:
                    continue
                section_blocks.setdefault(node.id, set()).add(block.block_id)
                dropped = block.metadata.get("math_claims_dropped") if isinstance(block.metadata, dict) else None
                if dropped:
                    out.blocks_with_dropped_claims += 1
                    out.claims_dropped += len(dropped.get("claims") or [])
                    out.claims_out_of_scope += len(dropped.get("claims") or [])
                    # user decision 2026-12-02: out of scope, not unresolved
                    out.out_of_scope.append(
                        OutOfScopeItem(
                            kind="claims_not_checkable", artifact_id=block.block_id,
                            detail=(
                                "calculations named for this block could not be anchored as numeric claims and "
                                f"were not checked ({dropped.get('reason', '')[:300]})"
                            ),
                        )
                    )
                metadata = block.metadata if isinstance(block.metadata, dict) else {}
                for entry in metadata.get("math_claims_out_of_scope") or []:
                    out.claims_out_of_scope += 1
                    claim_id = (entry.get("claim") or {}).get("claim_id") if isinstance(entry, dict) else None
                    out.out_of_scope.append(
                        OutOfScopeItem(
                            kind="claim_out_of_scope", artifact_id=block.block_id,
                            constraint_id=math_constraint_id(block.block_id, block.block_id, claim_id) if claim_id else None,
                            detail=str((entry or {}).get("reason", ""))[:300],
                        )
                    )
                for entry in metadata.get("math_rechecks") or []:
                    outcome = str((entry or {}).get("outcome", "")) if isinstance(entry, dict) else ""
                    if outcome:
                        out.claim_recheck_outcomes[outcome] = out.claim_recheck_outcomes.get(outcome, 0) + 1
                extraction = block.metadata.get("math_extraction") if isinstance(block.metadata, dict) else None
                if isinstance(extraction, dict) and extraction.get("status") == "failed":
                    out.blocks_extraction_failed += 1
                    unresolved.append(
                        UnresolvedItem(
                            kind="math_extraction_failed", artifact_id=block.block_id,
                            detail=(
                                "the calculation extractor gave no usable answer for this block, so whether it "
                                f"states any calculation is unknown ({str(extraction.get('reason', ''))[:300]})"
                            ),
                        )
                    )
                stored = self.store.latest(block.block_id)
                live = {e.constraint_id: e for e in self.store.live_evidence(block.block_id)} if stored else {}
                for claim in block.math_claims:
                    out.claims_declared += 1
                    cid = math_constraint_id(block.block_id, block.block_id, claim.claim_id)
                    item = live.get(cid)
                    if item is None:
                        out.claims_unknown += 1
                        not_pass_artifacts.add(block.block_id)
                        unresolved.append(
                            UnresolvedItem(
                                kind="latest_version_unverified", artifact_id=block.block_id, constraint_id=cid,
                                detail="no live verdict for the latest version of this block's claim",
                            )
                        )
                    elif item.outcome == CheckOutcome.PASS:
                        out.claims_pass += 1
                        section_pass[node.id] = section_pass.get(node.id, 0) + 1
                    elif item.outcome == CheckOutcome.FAIL:
                        out.claims_fail += 1
                        not_pass_artifacts.add(block.block_id)
                        unresolved.append(
                            UnresolvedItem(kind="math_fail", artifact_id=block.block_id, constraint_id=cid, detail=item.detail)
                        )
                    else:
                        out.claims_unknown += 1
                        not_pass_artifacts.add(block.block_id)
                        unresolved.append(
                            UnresolvedItem(kind="math_unknown", artifact_id=block.block_id, constraint_id=cid, detail=item.detail)
                        )

        declared, without = self._declared_shared_value_obligations()
        out.shared_value_obligations_without_declarations = len(without)
        out.declarations_not_compared = {k: dict(v) for k, v in self.resolver.not_compared.items()}
        # User decision 2026-11-27: a must_reuse obligation nobody declared a
        # value for takes the verification state of the material it reuses
        # (see _settle_reused_sources). One with a declaration conflict or a
        # not-compared declaration keeps its own reason below.
        inherit: List[CrossSectionObligation] = []
        for obligation in without:
            key = f"{obligation.dependency_id}::{obligation.target_section_id}"
            if (
                obligation.relation == DependencyRelation.MUST_REUSE
                and key not in self.resolver.not_compared
                and key not in self.resolver.conflicts
            ):
                inherit.append(obligation)
                continue
            left_out = self.resolver.not_compared.get(key)
            conflict = self.resolver.conflicts.get(key)
            artifact_id = obligation.matched_target_section_id or obligation.target_section_id
            if conflict and not left_out:
                # the sections DID declare the shared value, but inconsistently
                # (scope/unit/assumptions disagree): an open problem in scope
                unresolved.append(
                    UnresolvedItem(
                        kind="shared_value_declaration_conflict", artifact_id=artifact_id, constraint_id=key,
                        detail=f"{obligation.relation.value} obligation was not compared: {conflict}",
                    )
                )
                continue
            reason = (
                "; ".join(f"{symbol}: {why}" for symbol, why in sorted(left_out.items())) if left_out
                else "the source did not declare (role=define) and the target did not declare (role=use) a shared value"
            )
            # user decision 2026-12-02: no comparable numeric declaration =
            # out of the math verifier's scope, not unresolved
            out.out_of_scope.append(
                OutOfScopeItem(
                    kind="shared_value_not_checked", artifact_id=artifact_id, constraint_id=key,
                    detail=(
                        f"{obligation.relation.value} obligation was not checked: {reason}. "
                        "A reused definition or other non-numeric content is not verified by the math "
                        "verifier at all."
                    ),
                )
            )
        for obligation in declared:
            out.shared_value_obligations_checked += 1
            target_id = obligation.matched_target_section_id or ""
            cid = f"{obligation.dependency_id}::{obligation.target_section_id}"
            item = next((e for e in self.store.live_evidence(target_id) if e.constraint_id == cid), None)
            if item is None:
                out.shared_value_unknown += 1
                unresolved.append(
                    UnresolvedItem(
                        kind="latest_version_unverified", artifact_id=target_id, constraint_id=cid,
                        detail="no live shared-value verdict for the latest version of this section",
                    )
                )
            elif item.outcome == CheckOutcome.PASS:
                out.shared_value_pass += 1
            elif item.outcome == CheckOutcome.FAIL:
                out.shared_value_fail += 1
                unresolved.append(
                    UnresolvedItem(kind="shared_value_fail", artifact_id=target_id, constraint_id=cid, detail=item.detail)
                )
            else:
                out.shared_value_unknown += 1
                unresolved.append(
                    UnresolvedItem(kind="shared_value_unknown", artifact_id=target_id, constraint_id=cid, detail=item.detail)
                )

        # A state-bound repair event is kept only if its block is still not PASS.
        unresolved.extend(e for e in state_bound_events if e.artifact_id in not_pass_artifacts)
        self._settle_reused_sources(out, inherit, unresolved, section_blocks, section_pass)
        out.unresolved = unresolved
        decided = out.claims_pass + out.claims_fail + out.shared_value_pass + out.shared_value_fail
        out.verified = not unresolved and decided > 0
        out.status = "unresolved" if unresolved else ("verified" if out.verified else "nothing_checked")
        return out

    def _settle_reused_sources(
        self,
        out: MathVerificationSummary,
        obligations: List[CrossSectionObligation],
        unresolved: List[UnresolvedItem],
        section_blocks: Dict[str, Set[str]],
        section_pass: Dict[str, int],
    ) -> None:
        """User decision 2026-11-27: the reusing side of a ``must_reuse``
        obligation carries the verification state of the section it reuses.

        A source section is verified when, at its latest version, at least
        one of its declared calculations PASSed and nothing unresolved is
        about it or its blocks (a FAIL/UNKNOWN claim, dropped declarations,
        a failed repair, a check not executed, ...) -- and, if it reuses
        another section itself, that reuse is verified too (a cycle is not).
        Then the obligation is listed in ``reuse_inherited`` and is not
        unresolved; when something about the source is unresolved it is
        unresolved as ``reuse_source_unverified`` with the reasons; when the
        source has no PASS but nothing unresolved either (non-numeric
        material) it is out of scope as ``reuse_not_numeric`` (2026-12-02). Computed from the live state at summary
        time, so a source repaired later is reflected on the next summary.

        What this does NOT establish: that the target actually reuses the
        material. No verifier reads the target for that; it is the human
        evaluation's question. ``reuse_inherited`` says "the reused material
        is verified", never "the reuse was checked"."""
        targeting: Dict[str, List[CrossSectionObligation]] = {}
        for obligation in obligations:
            targeting.setdefault(obligation.matched_target_section_id or "", []).append(obligation)
        memo: Dict[str, List[str]] = {}
        base = list(unresolved)  # not the reuse items appended below: those are handled via `targeting`

        def reasons_against(section_id: str, visiting: Tuple[str, ...]) -> List[str]:
            if section_id in memo:
                return memo[section_id]
            if section_id in visiting:
                return [f"its reuse chain is circular ({' -> '.join(visiting + (section_id,))})"]
            # Only BLOCKING reasons (2026-12-02): a source with nothing numeric
            # that passed but nothing open either is out of scope below, and
            # does not block a section that reuses it in turn.
            reasons: List[str] = []
            scope = {section_id} | section_blocks.get(section_id, set())
            kinds = sorted({item.kind for item in base if item.artifact_id in scope})
            if kinds:
                reasons.append(f"{section_id!r} has unresolved items ({', '.join(kinds)})")
            for upstream in targeting.get(section_id, []):
                source = upstream.matched_source_section_id or ""
                upstream_reasons = reasons_against(source, visiting + (section_id,))
                if upstream_reasons:
                    reasons.append(
                        f"{section_id!r} reuses {source!r}, which is not verified ({'; '.join(upstream_reasons)})"
                    )
            memo[section_id] = reasons
            return reasons

        for obligation in obligations:
            source = obligation.matched_source_section_id or ""
            target = obligation.matched_target_section_id or obligation.target_section_id
            key = f"{obligation.dependency_id}::{obligation.target_section_id}"
            reasons = reasons_against(source, ())
            if reasons:
                unresolved.append(
                    UnresolvedItem(
                        kind="reuse_source_unverified", artifact_id=target, constraint_id=key,
                        detail=(
                            f"must_reuse of {source!r} takes the source's verification state, and the source is "
                            "not verified: " + "; ".join(reasons)
                        ),
                    )
                )
            elif not section_pass.get(source):
                # user decision 2026-12-02: nothing numeric to inherit and
                # nothing open -- out of scope, not unresolved
                out.out_of_scope.append(
                    OutOfScopeItem(
                        kind="reuse_not_numeric", artifact_id=target, constraint_id=key,
                        detail=(
                            f"must_reuse of {source!r}: no declared calculation in the source was checked and "
                            "passed, and nothing about it is unresolved -- the reused material is not numeric "
                            "and is not verified by the math verifier"
                        ),
                    )
                )
            else:
                out.reuse_inherited.append(
                    ReuseInheritance(
                        constraint_id=key, target_section_id=target, source_section_id=source,
                        source_claims_pass=section_pass.get(source, 0),
                    )
                )

    def dependency_summary(self) -> DependencyVerificationSummary:
        """Fix C / C4-C5. Built only from LIVE verdicts about the LATEST
        target versions, like ``summary()``. Every obligation of the mapping
        report is accounted for exactly once across the two summaries:
        reference/order here, shared-value relations in ``summary()`` (or
        here as ``shared_value_not_checked`` when the math family is off),
        unmapped ones of any relation here."""
        if not self.dependency_checks_enabled:
            return DependencyVerificationSummary(enabled=False)
        out = DependencyVerificationSummary(
            repairs_attempted=self._repairs_attempted[FAMILY_DEPENDENCY],
            repairs_succeeded=self._repairs_succeeded(FAMILY_DEPENDENCY),
            repairs_applied=self._repairs_applied[FAMILY_DEPENDENCY],
            checks_executed=self._checks_executed[FAMILY_DEPENDENCY],
            check_latency_s_total=self._check_latency_s[FAMILY_DEPENDENCY],
        )
        events = [e for e in self._events if e.family in (FAMILY_DEPENDENCY, FAMILY_ALL)]
        unresolved: List[UnresolvedItem] = [e for e in events if e.kind not in _STATE_BOUND_EVENT_KINDS]
        state_bound_events = [e for e in events if e.kind in _STATE_BOUND_EVENT_KINDS]
        not_pass: Set[str] = set()

        obligations = self.dependency_report.cross_section_obligations if self.dependency_report is not None else []
        out.obligations_total = len(obligations)
        for obligation in obligations:
            key = self._obligation_key(obligation)
            target_id = obligation.matched_target_section_id or obligation.target_section_id
            if obligation.status != MappingStatus.MATCHED:
                out.unmapped_obligations += 1
                unresolved.append(
                    UnresolvedItem(
                        kind="dependency_unmapped", artifact_id=target_id, constraint_id=key,
                        detail=(
                            f"{obligation.relation.value} obligation was not checked: mapping status "
                            f"{obligation.status.value} ({obligation.reason or 'no reason recorded'})"
                        ),
                        family=FAMILY_DEPENDENCY,
                    )
                )
                continue
            if obligation.relation in _SHARED_VALUE_RELATIONS:
                if self.math_checks_enabled:
                    out.shared_value_obligations_in_math_summary += 1
                else:
                    unresolved.append(
                        UnresolvedItem(
                            kind="shared_value_not_checked", artifact_id=target_id, constraint_id=key,
                            detail=(
                                f"{obligation.relation.value} obligation was not checked: the math verifier, "
                                "which runs this check, is disabled for this run"
                            ),
                            family=FAMILY_DEPENDENCY,
                        )
                    )
                continue

            is_reference = obligation.relation == DependencyRelation.MUST_REFERENCE
            prefix = "reference" if is_reference else "order"
            setattr(out, f"{prefix}_obligations", getattr(out, f"{prefix}_obligations") + 1)
            stored = self.store.latest(target_id)
            item = (
                next((e for e in self.store.live_evidence(target_id) if e.constraint_id == key), None)
                if stored is not None else None
            )
            if item is not None and item.outcome == CheckOutcome.PASS:
                setattr(out, f"{prefix}_pass", getattr(out, f"{prefix}_pass") + 1)
                continue
            not_pass.add(key)
            if item is None:
                setattr(out, f"{prefix}_unknown", getattr(out, f"{prefix}_unknown") + 1)
                unresolved.append(
                    UnresolvedItem(
                        kind="latest_version_unverified", artifact_id=target_id, constraint_id=key,
                        detail=f"no live {obligation.relation.value} verdict for the latest version of this section",
                        family=FAMILY_DEPENDENCY,
                    )
                )
            elif item.outcome == CheckOutcome.FAIL:
                setattr(out, f"{prefix}_fail", getattr(out, f"{prefix}_fail") + 1)
                detail = item.detail
                if not is_reference:
                    detail += (
                        " Not repaired: the order is the blueprint's section order, which no block patch changes, "
                        "and this pipeline has no replan step."
                    )
                unresolved.append(
                    UnresolvedItem(
                        kind=f"{prefix}_fail", artifact_id=target_id, constraint_id=key, detail=detail,
                        family=FAMILY_DEPENDENCY,
                    )
                )
            else:
                setattr(out, f"{prefix}_unknown", getattr(out, f"{prefix}_unknown") + 1)
                unresolved.append(
                    UnresolvedItem(
                        kind=f"{prefix}_unknown", artifact_id=target_id, constraint_id=key, detail=item.detail,
                        family=FAMILY_DEPENDENCY,
                    )
                )

        # A repair that failed or ran out of budget is history once its
        # obligation is PASS; it stays listed only while it is not.
        unresolved.extend(e for e in state_bound_events if e.constraint_id in not_pass)
        out.unresolved = unresolved
        decided = out.reference_pass + out.reference_fail + out.order_pass + out.order_fail
        out.verified = not unresolved and decided > 0
        return out

    def _checked_artifact_versions(self, evidence: List[Evidence]) -> Dict[str, Dict[str, Any]]:
        """``"<artifact_id>@v<version>" -> {artifact_id, version, kind,
        content}`` for every checked artifact version and every input
        version a verdict read. ``content`` is ``None`` when the store has
        no such version (it is never guessed from a newer one)."""
        versions: Dict[str, Dict[str, Any]] = {}
        for item in evidence:
            for ref in [item.checked_artifact, *item.input_versions]:
                key = f"{ref.artifact_id}@v{ref.version}"
                if key in versions:
                    continue
                stored = self.store.get_version(ref.artifact_id, ref.version)
                versions[key] = {
                    "artifact_id": ref.artifact_id,
                    "version": ref.version,
                    "kind": ref.kind.value,
                    "content": stored.content if stored is not None else None,
                }
        return versions

    def write_report(
        self,
        project_dir: Path,
        summary: MathVerificationSummary,
        dependency_summary: Optional[DependencyVerificationSummary] = None,
    ) -> Path:
        """``math_verification.json``: the summaries plus the full
        per-check record (every Evidence ever logged -- both families -- with
        its latency and findings, and the verifier's coverage reports) --
        the 'log' half of 'observation and log'. The file name is kept from
        B4 for the readers that already parse it."""
        checkpoint = self.store.save_checkpoint()
        if dependency_summary is None:
            dependency_summary = self.dependency_summary()
        record = {
            "summary": summary.model_dump(),
            "dependency_summary": dependency_summary.model_dump(),
            "coverage_reports": [r.model_dump() for r in self.verifier.reports],
            "evidence": [e.model_dump() for e in checkpoint.evidence],
            "tool_calls": [c.model_dump(mode="json") for c in checkpoint.tool_calls],
            "costs": [c.model_dump() for c in checkpoint.costs],
            # G2: the exact content each verdict was about (the checked
            # version and the source versions it read), so a human can label
            # the SAME version the verifier judged -- usually the pre-repair
            # one, which the section files on disk no longer hold
            "checked_artifact_versions": self._checked_artifact_versions(checkpoint.evidence),
            # G2/G4: the requirement -> generated-artifact mapping the checks
            # used, saved so evaluation never has to re-derive it with a
            # mapping rule that may have changed since the run
            "dependency_mapping": (
                self.dependency_report.model_dump(mode="json") if self.dependency_report is not None else None
            ),
        }
        path = project_dir / "math_verification.json"
        project_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return path


__all__ = [
    "DependencyVerificationSummary",
    "MathVerificationRuntime",
    "MathVerificationSummary",
    "RedraftDependents",
    "RepairRoute",
    "UnresolvedItem",
    "choose_citing_block",
    "route_failure",
    "route_reference_failure",
]
