"""I1 (Revision "Additional verifiers", step 4): the LangGraph controller
execution mode on the real pipeline.

Design: ``docs/av_stage4_i1_controller_design.md``. User decisions
(2026-11-27): a rule-based policy first (an LLM controller is the next
round); the controller owns checking, repair and re-verification after the
first draft, and assembly/compile/compile repair stay in the pipeline's
Phase 3, common to both modes.

What the two modes share, by construction:

- the store: the ``MathVerificationRuntime`` mirror (BLOCK and SECTION
  artifacts), plus one DOCUMENT artifact as the episode's ``document_ref``;
- the checker (``runtime.verifier``) and the constraint set
  (``RuntimeConstraintProvider`` -> ``runtime.checked_constraints``: exactly
  what the legacy path checks);
- the routing (``runtime.route_for``: ``route_failure`` /
  ``route_reference_failure``) and the repair execution
  (``runtime.carry_out_route``: ``repair_claim`` -- a re-declaration in
  extract mode, never a text change -- or ``regenerate_blocks`` with the
  route's error code), with the same per-(family, block) budget;
- the counters and the summaries (``runtime.summary()`` /
  ``dependency_summary()``), fed from one ledger: every CHECK the controller
  or its repair executor runs is logged once in the store's run log and
  counted from there (``runtime.absorb_tool_log``).

What differs is only who decides: here ``VerificationRuleController`` reads
the store's live evidence and staleness after every step and picks the next
action; the legacy path runs fixed loops. Repairs are carried out by the
controller's ``ToolExecutor`` -> ``RepairOperationExecutor`` -> the two
producers below, so each repaired artifact gets exactly one new version
(the producer mirrors only the other level: the owning section after a
block repair, the blocks after a section redraft).

One behavioral difference is inherited from ``RepairOperationExecutor``'s
cascade and stated, not hidden: after a section is redrafted, a dependent
that read it and still PASSes every check on re-check is reaffirmed (kept)
instead of redrafted; one with nothing to check stays stale and the policy
redrafts it. The legacy path redrafts every content-read dependent.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from src.common.state import NodeStatus, NodeType
from src.core.artifact_graph import ArtifactGraphStore
from src.core.controller import ControllerRuntime
from src.core.math_runtime import MathVerificationRuntime, RepairRoute
from src.core.schemas import (
    ArtifactKind,
    ArtifactRef,
    Budget,
    CheckCall,
    CheckOutcome,
    Constraint,
    ControllerState,
    FinishCall,
    PatchCall,
    ProductionResult,
    ProductionStatus,
    ToolCall,
)
from src.core.tool_executor import ToolExecutor

DOCUMENT_ARTIFACT_ID = "document"


class RuntimeConstraintProvider:
    """``ConstraintProvider`` over ``runtime.checked_constraints``: the
    controller and its repair executor ask for exactly the constraints the
    legacy path checks, with the same context."""

    def __init__(self, runtime: MathVerificationRuntime) -> None:
        self._runtime = runtime

    def __call__(self, ref: ArtifactRef) -> List[Constraint]:
        return self._runtime.checked_constraints(ref)

    def context_for(self, ref: ArtifactRef) -> Dict[str, Any]:
        return self._runtime.checked_context(ref)


class RoutedBlockRepairProducer:
    """BLOCK producer: carries out the route the policy chose for this block
    (``runtime.carry_out_route``), then mirrors the owning SECTION only; the
    repair executor writes the BLOCK version from the returned content."""

    def __init__(self, runtime: MathVerificationRuntime, routes: Dict[str, RepairRoute]) -> None:
        self._runtime = runtime
        self._routes = routes

    def produce(self, artifact_id: str, context: Dict[str, Any]) -> ProductionResult:
        route = self._routes.pop(artifact_id, None)
        if route is None:
            return ProductionResult(
                status=ProductionStatus.FAILED,
                error=f"no routed repair is pending for block {artifact_id!r} (only routed repairs are carried out)",
            )
        result = self._runtime.carry_out_route(route)
        if result != "repaired":
            return ProductionResult(status=ProductionStatus.FAILED, error=f"routed repair {result}: {route.reason}")
        self._runtime.sync_section(route.section_id, new_section_version=True, mirror_blocks=False)
        content = self._runtime.block_content(artifact_id)
        if content is None:
            return ProductionResult(status=ProductionStatus.FAILED, error=f"repaired block {artifact_id!r} is not on disk")
        return ProductionResult(
            status=ProductionStatus.SUCCESS,
            artifact=ArtifactRef(artifact_id=artifact_id, kind=ArtifactKind.BLOCK),
            content=content,
            read_input_versions=context.get("read_input_versions"),
        )


class SectionRedraftProducer:
    """SECTION producer: redrafts the section (``runtime.redraft_section``),
    then mirrors its BLOCKS only; the repair executor writes the SECTION
    version, bound to the sources the redraft actually read."""

    def __init__(self, runtime: MathVerificationRuntime) -> None:
        self._runtime = runtime

    def produce(self, artifact_id: str, context: Dict[str, Any]) -> ProductionResult:
        if not self._runtime.redraft_section(artifact_id):
            return ProductionResult(status=ProductionStatus.FAILED, error=f"redraft of section {artifact_id!r} failed")
        self._runtime.sync_section(artifact_id, mirror_section=False)
        content = self._runtime.section_content(artifact_id)
        if content is None:
            return ProductionResult(status=ProductionStatus.FAILED, error=f"redrafted section {artifact_id!r} is not on disk")
        return ProductionResult(
            status=ProductionStatus.SUCCESS,
            artifact=ArtifactRef(artifact_id=artifact_id, kind=ArtifactKind.SECTION),
            content=content,
            read_input_versions=self._runtime.section_source_refs(artifact_id),
        )


class VerificationRuleController:
    """Rule-based ``ControllerPolicy`` for the document episode. One action
    per step, re-reading the store's live evidence and staleness every time:

    1. The executor is suspended (budget/action cap) -> FINISH.
    2. A drafted section is stale (a section it read changed) -> redraft it
       (PATCH on the SECTION), at most ``max_redrafts_per_section`` times.
    3. An artifact has a checked constraint without a live verdict -> CHECK
       it, one family at a time; an artifact version is never checked twice
       for the same family (a check that could not run leaves the item
       unresolved, it is not retried forever).
    4. A live verdict the shared routing can act on -> PATCH the routed
       block, unless that (family, block) repair budget is spent (then the
       budget event is recorded and the FAIL stays unresolved).
    5. Nothing left to do -> FINISH, ``resolved`` only if every checked
       constraint has a live PASS.
    """

    def __init__(
        self,
        runtime: MathVerificationRuntime,
        routes: Dict[str, RepairRoute],
        *,
        max_redrafts_per_section: int = 2,
    ) -> None:
        self._runtime = runtime
        self._routes = routes
        self._max_redrafts = max_redrafts_per_section
        self._redrafts: Dict[str, int] = {}
        self._checked: Set[Tuple[str, int, str]] = set()

    # -- helpers --

    def _sections(self, store: ArtifactGraphStore) -> List[str]:
        graph = self._runtime._graph
        return [
            node.id for node in graph.nodes.values()
            if node.type in (NodeType.SECTION, NodeType.SUBSECTION)
            and node.status == NodeStatus.DRAFTED and store.latest(node.id) is not None
        ]

    def check_order(self, store: ArtifactGraphStore) -> List[ArtifactRef]:
        """Sections in plan order; within one, its blocks, then the section."""
        refs: List[ArtifactRef] = []
        for section_id in self._sections(store):
            for block in self._runtime._section_blocks(section_id):
                stored = store.latest(block.block_id) if block.block_id else None
                if stored is not None:
                    refs.append(stored.ref)
            refs.append(store.latest(section_id).ref)
        return refs

    def open_artifacts(self, store: ArtifactGraphStore) -> List[str]:
        """Artifacts with a checked constraint that has no live PASS, plus
        sections still stale."""
        open_ids: List[str] = []
        for ref in self.check_order(store):
            live = {e.constraint_id: e for e in store.live_evidence(ref.artifact_id)}
            for constraint in self._runtime.checked_constraints(ref):
                item = live.get(constraint.constraint_id)
                if item is None or item.outcome != CheckOutcome.PASS:
                    open_ids.append(ref.artifact_id)
                    break
        open_ids.extend(s for s in self._sections(store) if store.is_stale(s) and s not in open_ids)
        return open_ids

    # -- policy --

    def decide(self, state: ControllerState, store: ArtifactGraphStore, tool_executor: ToolExecutor) -> ToolCall:
        if tool_executor.is_suspended:
            return FinishCall(reason="budget_exhausted", unresolved_artifact_ids=self.open_artifacts(store))

        for section_id in self._sections(store):
            if store.is_stale(section_id) and self._redrafts.get(section_id, 0) < self._max_redrafts:
                self._redrafts[section_id] = self._redrafts.get(section_id, 0) + 1
                return PatchCall(
                    target=store.latest(section_id).ref,
                    feedback_text="a section this one read changed after it was drafted",
                )

        for ref in self.check_order(store):
            live = {e.constraint_id for e in store.live_evidence(ref.artifact_id)}
            pending: Dict[str, List[Constraint]] = {}
            for constraint in self._runtime.checked_constraints(ref):
                if constraint.constraint_id not in live:
                    pending.setdefault(self._runtime.constraint_family(constraint.constraint_id), []).append(constraint)
            for family in sorted(pending):
                key = (ref.artifact_id, ref.version, family)
                if key in self._checked:
                    continue
                self._checked.add(key)
                return CheckCall(artifact=ref, constraints=pending[family], context=self._runtime.checked_context(ref))

        for ref in self.check_order(store):
            for evidence in sorted(store.live_evidence(ref.artifact_id), key=lambda e: e.constraint_id):
                if evidence.outcome == CheckOutcome.PASS:
                    continue
                route = self._runtime.route_for(evidence)
                if route is None:
                    continue
                target = store.latest(route.block_id)
                if target is None:
                    continue
                if not self._runtime.repair_budget_left(route):
                    self._runtime.note_repair_budget_spent(route)
                    continue
                self._routes[route.block_id] = route
                return PatchCall(target=target.ref, feedback_text=route.feedback)

        open_ids = self.open_artifacts(store)
        return FinishCall(reason="unresolved_remaining" if open_ids else "resolved", unresolved_artifact_ids=open_ids)


class ControllerEpisodeReport(BaseModel):
    """One controller episode, for the run log."""

    label: str
    steps: int
    stop_reason: Optional[str] = None
    finish_reason: Optional[str] = None
    unresolved_artifact_ids: List[str] = Field(default_factory=list)
    actions: Dict[str, int] = Field(default_factory=dict)
    #: (artifact, constraint) pairs the shared constraint set names at the
    #: end, and how many of them have a live verdict -- a registered check
    #: that never ran shows as the difference (and in the summaries)
    registered_checks: int = 0
    checks_with_live_verdict: int = 0
    history: List[str] = Field(default_factory=list)


class ControllerModeRunner:
    """Runs controller episodes over one pipeline run's
    ``MathVerificationRuntime``. Each ``run_episode`` is a fresh
    ``ControllerRuntime`` over the same store (the first after drafting, a
    later one after a compile repair changed sections)."""

    def __init__(
        self,
        runtime: MathVerificationRuntime,
        *,
        max_steps: int = 400,
        max_redrafts_per_section: int = 2,
        repeat_threshold: int = 4,
        budget: Optional[Budget] = None,
        max_actions: int = 10**6,
    ) -> None:
        self.runtime = runtime
        self._max_steps = max_steps
        self._max_redrafts = max_redrafts_per_section
        self._repeat_threshold = repeat_threshold
        self._budget = budget
        self._max_actions = max_actions
        self.provider = RuntimeConstraintProvider(runtime)
        self.reports: List[ControllerEpisodeReport] = []

    def document_ref(self) -> ArtifactRef:
        """The DOCUMENT artifact: the section order as content, no inputs
        (it never goes stale, so it never reads as unresolved by itself)."""
        store = self.runtime.store
        sections = [
            node.id for node in self.runtime._graph.nodes.values()
            if node.type in (NodeType.SECTION, NodeType.SUBSECTION)
        ]
        content = json.dumps({"sections": sections})
        latest = store.latest(DOCUMENT_ARTIFACT_ID)
        if latest is None or latest.content != content:
            return store.add_version(DOCUMENT_ARTIFACT_ID, ArtifactKind.DOCUMENT, content=content, produced_by="mirror").ref
        return latest.ref

    def build(self, routes: Optional[Dict[str, RepairRoute]] = None) -> Tuple[ControllerRuntime, VerificationRuleController]:
        routes = {} if routes is None else routes
        policy = VerificationRuleController(self.runtime, routes, max_redrafts_per_section=self._max_redrafts)
        controller = ControllerRuntime(
            self.runtime.store,
            policy,
            self.runtime.verifier,
            {
                ArtifactKind.BLOCK: RoutedBlockRepairProducer(self.runtime, routes),
                ArtifactKind.SECTION: SectionRedraftProducer(self.runtime),
            },
            self.provider,
            document_ref=self.document_ref(),
            budget=self._budget or Budget(cap=float("inf")),
            max_actions=self._max_actions,
            max_steps=self._max_steps,
            repeat_threshold=self._repeat_threshold,
        )
        return controller, policy

    def run_episode(self, label: str) -> ControllerEpisodeReport:
        store = self.runtime.store
        start = len(store.log.tool_calls)
        controller, policy = self.build()
        final = controller.run(thread_id=label)
        return self._report(label, final, policy, start)

    def _report(
        self, label: str, final: ControllerState, policy: VerificationRuleController, start: int
    ) -> ControllerEpisodeReport:
        store = self.runtime.store
        self.runtime.absorb_tool_log(start)
        actions: Dict[str, int] = {}
        for record in final.history:
            actions[record.action.value] = actions.get(record.action.value, 0) + 1
        registered = with_verdict = 0
        for ref in policy.check_order(store):
            live = {e.constraint_id for e in store.live_evidence(ref.artifact_id)}
            for constraint in self.runtime.checked_constraints(ref):
                registered += 1
                with_verdict += 1 if constraint.constraint_id in live else 0
        finish = next((r.call_summary for r in reversed(final.history) if r.action.value == "finish"), None)
        report = ControllerEpisodeReport(
            label=label,
            steps=final.step_count,
            stop_reason=final.stop_reason.value if final.stop_reason is not None else None,
            finish_reason=finish.split(":", 1)[1] if finish and ":" in finish else finish,
            unresolved_artifact_ids=policy.open_artifacts(store),
            actions=actions,
            registered_checks=registered,
            checks_with_live_verdict=with_verdict,
            history=[r.call_summary for r in final.history],
        )
        self.reports.append(report)
        return report


__all__ = [
    "ControllerEpisodeReport",
    "ControllerModeRunner",
    "DOCUMENT_ARTIFACT_ID",
    "RoutedBlockRepairProducer",
    "RuntimeConstraintProvider",
    "SectionRedraftProducer",
    "VerificationRuleController",
]
