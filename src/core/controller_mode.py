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

What differs is only who decides: here a policy reads the store's live
evidence and staleness after every step and picks the next action; the
legacy path runs fixed loops. Both policies choose from the same candidate
list (``_VerificationPolicyBase.candidates``, in the rule's priority order):
``VerificationRuleController`` takes the first, ``VerificationLLMController``
(round 2, design §9) lets the LLM pick one -- so the model decides only the
order and when to stop, never what a check covers or how a repair is made. Repairs are carried out by the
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
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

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


@dataclass
class CandidateAction:
    """One action the policy could take this step. ``commit`` records the
    choice in the policy's own bookkeeping (a version checked for a family,
    a redraft counted, a route handed to the block producer); it runs only
    for the action actually chosen."""

    kind: str  # "redraft" | "check" | "repair" | "finish"
    call: ToolCall
    label: str
    commit: Callable[[], None] = field(default=lambda: None)


class _VerificationPolicyBase:
    """Candidate enumeration shared by the rule and the LLM policies. The
    list is in the rule's priority order, so the rule policy is "take the
    first candidate"; the LLM policy chooses among the same candidates, so
    what a check covers and how a repair is made never depend on which
    policy runs -- only the order and the moment to stop do."""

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

    def _count_redraft(self, section_id: str) -> None:
        self._redrafts[section_id] = self._redrafts.get(section_id, 0) + 1

    def _hand_route(self, route: RepairRoute) -> None:
        self._routes[route.block_id] = route

    def _note_spent(self, routes: List[RepairRoute]) -> None:
        for route in routes:
            self._runtime.note_repair_budget_spent(route)

    # -- candidates --

    def candidates(self, store: ArtifactGraphStore, tool_executor: ToolExecutor) -> List[CandidateAction]:
        """Every action possible now, in the rule's priority order:
        suspended -> FINISH only; else stale-section redrafts, pending
        checks (one per artifact version and family, never repeated),
        routed repairs with budget left (one per block), then FINISH --
        offered only when no check is pending (with repairs or redrafts
        left, it ends as ``stopped_with_pending_actions``)."""
        if tool_executor.is_suspended:
            open_ids = self.open_artifacts(store)
            return [CandidateAction(
                "finish", FinishCall(reason="budget_exhausted", unresolved_artifact_ids=open_ids),
                f"FINISH (budget exhausted): {len(open_ids)} artifact(s) still open",
            )]

        out: List[CandidateAction] = []
        for section_id in self._sections(store):
            used = self._redrafts.get(section_id, 0)
            if store.is_stale(section_id) and used < self._max_redrafts:
                ref = store.latest(section_id).ref
                out.append(CandidateAction(
                    "redraft",
                    PatchCall(target=ref, feedback_text="a section this one read changed after it was drafted"),
                    f"REDRAFT section {section_id} (v{ref.version}): a section it read changed after it was "
                    f"drafted; its checks wait for the new version (redraft {used + 1} of {self._max_redrafts})",
                    commit=lambda s=section_id: self._count_redraft(s),
                ))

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
                out.append(CandidateAction(
                    "check",
                    CheckCall(artifact=ref, constraints=pending[family], context=self._runtime.checked_context(ref)),
                    f"CHECK {ref.kind.value} {ref.artifact_id} (v{ref.version}): {family}, "
                    f"{len(pending[family])} constraint(s) without a verdict",
                    commit=lambda k=key: self._checked.add(k),
                ))

        spent: List[RepairRoute] = []
        routed_blocks: Set[str] = set()
        repairs: List[CandidateAction] = []
        for ref in self.check_order(store):
            for evidence in sorted(store.live_evidence(ref.artifact_id), key=lambda e: e.constraint_id):
                if evidence.outcome == CheckOutcome.PASS:
                    continue
                route = self._runtime.route_for(evidence)
                if route is None or route.block_id in routed_blocks:
                    continue
                target = store.latest(route.block_id)
                if target is None:
                    continue
                if not self._runtime.repair_budget_left(route):
                    spent.append(route)
                    continue
                routed_blocks.add(route.block_id)
                how = (
                    f"claim-level repair of {route.claim_id}" if route.claim_id
                    else f"rewrite the block ({route.error_code})"
                )
                repairs.append(CandidateAction(
                    "repair",
                    PatchCall(target=target.ref, feedback_text=route.feedback),
                    f"REPAIR block {route.block_id} (v{target.ref.version}) for {evidence.constraint_id} "
                    f"[{evidence.outcome.value} on {ref.artifact_id}]: {how}; repair "
                    f"{self._runtime.repairs_spent(route) + 1} of {self._runtime.max_repair_rounds}",
                    commit=lambda r=route: self._hand_route(r),
                ))
        if not out:
            # the rule path reaches its repair loop only when nothing is
            # stale or pending; a spent budget is recorded from there
            self._note_spent(spent)
        out.extend(repairs)

        if any(option.kind == "check" for option in out):
            # user decision 2026-11-27 (design §11): no FINISH while a check
            # is pending -- stopping then only leaves registered checks
            # unrun (the LLM pilot's two early stops); a stale section's
            # checks count as pending, since its verdicts are not live
            return out

        open_ids = self.open_artifacts(store)
        if out:
            reason = "stopped_with_pending_actions"
        else:
            reason = "unresolved_remaining" if open_ids else "resolved"
        out.append(CandidateAction(
            "finish",
            FinishCall(reason=reason, unresolved_artifact_ids=open_ids),
            f"FINISH: stop now; {len(open_ids)} artifact(s) without a PASS on every checked constraint"
            + (f" ({', '.join(open_ids[:8])}{', ...' if len(open_ids) > 8 else ''})" if open_ids else ""),
            commit=lambda routes=spent: self._note_spent(routes),
        ))
        return out


class VerificationRuleController(_VerificationPolicyBase):
    """Rule-based ``ControllerPolicy`` for the document episode: the first
    candidate, re-reading the store's live evidence and staleness every step:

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

    def decide(self, state: ControllerState, store: ArtifactGraphStore, tool_executor: ToolExecutor) -> ToolCall:
        chosen = self.candidates(store, tool_executor)[0]
        chosen.commit()
        return chosen.call


LLM_CONTROLLER_SYSTEM_PROMPT = """You are the verification controller of a document-generation pipeline. The first draft of the document is written. Your job is to get a verdict for every checked constraint of every block and section, to repair what fails, and to stop when nothing useful is left to do.

Each step you choose ONE action from a numbered list of the actions possible right now. What a check covers and how a repair is carried out are fixed; you choose only what to do next and when to stop.

What the actions do:
- CHECK runs the verifier on one artifact version for one family ("math" = the calculations declared in a block, "dependency" = a section's citation/reuse obligations). A version is checked at most once per family.
- REPAIR changes the named block in the way its failure was routed to. Each block has a small repair limit per family. The repaired block gets a new version, which needs a new CHECK before its verdict is known.
- REDRAFT rewrites a section because a section it read changed. Its blocks get new versions, which need new CHECKs.
- FINISH ends the episode. It is offered only when no check is pending. Everything without a PASS is reported as unresolved; a repair you did not try stays unresolved.

Answer with exactly one JSON object and nothing else:
{"choice": "A<n>", "reason": "<one short sentence>"}"""


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _ChoiceProducer:
    """One "which candidate?" LLM call as a ``Producer``, so the call goes
    through ``ToolExecutor.run_generation`` (admission, cost charge) like
    every other generation call. Never raises; an unparseable answer or an
    id that is not on the list is retried, then reported as FAILED.

    Token usage goes to both sinks: the cost tracker's (``context``, which
    ``CostTrackingProducer`` replaces with its own) and the run's
    (``run_usage_sink``), where every other LLM call of the run is counted."""

    def __init__(
        self, generator: Any, system_prompt: str, user_prompt: str, ids: List[str], max_attempts: int,
        run_usage_sink: Optional[list] = None,
    ) -> None:
        self._generator = generator
        self._run_usage_sink = run_usage_sink
        self._system_prompt = system_prompt
        self._user_prompt = user_prompt
        self._ids = ids
        self._max_attempts = max(1, max_attempts)
        self.attempts = 0

    def produce(self, artifact_id: str, context: Dict[str, Any]) -> ProductionResult:
        last_error = "no attempts made"
        for _ in range(self._max_attempts):
            self.attempts += 1
            usage: List[dict] = []
            try:
                try:
                    raw = self._generator.generate(
                        self._system_prompt, self._user_prompt, usage_sink=usage, max_new_tokens=512,
                    )
                finally:
                    for sink in {id(s): s for s in (context.get("usage_sink"), self._run_usage_sink) if s is not None}.values():
                        sink.extend(usage)
                payload = json.loads(self._generator.extract_json_block(raw))
                choice = str(payload.get("choice", "")).strip().upper()
                if choice not in self._ids:
                    raise ValueError(f"choice {payload.get('choice')!r} is not one of {self._ids}")
            except Exception as exc:  # noqa: BLE001 -- a failed call and a bad answer are both routine here
                last_error = str(exc)
                continue
            return ProductionResult(
                status=ProductionStatus.SUCCESS,
                artifact=ArtifactRef(artifact_id=artifact_id, kind=ArtifactKind.BLOCK),
                content=json.dumps({"choice": choice, "reason": str(payload.get("reason", ""))}),
            )
        return ProductionResult(status=ProductionStatus.FAILED, error=last_error)


class LLMDecisionRecord(BaseModel):
    """One step of the LLM policy, for the episode report."""

    step: int
    candidates: int
    chosen_kind: str
    chosen: str
    #: the rule policy's choice for the same state (always candidate A1)
    rule_kind: str
    same_as_rule: bool
    #: "llm" (answered), "single_candidate" (no call: only one action was
    #: possible), "fallback" (no usable answer: the rule's choice was taken)
    source: str
    reason: str = ""
    error: Optional[str] = None


class VerificationLLMController(_VerificationPolicyBase):
    """LLM ``ControllerPolicy`` for the document episode: the model picks
    one of the rule policy's candidates (the same list, in the same order;
    A1 is the rule's own choice). Nothing about a check or a repair is the
    model's to construct, so the shared checker, routing and repair
    execution stay in force; the model decides only the order and when to
    stop.

    - One candidate (FINISH alone, e.g. when suspended) -> no LLM call.
    - The call goes through ``tool_executor.run_generation`` (admission and
      cost on the episode's ledger; tokens on the run's usage sink).
    - No usable answer after ``max_attempts`` -> the rule's choice, recorded
      as a fallback (the episode never stops just because a call failed).
    """

    def __init__(
        self,
        runtime: MathVerificationRuntime,
        routes: Dict[str, RepairRoute],
        generator: Any,
        *,
        max_redrafts_per_section: int = 2,
        max_attempts: int = 2,
        model_name: str = "unknown",
        usage_sink: Optional[list] = None,
        history_steps: int = 6,
    ) -> None:
        super().__init__(runtime, routes, max_redrafts_per_section=max_redrafts_per_section)
        self._generator = generator
        self._max_attempts = max_attempts
        self._model_name = model_name
        self._usage_sink = usage_sink
        self._history_steps = history_steps
        self.decisions: List[LLMDecisionRecord] = []

    def decide(self, state: ControllerState, store: ArtifactGraphStore, tool_executor: ToolExecutor) -> ToolCall:
        options = self.candidates(store, tool_executor)
        rule_pick = options[0]
        if len(options) == 1:
            return self._take(state, options, rule_pick, rule_pick, "single_candidate")

        ids = [f"A{i + 1}" for i in range(len(options))]
        producer = _ChoiceProducer(
            self._generator, LLM_CONTROLLER_SYSTEM_PROMPT, self.user_prompt(state, store, options),
            ids, self._max_attempts, run_usage_sink=self._usage_sink,
        )
        observation = tool_executor.run_generation(
            producer, "controller_decision", {},
            model_name=self._model_name, stage="llm_controller_decision",
        )
        error: Optional[str] = None
        if not observation.ok:
            error = observation.error.message if observation.error is not None else "rejected"
        else:
            production = observation.output.production
            if production.status == ProductionStatus.SUCCESS and production.content:
                answer = json.loads(production.content)
                chosen = options[ids.index(answer["choice"])]
                return self._take(state, options, chosen, rule_pick, "llm", reason=answer.get("reason", ""))
            error = production.error
        return self._take(state, options, rule_pick, rule_pick, "fallback", error=error)

    def _take(
        self, state: ControllerState, options: List[CandidateAction], chosen: CandidateAction,
        rule_pick: CandidateAction, source: str, *, reason: str = "", error: Optional[str] = None,
    ) -> ToolCall:
        chosen.commit()
        self.decisions.append(LLMDecisionRecord(
            step=state.step_count, candidates=len(options), chosen_kind=chosen.kind, chosen=chosen.label,
            rule_kind=rule_pick.kind, same_as_rule=chosen is rule_pick, source=source,
            reason=_clip(reason, 300), error=_clip(error, 300) if error else None,
        ))
        return chosen.call

    def user_prompt(self, state: ControllerState, store: ArtifactGraphStore, options: List[CandidateAction]) -> str:
        counts = {"PASS": 0, "FAIL": 0, "UNKNOWN": 0, "no verdict yet": 0}
        problems: List[str] = []
        for ref in self.check_order(store):
            live = {e.constraint_id: e for e in store.live_evidence(ref.artifact_id)}
            for constraint in self._runtime.checked_constraints(ref):
                item = live.get(constraint.constraint_id)
                if item is None:
                    counts["no verdict yet"] += 1
                    continue
                counts[item.outcome.value.upper()] = counts.get(item.outcome.value.upper(), 0) + 1
                if item.outcome != CheckOutcome.PASS:
                    route = self._runtime.route_for(item)
                    repairs = (
                        f"; repairs spent on {route.block_id}: {self._runtime.repairs_spent(route)} of "
                        f"{self._runtime.max_repair_rounds}" if route is not None
                        else "; no repair can be routed for it"
                    )
                    problems.append(
                        f"- {ref.artifact_id} (v{ref.version}) {item.constraint_id}: {item.outcome.value.upper()} -- "
                        f"{_clip(item.detail, 240)}{repairs}"
                    )
        stale = [s for s in self._sections(store) if store.is_stale(s)]
        history = [
            f"- step {r.step_index}: {r.call_summary} -> "
            + ("ok" if r.ok else f"error={r.error_code.value if r.error_code else '?'}")
            + (f" | {_clip(r.detail, 200)}" if r.detail else "")
            for r in state.history[-self._history_steps:]
        ] or ["(no steps yet)"]
        lines = [
            f"Sections (plan order): {', '.join(self._sections(store))}",
            f"Stale sections: {', '.join(stale) if stale else 'none'}",
            "Checked constraints: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
            "Constraints whose verdict is not PASS:",
            *(problems or ["(none)"]),
            "Recent steps:",
            *history,
            "",
            "Possible actions now (exactly one will be carried out as described):",
            *(f"A{i + 1}. {option.label}" for i, option in enumerate(options)),
            "",
            'Answer with one JSON object: {"choice": "A<n>", "reason": "<one short sentence>"}',
        ]
        return "\n".join(lines)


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
    #: "rule" or "llm"; for "llm", the per-step decisions and their counts
    #: (by source: llm / single_candidate / fallback, and how many LLM
    #: answers differ from the rule's choice for the same state)
    policy: str = "rule"
    llm_decision_counts: Dict[str, int] = Field(default_factory=dict)
    llm_decisions: List[LLMDecisionRecord] = Field(default_factory=list)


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
        policy: str = "rule",
        generator: Any = None,
        model_name: str = "unknown",
        llm_max_attempts: int = 2,
    ) -> None:
        if policy not in ("rule", "llm"):
            raise ValueError(f"controller policy must be 'rule' or 'llm', got {policy!r}")
        if policy == "llm" and generator is None:
            raise ValueError("the llm controller policy needs a generator")
        self.runtime = runtime
        self.policy = policy
        self._generator = generator
        self._model_name = model_name
        self._llm_max_attempts = llm_max_attempts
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

    def build(self, routes: Optional[Dict[str, RepairRoute]] = None) -> Tuple[ControllerRuntime, _VerificationPolicyBase]:
        routes = {} if routes is None else routes
        policy: _VerificationPolicyBase
        if self.policy == "llm":
            policy = VerificationLLMController(
                self.runtime, routes, self._generator,
                max_redrafts_per_section=self._max_redrafts, max_attempts=self._llm_max_attempts,
                model_name=self._model_name, usage_sink=self.runtime._usage_sink,
            )
        else:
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
        self, label: str, final: ControllerState, policy: _VerificationPolicyBase, start: int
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
            policy=self.policy,
        )
        if isinstance(policy, VerificationLLMController):
            counts: Dict[str, int] = {}
            for record in policy.decisions:
                counts[record.source] = counts.get(record.source, 0) + 1
                if record.source == "llm" and not record.same_as_rule:
                    counts["llm_differs_from_rule"] = counts.get("llm_differs_from_rule", 0) + 1
            report.llm_decision_counts = counts
            report.llm_decisions = list(policy.decisions)
        self.reports.append(report)
        return report


__all__ = [
    "CandidateAction",
    "ControllerEpisodeReport",
    "ControllerModeRunner",
    "DOCUMENT_ARTIFACT_ID",
    "LLM_CONTROLLER_SYSTEM_PROMPT",
    "LLMDecisionRecord",
    "RoutedBlockRepairProducer",
    "RuntimeConstraintProvider",
    "SectionRedraftProducer",
    "VerificationLLMController",
    "VerificationRuleController",
]
