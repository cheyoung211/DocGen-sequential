"""Structured records for the Foundation evaluation layer.

These models capture what each pipeline stage's existing validation/retry
logic already does -- they add no new validation behavior of their own, only
a record of it. See ``event_logger.py`` for how they get populated and the
"Verification Evaluation Metrics" research spec for the metrics computed from
them (``metrics/*.py``).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.evaluation.gold_rubric import RUBRIC_FINALIZED, RUBRIC_VERSION


class Stage(str, Enum):
    """The pipeline stages a VerificationEvent can originate from.

    ``COMPOSER`` and ``COMPILE`` re-verify an artifact another stage already
    produced (they have no LLM output of their own to regenerate) --
    see GENERATION_STAGES below for the subset that does.
    """

    PLANNER = "planner"
    TEXT_AGENT = "text_agent"
    IMAGE_AGENT = "image_agent"
    COMPOSER = "composer"
    COMPILE = "compile"


# Used by EventLogger.total_generation_attempts: a composer/compile check
# re-verifies an artifact another stage already generated, it doesn't itself
# generate one, so it shouldn't count toward "generation attempts".
GENERATION_STAGES = frozenset({Stage.PLANNER, Stage.TEXT_AGENT, Stage.IMAGE_AGENT})


class RecoveryAction(str, Enum):
    """What kind of recovery a compile failure would need. See
    compile_log_parser.classify_recovery_action --
    ``scripts.run_full_pipeline.DocGenPipeline._repair_and_recompile`` acts
    on ``REGENERATE_CONTENT`` specifically; the other three are classified
    but never auto-recovered.
    """

    REGENERATE_CONTENT = "regenerate_content"
    DETERMINISTIC_REPAIR = "deterministic_repair"
    INFRASTRUCTURE_FAILURE = "infrastructure_failure"
    UNKNOWN = "unknown"

VerificationResultValue = Literal["pass", "fail"]

# No real verification-config toggle system exists yet (see
# VerificationConfigSnapshot below) -- every run today uses the same fixed
# configuration, so every RunResult can point at one shared name instead of
# inventing a per-run identity that would always be identical.
DEFAULT_CONFIG_NAME = "always_on_v1"


class VerificationEvent(BaseModel):
    """One verification mechanism's pass/fail judgment of one artifact/attempt.

    Deviates from the research spec's literal ``VerificationEvent`` class in
    two additive ways -- both required to compute the metrics the spec itself
    asks for, not decorative: ``failure_id`` is the join key a
    ``RecoveryEvent`` needs to reference *this* failure (Metric 2's own
    worked JSON example includes one; the spec's formal class omits it), and
    ``producer_model`` is needed for Metric 1's explicit "per producer model"
    aggregation requirement (no other field could supply it).

    ``failure_id`` is set by the caller, not auto-assigned here: its
    presence or absence is a structural fact about whether this stage *has* a
    recovery mechanism at all (``None`` for image_agent/compile, which have
    none), not a per-event choice -- see ``EventLogger.new_failure_id`` and
    ``AttemptTracker``.

    ``sequence_id`` and ``outer_iteration`` close a real provenance gap:
    within one inner retry loop, ``attempt`` is monotonic, but
    ``run_full_pipeline.py``'s *outer* Phase-2 loop re-dispatches a node with
    a brand-new inner loop on every iteration, so ``attempt`` alone resets to
    1 each time -- the same ``(run_id, stage, verifier, artifact_id,
    attempt)`` tuple can legitimately repeat across outer iterations.
    ``sequence_id`` is assigned by ``EventLogger`` itself, globally monotonic
    across every verification *and* recovery event for one run, so call
    order is always unambiguous and collision-free even when ``attempt``
    resets; ``outer_iteration`` additionally records *which* Phase-2 pass
    produced this event where that concept applies (``None`` for
    planner/composer/compile, which only ever run once per run).
    """

    run_id: str
    stage: Stage
    verifier: str
    artifact_id: Optional[str] = None
    section_id: Optional[str] = None
    block_id: Optional[str] = None
    attempt: int
    outer_iteration: Optional[int] = None
    sequence_id: Optional[int] = None
    result: VerificationResultValue
    signal_type: Optional[str] = None
    message: Optional[str] = None
    timestamp: Optional[str] = None
    producer_model: Optional[str] = None
    failure_id: Optional[str] = None


class RecoveryEvent(BaseModel):
    """One recovery action's outcome, joined to its triggering failure via ``failure_id``.

    ``attempt`` is the attempt index of the retry that produced this outcome
    (i.e. the attempt that resolved the *preceding* failure) -- following the
    spec's formal ``RecoveryEvent`` class shape rather than its illustrative
    JSON example's looser ``recovery_attempts`` count field, since the two
    are not the same thing and the formal class is the one with a `success`/
    `attempt` pair general enough to represent every retry outcome, not just
    a final tally.
    """

    run_id: str
    failure_id: str
    stage: Stage
    artifact_id: Optional[str] = None
    recovery_action: str
    attempt: int
    outer_iteration: Optional[int] = None
    sequence_id: Optional[int] = None
    success: bool
    resulting_artifact_id: Optional[str] = None


class CompileResult(BaseModel):
    """The richer per-compile record Metric 6's own JSON example asks for.

    Not part of the research spec's formal ``RunResult`` class (which only
    has a flat ``compile_success: bool``) -- persisted alongside the existing
    ``compile.log`` as ``compile_result.json``, and referenced from
    ``RunResult.compile_result``. ``compile_success`` is computed
    independently of ``fatal_error_count``/``warning_count`` -- a
    warnings-only compile can still be ``compile_success=True`` (per the
    spec's explicit caution that these must be tracked as separate values).
    """

    compile_success: bool
    engine: Optional[str] = None
    return_code: Optional[int] = None
    fatal_error_count: int = 0
    warning_count: int = 0
    first_error_type: Optional[str] = None
    # Populated by classify_recovery_action() from first_error_type -- no
    # retry loop consumes this yet, classification only.
    recovery_action: Optional[RecoveryAction] = None
    pdf_exists: bool = False


ContractItemStatus = Literal[
    "satisfied", "partially_satisfied", "missing", "not_representable", "not_applicable"
]


class ContractCategoryDetail(BaseModel):
    """Why one contract item did or didn't count as satisfied.

    Not in the spec's minimal ``contract_satisfaction`` JSON example (which
    only shows category-level floats) -- added for the same reason the spec
    asks Metrics 1-2 to keep raw events, not just aggregates: a category
    score alone can't distinguish a component that was actually missing from
    one that was never representable in this pipeline's current block-kind
    vocabulary (see ``metrics/contract_satisfaction.py``'s mapping table).

    ``matched_via``/``required_points_coverage`` are populated only for
    ``required_sections`` items -- see that check's docstring in
    ``metrics/contract_satisfaction.py`` for why a required section's status
    now depends on more than bare existence.
    """

    item_id: str
    status: ContractItemStatus
    reason: Optional[str] = None
    matched_via: Optional[str] = None
    required_points_coverage: Optional[float] = None


class ContractResult(BaseModel):
    """Category-level Contract Satisfaction Rate for one generated document.

    ``content_coverage`` and ``cross_section_dependency`` are semantic checks
    the research spec explicitly permits deferring. They are always ``None``
    here and listed in ``not_implemented`` -- never silently scored as 0 or
    dropped from the output.
    """

    overall: Optional[float] = None
    required_sections: Optional[float] = None
    required_components: Optional[float] = None
    content_coverage: Optional[float] = None
    terminology: Optional[float] = None
    notation: Optional[float] = None
    cross_section_dependency: Optional[float] = None
    not_implemented: List[str] = Field(
        default_factory=lambda: ["content_coverage", "cross_section_dependency"]
    )
    details: Dict[str, List[ContractCategoryDetail]] = Field(default_factory=dict)


class SemanticVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    #: a conditional required point whose condition does not arise (prompt sem_v2); left out of the score
    NOT_APPLICABLE = "n/a"
    #: no valid sample, or a tie for the most valid samples
    UNKNOWN = "unknown"


class SemanticSample(BaseModel):
    """One sampled answer of the judge about one target."""

    #: "pass"/"fail" (or "n/a" for a required point) as the judge wrote it; None when the answer had no usable verdict
    verdict: Optional[str] = None
    evidence: str = ""
    #: the second quote of a DEP-CONS answer (from the source section)
    source_evidence: str = ""
    reason: str = ""
    #: whether the quote occurs in the text the judge was shown; None when no quote was required
    evidence_found: Optional[bool] = None
    #: "verbatim" or "near" (``contract_semantic.evidence_match``); None when not found or not required
    evidence_match: Optional[str] = None
    #: counts toward the vote: a verdict, and a found quote wherever one is required
    valid: bool = False


class SemanticJudgment(BaseModel):
    """The judge's majority verdict on one contract target.

    ``target_id`` uses the gold task ids (``gold_labels.py``): ``<section_id>#p<n>``
    for SEC-POINT, ``<dependency_id>::<target>`` for DEP-CONS, so a human
    label and a judge verdict on the same target can be paired."""

    criterion_id: str
    target_id: str
    description: str
    verdict: SemanticVerdict
    #: where the passing quote was found: a section heading, "document" (front matter), or None
    location: Optional[str] = None
    #: True when a SEC-POINT failed in its own section and passed elsewhere (rubric R3)
    elsewhere: bool = False
    evidence: str = ""
    reason: str = ""
    #: pass / fail / invalid sample counts
    votes: Dict[str, int] = Field(default_factory=dict)
    samples: List[SemanticSample] = Field(default_factory=list)


class SemanticJudgeConfig(BaseModel):
    judge_model: str
    base_url: str
    prompt_version: str
    n_samples: int
    temperature: float
    max_tokens: int
    extra: Dict[str, Any] = Field(default_factory=dict)


class SemanticContractResult(BaseModel):
    """LLM-judged contract satisfaction for one document, recorded NEXT TO the
    deterministic ``ContractResult`` and never merged into it.

    Each score is the share of pass/fail targets that passed; ``unknown``
    and ``n/a`` targets are left out of the score and counted separately."""

    sample_id: str
    sec_point: Optional[float] = None
    sec_purpose: Optional[float] = None
    dep_cons: Optional[float] = None
    doc_alignment: Optional[float] = None
    overall: Optional[float] = None
    unknown: Dict[str, int] = Field(default_factory=dict)
    not_applicable: Dict[str, int] = Field(default_factory=dict)
    judge: SemanticJudgeConfig
    judgments: List[SemanticJudgment] = Field(default_factory=list)
    usage: Dict[str, int] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)


class TokenUsage(BaseModel):
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    call_count: int = 0
    by_stage: Dict[str, Dict[str, int]] = Field(default_factory=dict)


class VerificationConfigSnapshot(BaseModel):
    """What verification/recovery machinery is actually active for a run.

    No toggle system exists yet -- that's deferred to a future pass. Every
    field here just records today's always-on-or-nonexistent reality (for
    example ``compiler_recovery=False``, since no such mechanism exists), so
    this snapshot is already meaningful and its shape won't need to change
    once a real toggle system lands.
    """

    planner_validation: bool = True
    planner_fallback: bool = True
    text_validation: bool = True
    text_retry_feedback: bool = True
    image_validation: bool = True
    image_retry_feedback: bool = False
    composer_structural_validation: bool = True
    compiler_feedback: bool = False
    compiler_recovery: bool = False


class AdditionalVerifierRunMetadata(BaseModel):
    """Which Revision-(Additional verifiers) checks were active for this
    run, and the versions needed to interpret its Evidence later.

    Unlike ``VerificationConfigSnapshot`` above, every field here is
    actually set from real state at run time (see
    ``run_full_pipeline.py::_build_run_result``) -- never a hardcoded
    default standing in for a toggle that doesn't exist yet. Each
    ``*_enabled`` flag stays honestly ``False`` until the corresponding
    verifier (Fix A/B/C in the Revision (Additional verifiers) plan) is
    actually implemented and wired in; this schema exists now so every
    future stage writes into the same shape rather than each inventing
    its own. ``markdown_emphasis_enabled`` (Fix A, Stage 1) is the first of
    the three to flip -- read back from the real per-run
    ``TextAgent.enabled_validators["markdown_emphasis"]`` value, not a
    hardcoded constant, since an ablation run can still disable it.
    ``math_verifier_enabled``/``dependency_verifier_enabled`` (Fix B/C)
    default to ``False`` here; since B4 (math) and C4/C5 (dependency) the
    pipeline passes the trigger it actually applied.

    ``code_commit`` alone is not a reliable prompt/config identifier: it
    only pins what was committed, not what is actually on disk if the
    working tree has uncommitted edits (a very real case while iterating
    on a prompt). ``git_dirty`` makes that distinction checkable instead
    of silently assumed.

    A run actually involves (up to) three independently-promptable/
    configurable agents -- Planner, TextAgent, and the LaTeX assembler --
    not just TextAgent; a round-2 user review correctly pointed out the
    first pass only ever captured TextAgent's own slice. ``*_prompt_hash``
    identifies each agent's *actual* live prompt-template content,
    independent of git state entirely (``LatexAssembler`` has no
    ``SYSTEM_PROMPT``-style module constant in this codebase today, so
    there is deliberately no ``assembler_prompt_hash`` field -- adding one
    would hash nothing and silently imply a prompt that doesn't exist).
    ``*_enabled_validators_snapshot`` is each agent's real per-run
    ``.enabled_validators`` dict (not the static ``DEFAULT_ENABLED_*``) --
    ablation runs legitimately override this per instance
    (``TextAgent(enabled_validators={...})``), so the static default would
    misreport exactly the runs these fields exist to describe.

    ``rubric_version`` / ``rubric_finalized`` default to the human
    evaluation rubric in force (``src/evaluation/gold_rubric.py``; G1
    finalized it as ``av_rubric_v1`` on 2026-11-30 -- runs recorded before
    that carry ``gold_labeling_draft_2026-10-26`` / ``False``). Taken from
    that module's constants so the two can never drift apart.
    """

    markdown_emphasis_enabled: bool = False
    #: True when the math verifier (Fix B, Stage 4 / B4) actually ran in this
    #: run -- ``DocGenPipeline(math_verification_enabled=...)``. It is the
    #: *trigger* only: the prompt/declaration-rendering that lets a block
    #: declare calculations is part of the text agent and is on whether or
    #: not this is (so a trigger-off run varies one axis, see the P4 table).
    math_verifier_enabled: bool = False
    dependency_verifier_enabled: bool = False
    #: ``MathVerificationSummary.model_dump()`` for this run (None when the
    #: verifier was off or never reached). A plain dict because
    #: ``src.evaluation`` must not import ``src.core`` (core imports this
    #: module).
    math_verification_summary: Optional[Dict[str, Any]] = None
    #: ``DependencyVerificationSummary.model_dump()`` (Fix C / C4-C5): the
    #: must_reference/must_precede checks and unmapped obligations on the
    #: real execution path. None when that trigger was off or never reached.
    #: ``dependency_verifier_enabled`` above is that trigger -- the
    #: generation side of Fix C (C2) runs regardless of it.
    dependency_verification_summary: Optional[Dict[str, Any]] = None
    plan_doc_version: str = "2026-10-28"
    code_commit: Optional[str] = None
    git_dirty: Optional[bool] = None
    text_agent_prompt_hash: Optional[str] = None
    #: "inline" (the writer declares math_claims, B4) or "extract" (a separate
    #: extraction call does, 2026-11-27); None for runs recorded before it existed
    calc_declaration_mode: Optional[str] = None
    #: I1: "legacy" (the runtime's fixed loops decide checking/repair) or
    #: "controller" (a LangGraph controller episode decides); None before I1
    execution_mode: Optional[str] = None
    #: controller mode: "rule" (first candidate each step) or "llm" (the text
    #: model picks among the same candidates); None otherwise
    controller_policy: Optional[str] = None
    #: controller mode: one report per episode (steps, actions, finish
    #: reason, unresolved artifacts, registered vs live-verdict checks)
    controller_episodes: Optional[List[Dict[str, Any]]] = None
    #: per-section length budget (the Planner's normalized target_words)
    #: vs. prose words actually drafted, built from plan.json and the final
    #: blocks.json files by run_full_pipeline._word_budget_report; None when
    #: the request had no target_length
    word_budget_report: Optional[Dict[str, Any]] = None
    #: markdown_structure check: blocks sent back for Markdown, blocks kept
    #: with Markdown after running out of retries, and final blocks that
    #: still contain Markdown (run_full_pipeline._markdown_structure_report)
    markdown_structure_report: Optional[Dict[str, Any]] = None
    planner_prompt_hash: Optional[str] = None
    text_agent_enabled_validators_snapshot: Dict[str, bool] = Field(default_factory=dict)
    planner_enabled_validators_snapshot: Dict[str, bool] = Field(default_factory=dict)
    assembler_enabled_validators_snapshot: Dict[str, bool] = Field(default_factory=dict)
    rubric_version: Optional[str] = RUBRIC_VERSION
    rubric_finalized: bool = RUBRIC_FINALIZED


class RunResult(BaseModel):
    """Everything the Foundation metrics need about one pipeline run.

    ``run_id`` is the pipeline's existing ``request_id`` string, reused
    rather than duplicated as a separate identity. ``producer_models`` is
    additive beyond the spec's single ``producer_model`` field: this
    pipeline genuinely allows 4 independently-chosen models per run
    (planner/text/image/integrator), so collapsing to one string would lose
    real information for a mixed-model run; ``producer_model`` is kept too,
    set to the text model, since TextAgent is the pipeline's bulk producer.
    """

    run_id: str
    benchmark_id: Optional[str] = None
    producer_model: str
    producer_models: Dict[str, str] = Field(default_factory=dict)
    # The --seed value this run was invoked with, if any (see LLMClient/
    # get_client in run_full_pipeline.py) -- recorded so a run_result.json
    # can be traced back to whether/how it was seeded. None means no seed
    # was requested, not that determinism was achieved; note also that a
    # seed forces temperature=0 for OpenAI models rather than a true seed,
    # since the Responses API has no seed parameter at all.
    seed: Optional[int] = None
    config_name: str = DEFAULT_CONFIG_NAME
    verification_config: VerificationConfigSnapshot = Field(
        default_factory=VerificationConfigSnapshot
    )
    additional_verifier_metadata: AdditionalVerifierRunMetadata = Field(
        default_factory=AdditionalVerifierRunMetadata
    )
    completed: bool
    # More granular than `completed`: which of run_full_pipeline.py's 4
    # outcome buckets this run landed in ("success", "content_generation_error",
    # "integration_error", "compile_error") -- preserved from the pre-Foundation
    # run_result.json shape so no information is lost once this schema
    # becomes the file's top-level shape.
    status: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    compile_success: bool
    compile_result: Optional[CompileResult] = None
    verification_events: List[VerificationEvent] = Field(default_factory=list)
    recovery_events: List[RecoveryEvent] = Field(default_factory=list)
    contract_result: Optional[ContractResult] = None
    total_generation_attempts: int = 0
    total_recovery_attempts: int = 0
    token_usage: Optional[TokenUsage] = None
    elapsed_time: Optional[float] = None
