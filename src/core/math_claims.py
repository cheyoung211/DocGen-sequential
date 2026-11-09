"""``MathClaim`` schema for the "Revision (Additional verifiers)" plan's
Fix B, checklist item B1 ("검사 범위와 claim schema 고정") -- see
``docs/av_stage3_math_verifier.md`` for the MVP scope this schema is pinned
against.

A ``MathClaim`` is the structured record tying one real check's result
(B2's recompute-from-source, B3's shared-value consistency) back to
everything the plan's own text asks for: "block/artifact 버전, 원문 위치,
식 또는 연산, 관측값, 사용한 source 버전, 기호의 의미·scope, 가정, 단위와
허용 오차". It is a reporting/coverage structure, not a new checking
mechanism of its own -- the real checks still live in
``constraint_checks.BasicConstraintChecker`` (B2) and
``shared_value_registry`` (B3); this module only gives their results one
common, auditable shape, built from each check's REAL inputs/outputs
(never reverse-parsed from a free-text ``Evidence.detail`` string, which
would be guessing at what already-structured data the checker actually
had).

``MathCriterionId.LOGICAL_VALIDITY`` is declared but deliberately never
produced by any checker on this branch -- B6 (symbolic/logic review) is
explicit follow-up work, not started here. Keeping the criterion ID
declared now (rather than invented later) lets a future B6 claim reuse
this same coverage-reporting shape instead of a parallel one.
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING, List, Optional

from pydantic import BaseModel, Field

from src.core.schemas import ArtifactRef, CheckOutcome, UnknownReason
from src.core.shared_value_registry import NUMERIC_MATCH_TOLERANCE

if TYPE_CHECKING:
    from src.core.shared_value_registry import SharedValueConsistencyRecord


class MathCriterionId(str, Enum):
    """"계산 정확성, 값 일관성, 논리 타당성에 서로 다른 criterion ID를
    부여한다" (B1's first bullet) -- these three are never collapsed into
    one pass/fail, since a document can be numerically correct but
    inconsistent, or consistent but wrong, or either while the argument
    itself is invalid."""

    CALCULATION_CORRECTNESS = "calculation_correctness"
    VALUE_CONSISTENCY = "value_consistency"
    LOGICAL_VALIDITY = "logical_validity"


class MathClaimKind(str, Enum):
    CALCULATION = "calculation"
    SHARED_VALUE = "shared_value"


class MathClaim(BaseModel):
    """One mathematical assertion this verifier actually evaluated (or
    explicitly could not). ``source_ref`` is ``None`` exactly when this
    claim has no computable source at all (an externally-asserted fact,
    e.g. "the population of X is 1000") -- distinct from a claim that DOES
    have a source but the recompute check still came out UNKNOWN for some
    other reason (bad JSON, missing artifact, unsupported operation); see
    ``MathClaimCoverageReport.externally_sourced_count``."""

    claim_id: str
    kind: MathClaimKind
    criterion_id: MathCriterionId
    artifact_id: str
    #: ``None`` means "version unknown to whoever built this claim" --
    #: never a placeholder like ``1``. A fabricated version would silently
    #: misrepresent provenance for exactly the artifacts this schema
    #: exists to track honestly (see this module's own docstring and
    #: ``ProductionResult``'s identical "honest not-reported" discipline,
    #: ``src/core/schemas.py``).
    artifact_version: Optional[int] = None
    raw_text: str = ""
    matched_at_line: Optional[int] = None
    operation: Optional[str] = None
    #: The claim's own declared operands, when it carries them (B4's
    #: declared calculations). A claim with operands HAS a computable
    #: input even though ``source_ref`` is ``None`` (there is no separate
    #: source artifact) -- it must not be counted as an externally-asserted
    #: fact; see ``MathClaimCoverageReport.externally_sourced_count``.
    operands: Optional[List[float]] = None
    symbol: Optional[str] = None
    observed_value: Optional[float] = None
    expected_value: Optional[float] = None
    source_ref: Optional[ArtifactRef] = None
    scope: str = "global"
    unit: Optional[str] = None
    assumptions: List[str] = Field(default_factory=list)
    tolerance: Optional[float] = None
    outcome: CheckOutcome
    unknown_reason: Optional[UnknownReason] = None

    def model_post_init(self, __context: object) -> None:
        if self.outcome == CheckOutcome.UNKNOWN and self.unknown_reason is None:
            raise ValueError("MathClaim with outcome=UNKNOWN requires unknown_reason.")


class MathClaimCoverageReport(BaseModel):
    """Aggregate counts derived live from ``claims``, never a separately
    stored/maintained field -- the same "single source of truth" discipline
    ``DependencyVerificationResult`` already applies to C3's records."""

    claims: List[MathClaim] = Field(default_factory=list)

    @property
    def total_claims(self) -> int:
        return len(self.claims)

    @property
    def checked_claims(self) -> int:
        return sum(1 for c in self.claims if c.outcome != CheckOutcome.UNKNOWN)

    @property
    def pass_count(self) -> int:
        return sum(1 for c in self.claims if c.outcome == CheckOutcome.PASS)

    @property
    def fail_count(self) -> int:
        return sum(1 for c in self.claims if c.outcome == CheckOutcome.FAIL)

    @property
    def unknown_count(self) -> int:
        return sum(1 for c in self.claims if c.outcome == CheckOutcome.UNKNOWN)

    @property
    def externally_sourced_count(self) -> int:
        """CALCULATION claims with no computable source at all --
        distinct from a sourced claim that happened to come out UNKNOWN
        for some other reason (see this module's docstring). Restricted
        to ``MathClaimKind.CALCULATION``: a SHARED_VALUE claim always has
        a real source SECTION by construction (``check_shared_value_
        consistency`` always takes a ``source_section_id``) -- a caller
        that simply didn't pass a resolved ``ArtifactRef`` into
        ``math_claims_for_shared_value_record`` is a reporting gap, not
        the same "no source exists at all" fact this count is for."""
        return sum(
            1 for c in self.claims
            if c.kind == MathClaimKind.CALCULATION and c.source_ref is None and not c.operands
        )


def math_claim_for_recompute(
    *,
    claim_id: str,
    artifact: ArtifactRef,
    operation: str,
    observed_value: float,
    expected_value: Optional[float],
    outcome: CheckOutcome,
    source_ref: Optional[ArtifactRef] = None,
    unknown_reason: Optional[UnknownReason] = None,
    scope: str = "global",
    unit: Optional[str] = None,
    assumptions: Optional[List[str]] = None,
    tolerance: Optional[float] = None,
    raw_text: str = "",
) -> MathClaim:
    """Builds a B2 (recompute) ``MathClaim`` from a check's own real
    inputs/outputs -- the caller already has every one of these values
    from the same call that produced the corresponding ``Evidence``
    (``constraint_checks.BasicConstraintChecker._check_recompute*``); this
    function never re-derives them by parsing that ``Evidence``'s
    free-text ``detail``."""
    return MathClaim(
        claim_id=claim_id,
        kind=MathClaimKind.CALCULATION,
        criterion_id=MathCriterionId.CALCULATION_CORRECTNESS,
        artifact_id=artifact.artifact_id,
        artifact_version=artifact.version,
        raw_text=raw_text,
        operation=operation,
        observed_value=observed_value,
        expected_value=expected_value,
        source_ref=source_ref,
        scope=scope,
        unit=unit,
        assumptions=list(assumptions or []),
        tolerance=tolerance,
        outcome=outcome,
        unknown_reason=unknown_reason,
    )


def math_claims_for_shared_value_record(
    record: "SharedValueConsistencyRecord",
    *,
    target_ref: Optional[ArtifactRef] = None,
    source_ref: Optional[ArtifactRef] = None,
) -> List[MathClaim]:
    """Builds B3 ``MathClaim`` entries from a ``SharedValueConsistencyRecord``.
    Three independent kinds of fact, each preserved as its own claim(s)
    rather than one collapsing into or hiding another:

    1. One claim per TARGET USAGE of a symbol in ``checked_semantic_ids``
       (both a source definition and at least one target restatement were
       found) -- PASS or FAIL depending on whether THAT SPECIFIC usage's
       own number agreed with the source, never one claim per symbol
       covering every usage at once (a symbol restated more than once,
       e.g. once correctly then once wrong, needs its own claim per
       occurrence so a FAIL claim's evidence always points at the actual
       mismatching restatement, not an arbitrary one).
    2. One UNKNOWN claim per symbol in ``unresolved_semantic_ids`` (no
       source definition, an ambiguous source definition, or no target
       restatement). A review caught an earlier version of this function
       silently dropping these: it iterated only ``checked_semantic_ids``,
       so a dependency where ``n`` matched but a second required symbol
       ``k`` had no source definition converted to a single PASS claim
       for ``n`` with the record's own overall UNKNOWN nowhere to be
       found in the claims.
    3. One claim for the declared scope/unit/assumptions comparison
       (``record.context_outcome``), when there was anything to compare
       at all -- kept separate from any one symbol's numeric claim so
       "the numbers agree but the declared assumptions differ" cannot
       collapse into a bare PASS (the same review's second finding: a
       record that came out FAIL purely from a context mismatch, with
       every checked symbol's own numbers agreeing, converted to nothing
       but PASS claims).

    If none of the three produce anything (e.g. no ``relevant_symbols``
    configured at all, or every one was marked not-applicable), exactly
    one claim carrying the record's own aggregate outcome is produced
    instead, so the claim-level coverage total never silently drops an
    obligation that generated no per-symbol or per-context detail.

    ``target_ref``/``source_ref`` are the REAL, already-resolved
    ``ArtifactRef``s for the target/source sections this record checked
    -- the caller (whoever ran ``check_shared_value_consistency``
    against a real ``ArtifactGraphStore``) already has these; this
    function never fabricates a version number when they are omitted
    (``MathClaim.artifact_version`` stays honestly ``None`` instead of a
    guessed ``1`` -- the exact bug an earlier review caught in an even
    earlier version of this function). A SHARED_VALUE claim's
    ``source_ref`` is passed straight through (possibly ``None``, if the
    caller genuinely doesn't have it yet) -- never read as "externally
    sourced" the way a CALCULATION claim's missing ``source_ref`` is,
    since a shared-value obligation always has a real source SECTION by
    construction; see ``MathClaimCoverageReport.externally_sourced_count``."""
    artifact_id = target_ref.artifact_id if target_ref else record.target_section_id
    artifact_version = target_ref.version if target_ref else None

    definitions_by_id = {d.semantic_id: d for d in record.source_definitions}
    usages_by_id: dict = {}
    for usage in record.target_usages:
        usages_by_id.setdefault(usage.semantic_id, []).append(usage)

    claims: List[MathClaim] = []

    for semantic_id in record.unresolved_semantic_ids:
        definition = definitions_by_id.get(semantic_id)
        usages = usages_by_id.get(semantic_id, [])
        claims.append(
            MathClaim(
                claim_id=f"{record.dependency_id}::{record.target_section_id}::{semantic_id}",
                kind=MathClaimKind.SHARED_VALUE,
                criterion_id=MathCriterionId.VALUE_CONSISTENCY,
                artifact_id=artifact_id,
                artifact_version=artifact_version,
                raw_text=record.unresolved_detail_by_id.get(semantic_id, ""),
                matched_at_line=usages[0].matched_at_line if usages else None,
                symbol=semantic_id,
                observed_value=usages[0].value if usages else None,
                expected_value=definition.value if definition else None,
                source_ref=source_ref,
                scope=definition.scope if definition else "global",
                unit=definition.unit if definition else None,
                assumptions=list(definition.assumptions) if definition else [],
                outcome=CheckOutcome.UNKNOWN,
                unknown_reason=record.unresolved_reason_by_id.get(
                    semantic_id, UnknownReason.NOT_REPRESENTABLE
                ),
            )
        )

    for semantic_id in record.checked_semantic_ids:
        definition = definitions_by_id.get(semantic_id)
        usages = usages_by_id.get(semantic_id, [])
        # One claim PER TARGET USAGE, not one claim per symbol: a symbol
        # restated more than once in the target (e.g. "n = 10" then later
        # "n = 20") used to collapse into a single claim built from
        # usages[0] alone, with its outcome decided by whether ANY usage
        # mismatched -- so a claim could read outcome=FAIL while its own
        # observed_value/raw_text/matched_at_line still pointed at the
        # FIRST, MATCHING usage, self-contradictory evidence that can't
        # actually locate the real mismatch for a reader or a later
        # selective-repair step. Each usage's own outcome is recomputed
        # directly against the source definition's value, using the exact
        # same comparison and tolerance `check_shared_value_consistency`
        # itself already used to decide whether to record that usage in
        # `mismatches` -- never re-derived by string-matching that
        # aggregate list, which ties a PASS/FAIL outcome to a specific
        # usage's own evidence only by coincidence of ordering.
        #
        # ``occurrence_index`` (not just ``matched_at_line``) is part of
        # the claim_id: two usages of the SAME symbol on the SAME line
        # (e.g. "n = 10, then n = 20" restated in one sentence) produced
        # colliding IDs before this index was added -- a real bug, since a
        # caller storing claims keyed by claim_id would silently drop one
        # of the two (a PASS and a FAIL for the same symbol) depending on
        # write order.
        for occurrence_index, usage in enumerate(usages):
            usage_outcome = (
                CheckOutcome.FAIL
                if definition is not None
                and abs(usage.value - definition.value) > NUMERIC_MATCH_TOLERANCE
                else CheckOutcome.PASS
            )
            claims.append(
                MathClaim(
                    claim_id=(
                        f"{record.dependency_id}::{record.target_section_id}::"
                        f"{semantic_id}::line{usage.matched_at_line}::occ{occurrence_index}"
                    ),
                    kind=MathClaimKind.SHARED_VALUE,
                    criterion_id=MathCriterionId.VALUE_CONSISTENCY,
                    artifact_id=artifact_id,
                    artifact_version=artifact_version,
                    raw_text=usage.raw_text,
                    matched_at_line=usage.matched_at_line,
                    symbol=semantic_id,
                    observed_value=usage.value,
                    expected_value=definition.value if definition else None,
                    source_ref=source_ref,
                    scope=definition.scope if definition else "global",
                    unit=definition.unit if definition else None,
                    assumptions=list(definition.assumptions) if definition else [],
                    # checked_semantic_ids only ever contains a symbol once
                    # both a source definition and a target usage were
                    # actually found (check_shared_value_consistency's own
                    # construction) -- so a per-usage claim here is always
                    # PASS or FAIL, never UNKNOWN.
                    outcome=usage_outcome,
                )
            )

    if record.context_outcome is not None:
        claims.append(
            MathClaim(
                claim_id=f"{record.dependency_id}::{record.target_section_id}::context",
                kind=MathClaimKind.SHARED_VALUE,
                criterion_id=MathCriterionId.VALUE_CONSISTENCY,
                artifact_id=artifact_id,
                artifact_version=artifact_version,
                raw_text=record.context_detail,
                source_ref=source_ref,
                outcome=record.context_outcome,
                unknown_reason=(
                    UnknownReason.NOT_REPRESENTABLE
                    if record.context_outcome == CheckOutcome.UNKNOWN
                    else None
                ),
            )
        )

    if not claims:
        # Nothing checked, nothing unresolved, no declared-context
        # mismatch either -- e.g. no relevant_symbols configured at all,
        # or every relevant_symbols entry was marked not-applicable. The
        # obligation itself must still produce exactly one claim so the
        # claim-level coverage total never silently drops it.
        claims.append(
            MathClaim(
                claim_id=f"{record.dependency_id}::{record.target_section_id}",
                kind=MathClaimKind.SHARED_VALUE,
                criterion_id=MathCriterionId.VALUE_CONSISTENCY,
                artifact_id=artifact_id,
                artifact_version=artifact_version,
                raw_text=record.detail,
                source_ref=source_ref,
                outcome=record.outcome,
                unknown_reason=record.unknown_reason,
            )
        )

    return claims


__all__ = [
    "MathCriterionId",
    "MathClaimKind",
    "MathClaim",
    "MathClaimCoverageReport",
    "math_claim_for_recompute",
    "math_claims_for_shared_value_record",
]
