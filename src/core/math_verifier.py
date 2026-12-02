"""``MathVerifier`` and its input provider -- Fix B / B4 of the "Additional
verifiers" plan ("기존 check 도구에 MathVerifier를 연결하고,
ConstraintProvider가 실제 검증 입력을 공급하도록 한다. 검사 비용·timeout·
UNKNOWN을 공통 observation과 로그에 반영한다").

The plan's own description: ``MathVerifier`` is "하나의 LLM agent가 아니라
계산 도구와 결과 정리 계층이다. ConstraintProvider와 저장된 claim/source에서
검증 입력을 구성해 rule-based와 LLM controller가 같은 근거로 검사할 수 있게
한다." This module is exactly those two layers and nothing smarter:

- ``MathConstraintProvider`` builds the verification inputs from the claims
  STORED inside an artifact (``ContentBlock.math_claims``, rendered and
  anchored by ``math_declarations``), as a real ``repair_operations.
  ConstraintProvider`` that also exposes ``context_for`` -- the duck-typed
  hook both real call sites (``RepairOperationExecutor._check``,
  ``RuleBasedController.decide``) already thread into ``CheckCall.context``
  via ``repair_operations._context_for_check``. No new calling convention.
- ``MathVerifier`` is a ``Validator`` that DELEGATES every decision to
  ``constraint_checks.BasicConstraintChecker`` (never a second copy of the
  arithmetic) and adds only what that checker has no place for: a
  per-constraint latency, a cooperative time budget, and a coverage report
  that states -- in numbers -- what was and was not checked.

Cost accounting (the plan's "이중 집계되지 않도록"): ``ToolExecutor``
already charges the whole ``CheckCall`` once (``CostRecord(stage=
"tool_executor:check")``, wall clock, zero tokens). The per-constraint
``Evidence.latency_s`` and the report's totals are a *breakdown inside*
that one record, never a second ``CostRecord`` -- nothing here calls
``store.record_cost``.

Timeout, stated exactly: the time budget is **cooperative and checked
between constraints**. A constraint not reached before the deadline is
UNKNOWN/``SOLVER_TIMEOUT`` ("not reached"), never PASS. A single
constraint is bounded by input size (``recompute_ops.MAX_RECOMPUTE_
INPUTS``) rather than preempted -- every operation is one linear pass, so
this is a size bound, not a hard wall-clock kill, and it is not described
as one.

Coverage, stated exactly: a block with no declared claim yields no PASS --
it yields a report row saying ``0`` declared claims and how many standalone
numeric literals in its text are not tied to any claim. That count is a
*candidate finder's* output (``find_bare_number_tokens``); it never turns
into a verdict, in either direction.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.common.schemas import ContentBlock, DeclaredCalculation
from src.core.artifact_graph import ArtifactGraphStore
from src.core.constraint_checks import BasicConstraintChecker
from src.core.dependency_mapping import CrossSectionObligation
from src.core.document_text import parse_content_blocks, section_text
from src.core.math_claims import MathClaim, MathClaimCoverageReport, math_claim_for_recompute
from src.core.math_declarations import observed_value
from src.core.recompute_ops import compute_operation, is_supported_operation
from src.core.schemas import (
    ArtifactKind,
    ArtifactRef,
    CheckOutcome,
    Constraint,
    ConstraintKind,
    Evidence,
    UnknownReason,
)
from src.core.shared_value_registry import find_bare_number_tokens, find_symbol_value_occurrences

MATH_CONSTRAINT_PREFIX = "math::"
_SEPARATOR = "::"


def math_constraint_id(artifact_id: str, block_id: Optional[str], claim_id: str) -> str:
    return _SEPARATOR.join([MATH_CONSTRAINT_PREFIX.rstrip(":"), artifact_id, block_id or "", claim_id])


def parse_math_constraint_id(constraint_id: str) -> Optional[Tuple[str, Optional[str], str]]:
    """``(artifact_id, block_id, claim_id)`` for an id made by
    ``math_constraint_id``, else ``None``. Ids are built here, so this is a
    parse of our own format, not a guess about foreign ones."""
    parts = constraint_id.split(_SEPARATOR)
    if len(parts) != 4 or parts[0] != MATH_CONSTRAINT_PREFIX.rstrip(":"):
        return None
    return parts[1], (parts[2] or None), parts[3]


class MathVerifierPolicy(BaseModel):
    """Verifier-side parameters -- deliberately NOT part of a declared
    claim (a model that could choose its own tolerance could pass any
    wrong result). Relative 1e-9 absorbs binary floating-point noise
    (``0.1 + 0.2`` vs ``0.3``) without ever excusing a wrong number; a
    claim that displays rounded digits is compared after rounding both
    sides to ``decimals`` instead."""

    tolerance: float = 1e-9
    tolerance_mode: str = "relative"


class MathConstraintProvider:
    """A ``ConstraintProvider`` (``__call__``) plus ``context_for`` for
    RECOMPUTE constraints derived from claims stored in a BLOCK or SECTION
    artifact's content. Reads the version ``ref`` names, nothing else --
    callers pass ``store.latest(...).ref`` (both real call sites do), so
    the verified claims are always the live ones.

    An artifact whose content is not a block/section envelope, or which
    declares no claim, yields ``[]``: "nothing declared" is the honest
    answer, and ``MathVerifier``'s report states it. A claim whose
    operation is unsupported is still given a constraint -- the checker
    answers UNKNOWN/NOT_REPRESENTABLE for it -- so an unverifiable
    declaration stays visible instead of silently vanishing.
    """

    def __init__(
        self,
        store: ArtifactGraphStore,
        policy: Optional[MathVerifierPolicy] = None,
        *,
        kinds: Tuple[ArtifactKind, ...] = (ArtifactKind.BLOCK, ArtifactKind.SECTION),
    ) -> None:
        """``kinds`` restricts which artifact kinds yield constraints. A
        caller that checks claims block by block (the legacy-pipeline
        runtime) passes ``(BLOCK,)`` so the same claim is never ALSO
        checked a second time through its enclosing SECTION."""
        self._store = store
        self._policy = policy or MathVerifierPolicy()
        self._kinds = kinds

    def _declared(self, ref: ArtifactRef) -> List[Tuple[ContentBlock, DeclaredCalculation]]:
        if ref.kind not in self._kinds:
            return []
        stored = self._store.get_version(ref.artifact_id, ref.version)
        if stored is None:
            return []
        blocks = parse_content_blocks(stored.content) or []
        return [(block, claim) for block in blocks for claim in block.math_claims]

    def __call__(self, ref: ArtifactRef) -> List[Constraint]:
        return [
            Constraint(
                constraint_id=math_constraint_id(ref.artifact_id, block.block_id, claim.claim_id),
                kind=ConstraintKind.RECOMPUTE,
                description=(
                    f"declared {claim.operation} in block {block.block_id!r} recomputes to the "
                    "result stated in its text"
                ),
            )
            for block, claim in self._declared(ref)
        ]

    def context_for(self, ref: ArtifactRef) -> Dict[str, Any]:
        recompute: Dict[str, Any] = {}
        for block, claim in self._declared(ref):
            entry: Dict[str, Any] = {
                "operation": claim.operation,
                "operands": list(claim.operands),
                "observed": observed_value(claim),
                "anchor_block_id": block.block_id,
                "tolerance": self._policy.tolerance,
                "tolerance_mode": self._policy.tolerance_mode,
            }
            if claim.decimals is not None:
                entry["round_to"] = claim.decimals
            if claim.result_anchors:
                # Only a rendered claim has an anchor. A claim without one
                # is passed without it, and the checker then answers
                # UNKNOWN ("observed is not anchored") -- the verdict is
                # withheld, never guessed from the first number found.
                anchor = claim.result_anchors[0]
                entry["observed_anchor"] = {"line": anchor.line, "offset": anchor.offset}
            recompute[math_constraint_id(ref.artifact_id, block.block_id, claim.claim_id)] = entry
        return {"recompute": recompute}


class CompositeConstraintProvider:
    """Several ``ConstraintProvider``s behind one -- the controller and the
    repair executor hold exactly one provider, and the dependency and math
    families come from different classes. ``context_for`` merges each
    provider's context one level deep (``{"dependency": {...}}`` and
    ``{"recompute": {...}}`` are different keys, but two providers could
    both contribute to the same key); a duplicate constraint id is a
    configuration error and raises, because two constraints with one id
    would silently overwrite each other's context."""

    def __init__(self, *providers: Callable[[ArtifactRef], List[Constraint]]) -> None:
        self._providers = providers

    def __call__(self, ref: ArtifactRef) -> List[Constraint]:
        merged: List[Constraint] = []
        seen: set = set()
        for provider in self._providers:
            for constraint in provider(ref):
                if constraint.constraint_id in seen:
                    raise ValueError(f"duplicate constraint_id {constraint.constraint_id!r} from composed providers")
                seen.add(constraint.constraint_id)
                merged.append(constraint)
        return merged

    def context_for(self, ref: ArtifactRef) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        for provider in self._providers:
            context_for = getattr(provider, "context_for", None)
            if not callable(context_for):
                continue
            for key, value in context_for(ref).items():
                if isinstance(value, dict) and isinstance(merged.get(key), dict):
                    overlap = set(merged[key]) & set(value)
                    if overlap:
                        raise ValueError(f"context key {key!r}: duplicate entries {sorted(overlap)} from composed providers")
                    merged[key] = {**merged[key], **value}
                else:
                    merged[key] = value
        return merged


class SharedValueDeclarationResolver:
    """Derives, from the blocks' own ``shared_values`` declarations, the
    explicit per-obligation inputs ``shared_value_registry`` demands and
    never infers: which symbols a source/target pair shares, and their
    declared scope/unit/assumptions. Plugged into
    ``DependencyConstraintProvider`` as its ``extra_context_resolver``.

    A symbol is relevant to an obligation only when the SOURCE section
    declares ``role="define"`` for it AND the TARGET section declares
    ``role="use"`` -- both sides opted in, so an independent worked example
    that happens to reuse the letter ``n`` (declares nothing) is never
    compared. The registry's config carries ONE scope/unit/assumptions per
    side per obligation, not one per symbol, so when the declarations that
    would feed one side disagree among themselves the resolver returns NO
    relevant symbols (and says why in ``conflicts``) instead of picking one:
    the registry then answers UNKNOWN. Silently comparing under a guessed
    unit could PASS a unit mismatch, which is the one direction that must
    not happen. Per-symbol context is a documented limit of this stage.

    A symbol whose source ``define`` scope differs from its target ``use``
    scope is NOT compared (B5): two declarations that name different scopes
    are, by the declarations' own words, two different objects -- the
    plan's "다른 예제의 n 값은 다를 수 있다". Passing the two scopes through
    to the registry instead (what B4 did) made it report a scope difference
    as a FAIL, i.e. a false positive on exactly the legitimate case. The
    symbol is listed in ``not_compared`` with the reason; it is neither a
    PASS nor a FAIL, and when it was the only shared symbol the obligation
    stays UNKNOWN, never satisfied."""

    def __init__(self, store: ArtifactGraphStore) -> None:
        self._store = store
        self.conflicts: Dict[str, str] = {}
        #: obligation key -> {symbol: why it was left out of the comparison}
        self.not_compared: Dict[str, Dict[str, str]] = {}

    def _declarations(self, section_id: Optional[str], role: str) -> Dict[str, List[Any]]:
        if not section_id:
            return {}
        stored = self._store.latest(section_id)
        if stored is None:
            return {}
        declared: Dict[str, List[Any]] = {}
        for block in parse_content_blocks(stored.content) or []:
            for value in block.shared_values:
                if value.role == role:
                    declared.setdefault(value.symbol, []).append(value)
        return declared

    @staticmethod
    def _context(declarations: List[Any]) -> Optional[Tuple[str, Optional[str], Optional[Tuple[str, ...]]]]:
        """The single (scope, unit, assumptions) every declaration agrees
        on, or ``None`` if they disagree."""
        contexts = {
            (d.scope, d.unit, tuple(d.assumptions) if d.assumptions is not None else None) for d in declarations
        }
        return next(iter(contexts)) if len(contexts) == 1 else None

    def __call__(self, obligation: CrossSectionObligation) -> Dict[str, Any]:
        source_decls = self._declarations(obligation.matched_source_section_id, "define")
        target_decls = self._declarations(obligation.matched_target_section_id, "use")
        shared = [symbol for symbol in source_decls if symbol in target_decls]
        key = f"{obligation.dependency_id}::{obligation.target_section_id}"
        if not shared:
            self.not_compared.pop(key, None)
            return {}

        # Different declared scopes = different objects: leave the symbol out.
        # A source that declares the symbol but never states a value for it
        # (2026-12-02: "the sample size n" with no "n = 7") has nothing
        # numeric to compare either -- out of scope, not an UNKNOWN verdict.
        stored_source = self._store.latest(obligation.matched_source_section_id) \
            if obligation.matched_source_section_id else None
        source_text = section_text(stored_source.content) if stored_source is not None else None
        left_out: Dict[str, str] = {}
        comparable: List[str] = []
        for symbol in shared:
            source_scopes = {d.scope for d in source_decls[symbol]}
            target_scopes = {d.scope for d in target_decls[symbol]}
            if len(source_scopes) == 1 and len(target_scopes) == 1 and source_scopes != target_scopes:
                left_out[symbol] = (
                    f"declared scope differs (source '{next(iter(source_scopes))}' vs. target "
                    f"'{next(iter(target_scopes))}') -- a different object, not compared"
                )
            elif source_text is not None and not find_symbol_value_occurrences(source_text, symbol):
                left_out[symbol] = (
                    "the source declares the symbol but its text states no value for it -- nothing numeric "
                    "to compare"
                )
            else:
                comparable.append(symbol)
        if left_out:
            self.not_compared[key] = left_out
        else:
            self.not_compared.pop(key, None)
        shared = comparable
        if not shared:
            return {}

        source_ctx = self._context([d for s in shared for d in source_decls[s]])
        target_ctx = self._context([d for s in shared for d in target_decls[s]])
        if source_ctx is None or target_ctx is None:
            self.conflicts[key] = (
                f"declared scope/unit/assumptions disagree among {shared} on the "
                f"{'source' if source_ctx is None else 'target'} side -- no symbol compared"
            )
            return {}
        self.conflicts.pop(key, None)
        extra: Dict[str, Any] = {
            "relevant_symbols": shared,
            "source_scope": source_ctx[0],
            "target_scope": target_ctx[0],
            "source_unit": source_ctx[1],
            "target_unit": target_ctx[1],
        }
        if source_ctx[2] is not None:
            extra["source_assumptions"] = list(source_ctx[2])
        if target_ctx[2] is not None:
            extra["target_assumptions"] = list(target_ctx[2])
        return extra


class UncoveredLiteral(BaseModel):
    block_id: Optional[str]
    line: int
    raw: str


class MathVerificationReport(BaseModel):
    """What one ``MathVerifier.check()`` call did and did not cover -- the
    plan's "coverage·UNKNOWN·비용 보고". Counts are derived from ``claims``
    (``MathClaimCoverageReport``), never stored separately."""

    artifact: ArtifactRef
    claims: List[MathClaim] = Field(default_factory=list)
    blocks_inspected: List[str] = Field(default_factory=list)
    blocks_without_declared_claims: List[str] = Field(default_factory=list)
    uncovered_literal_count: int = 0
    uncovered_literals: List[UncoveredLiteral] = Field(default_factory=list)
    latency_s_total: float = 0.0
    timed_out_constraint_ids: List[str] = Field(default_factory=list)

    @property
    def coverage(self) -> MathClaimCoverageReport:
        return MathClaimCoverageReport(claims=self.claims)


_MAX_LISTED_UNCOVERED = 20


class MathVerifier:
    """A ``Validator`` that delegates every constraint to
    ``BasicConstraintChecker`` and wraps each call with latency, a
    cooperative deadline, and a coverage report -- see the module
    docstring. Drop-in for ``ToolExecutor(checker=...)``."""

    def __init__(
        self,
        store: ArtifactGraphStore,
        *,
        inner: Optional[BasicConstraintChecker] = None,
        time_budget_s: Optional[float] = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._store = store
        self._inner = inner or BasicConstraintChecker(store)
        self._time_budget_s = time_budget_s
        self._clock = clock
        self.last_report: Optional[MathVerificationReport] = None
        self.reports: List[MathVerificationReport] = []

    @property
    def config(self) -> Dict[str, bool]:
        return self._inner.config

    def set_enabled(self, kind: ConstraintKind, enabled: bool) -> None:
        self._inner.set_enabled(kind, enabled)

    def check(
        self,
        artifact: ArtifactRef,
        constraints: List[Constraint],
        context: Optional[Dict[str, Any]] = None,
    ) -> List[Evidence]:
        context = context or {}
        started = self._clock()
        deadline = None if self._time_budget_s is None else started + self._time_budget_s
        evidence: List[Evidence] = []
        timed_out: List[str] = []
        for constraint in constraints:
            if deadline is not None and self._clock() > deadline:
                timed_out.append(constraint.constraint_id)
                evidence.append(
                    Evidence(
                        constraint_id=constraint.constraint_id,
                        outcome=CheckOutcome.UNKNOWN,
                        checked_artifact=artifact,
                        detail=(
                            f"math verification time budget ({self._time_budget_s}s) was exhausted "
                            "before this constraint was reached -- not checked"
                        ),
                        unknown_reason=UnknownReason.SOLVER_TIMEOUT,
                        # Not run at all: "not measured" (None), not a 0.0
                        # that would read as a real, instantaneous check.
                        latency_s=None,
                    )
                )
                continue
            item_start = self._clock()
            produced = self._inner.check(artifact, [constraint], context)
            elapsed = self._clock() - item_start
            evidence.extend(item.model_copy(update={"latency_s": elapsed}) for item in produced)

        report = self._build_report(artifact, evidence, context, timed_out, self._clock() - started)
        self.last_report = report
        self.reports.append(report)
        return evidence

    def _build_report(
        self,
        artifact: ArtifactRef,
        evidence: Sequence[Evidence],
        context: Dict[str, Any],
        timed_out: List[str],
        elapsed: float,
    ) -> MathVerificationReport:
        recompute_ctx: Dict[str, Dict[str, Any]] = context.get("recompute", {})
        claims: List[MathClaim] = []
        for item in evidence:
            parsed = parse_math_constraint_id(item.constraint_id)
            entry = recompute_ctx.get(item.constraint_id)
            if parsed is None or entry is None:
                continue
            _, block_id, claim_id = parsed
            operation = str(entry.get("operation"))
            operands = entry.get("operands") or []
            expected: Optional[float] = None
            if is_supported_operation(operation):
                # Reporting only -- the verdict above was decided by the
                # checker; a failure here just leaves expected_value unset.
                try:
                    expected = compute_operation(operation, [float(n) for n in operands])
                except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                    expected = None
            claim = math_claim_for_recompute(
                claim_id=item.constraint_id,
                artifact=artifact,
                operation=operation,
                observed_value=float(entry.get("observed", 0.0)),
                expected_value=expected,
                outcome=item.outcome,
                unknown_reason=item.unknown_reason,
                tolerance=entry.get("tolerance"),
                raw_text=f"block {block_id!r} claim {claim_id!r}: {operation}({operands})",
            )
            claim = claim.model_copy(
                update={
                    "operands": [float(n) for n in operands],
                    "matched_at_line": (entry.get("observed_anchor") or {}).get("line"),
                }
            )
            claims.append(claim)

        blocks_inspected: List[str] = []
        without_claims: List[str] = []
        uncovered_all: List[UncoveredLiteral] = []
        stored = self._store.get_version(artifact.artifact_id, artifact.version)
        for block in (parse_content_blocks(stored.content) if stored is not None else None) or []:
            block_name = block.block_id or ""
            blocks_inspected.append(block_name)
            if not block.math_claims:
                without_claims.append(block_name)
            covered = {
                anchor.offset
                for claim in block.math_claims
                for anchor in (list(claim.result_anchors) + [a for group in claim.operand_anchors for a in group])
            }
            for token in find_bare_number_tokens(block.content):
                if token.start not in covered:
                    uncovered_all.append(UncoveredLiteral(block_id=block.block_id, line=token.line, raw=token.raw))

        return MathVerificationReport(
            artifact=artifact,
            claims=claims,
            blocks_inspected=blocks_inspected,
            blocks_without_declared_claims=without_claims,
            uncovered_literal_count=len(uncovered_all),
            uncovered_literals=uncovered_all[:_MAX_LISTED_UNCOVERED],
            latency_s_total=elapsed,
            timed_out_constraint_ids=timed_out,
        )


__all__ = [
    "CompositeConstraintProvider",
    "MATH_CONSTRAINT_PREFIX",
    "MathConstraintProvider",
    "MathVerificationReport",
    "MathVerifier",
    "MathVerifierPolicy",
    "SharedValueDeclarationResolver",
    "UncoveredLiteral",
    "math_constraint_id",
    "parse_math_constraint_id",
]
