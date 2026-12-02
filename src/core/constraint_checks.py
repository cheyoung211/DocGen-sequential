"""Basic constraint checking over the Stage 2 artifact graph (Stage 3 of the
"Revision 2026.10.15" plan, checklist item 2: "참조·필수 구성요소·숫자
재계산부터 구현하고, 필요한 좁은 제약군에만 solver를 적용한다").

``BasicConstraintChecker`` implements the Stage 1 ``Validator`` Protocol
(``src/core/interfaces.py``) -- it is not a new, parallel interface. It
operates purely over ``ArtifactGraphStore``/``ArtifactRef``/``Constraint``,
decoupled from the legacy ``ContentBlock``/``LayoutBlock`` domain that
``adapters.TextAgentValidatorAdapter`` wraps: the two ``Validator``
implementations check different things at different layers and neither
replaces the other.

Covers two of ``ConstraintKind``'s four families this stage:

- ``SCHEMA_CONTRACT``: both "참조 무결성" (reference integrity) and "필수
  구성요소" (required-component presence) collapse to the same mechanism
  here -- every ``ArtifactRef`` named in ``Constraint.applies_to`` must
  resolve to a real, stored ``(artifact_id, version)`` **of the exact
  ``kind`` it claims** -- a Stage 3 review found the first pass only
  checked id/version existence, so a constraint requiring a TABLE
  silently PASSed against a real, stored DEFINITION that merely happened
  to share the same id/version. Listing a required component's ref is
  indistinguishable, at this level, from listing a referenced target's
  ref; both are "this must exist, as this kind". **This cannot detect a
  reference that exists in an artifact's raw *content* but was never
  declared in ``applies_to``** -- that would be real reference-scanning,
  which Stage 2 already deferred explicitly
  (``docs/stage2_artifact_graph.md``, "하지 않은 것": "실제 레퍼런스 스캔
  기반 INFERRED edge 자동 탐지"). This checker only ever answers "are the
  artifacts this constraint says must exist actually there, as the kind
  claimed", not "does this artifact's content actually cite them".
- ``RECOMPUTE``: **two distinct modes, named precisely because a Stage 3
  review found the original single mode was accurately described only as
  numeric *comparison*, not *recomputation*:**

  1. **Direct comparison** (the original mode): caller supplies both
     ``expected``/``observed`` already computed, via
     ``context["recompute"][constraint_id] = {"expected": ..., "observed":
     ..., "tolerance": ..., "source_refs": [...]}``. This checker only
     compares the two numbers -- it does not compute ``expected`` itself,
     so describing this mode alone as "숫자 재계산" (numeric
     *recomputation*) would overstate what it does; "숫자 비교" (numeric
     comparison) is the accurate description.
  2. **Recompute from a structured source artifact** (added in the same
     review, to actually earn the "재계산" claim): caller supplies
     ``{"source_ref": ArtifactRef, "operation": "sum", "observed": ...,
     "tolerance": ...}``. This checker itself reads
     ``source_ref``'s stored content from the ``ArtifactGraphStore``,
     parses it as a JSON array of numbers, and computes ``expected`` via
     the named operation -- today only ``"sum"`` (deliberately one
     narrow, concrete case, not a general expression evaluator; any other
     operation name is UNKNOWN/NOT_REPRESENTABLE). ``expected`` is
     genuinely recomputed from a versioned artifact here, not merely
     handed in.

  3. **Recompute from the claim's own declared operands** (B4): caller
     supplies ``{"operation": ..., "operands": [...], "observed": ...,
     "observed_anchor": ..., "anchor_block_id": ...}`` with no
     ``source_ref``. This checker applies the operation itself, via the same
     ``_expected_from_numbers`` the stored-source mode uses. It establishes
     that the stated result follows from the stated operands -- not that
     the operands are right -- so it is NOT the independent-source mode and
     says so in its evidence detail. ``anchor_block_id`` names the block
     whose text (inside a producer's JSON envelope, see ``document_text``)
     the anchor was computed against.

  **All modes need the observed value anchored in the document
  (Stage 3 scope fixing, 2026-11-09).** A PASS/FAIL is a claim about the
  checked artifact, so ``observed`` -- which arrives as caller metadata --
  must be tied to the document: ``values["observed_anchor"] = {"line": N
  [, "offset": K]}`` plus a standalone numeric literal equal to
  ``observed`` at that place in the checked artifact's content
  (``shared_value_registry.find_bare_number_tokens``). Without it the
  verdict is withheld as UNKNOWN: recomputing ``expected`` from a source
  and comparing it to metadata the document may not even state verifies
  nothing about the document. The anchor shows the literal is present as a
  standalone number there, not what role it plays in the sentence --
  rendering the number from a structured claim (operation, source ref,
  observed), so the role is known by construction, is the generation
  stage's job (B4). Direct-comparison mode's ``expected`` is
  caller-trusted, not independently recomputed; only the source mode earns
  "독립 재계산".

  Both modes resolve every artifact ref the verdict actually consulted --
  ``constraint.applies_to`` merged with whichever mode-specific ref(s) the
  caller additionally supplies (direct mode: ``source_refs``; recompute
  mode: ``source_ref`` itself) -- via ``_resolve_input_refs``, which
  existence-checks each one *right now* and splits the result: resolved
  refs go on ``Evidence.input_versions``, refs whose exact
  ``(artifact_id, version)`` does not resolve go on
  ``Evidence.missing_inputs``, as the full ref, never just an id. Three
  Stage 3 reviews shaped this: (1) merging ``source_refs`` only, not
  ``applies_to`` too, left a caller who declared the source solely via
  ``applies_to`` (a legitimate choice -- the one mechanism SCHEMA_CONTRACT
  itself uses) with an empty ``input_versions``, so a later version
  change on that source never invalidated the verdict; (2) routing every
  merged ref onto ``input_versions`` unconditionally, with no existence
  check, meant declaring the *same not-yet-created* source via both
  ``applies_to`` and ``source_ref`` produced a ref required to
  simultaneously exist and not exist -- self-contradictory, never live;
  (3) tracking a not-found ref by id alone (not the full ref, version
  included) let *any other* version of that id count as "no longer
  missing," even one that does nothing to satisfy what was actually
  required. ``Validator.check(..., context=...)`` is the same extension
  point Stage 1's ``TextAgentValidatorAdapter`` already uses to carry
  whatever a given checker needs beyond the bare ``Constraint`` list.

``CSP_SMT`` and ``SYMBOLIC`` are deliberately left unimplemented this
stage: no concrete constraint instance needing Z3/SymPy exists yet, and
neither library is a dependency of this project
(``requirements.txt``). Both kinds always resolve to
``CheckOutcome.UNKNOWN``/``UnknownReason.NOT_REPRESENTABLE`` with a detail
string naming this explicitly, rather than silently reporting PASS or
raising ImportError. Tracked as explicit follow-up work in Notion
Progress.ver2 under Stage 3, not forgotten.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

from src.core.artifact_graph import ArtifactGraphStore
from src.core.dependency_mapping import CrossSectionObligation, MappingStatus
from src.core.document_text import block_text, section_text
from src.core.dependency_verifier import (
    _verify_must_precede,
    _verify_must_reference,
    _verify_shared_value_relation,
)
from src.core.shared_value_registry import (
    NUMERIC_MATCH_TOLERANCE,
    SharedValueCheckConfig,
    find_bare_number_tokens,
)
from src.core.schemas import (
    ArtifactRef,
    CheckOutcome,
    Constraint,
    ConstraintKind,
    Evidence,
    EvidenceFinding,
    UnknownReason,
)
from src.dataset.schemas import DependencyRelation
from src.core.recompute_ops import (  # noqa: F401 -- aliases keep the old private names importable
    MAX_RECOMPUTE_INPUTS as _MAX_RECOMPUTE_INPUTS,
    RECOMPUTE_OPERATION_ARITY as _RECOMPUTE_OPERATION_ARITY,
    RECOMPUTE_OPERATIONS as _RECOMPUTE_OPERATIONS,
    coerce_recompute_number as _coerce_recompute_number,
    compute_operation as _compute_operation,
    is_supported_operation as _is_supported_operation,
    operation_arity as _operation_arity,
)

# The three constraint kinds this checker can actually evaluate; CSP_SMT
# and SYMBOLIC still always fall through to the final "not implemented"
# branch in ``check()``. Kept as an explicit set (not an if/elif chain
# spread across the method) so the one place that decides "do we have a
# narrow-enough mechanism for this kind at all" is unambiguous.
#
# DEPENDENCY itself only has a REAL mechanism for two of the four
# DependencyRelation values (must_reference/must_precede, see
# ``_check_dependency``) -- must_reuse/must_be_consistent_with resolve to
# UNKNOWN/NOT_REPRESENTABLE inside that method, the same "kind recognized,
# no checker for this specific case yet" pattern CSP_SMT/SYMBOLIC already
# use at the whole-kind level, just one level more granular (per relation,
# not per kind) because this one kind covers four genuinely different
# relations instead of one.
_IMPLEMENTED_KINDS = frozenset(
    {ConstraintKind.SCHEMA_CONTRACT, ConstraintKind.RECOMPUTE, ConstraintKind.DEPENDENCY}
)


class BasicConstraintChecker:
    """``Validator`` over ``SCHEMA_CONTRACT`` (reference/required-component
    existence) and ``RECOMPUTE`` (numeric comparison) constraints, reading
    one ``ArtifactGraphStore`` branch.

    ``config``/``set_enabled`` follow exactly the same read-only-snapshot-
    vs-live-mutator split as ``adapters.TextAgentValidatorAdapter`` (see
    that class's and ``Validator``'s own docstrings for why a bare
    ``.config`` must never be assumed mutable): mutating the dict
    ``config`` returns has no effect; only ``set_enabled()`` changes what
    the next ``check()`` call actually runs.
    """

    def __init__(self, store: ArtifactGraphStore) -> None:
        self._store = store
        self._enabled: Dict[str, bool] = {
            ConstraintKind.SCHEMA_CONTRACT.value: True,
            ConstraintKind.RECOMPUTE.value: True,
            ConstraintKind.DEPENDENCY.value: True,
        }

    @property
    def config(self) -> Dict[str, bool]:
        """Read-only snapshot -- mutating the returned dict does not affect
        which checks ``check()`` runs next; see ``Validator.config``'s own
        docstring in ``interfaces.py``."""
        return dict(self._enabled)

    def set_enabled(self, kind: ConstraintKind, enabled: bool) -> None:
        key = kind.value if isinstance(kind, ConstraintKind) else kind
        if key not in self._enabled:
            raise ValueError(
                f"Unknown/unimplemented constraint kind for this checker: {key!r}. "
                f"Togglable kinds: {sorted(self._enabled)}."
            )
        self._enabled[key] = enabled

    def check(
        self,
        artifact: ArtifactRef,
        constraints: List[Constraint],
        context: Optional[Dict[str, Any]] = None,
    ) -> List[Evidence]:
        """Answers for every ``constraint`` given, matching ``Validator``'s
        contract in ``interfaces.py`` -- never silently drops one, and
        never consults previously recorded ``Evidence`` as a shortcut (see
        this module's docstring: a stale result is never reused in place
        of actually re-checking)."""
        context = context or {}
        recompute_inputs: Dict[str, Dict[str, Any]] = context.get("recompute", {})
        dependency_inputs: Dict[str, Dict[str, Any]] = context.get("dependency", {})

        evidence: List[Evidence] = []
        for constraint in constraints:
            if constraint.kind not in _IMPLEMENTED_KINDS:
                evidence.append(
                    Evidence(
                        constraint_id=constraint.constraint_id,
                        outcome=CheckOutcome.UNKNOWN,
                        checked_artifact=artifact,
                        detail=(
                            f"constraint kind {constraint.kind.value!r} has no solver-backed "
                            "checker implemented yet (schema_contract, recompute, and dependency "
                            "are implemented; csp_smt/symbolic are tracked as follow-up work)"
                        ),
                        unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                    )
                )
                continue

            if not self._enabled[constraint.kind.value]:
                evidence.append(
                    Evidence(
                        constraint_id=constraint.constraint_id,
                        outcome=CheckOutcome.UNKNOWN,
                        checked_artifact=artifact,
                        detail=f"trigger disabled for this run (kind={constraint.kind.value!r})",
                        unknown_reason=UnknownReason.NOT_CHECKED,
                    )
                )
                continue

            if constraint.kind == ConstraintKind.SCHEMA_CONTRACT:
                evidence.append(self._check_schema_contract(constraint, artifact))
            elif constraint.kind == ConstraintKind.RECOMPUTE:
                evidence.append(
                    self._check_recompute(constraint, artifact, recompute_inputs.get(constraint.constraint_id))
                )
            else:
                evidence.append(
                    self._check_dependency(constraint, artifact, dependency_inputs.get(constraint.constraint_id))
                )

        return evidence

    def _check_schema_contract(self, constraint: Constraint, artifact: ArtifactRef) -> Evidence:
        """PASS iff every ``ArtifactRef`` in ``constraint.applies_to``
        resolves to a real stored ``(artifact_id, version)`` *of the exact
        kind it claims* right now; FAIL lists exactly which ones do not,
        and why (not found vs. wrong kind) -- a Stage 3 review found the
        original version checked only id/version existence, so a
        constraint requiring kind=TABLE silently PASSed against a real,
        stored artifact of a *different* kind that merely shared the same
        id/version. An empty ``applies_to`` is vacuously PASS -- a
        schema-contract constraint naming nothing to check for existence
        has nothing it can fail on.

        A ref that resolved (found, right kind, *or* found with the wrong
        kind -- it still exists, just incorrectly) goes on
        ``Evidence.input_versions``: a later review found this check's own
        correctness also depends on that version staying the current one,
        PASS or FAIL alike. A ref whose exact ``(artifact_id, version)``
        was not found -- regardless of whether *other* versions of that
        same artifact_id exist -- goes on ``Evidence.missing_inputs``
        instead, as the full ``ArtifactRef`` (never just the id): a second
        review found that recording a not-found ref as if it were some
        trustworthy existing version inverted
        ``ArtifactGraphStore.live_evidence``'s invalidation direction for
        exactly this case, and a third review found that dropping the
        version number (id-only) wrongly let *any* other version of that
        id (e.g. ``table@1``, already present) count as "no longer
        missing" for a FAIL that specifically required ``table@2`` -- see
        ``Evidence.missing_inputs``'s own docstring.
        """
        unresolved_detail: List[str] = []
        live_refs: List[ArtifactRef] = []
        missing_refs: List[ArtifactRef] = []
        for ref in constraint.applies_to:
            stored = self._store.get_version(ref.artifact_id, ref.version)
            if stored is None:
                unresolved_detail.append(f"{ref.artifact_id}@v{ref.version} (not found)")
                missing_refs.append(ref)
            elif stored.ref.kind != ref.kind:
                unresolved_detail.append(
                    f"{ref.artifact_id}@v{ref.version} (expected kind={ref.kind.value!r}, "
                    f"actually stored as kind={stored.ref.kind.value!r})"
                )
                live_refs.append(ref)
            else:
                live_refs.append(ref)

        if unresolved_detail:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.FAIL,
                checked_artifact=artifact,
                detail=f"missing/unresolved required artifact(s): {', '.join(unresolved_detail)}",
                input_versions=live_refs,
                missing_inputs=missing_refs,
            )
        return Evidence(
            constraint_id=constraint.constraint_id,
            outcome=CheckOutcome.PASS,
            checked_artifact=artifact,
            detail="every applies_to artifact resolved to a real stored version of the claimed kind",
            input_versions=live_refs,
        )

    def _resolve_input_refs(
        self, constraint: Constraint, extra: List[ArtifactRef]
    ) -> Tuple[List[ArtifactRef], List[ArtifactRef]]:
        """``constraint.applies_to`` plus whatever extra refs a RECOMPUTE
        mode consulted beyond it (``source_refs``/``source_ref``), deduped
        by ``(artifact_id, version)`` and then split by whether each one
        actually resolves in the store **right now**: a resolved ref goes
        toward ``Evidence.input_versions`` (live iff it stays the current,
        non-stale version); a ref whose exact version does not resolve
        goes toward ``Evidence.missing_inputs`` (live iff that exact
        version still does not exist) -- see that field's docstring for
        why putting an unresolved ref on ``input_versions`` instead is
        backwards.

        A second Stage 3 review found that a RECOMPUTE constraint
        declaring its source only via ``applies_to`` -- the same
        mechanism SCHEMA_CONTRACT uses, instead of duplicating it into
        ``context["recompute"][...]["source_refs"]`` -- ended up with an
        empty ``Evidence.input_versions`` under the original,
        ``source_refs``-only merge, so a PASS kept reading as live
        evidence forever even after that source artifact changed version.
        A third review found the fix after *that* (merging unconditionally
        into ``input_versions``) broke the opposite case: declaring the
        *same not-yet-created* source via both ``applies_to`` and
        ``source_ref``/``source_refs`` produced an ``Evidence`` requiring
        that ref to simultaneously exist (``input_versions``) and not
        exist (``missing_inputs``) -- self-contradictory, so it could
        never be live. Existence-checking every ref here, regardless of
        which of the two APIs a caller declared it through, is what
        removes that contradiction: a given ref ends up on exactly one of
        the two lists, never both.
        """
        combined = list(constraint.applies_to)
        seen = {(ref.artifact_id, ref.version) for ref in combined}
        for ref in extra:
            key = (ref.artifact_id, ref.version)
            if key not in seen:
                combined.append(ref)
                seen.add(key)

        found: List[ArtifactRef] = []
        missing: List[ArtifactRef] = []
        for ref in combined:
            if self._store.get_version(ref.artifact_id, ref.version) is not None:
                found.append(ref)
            else:
                missing.append(ref)
        return found, missing

    def _check_recompute(
        self, constraint: Constraint, artifact: ArtifactRef, values: Optional[Dict[str, Any]]
    ) -> Evidence:
        """Dispatches to recompute-from-source (when ``values`` carries
        ``source_ref``+``operation``) or direct comparison (when it
        carries ``expected`` instead) -- see this module's docstring for
        what each mode actually does. Missing/incomplete ``values`` is
        UNKNOWN/NOT_CHECKED, not a silent FAIL or an exception -- this
        checker was simply never handed what it needs, which is a
        different fact than the comparison having run and mismatched."""
        if not values or "observed" not in values:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    "no observed value supplied in "
                    f"context['recompute'][{constraint.constraint_id!r}]"
                ),
                unknown_reason=UnknownReason.NOT_CHECKED,
            )

        try:
            observed = _coerce_recompute_number(values["observed"])
            tolerance = _coerce_recompute_number(values.get("tolerance", 0.0))
        except (ValueError, TypeError) as exc:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"observed/tolerance in context['recompute'][{constraint.constraint_id!r}] is not a finite number ({exc})",
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
            )
        tolerance_mode = values.get("tolerance_mode", "absolute")
        round_to = values.get("round_to")

        if "operands" in values and "operation" in values and "source_ref" not in values:
            evidence = self._anchor_gate(
                constraint, artifact, values, observed,
                self._check_recompute_inline(
                    constraint, artifact, values, observed, tolerance, tolerance_mode, round_to
                ),
            )
            anchor = values.get("observed_anchor")
            return evidence.model_copy(
                update={
                    "findings": [
                        EvidenceFinding(
                            role="claim_result",
                            artifact_id=artifact.artifact_id,
                            block_id=values.get("anchor_block_id"),
                            line=anchor.get("line") if isinstance(anchor, dict) else None,
                            value=observed,
                        )
                    ]
                }
            )

        if "source_ref" in values and "operation" in values:
            return self._anchor_gate(
                constraint, artifact, values, observed,
                self._check_recompute_from_source(
                    constraint, artifact, values, observed, tolerance, tolerance_mode, round_to
                ),
            )

        if "expected" in values:
            try:
                expected = _coerce_recompute_number(values["expected"])
            except (ValueError, TypeError) as exc:
                return Evidence(
                    constraint_id=constraint.constraint_id,
                    outcome=CheckOutcome.UNKNOWN,
                    checked_artifact=artifact,
                    detail=f"expected in context['recompute'][{constraint.constraint_id!r}] is not a finite number ({exc})",
                    unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                )
            raw_source_refs = values.get("source_refs") or []
            source_refs = [
                ref if isinstance(ref, ArtifactRef) else ArtifactRef.model_validate(ref)
                for ref in raw_source_refs
            ]
            input_versions, missing_inputs = self._resolve_input_refs(constraint, source_refs)
            return self._anchor_gate(
                constraint, artifact, values, observed,
                self._recompute_verdict(
                    constraint, artifact, expected=expected, observed=observed, tolerance=tolerance,
                    input_versions=input_versions, missing_inputs=missing_inputs, mode="comparison",
                    tolerance_mode=tolerance_mode, round_to=round_to,
                ),
            )

        return Evidence(
            constraint_id=constraint.constraint_id,
            outcome=CheckOutcome.UNKNOWN,
            checked_artifact=artifact,
            detail=(
                "no expected value or source_ref/operation supplied in "
                f"context['recompute'][{constraint.constraint_id!r}]"
            ),
            unknown_reason=UnknownReason.NOT_CHECKED,
        )

    def _anchor_gate(
        self,
        constraint: Constraint,
        artifact: ArtifactRef,
        values: Dict[str, Any],
        observed: float,
        evidence: Evidence,
    ) -> Evidence:
        """A PASS/FAIL about the DOCUMENT is only legitimate if ``observed``
        is actually what the document says. ``observed`` arrives as caller
        metadata; without this gate a document stating ``99`` with metadata
        ``observed=35.5`` PASSed a recompute of 35.5, i.e. the check
        verified metadata against source, never the document. A PASS or
        FAIL verdict therefore requires ``values["observed_anchor"] =
        {"line": N[, "offset": K]}`` and a standalone numeric literal equal
        to ``observed`` at that place in the checked artifact's content
        (``find_bare_number_tokens`` -- both ends confirmed, so a prefix of
        ``35.5x`` or ``1,000`` is not a match). Otherwise the verdict is
        downgraded to UNKNOWN. UNKNOWN verdicts pass through untouched
        (they already make no claim), keeping the ``input_versions`` /
        ``missing_inputs`` the verdict recorded so a later source change
        still invalidates them. The anchor proves the number appears there
        as a standalone literal, not what role it plays in the sentence;
        rendering the number from the structured claim (B4) is what closes
        that."""
        if evidence.outcome == CheckOutcome.UNKNOWN:
            return evidence

        problem = self._observed_anchor_problem(artifact, values, observed)
        if problem is None:
            line = values["observed_anchor"]["line"]
            return evidence.model_copy(
                update={"detail": f"{evidence.detail} [observed anchored at line {line} of {artifact.artifact_id}@v{artifact.version}]"}
            )
        detail, reason = problem
        return evidence.model_copy(
            update={
                "outcome": CheckOutcome.UNKNOWN,
                "unknown_reason": reason,
                "detail": f"{detail} (would-be verdict {evidence.outcome.value} withheld: {evidence.detail})",
            }
        )

    def _observed_anchor_problem(
        self, artifact: ArtifactRef, values: Dict[str, Any], observed: float
    ) -> Optional[Tuple[str, UnknownReason]]:
        anchor = values.get("observed_anchor")
        if anchor is None:
            return (
                "observed is not anchored to the checked document -- supply "
                "context['recompute'][...]['observed_anchor'] = {'line': N}",
                UnknownReason.NOT_CHECKED,
            )
        line = anchor.get("line") if isinstance(anchor, dict) else None
        offset = anchor.get("offset") if isinstance(anchor, dict) else None
        if isinstance(line, bool) or not isinstance(line, int) or line < 1 or (
            offset is not None and (isinstance(offset, bool) or not isinstance(offset, int) or offset < 0)
        ):
            return (
                f"observed_anchor {anchor!r} is malformed (need {{'line': int>=1[, 'offset': int>=0]}})",
                UnknownReason.NOT_REPRESENTABLE,
            )
        stored = self._store.get_version(artifact.artifact_id, artifact.version)
        if stored is None or stored.content is None:
            return (
                f"checked artifact {artifact.artifact_id}@v{artifact.version} has no content to anchor observed in",
                UnknownReason.MISSING_DEPENDENCY,
            )
        # A declared-claim check anchors into ONE block's text (the string
        # the render step computed the anchor against), not into the JSON
        # envelope a real producer stores -- see ``document_text``. No
        # ``anchor_block_id`` keeps the pre-B4 behavior: the stored content
        # is itself the text.
        anchor_block_id = values.get("anchor_block_id")
        text = stored.content if anchor_block_id is None else block_text(stored.content, anchor_block_id)
        if text is None:
            return (
                f"checked artifact {artifact.artifact_id}@v{artifact.version} has no block "
                f"{anchor_block_id!r} to anchor observed in",
                UnknownReason.MISSING_DEPENDENCY,
            )
        for token in find_bare_number_tokens(text):
            if (
                token.line == line
                and abs(token.value - observed) <= NUMERIC_MATCH_TOLERANCE
                and (offset is None or token.start == offset)
            ):
                return None
        return (
            f"no standalone number equal to observed={observed} at line {line}"
            f"{'' if offset is None else f' offset {offset}'} of {artifact.artifact_id}@v{artifact.version}",
            UnknownReason.NOT_CHECKED,
        )

    def _check_recompute_from_source(
        self,
        constraint: Constraint,
        artifact: ArtifactRef,
        values: Dict[str, Any],
        observed: float,
        tolerance: float,
        tolerance_mode: str = "absolute",
        round_to: Optional[int] = None,
    ) -> Evidence:
        """Actually recomputes ``expected`` from a stored source
        artifact's content -- the mode that earns "숫자 재계산" rather
        than mere "숫자 비교" (see this module's docstring)."""
        raw_ref = values["source_ref"]
        source_ref = raw_ref if isinstance(raw_ref, ArtifactRef) else ArtifactRef.model_validate(raw_ref)
        operation = values["operation"]

        if not _is_supported_operation(operation):
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    f"unsupported recompute operation {operation!r} -- only "
                    f"{sorted(_RECOMPUTE_OPERATIONS)} implemented this stage"
                ),
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
            )

        stored_source = self._store.get_version(source_ref.artifact_id, source_ref.version)
        if stored_source is None:
            # source_ref's exact version was not found -- let
            # _resolve_input_refs re-derive that itself (rather than
            # hardcoding it into missing_inputs here) so any OTHER
            # applies_to-declared ref that also happens to be missing is
            # caught too, and so declaring this same source via BOTH
            # applies_to and source_ref never produces a ref on both
            # input_versions and missing_inputs at once (a third review's
            # exact repro: that self-contradiction made the Evidence
            # un-live no matter what).
            input_versions, missing_inputs = self._resolve_input_refs(constraint, [source_ref])
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"source artifact {source_ref.artifact_id}@v{source_ref.version} not found",
                unknown_reason=UnknownReason.MISSING_DEPENDENCY,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        if stored_source.content is None:
            # The artifact exists (at this version) but was stored with no
            # content -- a real, trackable version, so source_ref itself
            # resolves to input_versions here; only some OTHER
            # applies_to-declared ref could still land on missing_inputs.
            input_versions, missing_inputs = self._resolve_input_refs(constraint, [source_ref])
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"source artifact {source_ref.artifact_id}@v{source_ref.version} has no content",
                unknown_reason=UnknownReason.MISSING_DEPENDENCY,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        try:
            raw_numbers = json.loads(stored_source.content)
            if not isinstance(raw_numbers, list):
                raise ValueError("not a JSON array")
            numbers = [_coerce_recompute_number(n) for n in raw_numbers]
        except (ValueError, TypeError, ZeroDivisionError, json.JSONDecodeError):
            input_versions, missing_inputs = self._resolve_input_refs(constraint, [source_ref])
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    f"source artifact {source_ref.artifact_id}@v{source_ref.version}'s content is "
                    "not a JSON array of numbers (plain numbers, decimal strings, or 'a/b' fraction "
                    "strings) -- cannot recompute"
                ),
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        source_label = f"source artifact {source_ref.artifact_id}@v{source_ref.version}"
        expected, unknown = self._expected_from_numbers(
            constraint, artifact, operation, numbers, extra_refs=[source_ref], source_label=source_label
        )
        if unknown is not None:
            return unknown
        assert expected is not None
        input_versions, missing_inputs = self._resolve_input_refs(constraint, [source_ref])
        return self._recompute_verdict(
            constraint, artifact, expected=expected, observed=observed, tolerance=tolerance,
            input_versions=input_versions, missing_inputs=missing_inputs,
            mode=f"recomputed via {operation!r} from {source_ref.artifact_id}@v{source_ref.version}",
            tolerance_mode=tolerance_mode, round_to=round_to,
        )

    def _expected_from_numbers(
        self,
        constraint: Constraint,
        artifact: ArtifactRef,
        operation: str,
        numbers: List[float],
        *,
        extra_refs: List[ArtifactRef],
        source_label: str,
    ) -> Tuple[Optional[float], Optional[Evidence]]:
        """The one place a RECOMPUTE operation is applied to its numbers --
        shared by the stored-source mode and the inline-operands mode
        (B4), so the size bound, the per-operation arity rule and the
        not-representable handling cannot differ between them. Returns
        ``(expected, None)`` or ``(None, UNKNOWN evidence)``; ``extra_refs``
        are the refs (beyond ``constraint.applies_to``) the verdict
        consulted, routed through ``_resolve_input_refs`` exactly as
        before. ``source_label`` only words the detail text."""

        def _unknown(detail: str, reason: UnknownReason) -> Tuple[None, Evidence]:
            input_versions, missing_inputs = self._resolve_input_refs(constraint, extra_refs)
            return None, Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=detail,
                unknown_reason=reason,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        if len(numbers) > _MAX_RECOMPUTE_INPUTS:
            return _unknown(
                f"{source_label} has {len(numbers)} values, over this checker's "
                f"{_MAX_RECOMPUTE_INPUTS}-value execution bound -- not recomputed",
                UnknownReason.SOLVER_TIMEOUT,
            )
        required_arity = _operation_arity(operation)
        if required_arity is not None and len(numbers) != required_arity:
            return _unknown(
                f"operation {operation!r} requires exactly {required_arity} source value(s), "
                f"{source_label} has {len(numbers)} -- insufficient input, not guessed at",
                UnknownReason.NOT_REPRESENTABLE,
            )
        if required_arity is None and not numbers:
            return _unknown(
                f"{source_label} has no values -- cannot recompute {operation!r} over an empty input",
                UnknownReason.NOT_REPRESENTABLE,
            )
        try:
            return _compute_operation(operation, numbers), None
        except (ZeroDivisionError, ValueError, OverflowError, TypeError) as exc:
            # Division by zero (ratio/percentage/percentage_change), a
            # negative base with a fractional exponent (power -> complex,
            # which float() then rejects), or an overflowing power -- all
            # genuinely "cannot represent this result", never a crash and
            # never silently coerced to some placeholder number.
            return _unknown(
                f"operation {operation!r} on {numbers!r} is not representable as a real number ({exc})",
                UnknownReason.NOT_REPRESENTABLE,
            )

    def _check_recompute_inline(
        self,
        constraint: Constraint,
        artifact: ArtifactRef,
        values: Dict[str, Any],
        observed: float,
        tolerance: float,
        tolerance_mode: str,
        round_to: Optional[int],
    ) -> Evidence:
        """Third RECOMPUTE mode (B4): ``values`` carries ``operation`` and
        the claim's own ``operands``; this checker applies the operation
        itself. It verifies that the stated result follows from the stated
        operands -- NOT that the operands are right, so it is not the
        "independent source" mode (that is the stored ``source_ref`` mode
        above) and is worded accordingly in the evidence detail. The
        operands live inside the checked artifact's own claim, so no extra
        input ref exists: a change to the artifact itself is what
        invalidates the verdict."""
        operation = values["operation"]
        if not _is_supported_operation(operation):
            input_versions, missing_inputs = self._resolve_input_refs(constraint, [])
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    f"unsupported recompute operation {operation!r} -- only "
                    f"{sorted(_RECOMPUTE_OPERATIONS)} implemented this stage"
                ),
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        try:
            raw_operands = values["operands"]
            if not isinstance(raw_operands, (list, tuple)):
                raise ValueError("operands is not a list")
            numbers = [_coerce_recompute_number(n) for n in raw_operands]
        except (ValueError, TypeError) as exc:
            input_versions, missing_inputs = self._resolve_input_refs(constraint, [])
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"declared operands are not a list of finite numbers ({exc}) -- cannot recompute",
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        expected, unknown = self._expected_from_numbers(
            constraint, artifact, operation, numbers, extra_refs=[],
            source_label=f"the declared operands of {artifact.artifact_id}",
        )
        if unknown is not None:
            return unknown
        assert expected is not None
        input_versions, missing_inputs = self._resolve_input_refs(constraint, [])
        return self._recompute_verdict(
            constraint, artifact, expected=expected, observed=observed, tolerance=tolerance,
            input_versions=input_versions, missing_inputs=missing_inputs,
            mode=f"recomputed via {operation!r} from the claim's {len(numbers)} declared operand(s)",
            tolerance_mode=tolerance_mode, round_to=round_to,
        )

    def _recompute_verdict(
        self,
        constraint: Constraint,
        artifact: ArtifactRef,
        *,
        expected: float,
        observed: float,
        tolerance: float,
        input_versions: List[ArtifactRef],
        missing_inputs: Optional[List[ArtifactRef]] = None,
        mode: str,
        tolerance_mode: str = "absolute",
        round_to: Optional[int] = None,
    ) -> Evidence:
        """Compares ``expected``/``observed`` -- optionally rounded first
        (B2's "반올림 자리"), with either an absolute tolerance (the
        original, default behavior) or a tolerance relative to
        ``abs(expected)`` (B2's "절대/상대 오차"). An unrecognized
        ``tolerance_mode`` is UNKNOWN/NOT_REPRESENTABLE, never silently
        treated as "absolute" -- a caller's typo in this parameter must
        not quietly change what tolerance was actually applied. This is
        also the one funnel point both RECOMPUTE modes' ``expected``
        value passes through, so it is where a final finiteness check
        lives: ``expected`` can still end up non-finite here even after
        every individual source value was validated (e.g. a legitimate
        overflow from summing many large finite numbers produces ``inf``
        with no exception raised at all) -- comparing a NaN/Infinity with
        ``<=`` never raises, it just silently resolves to a wrong
        FAIL/PASS (``nan <= anything`` is always ``False`` in Python),
        which this check must never do."""
        missing_inputs = missing_inputs or []
        if round_to is not None and (isinstance(round_to, bool) or not isinstance(round_to, int)):
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"round_to must be an integer, got {round_to!r}",
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        if tolerance_mode not in ("absolute", "relative"):
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"unsupported tolerance_mode {tolerance_mode!r} -- only 'absolute'/'relative' implemented",
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        if not (math.isfinite(expected) and math.isfinite(observed) and math.isfinite(tolerance)):
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    f"expected={expected}, observed={observed}, or tolerance={tolerance} is not a "
                    "finite real number -- not compared"
                ),
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        compare_expected, compare_observed = expected, observed
        rounding_note = ""
        if round_to is not None:
            compare_expected = round(expected, round_to)
            compare_observed = round(observed, round_to)
            rounding_note = f", rounded to {round_to} decimal place(s)"

        effective_tolerance = tolerance
        if tolerance_mode == "relative":
            effective_tolerance = tolerance * abs(compare_expected)

        diff = abs(compare_expected - compare_observed)
        tolerance_note = (
            f"tolerance={tolerance} ({tolerance_mode})"
            if tolerance_mode == "absolute"
            else f"tolerance={tolerance} relative to expected -> {effective_tolerance}"
        )
        if diff <= effective_tolerance:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.PASS,
                checked_artifact=artifact,
                detail=(
                    f"observed={compare_observed} matches expected={compare_expected} ({mode}){rounding_note} "
                    f"within {tolerance_note}"
                ),
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )
        return Evidence(
            constraint_id=constraint.constraint_id,
            outcome=CheckOutcome.FAIL,
            checked_artifact=artifact,
            detail=(
                f"observed={compare_observed} does not match expected={compare_expected} ({mode}){rounding_note} "
                f"(|diff|={diff} > {tolerance_note})"
            ),
            input_versions=input_versions,
            missing_inputs=missing_inputs,
        )

    def _check_dependency(
        self, constraint: Constraint, artifact: ArtifactRef, values: Optional[Dict[str, Any]]
    ) -> Evidence:
        """DEPENDENCY constraint check -- Fix C (the separate "Revision
        (Additional verifiers)" plan), checklist item C4's "dependency
        위반 evidence를 기존 check·patch·replan에 연결한다".

        Caller supplies the relation-specific parameters via
        ``context["dependency"][constraint.constraint_id]`` -- the same
        extension-point convention ``_check_recompute`` already established
        for ``context["recompute"][...]`` (see this module's own
        docstring). Expected keys: ``relation`` (a ``DependencyRelation``
        value), ``allowed_labels`` (``List[str]``, for ``must_reference``),
        ``order_hint`` (``[source_index, target_index]`` or ``None``, for
        ``must_precede``). ``constraint.applies_to`` must name the source
        artifact -- resolved via ``_resolve_input_refs`` exactly like every
        other kind here, so a since-moved or still-missing source
        correctly invalidates/holds back this verdict through the same
        ``Evidence.input_versions``/``missing_inputs`` mechanism, no
        dependency-specific invalidation logic needed.

        This method is a thin **adapter**, not a second implementation of
        the actual decision: it builds one ``dependency_mapping.
        CrossSectionObligation`` from ``values`` + the resolved source ref,
        and delegates the real must_reference/must_precede verdict to
        ``dependency_verifier``'s own functions (the same ones
        ``dependency_verifier.verify_cross_section_obligations`` uses for
        whole-document reporting) -- see
        ``docs/av_stage2_dependency_mapping.md`` §... for why reusing,
        rather than reimplementing, that decision is the point: this
        checker and the whole-document report must never be able to
        disagree about the same fact.

        ``must_reuse``/``must_be_consistent_with`` (Fix C checklist item
        C3's second bullet, now that Fix B's B3 registry exists) delegate
        to ``dependency_verifier._verify_shared_value_relation`` the same
        way -- but ONLY when the caller supplies a non-empty
        ``relevant_symbols`` list in ``values``; an empty/absent one stays
        UNKNOWN/NOT_REPRESENTABLE exactly as before this round, since a
        shared-value check with no explicit symbol allowlist would have
        to guess which symbols are shared, which this checker (and
        ``shared_value_registry`` underneath it) never does -- see that
        module's own docstring. Optional extra keys, all forwarded into a
        ``SharedValueCheckConfig``: ``symbol_aliases``,
        ``not_applicable_symbols``, ``source_scope``/``target_scope``,
        ``source_unit``/``target_unit``, ``source_assumptions``/
        ``target_assumptions``.
        """
        if not values or "relation" not in values:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=(
                    "no dependency parameters supplied in "
                    f"context['dependency'][{constraint.constraint_id!r}]"
                ),
                unknown_reason=UnknownReason.NOT_CHECKED,
            )

        relation = DependencyRelation(values["relation"])
        input_versions, missing_inputs = self._resolve_input_refs(constraint, [])
        if missing_inputs:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"source artifact(s) not found: {[r.artifact_id for r in missing_inputs]}",
                unknown_reason=UnknownReason.MISSING_DEPENDENCY,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        source_section_id = constraint.applies_to[0].artifact_id if constraint.applies_to else None
        order_hint = values.get("order_hint")
        obligation = CrossSectionObligation(
            dependency_id=constraint.constraint_id,
            relation=relation,
            description=constraint.description,
            source_section_id=source_section_id or artifact.artifact_id,
            target_section_id=artifact.artifact_id,
            status=MappingStatus.MATCHED,
            matched_source_section_id=source_section_id,
            matched_target_section_id=artifact.artifact_id,
            allowed_labels=values.get("allowed_labels", []),
            order_hint=tuple(order_hint) if order_hint is not None else None,
        )

        stored_target = self._store.get_version(artifact.artifact_id, artifact.version)
        target_content = section_text(stored_target.content) if stored_target is not None else None

        if relation == DependencyRelation.MUST_REFERENCE:
            rendered = {artifact.artifact_id: target_content} if target_content is not None else {}
            record = _verify_must_reference(obligation, rendered)
        elif relation == DependencyRelation.MUST_PRECEDE:
            record = _verify_must_precede(obligation)
        elif relation in (DependencyRelation.MUST_REUSE, DependencyRelation.MUST_BE_CONSISTENT_WITH):
            relevant_symbols = values.get("relevant_symbols") or []
            if not relevant_symbols:
                return Evidence(
                    constraint_id=constraint.constraint_id,
                    outcome=CheckOutcome.UNKNOWN,
                    checked_artifact=artifact,
                    detail=(
                        f"{relation.value} verification needs an explicit relevant_symbols "
                        "allowlist in context['dependency'][...] -- never guessed, to avoid "
                        "flagging an independently-scoped value as inconsistent."
                    ),
                    unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                    input_versions=input_versions,
                    missing_inputs=missing_inputs,
                )
            source_ref_obj = constraint.applies_to[0] if constraint.applies_to else None
            source_content = None
            if source_ref_obj is not None:
                stored_source = self._store.get_version(source_ref_obj.artifact_id, source_ref_obj.version)
                source_content = section_text(stored_source.content) if stored_source is not None else None
            rendered = {}
            if source_section_id and source_content is not None:
                rendered[source_section_id] = source_content
            if target_content is not None:
                rendered[artifact.artifact_id] = target_content
            shared_value_config = SharedValueCheckConfig(
                relevant_symbols=relevant_symbols,
                symbol_aliases=values.get("symbol_aliases") or {},
                not_applicable_symbols=values.get("not_applicable_symbols") or [],
                source_scope=values.get("source_scope", "global"),
                target_scope=values.get("target_scope", "global"),
                source_unit=values.get("source_unit"),
                target_unit=values.get("target_unit"),
                source_assumptions=values.get("source_assumptions"),
                target_assumptions=values.get("target_assumptions"),
            )
            record = _verify_shared_value_relation(obligation, rendered, shared_value_config)
        else:
            return Evidence(
                constraint_id=constraint.constraint_id,
                outcome=CheckOutcome.UNKNOWN,
                checked_artifact=artifact,
                detail=f"unrecognized dependency relation {relation.value!r}",
                unknown_reason=UnknownReason.NOT_REPRESENTABLE,
                input_versions=input_versions,
                missing_inputs=missing_inputs,
            )

        return Evidence(
            constraint_id=constraint.constraint_id,
            outcome=record.outcome,
            checked_artifact=artifact,
            detail=record.detail,
            unknown_reason=record.unknown_reason,
            input_versions=input_versions,
            missing_inputs=missing_inputs,
            findings=_shared_value_findings(record.shared_value_record, mismatching_only=True),
        )


def _shared_value_findings(record: Any, *, mismatching_only: bool) -> List[EvidenceFinding]:
    """Located facts from a B3 record. For a FAIL only the usages that
    actually disagree with the source are listed as ``target_usage`` (a
    restatement that agreed is not what needs fixing); the source
    definition they were compared to and any source-side ambiguity are
    always listed so the router can tell a target mismatch from a
    contradiction in the source itself."""
    if record is None:
        return []
    findings: List[EvidenceFinding] = []
    source_value_by_id = {d.semantic_id: d.value for d in record.source_definitions}
    for definition in record.source_definitions:
        findings.append(
            EvidenceFinding(
                role="source_definition",
                artifact_id=definition.source_section_id,
                line=definition.matched_at_line,
                semantic_id=definition.semantic_id,
                value=definition.value,
            )
        )
    for usage in record.target_usages:
        source_value = source_value_by_id.get(usage.semantic_id)
        disagrees = source_value is not None and abs(usage.value - source_value) > NUMERIC_MATCH_TOLERANCE
        if mismatching_only and not disagrees:
            continue
        findings.append(
            EvidenceFinding(
                role="target_usage",
                artifact_id=usage.target_section_id,
                line=usage.matched_at_line,
                semantic_id=usage.semantic_id,
                value=usage.value,
            )
        )
    for occurrence in record.ambiguous_source_occurrences:
        findings.append(
            EvidenceFinding(
                role="source_ambiguity",
                artifact_id=occurrence.source_section_id,
                line=occurrence.matched_at_line,
                semantic_id=occurrence.semantic_id,
                value=occurrence.value,
            )
        )
    return findings


__all__ = ["BasicConstraintChecker"]
