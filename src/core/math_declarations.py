"""Generation-side structuring for Fix B (Revision "Additional verifiers",
B4): render the document's numbers FROM a declared calculation.

Why this exists (``docs/av_stage3_math_verifier.md`` §0 item 3 and §5.11's
"known limit"): the recompute checker can only issue PASS/FAIL about the
*document* if the number it compares is tied to a place in the document,
and a regex that finds "some number on line N" proves a literal is present,
not that it is the claim's result. The only way to know the role of a
number by construction is to not let the model type it. A block therefore
declares ``DeclaredCalculation``s (``operation``, ``operands``, ``result``)
and writes ``[[calc:<id>]]`` / ``[[calc:<id>#<i>]]`` in its text; this
module substitutes the numbers and records exactly where each one landed.

Scope, stated exactly:

- This verifies that the *stated result follows from the stated operands*
  under a named operation (arithmetic correctness). The operands are
  declared by the same generation step, so this is not "independent source
  data" in the plan's sense -- recomputing from a separately stored
  ``SOURCE_DATA`` artifact remains the checker's existing source mode and is
  not conflated with this one. What IS closed here is the gap §5.11 named:
  every operand and the result displayed in the text are rendered from the
  declaration, so the metadata cannot disagree with the page.
- Only a number the model *declared* is covered. An undeclared computed-
  looking number is reported by the coverage layer as uncovered, never
  PASSed, and nothing here extends the regex parser (the user's standing
  rule: regex stays a candidate finder).
- Tolerance is not model-controllable (see ``DeclaredCalculation``).
- A result that cannot be confirmed as a standalone numeric literal after
  rendering (``[[calc:r]]\\%`` -- a backslash follows the number; ``x^``
  continuation, a glued letter, ...) is a *render error*, not a silently
  unanchored claim: the checker withholds every verdict for an unanchored
  observed value (``BasicConstraintChecker._anchor_gate``), so accepting
  such a claim would produce a claim that can never be decided. The error
  text tells the model how to write it ("write a percentage as
  ``[[calc:p]] percent``").
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from src.common.schemas import DeclaredCalculation, MathAnchor
from src.core.recompute_ops import RECOMPUTE_OPERATION_ARITY, RECOMPUTE_OPERATIONS
from src.core.shared_value_registry import NUMERIC_MATCH_TOLERANCE, find_bare_number_tokens

#: ``[[calc:<claim_id>]]`` is the result; ``[[calc:<claim_id>#<i>]]`` is
#: operand ``i`` (0-based). Square brackets, not braces: ``{{...}}`` collides
#: with LaTeX grouping (``^{{{calc:p#1}}}``), where a replacement that
#: swallows one pair of braces silently changes the math.
PLACEHOLDER_PATTERN = re.compile(r"\[\[calc:([a-z][a-z0-9_]{0,40})(?:#(\d+))?\]\]")
_ANY_PLACEHOLDER_MARKER = "[[calc:"

#: Keeps every rendered number a plain fixed-point literal (no exponent).
_MAX_MAGNITUDE = 1e15


class MathDeclarationError(BaseModel):
    """One reason a block's declarations could not be rendered. ``claim_id``
    is ``None`` for an error not attributable to one claim."""

    claim_id: Optional[str] = None
    message: str


class RenderedCalculations(BaseModel):
    """``content``/``claims`` are the ORIGINAL inputs, unchanged, whenever
    ``errors`` is non-empty -- a failed render never half-applies."""

    content: str
    claims: List[DeclaredCalculation] = Field(default_factory=list)
    errors: List[MathDeclarationError] = Field(default_factory=list)

    @property
    def rendered(self) -> bool:
        return not self.errors


def observed_value(claim: DeclaredCalculation) -> float:
    """The number the document actually displays for the result: the
    declared ``result`` rounded to ``decimals`` when given. This -- not the
    raw ``result`` -- is the checker's ``observed``."""
    if claim.decimals is None:
        return claim.result
    return round(claim.result, claim.decimals)


def format_rendered_number(value: float, decimals: Optional[int] = None) -> str:
    """Deterministic plain-literal rendering. ``decimals`` fixes the number
    of fractional digits (trailing zeros kept); otherwise the shortest
    round-trippable form, with an integral value printed without ``.0``.
    Never an exponent form: ``find_bare_number_tokens`` would not read
    ``1e-05`` as a standalone number."""
    if decimals is not None:
        return f"{value:.{decimals}f}"
    text = repr(float(value))
    if "e" in text or "E" in text:
        text = format(Decimal(text), "f")
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _rendered_text(claim: DeclaredCalculation, operand_index: Optional[int]) -> str:
    if operand_index is None:
        return format_rendered_number(claim.result, claim.decimals)
    return format_rendered_number(claim.operands[operand_index], None)


def _validate_claims(claims: List[DeclaredCalculation]) -> List[MathDeclarationError]:
    errors: List[MathDeclarationError] = []
    seen = set()
    for claim in claims:
        if claim.claim_id in seen:
            errors.append(MathDeclarationError(claim_id=claim.claim_id, message="duplicate claim_id"))
        seen.add(claim.claim_id)
        if claim.operation not in RECOMPUTE_OPERATIONS:
            errors.append(
                MathDeclarationError(
                    claim_id=claim.claim_id,
                    message=(
                        f"unsupported operation {claim.operation!r}; supported: "
                        f"{sorted(RECOMPUTE_OPERATIONS)}"
                    ),
                )
            )
        else:
            arity = RECOMPUTE_OPERATION_ARITY[claim.operation]
            if arity is None and not claim.operands:
                errors.append(
                    MathDeclarationError(
                        claim_id=claim.claim_id,
                        message=f"operation {claim.operation!r} needs at least one operand",
                    )
                )
            if arity is not None and len(claim.operands) != arity:
                errors.append(
                    MathDeclarationError(
                        claim_id=claim.claim_id,
                        message=(
                            f"operation {claim.operation!r} needs exactly {arity} operand(s), "
                            f"got {len(claim.operands)}"
                        ),
                    )
                )
        for label, value in [("result", claim.result)] + [
            (f"operand {i}", v) for i, v in enumerate(claim.operands)
        ]:
            if not math.isfinite(value) or abs(value) >= _MAX_MAGNITUDE:
                errors.append(
                    MathDeclarationError(
                        claim_id=claim.claim_id,
                        message=f"{label} {value!r} is not a finite number below {_MAX_MAGNITUDE:g}",
                    )
                )
    return errors


def _context_snippet(text: str, start: int, length: int) -> str:
    left = text[max(0, start - 15) : start]
    right = text[start + length : start + length + 15]
    return f"{left!r} + <number> + {right!r}"


def render_declared_calculations(
    content: str, claims: List[DeclaredCalculation]
) -> RenderedCalculations:
    """Substitute every ``[[calc:...]]`` placeholder in ``content`` with the
    number its declaration dictates, and record each rendered number's
    ``MathAnchor``.

    All-or-nothing: any error (unknown claim id, operand index out of
    range, a claim whose result or an operand is never placed in the text
    -- an operand counts as placed when another placeholder renders exactly
    its text, rule version 3 --
    unsupported operation/arity, a result that does not land as a
    standalone numeric literal, a malformed leftover marker) returns the
    ORIGINAL ``content``/``claims`` plus the full error list, so the block
    can be retried with precise feedback instead of persisting something
    half-rendered. Every placeholder of one claim is rendered from the same
    value, so any occurrence is equally valid; all are anchored.

    Idempotent on an already-rendered block: with no placeholders left and
    anchors already present, nothing is re-rendered (callers use
    ``verify_declared_anchors`` for the pure re-check).
    """
    working = [claim.model_copy(deep=True) for claim in claims]
    for claim in working:
        claim.result_anchors = []
        claim.operand_anchors = [[] for _ in claim.operands]

    errors = _validate_claims(working)
    by_id = {claim.claim_id: claim for claim in working}
    matches = list(PLACEHOLDER_PATTERN.finditer(content))

    result_seen = {claim.claim_id: 0 for claim in working}
    operand_seen = {claim.claim_id: [0] * len(claim.operands) for claim in working}
    #: rendered text of every valid placeholder occurrence -- what a shared
    #: operand may be anchored to (see below)
    rendered_texts = set()
    for match in matches:
        claim_id, index_text = match.group(1), match.group(2)
        claim = by_id.get(claim_id)
        if claim is None:
            errors.append(
                MathDeclarationError(
                    claim_id=claim_id,
                    message=f"placeholder {match.group(0)!r} names a claim that was not declared in math_claims",
                )
            )
            continue
        if index_text is None:
            result_seen[claim_id] += 1
            rendered_texts.add(_rendered_text(claim, None))
        else:
            index = int(index_text)
            if index >= len(claim.operands):
                errors.append(
                    MathDeclarationError(
                        claim_id=claim_id,
                        message=(
                            f"placeholder {match.group(0)!r} names operand {index}, but the claim "
                            f"declares only {len(claim.operands)} operand(s)"
                        ),
                    )
                )
            else:
                operand_seen[claim_id][index] += 1
                rendered_texts.add(_rendered_text(claim, index))

    # Rule version 3 (user decision 2026-11-26, after the real pilot): an
    # operand need not have its OWN placeholder when another placeholder in
    # the same content renders exactly the same text -- the model writes
    # "[[calc:diff#0]] ... grew by [[calc:pct]] percent" and pct's operand 0
    # is the same 100 that diff#0 shows. The page still cannot show a
    # different operand than the declared one: the shared position is
    # anchored for both claims, and verify_declared_anchors re-checks that
    # the text there equals each claim's own rendering. Only operands are
    # shared; a result must be placed by its own placeholder.
    shared_operands: List[tuple] = []  # (claim, index, rendered text)
    for claim in working:
        if result_seen[claim.claim_id] == 0:
            errors.append(
                MathDeclarationError(
                    claim_id=claim.claim_id,
                    message=(
                        f"the result is never placed in the text -- write [[calc:{claim.claim_id}]] "
                        "where the result belongs"
                    ),
                )
            )
        for index, count in enumerate(operand_seen[claim.claim_id]):
            if count:
                continue
            text = _rendered_text(claim, index)
            if text in rendered_texts:
                shared_operands.append((claim, index, text))
                continue
            errors.append(
                MathDeclarationError(
                    claim_id=claim.claim_id,
                    message=(
                        f"operand {index} is never placed in the text -- write "
                        f"[[calc:{claim.claim_id}#{index}]] where it is used (or reuse another claim's "
                        f"placeholder that shows exactly {text}), so the page cannot show a different "
                        "operand than the one declared"
                    ),
                )
            )

    if errors:
        return RenderedCalculations(content=content, claims=[c.model_copy(deep=True) for c in claims], errors=errors)

    pieces: List[str] = []
    built_length = 0
    cursor = 0
    occurrences = []  # (claim, operand_index_or_None, start_in_output, rendered_text)
    for match in matches:
        prefix = content[cursor : match.start()]
        pieces.append(prefix)
        built_length += len(prefix)
        claim = by_id[match.group(1)]
        operand_index = None if match.group(2) is None else int(match.group(2))
        text = _rendered_text(claim, operand_index)
        occurrences.append((claim, operand_index, built_length, text))
        pieces.append(text)
        built_length += len(text)
        cursor = match.end()
    pieces.append(content[cursor:])
    rendered = "".join(pieces)

    if _ANY_PLACEHOLDER_MARKER in rendered:
        position = rendered.index(_ANY_PLACEHOLDER_MARKER)
        return RenderedCalculations(
            content=content,
            claims=[c.model_copy(deep=True) for c in claims],
            errors=[
                MathDeclarationError(
                    message=(
                        "a '[[calc:' marker remains that is not a valid placeholder "
                        f"([[calc:<id>]] or [[calc:<id>#<i>]], id = lowercase letters/digits/_): "
                        f"{rendered[position:position + 30]!r}"
                    )
                )
            ],
        )

    for claim, operand_index, start, text in occurrences:
        anchor = MathAnchor(line=rendered.count("\n", 0, start) + 1, offset=start)
        if operand_index is None:
            claim.result_anchors.append(anchor)
        else:
            claim.operand_anchors[operand_index].append(anchor)
    for claim, operand_index, text in shared_operands:
        for _other, _index, start, shown in occurrences:
            if shown == text:
                claim.operand_anchors[operand_index].append(
                    MathAnchor(line=rendered.count("\n", 0, start) + 1, offset=start)
                )

    standalone = {token.start: token for token in find_bare_number_tokens(rendered)}
    anchor_errors: List[MathDeclarationError] = []
    for claim, operand_index, start, text in occurrences:
        if operand_index is not None:
            continue
        token = standalone.get(start)
        if token is None or token.raw != text or abs(token.value - observed_value(claim)) > NUMERIC_MATCH_TOLERANCE:
            anchor_errors.append(
                MathDeclarationError(
                    claim_id=claim.claim_id,
                    message=(
                        f"the rendered result {text!r} is not a standalone numeric literal here "
                        f"({_context_snippet(rendered, start, len(text))}): a number directly followed by "
                        "a backslash command (e.g. \\%), '^', '_', '/', a letter, or another digit cannot be "
                        "verified. Put the result where it ends at a space/punctuation, the end of its math "
                        "delimiter ($, \\), \\], \\end{...}) or a table cell/row boundary (|, &, \\\\), e.g. "
                        f"write a percentage as '[[calc:{claim.claim_id}]] percent'."
                    ),
                )
            )
    if anchor_errors:
        return RenderedCalculations(content=content, claims=[c.model_copy(deep=True) for c in claims], errors=anchor_errors)
    return RenderedCalculations(content=rendered, claims=working, errors=[])


def unrendered_placeholders(content: str) -> List[str]:
    """Every ``[[calc:`` marker still present in ``content`` (valid-looking
    or not). A persisted block must have none."""
    return [
        content[m.start() : m.start() + 30]
        for m in re.finditer(re.escape(_ANY_PLACEHOLDER_MARKER), content)
    ]


def verify_declared_anchors(content: str, claims: List[DeclaredCalculation]) -> List[str]:
    """Pure re-check of an already-rendered block (no mutation): does the
    text at every recorded anchor still equal what the declaration
    renders, on the recorded line, and is each result still a standalone
    numeric literal? Returns human-readable problems (empty = consistent).
    A claim with no recorded result anchor is itself a problem -- a
    declaration that was never rendered into the text verifies nothing."""
    problems: List[str] = []
    for marker in unrendered_placeholders(content):
        problems.append(f"unrendered placeholder remains: {marker!r}")
    standalone = {token.start: token for token in find_bare_number_tokens(content)}
    for claim in claims:
        if not claim.result_anchors:
            problems.append(f"claim {claim.claim_id!r} has no rendered result in the text")
        if len(claim.operand_anchors) != len(claim.operands) or any(
            not anchors for anchors in claim.operand_anchors
        ):
            problems.append(f"claim {claim.claim_id!r} has an operand that was never rendered into the text")
        groups = [(None, claim.result_anchors)] + [
            (i, anchors) for i, anchors in enumerate(claim.operand_anchors)
        ]
        for operand_index, anchors in groups:
            if operand_index is not None and operand_index >= len(claim.operands):
                continue
            expected = _rendered_text(claim, operand_index)
            label = "result" if operand_index is None else f"operand {operand_index}"
            for anchor in anchors:
                actual = content[anchor.offset : anchor.offset + len(expected)]
                actual_line = content.count("\n", 0, anchor.offset) + 1
                if actual != expected or actual_line != anchor.line:
                    problems.append(
                        f"claim {claim.claim_id!r} {label}: expected {expected!r} at line {anchor.line} "
                        f"offset {anchor.offset}, found {actual!r} (line {actual_line})"
                    )
                elif operand_index is None:
                    token = standalone.get(anchor.offset)
                    if token is None or token.raw != expected:
                        problems.append(
                            f"claim {claim.claim_id!r} result at offset {anchor.offset} is no longer a "
                            "standalone numeric literal"
                        )
    return problems


def operations_reproducing(claim: DeclaredCalculation) -> List[tuple]:
    """Every ``(operation, operands)`` -- the declared operands, or for a
    two-operand operation also the two swapped -- under which a supported
    operation gives exactly the number the text shows for ``claim``'s result
    (compared as rendered text at the claim's ``decimals``; to within
    ``NUMERIC_MATCH_TOLERANCE`` when no ``decimals`` is declared). The
    claim's own reading is included when it already holds. An operation
    that raises (division by zero, overflow) or gives a non-finite number
    is simply not a reading."""
    shown = observed_value(claim)
    shown_text = _rendered_text(claim, None)
    orders = [list(claim.operands)]
    if len(claim.operands) == 2 and claim.operands[0] != claim.operands[1]:
        orders.append([claim.operands[1], claim.operands[0]])
    readings: List[tuple] = []
    for name in sorted(RECOMPUTE_OPERATIONS):
        arity = RECOMPUTE_OPERATION_ARITY[name]
        for operands in orders if arity == 2 else orders[:1]:
            if (arity is not None and len(operands) != arity) or not operands:
                continue
            try:
                value = float(RECOMPUTE_OPERATIONS[name](list(operands)))
            except (ArithmeticError, ValueError, TypeError):
                continue
            if not math.isfinite(value) or abs(value) >= _MAX_MAGNITUDE:
                continue
            if claim.decimals is not None:
                same = format_rendered_number(round(value, claim.decimals), claim.decimals) == shown_text
            else:
                same = abs(value - shown) <= NUMERIC_MATCH_TOLERANCE * max(1.0, abs(shown))
            if same:
                readings.append((name, list(operands)))
    return readings


class PatchedBlock(BaseModel):
    """Result of ``patch_claim``: the new content/claims, or the reasons
    the patch was refused (``content``/``claims`` are then the inputs)."""

    content: str
    claims: List[DeclaredCalculation] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)

    @property
    def patched(self) -> bool:
        return not self.errors


def patch_claim(
    content: str, claims: List[DeclaredCalculation], new_claim: DeclaredCalculation
) -> PatchedBlock:
    """Claim-level repair (user decision 2026-11-26): replace ONE already-
    rendered claim of a block by ``new_claim`` (same ``claim_id``) and
    rewrite only the numbers at that claim's recorded anchors. Every other
    character of ``content`` and every other claim stay as they were (their
    anchors are shifted when a rewritten number changes length).

    Refused, with the reasons, when: the claim id is not declared; the new
    claim is invalid (operation, arity, finite values); it has a different
    number of operands than the text places; the block is not consistent
    with its declarations to begin with; a rewritten position is shared
    with another claim and its number would change (that would silently
    change the other claim's displayed number); the result would change
    although another supported operation on the same operands already gives
    the shown result (``operations_reproducing``; user decision 2026-11-27,
    option (b)); or the result no longer lands as a standalone number."""
    refused = lambda reasons: PatchedBlock(  # noqa: E731
        content=content, claims=[c.model_copy(deep=True) for c in claims], errors=reasons
    )
    by_id = {claim.claim_id: claim for claim in claims}
    old = by_id.get(new_claim.claim_id)
    if old is None:
        return refused([f"claim {new_claim.claim_id!r} is not declared in this block"])
    problems = [e.message for e in _validate_claims([new_claim])]
    if len(new_claim.operands) != len(old.operands):
        problems.append(
            f"keep exactly {len(old.operands)} operand(s): the text places {len(old.operands)} operand position(s) "
            "for this claim and only the numbers at them are rewritten"
        )
    if not problems and _rendered_text(new_claim, None) != _rendered_text(old, None):
        # User decision 2026-11-27, option (b). A shown result that another
        # supported operation on the same operands reproduces is evidence
        # that the operation, not the number, was mis-declared: changing the
        # number would make the arithmetic pass and the text wrong (pilot r2
        # finance: ratio(...)=36.36 "repaired" to 0.36, read as "0.36 percent").
        readings = operations_reproducing(old)
        if readings:
            shown = _rendered_text(old, None)
            options = "; ".join(f"{op}({[format_rendered_number(v) for v in ops]})" for op, ops in readings)
            problems.append(
                f"do not change the result: the text shows {shown}, and {options} gives exactly {shown}. "
                f"Keep result {shown} and declare that operation (and operand order) instead"
            )
    before = verify_declared_anchors(content, claims)
    if before:
        problems.append("the block is not consistent with its declarations: " + "; ".join(before))
    if problems:
        return refused(problems)

    # offset -> (claim_id, operand index or None) for every OTHER claim
    others: dict = {}
    for claim in claims:
        if claim.claim_id == old.claim_id:
            continue
        for anchor in claim.result_anchors:
            others.setdefault(anchor.offset, []).append((claim.claim_id, None))
        for index, anchors in enumerate(claim.operand_anchors):
            for anchor in anchors:
                others.setdefault(anchor.offset, []).append((claim.claim_id, index))

    # Which OLD operand position each new operand takes. A new operand whose
    # number is already shown at one of the old claim's operand positions
    # takes that position as it is -- so a fix that only reorders the
    # operands (percentage([500000, 200000]) -> percentage([200000, 500000]),
    # seen in the real pilot on 2026-11-26, where the positions were also
    # another claim's numbers) changes no character of the text. Only the
    # operands left over are rewritten, at a position nobody else took.
    n = len(old.operands)
    old_texts = [_rendered_text(old, i) for i in range(n)]
    new_texts = [_rendered_text(new_claim, i) for i in range(n)]
    position_of: dict = {}
    taken: set = set()
    for i in range(n):
        if new_texts[i] == old_texts[i]:
            position_of[i] = i
            taken.add(i)
    for i in range(n):
        if i not in position_of:
            j = next((j for j in range(n) if j not in taken and old_texts[j] == new_texts[i]), None)
            if j is not None:
                position_of[i] = j
                taken.add(j)
    rewritten: List[tuple] = []  # (new operand index, old position index)
    for i in range(n):
        if i not in position_of:
            j = i if i not in taken else next(j for j in range(n) if j not in taken)
            position_of[i] = j
            taken.add(j)
            rewritten.append((i, j))

    edits: dict = {}  # offset -> (old text, new text)
    groups = [("result", _rendered_text(old, None), _rendered_text(new_claim, None), old.result_anchors)]
    groups += [
        (f"operand {i}", old_texts[j], new_texts[i], old.operand_anchors[j]) for i, j in rewritten
    ]
    for label, old_text, new_text, anchors in groups:
        for anchor in anchors:
            if anchor.offset in edits and edits[anchor.offset][1] != new_text:
                problems.append(f"two positions of this claim share offset {anchor.offset} with different numbers")
            edits[anchor.offset] = (old_text, new_text)
            if new_text != old_text and anchor.offset in others:
                owners = ", ".join(
                    f"{cid!r} {'result' if idx is None else f'operand {idx}'}" for cid, idx in others[anchor.offset]
                )
                problems.append(
                    f"the {label} position (showing {old_text}) is also {owners}; changing it to {new_text} would "
                    "change that claim too -- keep this value"
                )
    if problems:
        return refused(problems)

    ordered = sorted(edits.items())
    pieces: List[str] = []
    cursor = 0
    shifts: List[tuple] = []  # (old offset, delta)
    for offset, (old_text, new_text) in ordered:
        pieces.append(content[cursor:offset])
        pieces.append(new_text)
        cursor = offset + len(old_text)
        shifts.append((offset, len(new_text) - len(old_text)))
    pieces.append(content[cursor:])
    patched = "".join(pieces)

    def moved(anchor: MathAnchor) -> MathAnchor:
        delta = sum(d for offset, d in shifts if offset < anchor.offset)
        return MathAnchor(line=anchor.line, offset=anchor.offset + delta)

    new_claims: List[DeclaredCalculation] = []
    for claim in claims:
        source = new_claim if claim.claim_id == old.claim_id else claim
        copy = source.model_copy(deep=True)
        copy.result_anchors = [moved(a) for a in claim.result_anchors]
        if claim.claim_id == old.claim_id:
            copy.operand_anchors = [[moved(a) for a in claim.operand_anchors[position_of[i]]] for i in range(n)]
        else:
            copy.operand_anchors = [[moved(a) for a in anchors] for anchors in claim.operand_anchors]
        new_claims.append(copy)
    after = verify_declared_anchors(patched, new_claims)
    if after:
        return refused(after)
    return PatchedBlock(content=patched, claims=new_claims, errors=[])


class DroppedDeclarations(BaseModel):
    """Result of ``drop_declarations``. ``content`` has every placeholder
    replaced by the number its declaration gives; ``errors`` lists the
    placeholders that name no usable number (then ``content`` is the input)."""

    content: str
    errors: List[str] = Field(default_factory=list)

    @property
    def dropped(self) -> bool:
        return not self.errors


def drop_declarations(content: str, claims: List[DeclaredCalculation]) -> DroppedDeclarations:
    """Generation fallback (user decision 2026-11-26): a block whose
    declarations still cannot be rendered on the last attempt keeps its
    text, with each ``[[calc:...]]`` replaced by the number the model
    declared for it, and loses its ``math_claims``. The numbers are then
    UNVERIFIED -- the caller records the dropped claims so the report says
    so. A placeholder naming an undeclared claim, an operand index out of
    range, or a non-finite value has no number to show, so the block cannot
    be rescued this way."""
    by_id = {claim.claim_id: claim for claim in claims}
    errors: List[str] = []

    def number(match: "re.Match[str]") -> str:
        claim = by_id.get(match.group(1))
        if claim is None:
            errors.append(f"{match.group(0)!r} names a claim that was not declared")
            return match.group(0)
        index = None if match.group(2) is None else int(match.group(2))
        if index is not None and index >= len(claim.operands):
            errors.append(f"{match.group(0)!r} names operand {index} of a claim with {len(claim.operands)} operand(s)")
            return match.group(0)
        value = claim.result if index is None else claim.operands[index]
        if not math.isfinite(value) or abs(value) >= _MAX_MAGNITUDE:
            errors.append(f"{match.group(0)!r} has no finite value")
            return match.group(0)
        return _rendered_text(claim, index)

    replaced = PLACEHOLDER_PATTERN.sub(number, content)
    if not errors and _ANY_PLACEHOLDER_MARKER in replaced:
        position = replaced.index(_ANY_PLACEHOLDER_MARKER)
        errors.append(f"a malformed '[[calc:' marker remains: {replaced[position:position + 30]!r}")
    if errors:
        return DroppedDeclarations(content=content, errors=errors)
    return DroppedDeclarations(content=replaced, errors=[])


class ExtractedCalculations(BaseModel):
    """Result of ``accept_extracted_calculations``. ``claims`` are the
    accepted claims, anchored in the ORIGINAL text (which is never changed);
    ``rejected`` maps each refused claim id to why."""

    claims: List[DeclaredCalculation] = Field(default_factory=list)
    rejected: dict = Field(default_factory=dict)
    #: a reason no claim at all could be considered (the annotation is unusable)
    error: Optional[str] = None


#: What may stand under a placeholder in the original text: one plain number
#: literal, exactly as ``format_rendered_number`` writes one (no thousands
#: separator, no exponent).
_NUMBER_UNDER_PLACEHOLDER = re.compile(r"-?\d+(?:\.\d+)?")


def _align_annotation(original: str, annotated: str) -> tuple:
    """Map every placeholder of ``annotated`` to the number literal it
    replaced in ``original``. The annotation must be ``original`` with some
    number literals replaced by placeholders and NOTHING else changed.
    Returns ``(surfaces, None)`` -- one original literal per placeholder, in
    order -- or ``(None, reason)``."""
    surfaces: List[str] = []
    pos_o = pos_a = 0
    for match in PLACEHOLDER_PATTERN.finditer(annotated):
        literal = annotated[pos_a:match.start()]
        if not original.startswith(literal, pos_o):
            return None, "the annotation changes the text " + _first_difference(original[pos_o:], literal, pos_o)
        pos_o += len(literal)
        number = _NUMBER_UNDER_PLACEHOLDER.match(original, pos_o)
        if number is None:
            return None, (
                f"{match.group(0)} stands where the original has no plain number: "
                f"{original[max(0, pos_o - 20):pos_o + 20]!r}"
            )
        surfaces.append(number.group(0))
        pos_o, pos_a = number.end(), match.end()
    if original[pos_o:] != annotated[pos_a:]:
        return None, "the annotation changes the text " + _first_difference(original[pos_o:], annotated[pos_a:], pos_o)
    return surfaces, None


def _first_difference(a: str, b: str, base: int = 0) -> str:
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return (
        f"at offset {base + i}: the original has {a[max(0, i - 20):i + 20]!r}, "
        f"the annotation gives {b[max(0, i - 20):i + 20]!r}"
    )


def _fill_except(annotated: str, surfaces: List[str], keep: set) -> str:
    """``annotated`` with every placeholder of a claim not in ``keep`` put
    back to the original number it replaced."""
    counter = iter(range(len(surfaces)))

    def fill(match: "re.Match[str]") -> str:
        index = next(counter)
        return match.group(0) if match.group(1) in keep else surfaces[index]

    return PLACEHOLDER_PATTERN.sub(fill, annotated)


def accept_extracted_calculations(
    original: str, annotated: str, claims: List[DeclaredCalculation]
) -> ExtractedCalculations:
    """Deterministic acceptance of a calculation extractor's answer (user
    decision 2026-11-27: writing and declaring are separate steps).

    The extractor returns ``annotated`` -- the finished block text with the
    numbers of each calculation replaced by ``[[calc:...]]`` placeholders --
    and the claims. First the annotation must be the original with only
    number literals replaced (``_align_annotation``); otherwise nothing is
    accepted. Then a claim is accepted only if rendering the annotation
    with it reproduces ``original`` EXACTLY, every other placeholder being
    put back to the number it replaced. So an accepted claim's anchors sit
    on numbers the original really shows, its declared operands/result ARE
    those numbers, and the text is never changed by this step. All existing
    render rules apply unchanged (result standalone, every operand placed
    or shared, ...).

    Claims are tried in order and kept greedily: each is accepted together
    with the ones already accepted, so a claim whose operand is shown only
    by a rejected claim's placeholder is rejected too (conservative)."""
    surfaces, misaligned = _align_annotation(original, annotated)
    if misaligned is not None:
        return ExtractedCalculations(rejected={c.claim_id: misaligned for c in claims}, error=misaligned)
    if not claims:
        if surfaces:
            return ExtractedCalculations(error="placeholders were written but no claim was declared")
        return ExtractedCalculations()
    seen: set = set()
    duplicates = {c.claim_id for c in claims if c.claim_id in seen or seen.add(c.claim_id)}
    if duplicates:
        reason = f"duplicate claim_id(s) {sorted(duplicates)}"
        return ExtractedCalculations(rejected={c.claim_id: reason for c in claims}, error=reason)
    declared_ids = {c.claim_id for c in claims}
    undeclared = sorted({m.group(1) for m in PLACEHOLDER_PATTERN.finditer(annotated)} - declared_ids)
    if undeclared:
        reason = f"placeholders name undeclared claim(s) {undeclared}"
        return ExtractedCalculations(rejected={c.claim_id: reason for c in claims}, error=reason)
    kept: List[DeclaredCalculation] = []
    rejected: dict = {}
    accepted_claims: List[DeclaredCalculation] = []
    for claim in claims:
        invalid = [e.message for e in _validate_claims([claim])]
        if invalid:
            rejected[claim.claim_id] = "; ".join(invalid)
            continue
        trial = kept + [claim]
        text = _fill_except(annotated, surfaces, {c.claim_id for c in trial})
        rendered = render_declared_calculations(text, [c.model_copy(deep=True) for c in trial])
        if not rendered.rendered:
            own = [e.message for e in rendered.errors if e.claim_id in (None, claim.claim_id)]
            rejected[claim.claim_id] = "; ".join(own or [e.message for e in rendered.errors])
            continue
        if rendered.content != original:
            shown = []
            for match, surface in zip(PLACEHOLDER_PATTERN.finditer(annotated), surfaces):
                if match.group(1) != claim.claim_id:
                    continue
                index = None if match.group(2) is None else int(match.group(2))
                declared = _rendered_text(claim, index)
                if declared != surface:
                    shown.append(f"{match.group(0)} is declared as {declared} but the text shows {surface}")
            rejected[claim.claim_id] = (
                ("; ".join(shown) if shown else "the annotation does not reproduce the original text "
                 + _first_difference(original, rendered.content))
                + " -- declare exactly the numbers the text shows"
            )
            continue
        kept = trial
        accepted_claims = rendered.claims
    return ExtractedCalculations(claims=accepted_claims, rejected=rejected)


#: Bumped whenever rendering/anchoring rules change, so a persisted record is
#: always attributable to the rules that produced it (same convention as
#: ``MARKDOWN_EMPHASIS_RULE_VERSION``). 1 = initial B4 rules.
#: 2 = B5: a result may end at a table cell/row boundary (pipe, ampersand, a
#: double-backslash row break), at its own math span's closer (backslash-paren,
#: backslash-bracket, end-of-environment) or at any end-of-environment --
#: shared_value_registry's terminator whitelist grew.
#: 3 = after the real pilot (2026-11-26): an operand may be anchored to
#: another placeholder that renders exactly the same text (shared operand);
#: ``patch_claim`` (claim-level repair) and ``drop_declarations`` (the
#: generation fallback that keeps the text and gives up verification) added.
MATH_DECLARATION_RULE_VERSION = 3


def persist_math_declaration_pass(
    sections_dir: Path,
    node_id: str,
    *,
    phase: str,
    block_id: Optional[str],
    original_content: str,
    result: RenderedCalculations,
    latency_s: float,
) -> None:
    """One provenance record per render pass over one block, whatever the
    outcome (success, failure, nothing to render) -- the render step
    substitutes numbers into stored content, so the original text, the
    rendered text, the anchors, and the cost must be recoverable, exactly
    as ``persist_markdown_emphasis_pass`` does for the emphasis
    conversion. A failed pass is recorded too: the rejected attempt's
    declarations are the evidence for why a retry happened."""
    sections_dir.mkdir(parents=True, exist_ok=True)
    existing = list(sections_dir.glob(f"{node_id}.math_declaration_pass_*.json"))
    record = {
        "node_id": node_id,
        "block_id": block_id,
        "phase": phase,
        "rule_version": MATH_DECLARATION_RULE_VERSION,
        "rendered": result.rendered,
        "original_content": original_content,
        "rendered_content": result.content if result.rendered else None,
        "claims": [claim.model_dump() for claim in result.claims],
        "errors": [error.model_dump() for error in result.errors],
        "transform_latency_s": latency_s,
    }
    path = sections_dir / f"{node_id}.math_declaration_pass_{len(existing) + 1}.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


__all__ = [
    "DroppedDeclarations",
    "MATH_DECLARATION_RULE_VERSION",
    "PatchedBlock",
    "drop_declarations",
    "patch_claim",
    "persist_math_declaration_pass",
    "MathDeclarationError",
    "PLACEHOLDER_PATTERN",
    "RenderedCalculations",
    "format_rendered_number",
    "observed_value",
    "render_declared_calculations",
    "unrendered_placeholders",
    "verify_declared_anchors",
]
