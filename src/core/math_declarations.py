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
    range, a claim whose result or an operand is never placed in the text,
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
            if count == 0:
                errors.append(
                    MathDeclarationError(
                        claim_id=claim.claim_id,
                        message=(
                            f"operand {index} is never placed in the text -- write "
                            f"[[calc:{claim.claim_id}#{index}]] where it is used, so the page cannot "
                            "show a different operand than the one declared"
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


#: Bumped whenever rendering/anchoring rules change, so a persisted record is
#: always attributable to the rules that produced it (same convention as
#: ``MARKDOWN_EMPHASIS_RULE_VERSION``). 1 = initial B4 rules.
#: 2 = B5: a result may end at a table cell/row boundary (pipe, ampersand, a
#: double-backslash row break), at its own math span's closer (backslash-paren,
#: backslash-bracket, end-of-environment) or at any end-of-environment --
#: shared_value_registry's terminator whitelist grew.
MATH_DECLARATION_RULE_VERSION = 2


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
    "MATH_DECLARATION_RULE_VERSION",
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
