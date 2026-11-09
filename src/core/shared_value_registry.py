"""Shared value/coefficient consistency checking for the "Revision
(Additional verifiers)" plan's Fix B, checklist item B3 ("공유 값·계수
일관성 검사") -- see ``docs/av_stage3_math_verifier.md`` for the full design
and the Gold Labeling repros this traces back to (sample_005's bending-stress/
deflection 10x/25x errors; sample_003/007/008's silent notation swaps).

Deliberately narrow, deterministic, and explicit rather than inferential:

- **No NLP/LLM guessing of "which symbols are the same referent."** A
  caller must explicitly name the symbol(s) to check per obligation
  (``SharedValueCheckConfig.relevant_symbols``) and, if two differently-
  spelled symbols denote the same thing, explicitly declare that via
  ``symbol_aliases`` -- the plan's own text: "기호 문자열만 비교하지 않고
  의미 ID... 사용한다... 명시적으로 정의한 표기 alias도 허용할 수 있다."
  An empty ``relevant_symbols`` list is UNKNOWN, never a guess -- this is
  what keeps a legitimately-independent worked-example's own ``n`` (Gold
  Labeling: "다른 예제의 n 값은 다를 수 있고") from ever being
  misdetected as an inconsistency: nothing is compared unless a caller
  explicitly said it should be.
- **Literal restatement comparison only**, not formula/derivation
  checking. If the target section never restates a relevant symbol's
  value at all, that is UNKNOWN (cannot confirm OR deny), never a silent
  PASS -- a target can legitimately reuse a definition/formula without
  literally repeating its number (the plan's "인용 한 개가 있다는 사실만
  으로 자동 PASS하지 않는다" cuts the other way too: no restatement found
  must not read as "quietly fine" either).
- **Never promotes an ambiguous source to a guessed answer.** If the
  source text itself states two different values for the same symbol,
  this is reported distinctly from a genuine source-vs-target mismatch --
  the plan explicitly warns against assuming the upstream value is
  correct ("원자료·요구사항·가정으로 수정 대상을 판단한다", not this
  module's job to decide).
- **Every relevant symbol must individually resolve before the whole
  obligation can PASS.** One symbol's successful comparison must never
  silently carry a dependency to PASS while a different relevant symbol
  was ambiguous, undefined, or never restated -- that other symbol's
  unresolved state would otherwise disappear from the result entirely. A
  symbol genuinely out of scope for THIS specific obligation (as opposed
  to merely unresolved) is tracked as its own, separate "N/A" category
  (``SharedValueCheckConfig.not_applicable_symbols``) -- never silently
  dropped from the result, and never conflated with "could not check".
- **A numeric match alone never confirms ``must_reuse``.** Restating the
  same number is necessary but not sufficient evidence that a target
  actually applied the source's definition/formula -- a numeric
  MISMATCH is still real, sufficient evidence AGAINST either
  ``must_reuse`` or ``must_be_consistent_with`` (a wrong restated number
  is a real problem either way), but a numeric match can only confirm
  ``must_be_consistent_with`` (literally the question being asked);
  ``must_reuse`` stays UNKNOWN even on a full match, honestly naming that
  this checker cannot confirm actual application from restatement alone.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from src.core.schemas import CheckOutcome, UnknownReason
from src.dataset.schemas import DependencyRelation

#: Shared with math_claims.py -- a single named tolerance for "two restated
#: numbers count as the same value," so a per-usage MathClaim's own outcome
#: (recomputed independently against the source definition) can never
#: disagree with this module's own mismatch detection over a float-precision
#: edge case.
NUMERIC_MATCH_TOLERANCE = 1e-9


class SharedValueOccurrence(BaseModel):
    """One ``symbol = number`` restatement actually found in rendered
    text, at a specific 1-indexed line."""

    value: float
    raw_text: str
    line: int


#: The ONLY characters that may directly follow a restated bare number
#: (after optional whitespace) without making this module doubt that the
#: number is the whole right-hand side: clause punctuation ``, ; . :``
#: (each only when NOT itself followed by a digit -- ``1,000`` / ``10.5.3`` /
#: ``5:30`` are numeric notations this module does not parse) and the
#: closing brackets ``) ] }`` (a close bracket ends a parenthetical
#: remark; it never continues the number). Everything else -- operators,
#: opening brackets, ``!``, ``_``, ``'``, ``%``, ``|``, a degree sign, a
#: backslash command, any symbol never seen before -- is NOT on this list,
#: so it reads as "right-hand side not confirmed" (UNKNOWN) by default.
#: This is a WHITELIST on purpose: eleven review rounds of extending a
#: blacklist of continuation characters one report at a time showed that
#: the set of things that can follow a number is open-ended, while the set
#: of things that legitimately END one is small and closed.
_CLAUSE_PUNCTUATION = frozenset(",;.:")
_CLOSING_BRACKETS = frozenset(")]}")

#: LaTeX environment names (``\begin{name}...\end{name}``) this module
#: recognizes as math mode -- the common display-math environments, plus
#: their starred variants. Deliberately a short, explicit list rather than
#: an attempt to recognize every environment LaTeX ships (e.g. "array",
#: "matrix" are intentionally excluded: those commonly appear inside an
#: already-recognized outer math region, e.g. ``$\begin{matrix}...
#: \end{matrix}$``, so this module does not need to recognize them on
#: their own to get the outer span right).
_MATH_ENVIRONMENTS = frozenset({
    "equation", "equation*",
    "align", "align*",
    "alignat", "alignat*",
    "gather", "gather*",
    "multline", "multline*",
    "eqnarray", "eqnarray*",
    "math", "displaymath",
})


def _find_unescaped(text: str, needle: str, start: int) -> int:
    """Like ``text.find(needle, start)``, but never matches ``needle``
    where it would actually be part of a backslash escape -- i.e. never
    inside a ``\\X`` two-character unit, for any ``X``. Used by
    ``_math_spans`` to search for a math span's CLOSING delimiter: the
    main scan loop already treats ``\\$`` as literal text (never an
    opening/closing ``$``) while walking FORWARD through ``text``, but an
    earlier version of this function searched for the closing delimiter
    with a plain ``str.find`` call, which has no such escape-awareness --
    so an escaped ``\\$`` appearing INSIDE a span (e.g. a literal dollar
    amount inside a formula) could be mistaken for that span's own
    closing delimiter, ending it early and leaving the REST of the actual
    formula to be read as ordinary, non-math text."""
    i = start
    n = len(text)
    while i < n:
        if text[i] == "\\" and i + 1 < n:
            i += 2
            continue
        if text.startswith(needle, i):
            return i
        i += 1
    return -1


def _math_spans(text: str) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Scans ``text`` for LaTeX math delimiters -- ``$...$``, ``$$...$$``,
    ``\\(...\\)``, ``\\[...\\]``, and a known math environment's
    ``\\begin{name}...\\end{name}`` (see ``_MATH_ENVIRONMENTS``) -- and
    returns ``(confirmed, unparseable)``, two separate lists of
    ``(start, end)`` spans:

    - ``confirmed``: both the opening AND a matching closing delimiter
      were actually found. A ``symbol = number`` restatement inside one
      of these is checked under math-mode grammar -- a space-separated
      letter right after the number is algebraic multiplication
      (``$n = 2 x$`` means ``n = 2 * x``, not "n is 2, for some reason
      named x"), not the ordinary-prose shape that identical text would
      be outside any math delimiter (``n = 10 kg``); see
      ``_is_bare_literal_terminated``'s ``in_math`` parameter.
    - ``unparseable``: an opening delimiter was found with NO matching
      close anywhere in the rest of ``text``. An EARLIER version of this
      function silently skipped an unmatched opener and let whatever
      followed it fall back to ordinary, non-math rules -- which is its
      own bug, not a safe default: an opening delimiter this function
      cannot even find the end of means we genuinely do not know what the
      rest of that formula says, so a restatement found anywhere inside
      an ``unparseable`` span must be discarded outright, unconditionally,
      regardless of what character follows it (see ``find_symbol_value_
      occurrences``) -- never read as a confirmed plain value just
      because the specific trailing character it happens to be followed
      by isn't one this module's letter/operator rules already reject.
      Each unparseable span extends from its opening delimiter to the END
      of ``text`` (not just the current line): once a delimiter cannot be
      resolved, nothing after it in this string can be trusted to be
      outside that same unresolved formula either, so scanning stops
      there entirely.

    A ``\\$`` is never treated as an opening/closing delimiter (an escaped
    dollar sign is literal text, the same escape-awareness ``src/agents/
    latex_assembler.py``'s own math-span handling already established was
    necessary -- re-implemented locally here, deliberately NOT imported
    from that module, since ``src/core`` does not depend on ``src/agents``
    and this module only needs this one narrow fact, not that module's
    full literal/texttt masking). This applies to BOTH directions: the
    main scan loop below never treats an escaped ``\\$`` as opening a new
    span, and the CLOSING-delimiter search (``_find_unescaped``) never
    treats one as closing an already-open span either -- an earlier
    version only got the first direction right, so a literal ``\\$``
    appearing inside a real formula could prematurely end that formula's
    own span right there, leaving the rest of it to be read as ordinary
    text. Not a LaTeX parser -- a best-effort delimiter scan, not a
    validator of what's actually well-formed LaTeX inside a span it does
    confirm."""
    confirmed: List[Tuple[int, int]] = []
    unparseable: List[Tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and text.startswith("begin{", i + 1):
            name_start = i + len("\\begin{")
            name_end = text.find("}", name_start)
            if name_end != -1 and text[name_start:name_end] in _MATH_ENVIRONMENTS:
                name = text[name_start:name_end]
                close_tag = "\\end{" + name + "}"
                close_at = text.find(close_tag, name_end + 1)
                if close_at == -1:
                    unparseable.append((i, n))
                    break
                confirmed.append((i, close_at + len(close_tag)))
                i = close_at + len(close_tag)
                continue
            # Not a recognized math environment (or a malformed
            # "\begin{" with no closing brace for the name) -- falls
            # through to the generic backslash-escape handling below, so
            # this "\" is simply consumed as an ordinary character.
        if ch == "\\" and i + 1 < n and text[i + 1] in "([":
            closer = ")" if text[i + 1] == "(" else "]"
            end = text.find("\\" + closer, i + 2)
            if end == -1:
                unparseable.append((i, n))
                break
            confirmed.append((i, end + 2))
            i = end + 2
            continue
        if ch == "\\":
            # Any other backslash escape, including "\$" -- skip as a
            # two-character unit so an escaped dollar sign is never
            # misread as an opening/closing "$" below.
            i += 2
            continue
        if ch == "$":
            if i + 1 < n and text[i + 1] == "$":
                end = _find_unescaped(text, "$$", i + 2)
                if end == -1:
                    unparseable.append((i, n))
                    break
                confirmed.append((i, end + 2))
                i = end + 2
                continue
            end = _find_unescaped(text, "$", i + 1)
            if end == -1:
                unparseable.append((i, n))
                break
            confirmed.append((i, end + 1))
            i = end + 1
            continue
        i += 1
    return confirmed, unparseable


def _is_within_math_span(pos: int, spans: List[Tuple[int, int]]) -> bool:
    """``pos`` (a ``match.end()``) counts as inside ``(start, end)`` when
    ``start <= pos <= end`` -- inclusive on the right, unlike a normal
    half-open slice range. An ``unparseable`` span's ``end`` is exactly
    ``len(text)``, and a restated number can legitimately be the very
    last characters of ``text`` (``"$n = 2"``, no closing delimiter and
    nothing trailing at all) -- with a strict ``<``, ``match.end() ==
    len(text) == end`` would read as NOT inside the span, silently
    exempting exactly the "nothing follows, so there's nothing to reject"
    case an unparseable span exists to catch unconditionally. A real
    CONFIRMED span's own ``end`` is always one past an actual delimiter
    character, which a number match can never advance into, so this
    inclusive check never wrongly pulls in a different, later match."""
    return any(start <= pos <= end for start, end in spans)


def _enclosing_span(pos: int, spans: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """The confirmed math span containing ``pos`` (same inclusive-right rule
    as ``_is_within_math_span``), or ``None``. Spans are produced by one
    left-to-right scan and never overlap, so there is at most one."""
    for span in spans:
        if span[0] <= pos <= span[1]:
            return span
    return None


def _span_closer(text: str, span: Tuple[int, int]) -> str:
    """The exact closing delimiter of a confirmed ``span``, derived from how
    it was opened (``_math_spans`` only emits a span after finding that
    closer, so it is always present at ``span[1] - len(closer)``)."""
    start = span[0]
    if text.startswith("$$", start):
        return "$$"
    if text.startswith("$", start):
        return "$"
    if text.startswith("\\(", start):
        return "\\)"
    if text.startswith("\\[", start):
        return "\\]"
    if text.startswith("\\begin{", start):
        name_end = text.find("}", start)
        if name_end != -1:
            return "\\end{" + text[start + len("\\begin{"):name_end] + "}"
    return ""


def _line_is_markdown_table_row(text: str, pos: int) -> bool:
    """Whether the line containing ``pos`` is a Markdown pipe-table row
    (its first non-blank character is ``|``)."""
    line_start = text.rfind("\n", 0, pos) + 1
    line_end = text.find("\n", pos)
    if line_end == -1:
        line_end = len(text)
    return text[line_start:line_end].lstrip().startswith("|")


#: Characters whose Unicode "whitespace-ness" carries newline/paragraph
#: semantics (a new logical line), as opposed to merely visual spacing
#: within one line. ``str.isspace()`` is True for both kinds -- this set
#: is what lets ``_should_skip_whitespace`` tell them apart.
_NEWLINE_CHARS = frozenset("\n\r")


def _should_skip_whitespace(ch: str, in_math: bool) -> bool:
    """Whether ``_is_bare_literal_terminated`` should skip over ``ch`` while
    looking for the first non-whitespace character after a restated
    number. CATEGORICAL (``str.isspace()``), not a hand-picked set of
    specific characters -- a prior version only ever recognized the
    exact ASCII/control characters a specific bug report happened to
    name (`` ``, ``\\t``, then ``\\n``), which is the identical
    enumeration mistake this module's own regex rules were already
    rewritten away from once (see ``_is_bare_literal_terminated``'s
    docstring) -- so CRLF (``\\r``) and non-breaking spaces (and any
    other Unicode space separator) were silently NOT skipped, hiding
    whatever followed them from this function's checks entirely, the
    exact same shape of bug as the un-skipped bare ``\\n`` round 8 fixed.
    A newline character specifically (``\\n`` or ``\\r``, tracked
    separately via ``_NEWLINE_CHARS`` since ``str.isspace()`` does not
    distinguish them from ordinary spacing) is skipped ONLY when
    ``in_math`` is true -- see ``_is_bare_literal_terminated``'s own docstring for
    why that distinction still matters outside math mode."""
    if ch in _NEWLINE_CHARS:
        return in_math
    return ch.isspace()


def _is_bare_literal_terminated(
    text: str, pos: int, in_math: bool, span: Optional[Tuple[int, int]] = None
) -> bool:
    """True only if the number ending at ``pos`` is POSITIVELY confirmed to
    be the whole right-hand side -- i.e. what follows it is one of the few
    things that legitimately end a bare number. Anything else (including
    every character nobody has thought of yet) returns False, and the
    caller then discards the candidate: an unconfirmed right-hand side is
    UNKNOWN, never a number read from its leading digits.

    This replaced a blacklist (``_is_continuation_at``: "reject if the next
    character is a digit / operator / bracket / backslash / ...") that
    needed a new entry after nearly every review report. After optional
    whitespace (``_should_skip_whitespace``), the ONLY accepted
    continuations are:

    - end of text, or -- outside math mode only -- a line break (a
      following markdown bullet is a new line, not part of this number);
    - inside a confirmed math span, the span's own closing ``$``;
    - ``, ; . :`` NOT immediately followed by a digit (``1,000``,
      ``10.5.3``, ``5:30`` are numeric notations this module does not
      parse), and the closing brackets ``) ] }``;
    - a letter separated from the number by whitespace, OUTSIDE math mode
      (ordinary prose: ``n = 5 for this example``, ``n = 10 kg``). A letter
      glued to the number (``10x``), or any letter inside math mode
      (``$n = 2 x$`` is multiplication), is not confirmed.

    STRUCTURAL BOUNDARIES (added by B5; before it, a number as the last
    thing in a table cell or in a ``\\[ ... \\]`` / ``equation`` body was
    unconfirmed, so a declared result could not be placed there at all).
    These are accepted because each one ENDS the construct the number sits
    in -- none of them can continue the number into a larger expression:

    - ``span``, the confirmed math span the number is inside: the span's
      OWN closing delimiter (``$$``, ``\\)``, ``\\]``, ``\\end{<same
      environment>}``), derived from how the span was opened. A different
      delimiter, or one that is not this span's closer, is not accepted;
    - ``&`` (a cell / alignment separator) and the control symbol ``\\\\``
      (a row break) -- LaTeX ``tabular``/``array``/``align`` row structure.
      An escaped ``\\&`` starts with a backslash and is not ``&``;
    - ``\\end{`` (the end of any environment: ``tabular``, ``itemize``, ...);
    - outside math, ``|`` on a line that is a Markdown pipe-table row (its
      first non-blank character is ``|``). The same ``|`` inside math is
      absolute-value notation (``|x - 3|``) and stays unconfirmed, as does
      a ``|`` on a prose line.

    ``\\%`` (a percent sign glued to the number) is deliberately NOT here:
    the prompt tells the model to write ``[[calc:p]] percent``, and a test
    pins that choice."""
    i = pos
    while i < len(text) and _should_skip_whitespace(text[i], in_math):
        i += 1
    glued = i == pos
    if i >= len(text):
        return True
    ch = text[i]
    if ch in _NEWLINE_CHARS:
        return True
    if in_math and ch == "$":
        return True
    if span is not None:
        closer = _span_closer(text, span)
        if closer and i + len(closer) == span[1] and text.startswith(closer, i):
            return True
    if ch == "&" or text.startswith("\\\\", i) or text.startswith("\\end{", i):
        return True
    if ch == "|" and not in_math and _line_is_markdown_table_row(text, i):
        return True
    if ch in _CLAUSE_PUNCTUATION:
        return not (i + 1 < len(text) and text[i + 1].isdigit())
    if ch in _CLOSING_BRACKETS:
        return True
    if ch.isalpha():
        return not glued and not in_math
    return False


def _occurrence_pattern(symbol: str) -> "re.Pattern[str]":
    """A regex anchored to this exact literal symbol spelling -- never a
    fuzzy/substring match. A backslash-led LaTeX command (``\\alpha``) only
    needs a lookahead boundary (the leading backslash is itself already a
    left boundary); a plain identifier (``n``, ``n_0``, ``R_g``) needs both
    boundaries, so ``n`` never matches inside ``n_0`` or ``xn``.

    Captures a plain (optionally signed, optionally decimal) number
    greedily -- whether the ENTIRE right-hand side is actually just that
    bare literal (vs. continuing into a larger expression) is decided
    separately, by ``_is_bare_literal_terminated`` on the matched text, not by
    this pattern itself; see that function for why, and ``find_symbol_
    value_occurrences`` for how the two combine."""
    escaped = re.escape(symbol)
    if symbol.startswith("\\"):
        left_boundary = ""
        right_boundary = r"(?![A-Za-z])"
    else:
        left_boundary = r"(?<![A-Za-z0-9_\\])"
        right_boundary = r"(?![A-Za-z0-9_])"
    return re.compile(
        left_boundary + escaped + right_boundary
        + r"\s*=\s*(?P<value>-?\d+(?:\.\d+)?)"
    )


def find_symbol_value_occurrences(text: str, symbol: str) -> List[SharedValueOccurrence]:
    """Every literal ``symbol = <number>`` restatement in ``text``, each
    with its own 1-indexed line and raw snippet. Deterministic regex scan
    over rendered LaTeX/content text -- not a general expression parser;
    a right-hand side that isn't a plain (optionally signed, optionally
    decimal) literal number is simply not matched, never guessed at (a
    match whose right-hand side continues into a larger expression --
    checked via ``_is_bare_literal_terminated`` immediately after the matched
    number -- is discarded here rather than reported as a truncated-prefix
    value; no backtracking/retry with fewer digits is attempted, so e.g.
    ``n = 10.5.3`` yields zero occurrences, never a fallback ``10``). A
    match found inside an ``unparseable`` math span (an opening ``$``/
    ``\\(``/``\\[``/math-environment delimiter this module could not find
    a matching close for) is discarded unconditionally, regardless of
    what follows it -- see ``_math_spans``."""
    pattern = _occurrence_pattern(symbol)
    confirmed_spans, unparseable_spans = _math_spans(text)
    occurrences: List[SharedValueOccurrence] = []
    for match in pattern.finditer(text):
        if _is_within_math_span(match.end(), unparseable_spans):
            continue
        span = _enclosing_span(match.end(), confirmed_spans)
        in_math = span is not None
        if not _is_bare_literal_terminated(text, match.end(), in_math, span):
            continue
        line = text.count("\n", 0, match.start()) + 1
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        if line_end == -1:
            line_end = len(text)
        occurrences.append(
            SharedValueOccurrence(
                value=float(match.group("value")),
                raw_text=text[line_start:line_end].strip(),
                line=line,
            )
        )
    return occurrences


class BareNumberToken(BaseModel):
    """One standalone numeric literal found in rendered text: a number
    whose both ends are confirmed (see ``find_bare_number_tokens``)."""

    value: float
    raw: str
    line: int
    start: int


#: A number is only a standalone token if it is not glued to the left to
#: part of a larger token: a word character (``x35``, ``a_3``), a decimal
#: point or thousands comma (``1,35``), a backslash command, a ``^``/``-``
#: operand position (``5-3`` is a subtraction, not the number 3).
_BARE_NUMBER_PATTERN = re.compile(r"(?<![\w.,\\^-])(?P<value>-?\d+(?:\.\d+)?)")


def find_bare_number_tokens(text: str) -> List[BareNumberToken]:
    """Every standalone numeric literal in ``text``, each with its
    1-indexed line and absolute character offset. A candidate is kept only
    if BOTH ends are confirmed: the left side is not glued to a larger
    token (``_BARE_NUMBER_PATTERN``) and the right side passes the same
    positive terminator whitelist ``find_symbol_value_occurrences`` uses
    (``_is_bare_literal_terminated``); candidates inside an unparseable
    math span are dropped. Used to tie a claimed observed value to the
    document that supposedly states it -- it proves the literal appears
    as a standalone number at that place, NOT which role it plays in the
    sentence (rendering the number from a structured claim, so that role
    is known by construction, is the generation stage's job, B4)."""
    confirmed_spans, unparseable_spans = _math_spans(text)
    tokens: List[BareNumberToken] = []
    for match in _BARE_NUMBER_PATTERN.finditer(text):
        if _is_within_math_span(match.end(), unparseable_spans):
            continue
        span = _enclosing_span(match.end(), confirmed_spans)
        in_math = span is not None
        if not _is_bare_literal_terminated(text, match.end(), in_math, span):
            continue
        tokens.append(
            BareNumberToken(
                value=float(match.group("value")),
                raw=match.group("value"),
                line=text.count("\n", 0, match.start()) + 1,
                start=match.start(),
            )
        )
    return tokens


class SharedValueCheckConfig(BaseModel):
    """What a caller explicitly declares for ONE ``CrossSectionObligation``
    before this module will check anything -- see this module's own
    docstring for why every field here is deliberately opt-in, never
    inferred.

    ``source_scope``/``target_scope`` default to the same value
    (``"global"``) so two obligations that never mention scope at all
    never trigger a scope mismatch -- only an EXPLICIT difference is a
    finding. ``source_unit``/``target_unit`` and ``source_assumptions``/
    ``target_assumptions`` default to ``None`` (not declared); a mismatch
    is only reported when BOTH sides are explicitly given and genuinely
    differ, and it is reported as UNKNOWN (not skipped, not assumed
    equal) when only ONE side is given -- "지원하지 않는 항목", this
    checker has no basis to confirm or deny the undeclared side.
    """

    relevant_symbols: List[str] = Field(default_factory=list)
    #: semantic_id -> the literal symbol spellings that denote it. A
    #: ``relevant_symbols`` entry with no key here is its own sole alias
    #: (i.e. compared against itself, literally).
    symbol_aliases: Dict[str, List[str]] = Field(default_factory=dict)
    #: Symbols explicitly declared out of scope for THIS specific
    #: obligation -- excluded from the PASS/FAIL/UNKNOWN decision
    #: entirely and reported separately as N/A, never silently dropped.
    not_applicable_symbols: List[str] = Field(default_factory=list)
    source_scope: str = "global"
    target_scope: str = "global"
    source_unit: Optional[str] = None
    target_unit: Optional[str] = None
    source_assumptions: Optional[List[str]] = None
    target_assumptions: Optional[List[str]] = None

    def aliases_for(self, semantic_id: str) -> List[str]:
        return self.symbol_aliases.get(semantic_id) or [semantic_id]


class SharedValueDefinition(BaseModel):
    """One source-side binding actually found in rendered text: 'this
    semantic_id means this number, in this scope, as of this source
    section.'"""

    semantic_id: str
    source_section_id: str
    scope: str
    unit: Optional[str] = None
    assumptions: List[str] = Field(default_factory=list)
    value: float
    raw_text: str
    matched_at_line: Optional[int] = None


class SharedValueUsage(BaseModel):
    """One target-side restatement actually found in rendered text."""

    semantic_id: str
    target_section_id: str
    value: float
    raw_text: str
    matched_at_line: Optional[int] = None


class SharedValueConsistencyRecord(BaseModel):
    """Per-target verdict for one ``must_reuse``/``must_be_consistent_with``
    obligation's numeric-restatement component specifically -- never a
    claim about general semantic reuse (formula/classification reuse
    without a literal number is explicitly out of this module's scope,
    deferred to B6's logic review).

    ``checked_semantic_ids`` lists every symbol where BOTH a source
    definition AND a target restatement were actually found -- regardless
    of whether they agreed (a mismatched symbol is still "checked", just
    with its own entry in ``mismatches`` too). ``not_applicable_semantic_ids``
    is the separate, explicit "this symbol does not apply to this
    obligation" category (never conflated with "could not be resolved").
    Any ``relevant_symbols`` entry missing from BOTH lists is in
    ``unresolved_semantic_ids`` instead (no source definition, an
    ambiguous source definition, or no target restatement) -- that
    unresolved state is what forces the record's overall outcome to
    UNKNOWN rather than letting some OTHER symbol's success silently
    stand in for it, and is also what lets a MathClaim be built per
    unresolved symbol instead of that symbol's UNKNOWN fact disappearing
    during claim conversion (``unresolved_reason_by_id``/
    ``unresolved_detail_by_id`` carry the specific reason/detail text for
    each one). ``context_outcome``/``context_detail`` are the separate,
    OBLIGATION-level (not per-symbol) verdict from comparing the caller's
    declared scope/unit/assumptions (``None`` when nothing was declared
    on either side, the common case) -- kept distinct from the per-symbol
    numeric ``mismatches`` so a MathClaim can represent "the numbers
    agree but the declared assumptions don't" as its own claim rather
    than letting a clean numeric match silently absorb it.
    """

    dependency_id: str
    relation: DependencyRelation
    target_section_id: str
    outcome: CheckOutcome
    unknown_reason: Optional[UnknownReason] = None
    detail: str = ""
    checked_semantic_ids: List[str] = Field(default_factory=list)
    not_applicable_semantic_ids: List[str] = Field(default_factory=list)
    unresolved_semantic_ids: List[str] = Field(default_factory=list)
    unresolved_reason_by_id: Dict[str, UnknownReason] = Field(default_factory=dict)
    unresolved_detail_by_id: Dict[str, str] = Field(default_factory=dict)
    context_outcome: Optional[CheckOutcome] = None
    context_detail: str = ""
    mismatches: List[str] = Field(default_factory=list)
    source_definitions: List[SharedValueDefinition] = Field(default_factory=list)
    target_usages: List[SharedValueUsage] = Field(default_factory=list)
    #: Symbols whose SOURCE section states two different values for them
    #: (structured -- a repair router must not have to match the
    #: ``unresolved_detail_by_id`` prose), and every conflicting occurrence
    #: with its line, so the contradiction can be located and the right
    #: upstream block repaired. These symbols are also in
    #: ``unresolved_semantic_ids`` (never compared, never a FAIL).
    ambiguous_source_semantic_ids: List[str] = Field(default_factory=list)
    ambiguous_source_occurrences: List[SharedValueDefinition] = Field(default_factory=list)

    def model_post_init(self, __context: object) -> None:
        if self.outcome == CheckOutcome.UNKNOWN and self.unknown_reason is None:
            raise ValueError("SharedValueConsistencyRecord with outcome=UNKNOWN requires unknown_reason.")


def _compare_declared_context(
    config: SharedValueCheckConfig,
) -> Tuple[Optional[CheckOutcome], str]:
    """Compares the OBLIGATION-level (not per-symbol) scope/unit/assumptions
    a caller explicitly declared for the source vs. the target side.
    Returns ``(None, "")`` when there is nothing to report (the common
    case: neither side declared anything beyond the default scope).
    FAIL outranks UNKNOWN -- a confirmed difference is reported even if
    another field on the same call couldn't be compared."""
    fail_parts: List[str] = []
    unknown_parts: List[str] = []

    if config.source_scope != config.target_scope:
        fail_parts.append(
            f"scope differs: source={config.source_scope!r} vs. target={config.target_scope!r}."
        )

    if config.source_unit is not None and config.target_unit is not None:
        if config.source_unit != config.target_unit:
            fail_parts.append(
                f"unit differs: source={config.source_unit!r} vs. target={config.target_unit!r}."
            )
    elif config.source_unit is not None or config.target_unit is not None:
        unknown_parts.append(
            "unit declared on only one side -- cannot confirm the other side's unit matches."
        )

    if config.source_assumptions is not None and config.target_assumptions is not None:
        if set(config.source_assumptions) != set(config.target_assumptions):
            fail_parts.append(
                f"assumptions differ: source={sorted(config.source_assumptions)} vs. "
                f"target={sorted(config.target_assumptions)}."
            )
    elif config.source_assumptions is not None or config.target_assumptions is not None:
        unknown_parts.append(
            "assumptions declared on only one side -- cannot confirm the other side's assumptions match."
        )

    if fail_parts:
        return CheckOutcome.FAIL, " ".join(fail_parts)
    if unknown_parts:
        return CheckOutcome.UNKNOWN, " ".join(unknown_parts)
    return None, ""


def check_shared_value_consistency(
    *,
    dependency_id: str,
    relation: DependencyRelation,
    source_section_id: str,
    target_section_id: str,
    source_text: str,
    target_text: str,
    config: SharedValueCheckConfig,
) -> SharedValueConsistencyRecord:
    """The real check: for every ``config.relevant_symbols`` entry (minus
    any ``not_applicable_symbols``), does the target restate the same
    value the source defines (via any declared alias)? Every one of them
    must individually resolve -- a mismatch anywhere is FAIL; an
    unresolved symbol anywhere (no source definition, an ambiguous source
    definition, or no target restatement) is UNKNOWN, regardless of
    whether some OTHER symbol matched cleanly; PASS requires every
    relevant, applicable symbol to have been actually compared and agree.
    ``must_reuse`` additionally never reaches PASS from this numeric
    check alone (see this module's own docstring)."""
    if not config.relevant_symbols:
        return SharedValueConsistencyRecord(
            dependency_id=dependency_id,
            relation=relation,
            target_section_id=target_section_id,
            outcome=CheckOutcome.UNKNOWN,
            unknown_reason=UnknownReason.NOT_REPRESENTABLE,
            detail=(
                "no relevant_symbols configured for this obligation -- a shared-value check "
                "never guesses which symbols a dependency shares, to avoid flagging "
                "independently-scoped values (e.g. a different worked example's own n) as "
                "inconsistent."
            ),
        )

    checked_ids: List[str] = []
    not_applicable_ids: List[str] = []
    mismatches: List[str] = []
    unresolved_ids: List[str] = []
    unresolved_reason_by_id: Dict[str, UnknownReason] = {}
    unresolved_detail_by_id: Dict[str, str] = {}
    unresolved_details: List[str] = []
    unresolved_reasons: List[UnknownReason] = []
    source_definitions: List[SharedValueDefinition] = []
    target_usages: List[SharedValueUsage] = []
    ambiguous_ids: List[str] = []
    ambiguous_occurrences: List[SharedValueDefinition] = []

    def _mark_unresolved(semantic_id: str, reason: UnknownReason, detail: str) -> None:
        unresolved_ids.append(semantic_id)
        unresolved_reason_by_id[semantic_id] = reason
        unresolved_detail_by_id[semantic_id] = detail
        unresolved_reasons.append(reason)
        unresolved_details.append(detail)

    for semantic_id in config.relevant_symbols:
        if semantic_id in config.not_applicable_symbols:
            not_applicable_ids.append(semantic_id)
            continue

        aliases = config.aliases_for(semantic_id)

        source_hits: List[Tuple[str, SharedValueOccurrence]] = []
        for alias in aliases:
            source_hits.extend((alias, occ) for occ in find_symbol_value_occurrences(source_text, alias))
        if not source_hits:
            _mark_unresolved(
                semantic_id, UnknownReason.MISSING_DEPENDENCY,
                f"{semantic_id}: source section {source_section_id!r} never defines this symbol.",
            )
            continue

        distinct_source_values: Set[float] = {round(occ.value, 9) for _, occ in source_hits}
        if len(distinct_source_values) > 1:
            # An ambiguous SOURCE definition is a different fact than a
            # genuine source-vs-target mismatch -- it must never feed the
            # `mismatches` list that drives the FAIL branch below, or an
            # unresolvable source-side ambiguity would be misreported as
            # a confirmed target violation (the plan's own "정답 source를
            # 추측해 덮어쓰지 않는다" cuts against guessing in either
            # direction).
            values_detail = ", ".join(str(v) for v in sorted(distinct_source_values))
            ambiguous_ids.append(semantic_id)
            for _, hit in source_hits:
                ambiguous_occurrences.append(
                    SharedValueDefinition(
                        semantic_id=semantic_id,
                        source_section_id=source_section_id,
                        scope=config.source_scope,
                        unit=config.source_unit,
                        assumptions=list(config.source_assumptions or []),
                        value=hit.value,
                        raw_text=hit.raw_text,
                        matched_at_line=hit.line,
                    )
                )
            _mark_unresolved(
                semantic_id, UnknownReason.NOT_REPRESENTABLE,
                f"{semantic_id}: source section {source_section_id!r} itself states inconsistent "
                f"values ({values_detail}) -- not used as a basis for comparison, the correct "
                "one is not guessed.",
            )
            continue

        _, source_occ = source_hits[0]
        target_hits: List[Tuple[str, SharedValueOccurrence]] = []
        for alias in aliases:
            target_hits.extend((alias, occ) for occ in find_symbol_value_occurrences(target_text, alias))
        if not target_hits:
            _mark_unresolved(
                semantic_id, UnknownReason.NOT_CHECKED,
                f"{semantic_id}: target section {target_section_id!r} never restates this symbol.",
            )
            continue

        # Both sides resolved -- this symbol is now actually "checked",
        # whether or not it turns out to match.
        checked_ids.append(semantic_id)
        source_definitions.append(
            SharedValueDefinition(
                semantic_id=semantic_id,
                source_section_id=source_section_id,
                scope=config.source_scope,
                unit=config.source_unit,
                assumptions=list(config.source_assumptions or []),
                value=source_occ.value,
                raw_text=source_occ.raw_text,
                matched_at_line=source_occ.line,
            )
        )
        for _, occ in target_hits:
            target_usages.append(
                SharedValueUsage(
                    semantic_id=semantic_id,
                    target_section_id=target_section_id,
                    value=occ.value,
                    raw_text=occ.raw_text,
                    matched_at_line=occ.line,
                )
            )
            if abs(occ.value - source_occ.value) > NUMERIC_MATCH_TOLERANCE:
                mismatches.append(
                    f"{semantic_id}: source {source_section_id!r}={source_occ.value} vs. "
                    f"target {target_section_id!r}={occ.value} (line {occ.line})."
                )

    context_outcome, context_detail = _compare_declared_context(config)

    if mismatches or context_outcome == CheckOutcome.FAIL:
        detail_parts = list(mismatches)
        if context_outcome == CheckOutcome.FAIL:
            detail_parts.append(context_detail)
        return SharedValueConsistencyRecord(
            dependency_id=dependency_id,
            relation=relation,
            target_section_id=target_section_id,
            outcome=CheckOutcome.FAIL,
            detail="; ".join(detail_parts),
            checked_semantic_ids=checked_ids,
            not_applicable_semantic_ids=not_applicable_ids,
            unresolved_semantic_ids=unresolved_ids,
            unresolved_reason_by_id=unresolved_reason_by_id,
            unresolved_detail_by_id=unresolved_detail_by_id,
            context_outcome=context_outcome,
            context_detail=context_detail,
            mismatches=mismatches,
            source_definitions=source_definitions,
            target_usages=target_usages,
            ambiguous_source_semantic_ids=ambiguous_ids,
            ambiguous_source_occurrences=ambiguous_occurrences,
        )

    if unresolved_details or context_outcome == CheckOutcome.UNKNOWN:
        detail_parts = list(unresolved_details)
        if context_outcome == CheckOutcome.UNKNOWN:
            detail_parts.append(context_detail)
        # One record carries one unknown_reason; an obligation checking
        # several symbols can have several different unresolved reasons
        # at once (one missing from source, another never restated) --
        # the first one encountered (relevant_symbols order) is reported,
        # same "don't average/guess, report the first real fact found"
        # discipline the rest of this module already applies.
        reason = unresolved_reasons[0] if unresolved_reasons else UnknownReason.NOT_REPRESENTABLE
        return SharedValueConsistencyRecord(
            dependency_id=dependency_id,
            relation=relation,
            target_section_id=target_section_id,
            outcome=CheckOutcome.UNKNOWN,
            unknown_reason=reason,
            detail="; ".join(detail_parts),
            checked_semantic_ids=checked_ids,
            not_applicable_semantic_ids=not_applicable_ids,
            unresolved_semantic_ids=unresolved_ids,
            unresolved_reason_by_id=unresolved_reason_by_id,
            unresolved_detail_by_id=unresolved_detail_by_id,
            context_outcome=context_outcome,
            context_detail=context_detail,
            source_definitions=source_definitions,
            target_usages=target_usages,
            ambiguous_source_semantic_ids=ambiguous_ids,
            ambiguous_source_occurrences=ambiguous_occurrences,
        )

    if not checked_ids:
        # Every relevant_symbols entry was N/A -- nothing was ever
        # actually confirmed, so this can never read as PASS (the same
        # "no FAIL is not PASS" principle applied to "no comparison
        # happened" rather than "no mismatch happened").
        return SharedValueConsistencyRecord(
            dependency_id=dependency_id,
            relation=relation,
            target_section_id=target_section_id,
            outcome=CheckOutcome.UNKNOWN,
            unknown_reason=UnknownReason.NOT_CHECKED,
            detail="every relevant_symbols entry was marked not-applicable to this obligation -- nothing checked.",
            not_applicable_semantic_ids=not_applicable_ids,
            context_outcome=context_outcome,
            context_detail=context_detail,
        )

    # Every relevant, applicable symbol resolved and agreed, and no
    # declared-context mismatch was found.
    if relation != DependencyRelation.MUST_BE_CONSISTENT_WITH:
        # must_reuse (and, defensively, anything else routed through this
        # numeric-only checker): a clean numeric match is necessary but
        # not sufficient evidence that the source's definition/formula
        # was actually applied -- see this module's own docstring. Stays
        # UNKNOWN, never PASS, from this check alone.
        return SharedValueConsistencyRecord(
            dependency_id=dependency_id,
            relation=relation,
            target_section_id=target_section_id,
            outcome=CheckOutcome.UNKNOWN,
            unknown_reason=UnknownReason.NOT_REPRESENTABLE,
            detail=(
                f"numeric restatement is consistent for {checked_ids}, but a numeric match alone "
                f"does not confirm {relation.value} was actually satisfied -- this checker only "
                "verifies the numeric-restatement component, never general semantic reuse."
            ),
            checked_semantic_ids=checked_ids,
            not_applicable_semantic_ids=not_applicable_ids,
            unresolved_semantic_ids=unresolved_ids,
            context_outcome=context_outcome,
            context_detail=context_detail,
            source_definitions=source_definitions,
            target_usages=target_usages,
        )

    return SharedValueConsistencyRecord(
        dependency_id=dependency_id,
        relation=relation,
        target_section_id=target_section_id,
        outcome=CheckOutcome.PASS,
        detail=f"consistent restated value(s) for {checked_ids}.",
        checked_semantic_ids=checked_ids,
        not_applicable_semantic_ids=not_applicable_ids,
        unresolved_semantic_ids=unresolved_ids,
        context_outcome=context_outcome,
        context_detail=context_detail,
        source_definitions=source_definitions,
        target_usages=target_usages,
    )


__all__ = [
    "NUMERIC_MATCH_TOLERANCE",
    "BareNumberToken",
    "find_bare_number_tokens",
    "SharedValueOccurrence",
    "find_symbol_value_occurrences",
    "SharedValueCheckConfig",
    "SharedValueDefinition",
    "SharedValueUsage",
    "SharedValueConsistencyRecord",
    "check_shared_value_consistency",
]
