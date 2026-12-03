"""Semantic content generation aligned with a DocumentBlueprint."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import ValidationError

from scripts.llm_client import LLMClient
from src.agents.latex_assembler import (
    ENVIRONMENT_TOKEN,
    MARKDOWN_STRUCTURE_MAX_RETRIES,
    RAW_ARGUMENT_COMMANDS,
    TABLE_RULE_COMMANDS,
    iter_latex_tables,
    describe_markdown_structure,
    equation_body_problem,
    convert_markdown_emphasis,
    find_markdown_emphasis_matches,
    find_literal_markdown_structure,
    is_markdown_table,
    persist_markdown_emphasis_pass,
    validate_fragment_environments,
    validate_latex_table_columns,
    validate_markdown_table_columns,
    validate_no_manual_labels,
    validate_plain_caption,
    validate_plain_title,
)
from src.common.schemas import (
    ContentBlock,
    DeclaredCalculation,
    SemanticBlockType,
    TextAgentOutput,
    ToolResponse,
)
from src.common.state import DocumentGraph, LayoutBlock, LayoutBlockKind, NodeStatus, SectionLayout
from src.common.word_budget import count_prose_words
from src.core.math_declarations import (
    MathDeclarationError,
    RenderedCalculations,
    accept_indexed_calculations,
    number_candidates,
    tagged_text,
    format_rendered_number,
    drop_declarations,
    expression_claim_from_refs,
    numeric_context_problem,
    patch_claim,
    persist_math_declaration_pass,
    rewrite_claim_result,
    shows_value,
    render_declared_calculations,
    unrendered_placeholders,
    verify_declared_anchors,
)
from src.core.recompute_ops import compute_operation
from src.dataset.schemas import DependencyRelation
from src.evaluation.event_logger import AttemptTracker, EventLogger
from src.evaluation.metrics.contract_satisfaction import _keywords
from src.helpers.tools import pandas_csv_to_latex_table


def _classify_generation_error(exc: Exception) -> str:
    """Map a process_node() retry-loop exception to a small, stable signal_type
    vocabulary for the evaluation layer's Verification Trigger Rate."""
    if isinstance(exc, json.JSONDecodeError):
        return "json_parse_error"
    if isinstance(exc, ValidationError):
        return "schema_validation_error"
    if isinstance(exc, ValueError):
        # Covers _validate_blocks_against_layout's own raises (id/order
        # mismatch, not-a-JSON-array, ...) and SemanticBlockErrors (the
        # per-block content violations collected from validate_fragment_
        # environments/validate_no_manual_labels/validate_markdown_table_
        # columns/validate_plain_title/figure checks) -- the dominant
        # failure mode here.
        return "content_validation_error"
    return "generation_error"


class SemanticBlockError(ValueError):
    """One block's content violates a specific, named contract rule.

    ``code`` is a stable key into ``REMEDIATION_HINTS`` and into
    ``TextAgent.enabled_validators`` -- it is what lets a retry attempt (a)
    target a deterministic, rule-specific fix instead of a generic "try
    again", and (b) let an ablation run disable one named check without
    touching the others.
    """

    def __init__(self, code: str, block_id: Optional[str], message: str) -> None:
        super().__init__(message)
        self.code = code
        self.block_id = block_id


class SemanticBlockErrors(ValueError):
    """Aggregates every block-level failure from one validation pass.

    Also carries every ``ContentBlock`` that *did* parse (``blocks``, both
    passing and failing) so a caller can keep the blocks that passed instead
    of discarding a whole attempt over one bad block -- see
    ``TextAgent.process_node``'s progressive narrowing.
    """

    def __init__(self, blocks: List["ContentBlock"], errors: List[SemanticBlockError]) -> None:
        self.blocks = blocks
        self.errors = errors
        summary = "; ".join(f"[{error.block_id}:{error.code}] {error}" for error in errors)
        super().__init__(f"{len(errors)} block(s) failed validation: {summary}")


# Every entry here is a *content-quality* verifier that TextAgent runs on top
# of the structural contract (block id/order, required type, non-empty
# content -- always enforced, never toggleable, since the composer's
# single-sole-input contract depends on them and disabling them would break
# the pipeline rather than test anything). Meant to be flipped off per-code
# for verifier ablation experiments, e.g. TextAgent(enabled_validators=
# {"table_columns": False}) to measure how much that one check actually
# contributes to recovery/compile success.
DEFAULT_ENABLED_VALIDATORS: Dict[str, bool] = {
    "forbidden_environment": True,
    "manual_label": True,
    "table_columns": True,
    "plain_title": True,
    "figure_content": True,
    "unicode_math_symbol": True,
    "bare_math_notation": True,
    "table_shape": True,
    "equation_shape": True,
    "markdown_emphasis": True,
    # Markdown list lines / pipe-table rows / '#' headings in content
    # (2026-11-30). Sends a block back at most MARKDOWN_STRUCTURE_MAX_RETRIES
    # times, then keeps it as written -- see _run_generation_loop.
    "markdown_structure": True,
    # Revision "Additional verifiers" Fix B / B4: gates the pure
    # declaration/anchor consistency check in _validate_one_block. The
    # render step itself (substituting [[calc:...]] placeholders) is a
    # transform, not a check -- it always runs when a block declares
    # anything, because content with an unresolved placeholder can never be
    # saved; see _validate_blocks_against_layout.
    "math_claim": True,
}

# A raw Unicode Greek letter or math symbol renders correctly by pure luck
# (most PDF viewers happen to have the glyph), but breaks the moment the
# document needs the symbol to behave like math (spacing, italics, no
# hyphenation, kerning against subscripts) -- and breaks outright under a
# strict LaTeX engine without full Unicode/fontspec support. Every key here
# is a character _validate_one_block rejects; every value is the LaTeX
# command REMEDIATION_HINTS tells the model to use instead.
UNICODE_MATH_SYMBOLS: Dict[str, str] = {
    "ε": r"\epsilon", "δ": r"\delta", "α": r"\alpha", "β": r"\beta", "γ": r"\gamma",
    "θ": r"\theta", "λ": r"\lambda", "μ": r"\mu", "π": r"\pi", "σ": r"\sigma",
    "φ": r"\phi", "ψ": r"\psi", "ω": r"\omega", "χ": r"\chi", "ξ": r"\xi",
    "ζ": r"\zeta", "η": r"\eta", "ι": r"\iota", "κ": r"\kappa", "ν": r"\nu",
    "ρ": r"\rho", "τ": r"\tau", "υ": r"\upsilon",
    "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda", "Ξ": r"\Xi",
    "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega",
    "≤": r"\leq", "≥": r"\geq", "≠": r"\neq", "≈": r"\approx", "∈": r"\in",
    "∉": r"\notin", "⊂": r"\subset", "⊆": r"\subseteq", "∪": r"\cup", "∩": r"\cap",
    "∀": r"\forall", "∃": r"\exists", "∞": r"\infty", "∂": r"\partial",
    "∇": r"\nabla", "∑": r"\sum", "∏": r"\prod", "√": r"\sqrt", "±": r"\pm",
    "×": r"\times", "÷": r"\div", "→": r"\to", "⇒": r"\Rightarrow", "·": r"\cdot",
}

# Command names that only mean something inside math mode -- used to detect a
# math expression left bare in prose (no surrounding $...$). Deliberately
# narrow (math-only macros, not '^'/'_'): those two characters have a
# legitimate bare-prose meaning too (a literal underscore in a filename, for
# instance) that LatexAssembler._sanitize_prose already escapes safely
# outside math mode, so flagging them here would false-positive on prose that
# was never broken.
MATH_ONLY_COMMANDS = frozenset({
    "epsilon", "varepsilon", "delta", "alpha", "beta", "gamma", "theta", "vartheta",
    "lambda", "mu", "nu", "xi", "pi", "rho", "sigma", "varsigma", "tau", "upsilon",
    "phi", "varphi", "psi", "omega", "chi", "zeta", "eta", "iota", "kappa",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Phi", "Psi", "Omega",
    "leq", "geq", "neq", "approx", "sim", "equiv", "in", "notin", "subset", "subseteq",
    "cup", "cap", "forall", "exists", "infty", "partial", "nabla", "sum", "prod",
    "int", "sqrt", "frac", "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow",
    "cdot", "times", "div", "pm", "mp", "mid", "mathbb", "mathcal", "binom",
    "lim", "sup", "inf",
})


def _validate_unicode_math_symbols(content: str, block_id: Optional[str]) -> None:
    found = sorted({char for char in content if char in UNICODE_MATH_SYMBOLS})
    if found:
        replacements = ", ".join(f"'{char}' -> '{UNICODE_MATH_SYMBOLS[char]}'" for char in found)
        raise ValueError(
            f"Block '{block_id}' uses raw Unicode math symbol(s) instead of LaTeX "
            f"commands: {replacements}."
        )


def _validate_bare_math_commands(content: str, block_id: Optional[str]) -> None:
    """Reject a math-only LaTeX command (e.g. ``\\epsilon``) written outside
    ``$...$``/``\\(...\\)``/``\\[...\\]``.

    Mirrors LatexAssembler._sanitize_prose's own $/\\(\\)/\\[\\] state
    tracking (including treating a ``$$`` run as one toggle, not two) so this
    check agrees with how the composer will actually interpret math mode --
    a command's own ``{...}`` argument is skipped rather than scanned, since
    it is typically an identifier (e.g. \\mathbb{R}'s argument), not prose.
    """
    text = content.replace("\r\n", "\n")
    length = len(text)
    index = 0
    in_math = False
    offenders: List[str] = []
    while index < length:
        char = text[index]
        if char == "\\":
            if index + 1 < length and text[index + 1].isalpha():
                end = index + 2
                while end < length and text[end].isalpha():
                    end += 1
                command_name = text[index + 1 : end]
                if not in_math and command_name in MATH_ONLY_COMMANDS:
                    offenders.append(f"\\{command_name}")
                index = end
                if index < length and text[index] == "{":
                    depth = 0
                    while index < length:
                        if text[index] == "{":
                            depth += 1
                        elif text[index] == "}":
                            depth -= 1
                            if depth == 0:
                                index += 1
                                break
                        index += 1
                continue
            if index + 1 < length and text[index : index + 2] in (r"\(", r"\["):
                in_math = True
                index += 2
                continue
            if index + 1 < length and text[index : index + 2] in (r"\)", r"\]"):
                in_math = False
                index += 2
                continue
            index += 2
            continue
        if char == "$":
            if index + 1 < length and text[index + 1] == "$":
                in_math = not in_math
                index += 2
                continue
            in_math = not in_math
            index += 1
            continue
        index += 1
    if offenders:
        unique = sorted(set(offenders))
        raise ValueError(
            f"Block '{block_id}' has math command(s) outside '$...$' (or "
            f"'\\(...\\)'/'\\[...\\]'): {', '.join(unique)}. Wrap the whole "
            "expression in math delimiters."
        )


# --- Math outside math mode in a LaTeX table (2026-12-03) --------------------
# Since c35e04f the writer writes tables as LaTeX tabularx fragments, and the
# composer uses a LaTeX table exactly as written. (A Markdown pipe table went
# through _sanitize_prose, which turned a bare '_' into a printed underscore.)
# A symbol cell written without '$' -- "x_i", "s^2", "p_{(i)}", "f^{(n)}(a)"
# -- stops the compile with "Missing $ inserted", reported at the table's
# \end{tabularx} line, not at the cell. 4 of the 5 "Missing $" failures in
# the G4 run (145 documents) and 1 in the 12-document dev pilot were this,
# all in a notation table's symbol column. The compile repair did not fix
# them: the message named no cell, and the model wrote the same table again.
# _validate_bare_math_commands leaves '_'/'^' alone on purpose (prose gets
# them escaped), so nothing caught it before the compile.
#
# find_table_math_outside_math_mode reads every cell of every tabular/
# tabularx/longtable with its own math-mode tracking (a '&' or '\\' inside
# $...$ -- a matrix -- does not end a cell) and reports:
# - '_'/'^' or a math-only command outside math: breaks the compile;
# - a bare symbol ("n", "f(x)", "x1") in a notation_table's first column:
#   compiles, but prints in the text font instead of as math.
# `array` is not read: it is a math-mode environment.

_TEXT_MODE_TABLES = frozenset({"tabular", "tabular*", "tabularx", "longtable"})
#: A column spec that typesets its cells in math mode itself (">{$}c<{$}").
_MATH_MODE_COLUMN_SPEC = re.compile(r"[<>]\s*\{\s*(?:\$|\\\(|\\\)|\\ensuremath)")
#: Commands whose argument is a key or a URL, never typeset text or math.
_TABLE_RAW_ARGUMENT_COMMANDS = frozenset(RAW_ARGUMENT_COMMANDS) | {"url", "href", "cite", "citep", "citet"}
_LEADING_TABLE_RULES = re.compile(r"(?:\s+|" + TABLE_RULE_COMMANDS.pattern + r")*")
#: One letter, then digits or primes, then an optional argument list:
#: "n", "x1", "f'", "f(x)", "P(A)". Words and acronyms ("Mean", "WACC")
#: are terms, not symbols, and are not matched.
_BARE_SYMBOL_CELL = re.compile(r"[A-Za-z](?:[0-9]+|'+)?(?:\([A-Za-z0-9, ]*\))?")
#: A cell holding one of these cannot be wrapped in $...$ as a whole: their
#: argument is text again, where '_' and '^' still break.
_TEXT_MODE_COMMAND = re.compile(r"\\(?:text[A-Za-z]*|emph|mbox|makebox|hbox|multicolumn|multirow)(?![A-Za-z])")
BARE_SYMBOL = "bare symbol"
_TABLE_LAYOUT_KINDS = frozenset({LayoutBlockKind.TABLE, LayoutBlockKind.NOTATION_TABLE, LayoutBlockKind.COMPARISON})


@dataclass(frozen=True)
class TableMathFinding:
    """One table cell with math outside math mode.

    ``row``/``column`` are 1-based within the table (the header row is row
    1). ``problems`` names what is outside math: "_", "^", a math-only
    command such as "\\mu", or ``BARE_SYMBOL``. ``start``/``end`` delimit
    the cell text (without surrounding spaces and leading table rules) in
    the block content.
    """

    row: int
    column: int
    cell: str
    problems: Tuple[str, ...]
    start: int
    end: int

    @property
    def breaks_compile(self) -> bool:
        return any(problem != BARE_SYMBOL for problem in self.problems)

    @property
    def wrapped(self) -> Optional[str]:
        """``$cell$`` when the whole cell is one math expression -- no math
        delimiter, no text-mode command, no word of two or more letters
        outside a command name -- else None (a cell that mixes words and
        math needs a writer to say where the math starts)."""
        cell = self.cell
        if not cell or "$" in cell or "\\(" in cell or "\\[" in cell or _TEXT_MODE_COMMAND.search(cell):
            return None
        if re.search(r"[A-Za-z]{2,}", re.sub(r"\\[A-Za-z]+", " ", cell)):
            return None
        return f"${cell}$"


def find_table_math_outside_math_mode(content: str, block_kind: str) -> List[TableMathFinding]:
    """Every cell of the LaTeX tables in ``content`` with math outside math
    mode (see the comment above). ``block_kind`` is the layout kind's value;
    the bare-symbol rule applies to the first column of a "notation_table"."""
    findings: List[TableMathFinding] = []
    for name, spec, body_start, body_end in iter_latex_tables(content):
        if name not in _TEXT_MODE_TABLES or _MATH_MODE_COLUMN_SPEC.search(spec):
            continue
        findings.extend(
            _scan_table_cells(content, body_start, body_end, symbol_column=block_kind == "notation_table")
        )
    return findings


def _scan_table_cells(content: str, start: int, end: int, symbol_column: bool) -> List[TableMathFinding]:
    findings: List[TableMathFinding] = []
    row = 1
    column = 1
    cell_start = start
    problems: List[str] = []
    in_math = False

    def close_cell(cell_end: int) -> None:
        lead = _LEADING_TABLE_RULES.match(content, cell_start, cell_end)
        text_start = lead.end() if lead else cell_start
        cell = content[text_start:cell_end].strip()
        if not cell:
            return
        found = list(dict.fromkeys(problems))
        if not found and symbol_column and column == 1 and _BARE_SYMBOL_CELL.fullmatch(cell):
            found = [BARE_SYMBOL]
        if found:
            cell_offset = content.index(cell, text_start, cell_end)
            findings.append(
                TableMathFinding(row, column, cell, tuple(found), cell_offset, cell_offset + len(cell))
            )

    index = start
    while index < end:
        char = content[index]
        if char == "\\" and index + 1 < end:
            following = content[index + 1]
            if following == "\\" and not in_math:
                # end of a row, with an optional "[2pt]" spacing argument
                close_cell(index)
                row += 1
                column = 1
                index += 2
                after = index
                while after < end and content[after].isspace():
                    after += 1
                if after < end and content[after] == "[":
                    close = content.find("]", after, end)
                    if close != -1:
                        index = close + 1
                cell_start = index
                problems = []
                continue
            if following.isalpha():
                stop = index + 2
                while stop < end and content[stop].isalpha():
                    stop += 1
                command = content[index + 1 : stop]
                if not in_math and command in MATH_ONLY_COMMANDS:
                    problems.append(f"\\{command}")
                index = stop
                if command in _TABLE_RAW_ARGUMENT_COMMANDS:
                    while index < end and content[index].isspace():
                        index += 1
                    if index < end and content[index] == "{":
                        close = content.find("}", index, end)
                        if close != -1:
                            index = close + 1
                continue
            pair = content[index : index + 2]
            if pair in (r"\(", r"\["):
                in_math = True
            elif pair in (r"\)", r"\]"):
                in_math = False
            index += 2
            continue
        if char == "$":
            in_math = not in_math
            index += 2 if content.startswith("$$", index) else 1
            continue
        if not in_math:
            if char == "&":
                close_cell(index)
                column += 1
                index += 1
                cell_start = index
                problems = []
                continue
            if char in "_^":
                problems.append(char)
        index += 1
    close_cell(end)
    return findings


def describe_table_math_findings(block_id: Optional[str], findings: List[TableMathFinding]) -> str:
    """The retry message: every offending cell, each with its fix."""
    parts = []
    for finding in findings:
        where = f"row {finding.row}, column {finding.column}: '{finding.cell[:80]}'"
        if finding.wrapped is not None:
            parts.append(f"{where} -> '{finding.wrapped}'")
        else:
            parts.append(
                f"{where} has {', '.join(finding.problems)} outside math -> put the symbol or "
                "formula inside '$...$' (a literal underscore in a word is '\\_')"
            )
    return (
        f"Block '{block_id}' has math outside '$...$' in its table. The table is compiled "
        "exactly as written: a '_' or '^' outside '$...$' stops the whole document from "
        "compiling, and a symbol outside '$...$' prints in the text font. Fix these cells: "
        + "; ".join(parts)
        + ". Write every symbol or formula in a cell inside '$...$', even a single letter."
    )


def wrap_table_math_cells(content: str, findings: List[TableMathFinding]) -> Tuple[str, List[TableMathFinding]]:
    """Wrap each finding whose whole cell is one math expression
    (``TableMathFinding.wrapped``) in ``$...$``. Returns the new content and
    the findings that were wrapped."""
    wrapped = [finding for finding in findings if finding.wrapped is not None]
    for finding in sorted(wrapped, key=lambda f: f.start, reverse=True):
        content = content[: finding.start] + finding.wrapped + content[finding.end :]
    return content, wrapped


# table_columns (above) only checks a table's *internal* correctness (every
# row has the header's column count) once it's already recognized as a
# table -- it silently no-ops on content that isn't table-shaped at all
# (see is_markdown_table). Nothing used to catch that case: a `table`/
# `notation_table` block containing plain prose passed every existing check
# and reached LatexAssembler, which silently wrapped the whole prose blob as
# a fake one-cell table (_single_column_table) instead of failing anywhere.
# Symmetrically, `bare_math_notation` is explicitly skipped for `equation`
# blocks (their content IS the math body, no $...$ wrapper needed), which
# left an equation block with literally no math notation at all -- plain
# English prose -- completely unchecked; LatexAssembler._render_equation
# then wrapped it verbatim, unescaped, inside \begin{equation}...\end{equation}.
# Deliberately narrow: chars that essentially never appear in ordinary
# English prose but are near-universal in even a bare (undelimited) formula
# like "E = mc^2" -- this must not reject a legitimate bare equation body
# just because it has no '$'.
_EQUATION_MATH_SIGNAL_CHARS = "=^_$\\"


def _validate_component_content_shape(
    kind: LayoutBlockKind, content: str, block_id: Optional[str]
) -> None:
    if kind in (LayoutBlockKind.TABLE, LayoutBlockKind.NOTATION_TABLE):
        if not (is_markdown_table(content) or ENVIRONMENT_TOKEN.search(content)):
            raise ValueError(
                f"Block '{block_id}' is a table/notation_table block but its content "
                "isn't table-shaped -- write a tabularx (or tabular/longtable) "
                "fragment, not prose."
            )
    elif kind == LayoutBlockKind.EQUATION:
        if not any(char in content for char in _EQUATION_MATH_SIGNAL_CHARS):
            raise ValueError(
                f"Block '{block_id}' is an equation block but its content has no math "
                "notation ('=', '^', '_', '$', or a LaTeX command) -- write an actual "
                "mathematical expression, not a prose description of one."
            )
        body_problem = equation_body_problem(content)
        if body_problem is not None:
            raise ValueError(f"Block '{block_id}': {body_problem}.")


# One deterministic, rule-specific remediation instruction per SemanticBlockError
# code. Looked up by _build_prompt_from_node and injected next to that block's
# own error message, instead of the one hard-coded, equation-shaped hint every
# failure used to get regardless of what actually went wrong.
REMEDIATION_HINTS: Dict[str, str] = {
    "type_mismatch": (
        "Set \"type\" to exactly the required_type listed for this block_id -- "
        "do not substitute a different (even related) type."
    ),
    "empty_content": '"content" must not be blank -- write the actual block content.',
    "forbidden_environment": (
        "Use only the LaTeX commands/environments this block type allows (see "
        "<Content rules by block type>). Prose-only types (paragraph, "
        "key_takeaway, warning, case_study, definition, theorem, proof_sketch) "
        "may not contain a numbered/labeled display-math, table or box environment "
        "(itemize/enumerate lists ARE allowed in them), "
        "even if the instructions ask for something \"numbered\" or \"labeled\" -- "
        "write it as inline math ($...$) instead; a numbered, cross-referenceable "
        "version belongs in a dedicated `equation` block only. In an `equation` block, write "
        "several aligned lines as \\begin{align}...\\end{align}, never `aligned` or `split`. Exception: matrix "
        "notation (matrix, pmatrix, bmatrix, vmatrix, Vmatrix, smallmatrix) is "
        "allowed directly in any block type's content, inside $...$ -- it is not "
        "numbered/labeled, so it does not need a dedicated `equation` block."
    ),
    "manual_label": (
        "Do not write your own \\label{...}. Cite one of the exact strings from "
        "\"Available cross-reference labels\" instead of inventing a new label."
    ),
    "table_columns": (
        "Rewrite the table as a LaTeX tabularx fragment (see <LaTeX tables>), not a "
        "Markdown pipe table. Count the columns your header row really has and write "
        "the column specification for that count ('@{}l' plus one 'X' per further "
        "column plus '@{}', e.g. 4 columns -> '@{}lXXX@{}'); every row then has "
        "(columns - 1) '&' separators ending in '\\\\'. Use '\\mid' for a "
        "conditional-probability or set-builder bar."
    ),
    "table_shape": (
        "Rewrite \"content\" as an actual table: a LaTeX tabularx fragment with "
        "\\toprule, a header row, \\midrule, data rows and \\bottomrule (see "
        "<LaTeX tables>). Do not describe the table in prose."
    ),
    "equation_shape": (
        "Rewrite \"content\" as an actual mathematical expression (using '=', "
        "'^', '_', LaTeX commands like '\\frac{}{}', etc.), not a prose "
        "description of one. No '$...$' wrapper is needed -- the composer adds it."
    ),
    "plain_title": (
        '"title" is plain text only -- remove the backslash/LaTeX command or '
        'Markdown emphasis (**/__) from it. Put math notation in "content" '
        "instead, inside $...$, and bold text in \"content\" using \\textbf{...}."
    ),
    "plain_caption": (
        '"caption" is plain text only -- remove the backslash/LaTeX command '
        'or Markdown emphasis (**/__) from it.'
    ),
    "markdown_emphasis": (
        "Replace Markdown emphasis (**bold** or __bold__) with \\textbf{...} -- "
        "never leave '**'/'__' in the output. If the exact bold span is unclear "
        "(unterminated marker, or overlapping with a different marker), rewrite "
        "that part in plain prose plus \\textbf{...} instead of using '**'/'__' "
        "at all."
    ),
    "markdown_structure": (
        "This content is compiled as LaTeX, so Markdown structure prints as literal "
        "text. Rewrite every flagged line in LaTeX, keeping its wording: a run of "
        "'- '/'* ' lines -> \\begin{itemize} \\item ... \\item ... \\end{itemize}; a run of "
        "'1. '/'1) ' lines -> \\begin{enumerate} \\item ... \\end{enumerate} (no optional "
        "arguments, no manual numbers); a '#' heading -> an ordinary sentence or a "
        "\\textbf{...} lead-in; '| a | b |' rows -> a tabularx fragment in a table block, "
        "otherwise prose or an itemize list. Do not start any line of prose with '-', "
        "'*', '+', '#', '|' or 'N.'."
    ),
    "math_claim": (
        "Fix the block's `math_claims` declaration or its placeholders, never by typing "
        "numbers into `content` yourself: every claim needs a supported operation with "
        "the right number of operands, and `content` must contain [[calc:<claim_id>]] "
        "for the result and [[calc:<claim_id>#<i>]] for EVERY operand (i from 0). A "
        "result placeholder must be followed by a space, punctuation, a closing math "
        "delimiter, or the end of a table cell -- write a percentage as '[[calc:p]] percent', "
        "not '[[calc:p]]\\%'."
    ),
    "math_recompute": (
        "The verifier recomputed one of this block's declared calculations and it does "
        "not match the declared result. Correct the claim in `math_claims` (the "
        "`result`, or the `operation`/`operands` if THEY were wrong) so the result is "
        "what the operation really gives for those operands, and keep every number in "
        "`content` as a [[calc:...]] placeholder -- do not retype numbers."
    ),
    "math_inconsistent_value": (
        "A value this block states disagrees with the section that defines it. Use the "
        "defining section's value exactly as given in the error message (do not change "
        "the definition), keep the `shared_values` declarations, and restate the value "
        "as a literal like $n = 10$."
    ),
    "math_source_contradiction": (
        "This section states two different values for the same shared symbol. Keep ONE "
        "value consistently throughout the block(s) that define it, as the error message "
        "lists, and keep the `shared_values` declaration."
    ),
    "dependency_missing_reference": (
        "This section is required to cite another section and does not. Keep the block's "
        "existing content, and add a citation with \\Cref{} using one of the exact labels "
        "the error message lists (copy the label string as given). Mentioning the other "
        "section by name or number in prose is not a citation."
    ),
    "figure_asset_mismatch": (
        "This figure_reference block's \"asset_id\" must be exactly the "
        "asset_id given for this block_id in the request -- do not invent or "
        "guess a different one."
    ),
    "figure_forbidden_content": (
        "A figure_reference block must not contain \\begin{figure} or "
        "\\includegraphics -- reference the figure in a plain sentence only; "
        "the Composer places the image."
    ),
    "unicode_math_symbol": (
        "Replace every raw Unicode Greek letter/math symbol named in the error "
        "with its LaTeX command (e.g. 'ε' -> '\\epsilon', 'δ' -> '\\delta'), "
        "written inside $...$."
    ),
    "bare_math_notation": (
        "Wrap the math command(s) named in the error -- and the full expression "
        "they belong to -- in '$...$' (for example '$\\epsilon > 0$', not "
        "'\\epsilon > 0'). For a table cell named in the error, write it as the "
        "error shows (for example '$x_i$', not 'x_i'); keep every other cell as it is."
    ),
    "compile_error": (
        "This exact block failed to compile as LaTeX with the error shown above. "
        "Rewrite \"content\" to fix that specific syntax problem (for example, "
        "close every '$...$'/environment you open, and never leave a math command "
        "outside '$...$') while preserving the block's meaning -- do not change "
        "what it says, only the broken LaTeX syntax."
    ),
}

SYSTEM_PROMPT = r"""
You are a senior technical writer in a blueprint-driven LaTeX document system.
Generate content for exactly the requested layout blocks.

<Scope>
- Return content only for supplied block IDs. Do not add, remove, rename, or
  reorder block IDs.
- The Composer owns the preamble, document class, sections, labels, numbering,
  box environments, table/figure wrappers, and image placement.
- Never produce a preamble, \section command, \label command, figure
  environment, or \includegraphics command.
- Use valid LaTeX fragments where needed and escape literal LaTeX special
  characters in prose.
- Return only valid JSON matching the schema below.

<Output format: LaTeX only, never Markdown>
- Every "content" string is LaTeX source that is compiled exactly as written.
  It is NOT plain text, and it is NOT Markdown. Markdown syntax is not
  interpreted: it is printed literally into the PDF. For example, lines that
  start with "- " are joined into one paragraph with visible hyphens.
- A symbol or formula is math wherever it appears -- in a sentence, a list
  item or a table cell -- and math is written inside `$...$`, even a single
  letter: `$n$`, `$x_i$`, `$s^2$`. Outside `$...$` a `_` or `^` stops the
  whole document from compiling.
- Write every structure in its LaTeX form (Markdown form => LaTeX form):
  bulleted lines starting with "- ", "* " or "+ "  =>  \begin{itemize} \item ... \item ... \end{itemize}
  numbered lines starting with "1. ", "2) " or "(a) "  =>  \begin{enumerate} \item ... \item ... \end{enumerate}
  a pipe table such as "| a | b |"  =>  a tabularx table (see <LaTeX tables>)
  "# Heading" or "## Heading"  =>  no heading at all (the Composer owns section headings); at most \textbf{...} opening a sentence
  **bold** or __bold__  =>  \textbf{...}
  *italic* or _italic_  =>  \emph{...}
  `code`  =>  \texttt{...}
  [text](url)  =>  the text alone
  "Step 1: ... Step 2: ..." on separate lines  =>  \begin{enumerate} \item ... \end{enumerate}, or separate paragraphs
- Lists: write \begin{itemize} or \begin{enumerate} with NO optional
  argument (no [label=...], no [leftmargin=...]), one \item per entry, and
  close every list you open. Lists may be nested.
- Paragraphs: separate them with one blank line. A single line break does not
  start a new line or paragraph in LaTeX.
- Before returning, re-read every "content": if any line starts with "- ",
  "* ", "1. " or "#", or contains a "|...|" table row, rewrite it in LaTeX.

<Cross-references and titles>
- Use \Cref{} or \ref{} only with an exact label listed in
  `available_cross_reference_labels`. Never invent labels.
- Titles are plain text: never use LaTeX commands, `$...$`, math notation, or
  Markdown emphasis (`**bold**`, `__bold__`) in `title` or `caption`. Put
  mathematical notation in `content`, and bold text in `content` using
  `\textbf{...}`.

<Text emphasis>
- Never write Markdown emphasis syntax (`**bold**` or `__bold__`) anywhere in
  `content`, including inside table cells and list items. Use `\textbf{...}`
  for bold text instead (wrong: "**Note:** this matters"; right:
  "\textbf{Note:} this matters").

<Math notation>
- Never write a raw Unicode Greek letter or math symbol (e.g. ε, δ, α, θ, λ,
  π, σ, ≤, ≥, ∈, →, ∞). Always use the equivalent LaTeX command instead
  (`\epsilon`, `\delta`, `\alpha`, `\theta`, `\lambda`, `\pi`, `\sigma`,
  `\leq`, `\geq`, `\in`, `\to`, `\infty`, ...).
- Every math expression must be wrapped in delimiters: `$...$` for inline
  math in prose, or the block's own math body for an `equation` block. Never
  write a LaTeX math command or expression as bare text outside `$...$`
  (wrong: "for every \epsilon > 0"; right: "for every $\epsilon > 0$").
- Write money and other amounts that would need a symbol in words: "400000
  dollars", "15 euros", "25 percent" -- never "$400000", "\$400000" or
  "25\%". A bare `$` opens math mode and breaks the document.
- Matrix notation (`matrix`, `pmatrix`, `bmatrix`, `vmatrix`, `Vmatrix`,
  `smallmatrix`) is allowed inside `$...$` in any block type's content, not
  only `equation` -- it is not numbered/labeled, so it never needs its own
  dedicated `equation` block.

<Content rules by block type>
- paragraph, key_takeaway, warning, case_study, definition: LaTeX prose with
  inline math. May contain `itemize`/`enumerate` lists (parameters,
  assumptions, solution steps). No tables, no display-math environments.
- list: one complete `itemize` or `enumerate` environment.
- comparison: LaTeX prose, or one `tabularx` table (see <LaTeX tables>)
  optionally followed by prose. No box or layout environments.
- table, notation_table: one `tabularx` (or `tabular`) table fragment (see
  <LaTeX tables>), or a complete table returned by a data tool. No `table`
  float, caption or label: the Composer adds them. In a notation_table, every
  cell of the symbol column is math: `$n$`, `$x_i$`, `$\bar{x}$`, `$f(x)$`.
- theorem: the statement only; no theorem environment or label. May contain
  an `enumerate` list of conditions.
- proof_sketch: the proof steps only; no proof environment. May contain an
  `enumerate` list of steps.
- equation: the math body only, or one complete environment that opens math
  mode itself (`align`, `gather`, `multline`, `equation`). For several
  aligned lines (a derivation),
  write `\begin{align}...\end{align}`; never `aligned` or `split`.
- figure_reference: one sentence referencing an existing supplied asset and
  figure label; no image or figure environment.

<LaTeX tables>
- Write a table like this 3-column example (booktabs rules):
  \begin{tabularx}{\linewidth}{@{}lXX@{}}
  \toprule
  \textbf{Term} & \textbf{Meaning} & \textbf{Example} \\
  \midrule
  $a_n$ & the $n$-th term & $a_n = 1/n$ \\
  $L$ & the limit & $L = 0$ \\
  \bottomrule
  \end{tabularx}
- Build the column specification from YOUR table, never copy the example's:
  `@{}l` for the first column, one `X` for EACH further column, then `@{}`.
  2 columns: `@{}lX@{}`; 3 columns: `@{}lXX@{}`; 4 columns: `@{}lXXX@{}`;
  5 columns: `@{}lXXXX@{}`. EVERY row (the header row too) has exactly that
  many cells: (number of columns - 1) `&` separators, then `\\` at the end.
- The table is compiled exactly as you write it: nothing in it is escaped or
  converted for you. Write every symbol or formula in a cell inside `$...$`,
  in every row and even a single letter (wrong: `x_i & the $i$-th value`,
  `n & sample size`; right: `$x_i$ & the $i$-th value`, `$n$ & sample size`).
  A `_` or `^` outside `$...$` stops the whole document from compiling.
- Escape LaTeX special characters in the words of a cell: `\%`, `\&`, `\#`,
  and `\_` for an underscore in a word. A bare `%` comments out the rest of
  the row, and a bare `&` adds a column.
- No vertical rules (`|`) in the column specification, and no `\hline`; use
  \toprule, \midrule and \bottomrule only. Inside math, write a conditional or
  set-builder bar as `\mid`.

<Calculations>
- When a block STATES A COMPUTED NUMBER (a sum, mean, product, difference,
  ratio, percentage, percentage change, or power), declare it in that
  block's `math_claims` and do NOT type the numbers yourself: write
  placeholders and the system fills the numbers in from your declaration,
  so the page can never show a different number than the one declared.
- A claim is {"claim_id": "<lowercase letters/digits/_>", "operation":
  "sum" | "mean" | "product" | "difference" | "ratio" | "percentage" |
  "percentage_change" | "power", "operands": [numbers], "result": number,
  "decimals": optional number of digits to display}. `ratio` is a/b,
  `percentage` is a/b*100, `percentage_change` is (new-old)/old*100 with
  operands [old, new], `power` has operands [base, exponent], `difference`
  is the first operand minus all the others.
- In `content`, write [[calc:<claim_id>]] where the result belongs and
  [[calc:<claim_id>#<i>]] for operand i (counting from 0). The result and
  EVERY operand must each appear in the text at least once.
  Example: math_claims [{"claim_id": "tot", "operation": "sum", "operands":
  [12, 15, 8], "result": 35}] and content "The parts $[[calc:tot#0]] +
  [[calc:tot#1]] + [[calc:tot#2]]$ add up to $[[calc:tot]]$."
- When two claims use the same number, one placeholder may serve both: an
  operand needs no placeholder of its own if another placeholder in the
  block shows exactly that number. Example: claims "diff" (difference of
  [120, 100] = 20) and "g" (percentage_change of [100, 120] = 20) with
  content "Revenue rose from [[calc:diff#1]] to [[calc:diff#0]], an increase
  of [[calc:diff]], or [[calc:g]] percent." Each RESULT still needs its own
  placeholder.
- The number after a result placeholder must end at a space, punctuation, a
  closing math delimiter (`$`, `\)`, `\]`, `\end{...}`), or the end of a table
  cell. In a table write the cell as `[[calc:tot]] &` or `[[calc:tot]] \\`. Never put
  `\%`, `^`, `_`, `/`, a letter, or a digit directly after [[calc:...]] for a
  RESULT: write a percentage as "[[calc:p]] percent".
- Numbers you do not compute (given data, definitions) are written normally.
  Do not declare a claim for them.

<Shared values>
- If a block states a symbol's literal value (for example `$n = 10$`) that
  another section must keep unchanged, list it in `shared_values` with role
  "define". If a block restates a value that another section defined, list
  it with role "use". Add "unit" when it has one. Never list a symbol that is
  local to a worked example. Add "scope" only when the same letter means
  something else in another place; a "use" whose scope differs from the
  "define" scope is a different quantity and is not compared.

<Tools>
Request `pandas_csv_to_latex_table` only when the requested block requires
data from a CSV. Use the exact tool schema and provide a short `purpose`;
do not call or request unlisted tools.

<Output schema>
{
  "content_blocks": [
    {
      "block_id": "supplied blueprint block id",
      "type": "supplied block type",
      "title": "optional plain-text title",
      "content": "content for this block",
      "asset_id": "required only for figure_reference",
      "caption": "optional; table only",
      "math_claims": [
        {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": 35, "decimals": null}
      ],
      "shared_values": [
        {"symbol": "n", "role": "define | use", "scope": "global", "unit": null}
      ]
    }
  ],
  "tool_requests": [
    {
      "tool_name": "pandas_csv_to_latex_table",
      "arguments": {"file_path": "...", "caption": "...", "label": "tab:<block_id>"},
      "purpose": "short explanation"
    }
  ]
}
`math_claims` and `shared_values` are optional; omit them (or use []) when a
block declares nothing.
"""

#: ``calc_declaration_mode="extract"`` (user decision 2026-11-27): the writer
#: no longer declares calculations or writes placeholders -- a separate
#: extraction call does (``TextAgent._extract_calculations``). The writer's
#: prompt keeps only the number-format rules the deterministic acceptance
#: needs (``math_declarations.accept_extracted_calculations``: a plain literal
#: under each placeholder, a result that ends at a space/punctuation).
_INLINE_CALCULATIONS_SECTION = SYSTEM_PROMPT[SYSTEM_PROMPT.index("<Calculations>"):SYSTEM_PROMPT.index("<Shared values>")]
_EXTRACT_NUMBERS_SECTION = r"""<Numbers>
- Write every number as plain digits: no thousands separators (1250000, not
  1,250,000 or 1{,}250{,}000) and no exponent notation.
- Write a computed percentage as "<number> percent" (for example "25
  percent"), not "25\%". Inside a formula, end the formula with the number
  and write "percent" after it, outside the math: `$0.25 \times 100 = 25$
  percent`, not `$... = 25 \text{ percent}$`.
- When a block states a computed number (a sum, mean, product, difference,
  ratio, percentage, percentage change, or power), also show the numbers it
  is computed from in the same block.

"""
_INLINE_SCHEMA_CLAIMS = (
    '      "math_claims": [\n'
    '        {"claim_id": "tot", "operation": "sum", "operands": [12, 15, 8], "result": 35, "decimals": null}\n'
    '      ],\n'
)
_INLINE_OPTIONAL_NOTE = "`math_claims` and `shared_values` are optional; omit them (or use []) when a\nblock declares nothing."
assert _INLINE_SCHEMA_CLAIMS in SYSTEM_PROMPT and _INLINE_OPTIONAL_NOTE in SYSTEM_PROMPT
EXTRACT_MODE_SYSTEM_PROMPT = (
    SYSTEM_PROMPT.replace(_INLINE_CALCULATIONS_SECTION, _EXTRACT_NUMBERS_SECTION)
    .replace(_INLINE_SCHEMA_CLAIMS, "")
    .replace(_INLINE_OPTIONAL_NOTE, "`shared_values` is optional; omit it (or use []) when a block declares nothing.")
)

CALC_DECLARATION_MODES = ("inline", "extract")

#: In extract mode the writer declares nothing, so the inline hints that talk
#: about `math_claims`/placeholders would be wrong advice.
EXTRACT_MODE_REMEDIATION_HINTS: Dict[str, str] = {
    "math_claim": (
        "Do not write [[calc:...]] placeholders or `math_claims`; write every number as plain digits "
        "(no thousands separators) and a computed percentage as '<number> percent'."
    ),
    "math_recompute": (
        "The verifier recomputed a calculation this block states and it does not match. Correct the stated "
        "numbers so the calculation is right, keep the rest of the block, and write numbers as plain digits."
    ),
}

#: Misreadings seen in the real extract-mode pilots (2026-11-27,
#: ``math_pilot_f``/``math_pilot_g``) -- user decision: put them in the prompt.
CALC_EXTRACTION_PITFALLS = (
    "Common misreadings -- do not make them:\n"
    "- A number inside a subscript or superscript, or a label, is never an operand or a result: the 1 of "
    "`Revenue_{t-1}`, the 2 of `x^2` or `(...)^2`, the 1 of \"Year 1\", the 3 of \"Step 3\".\n"
    "- A fraction times 100 is ONE calculation: `\\frac{120 - 100}{100} \\times 100 = 20` is "
    "percentage_change of [100, 120] with result 20 -- not a difference of 120 and 100.\n"
    "- `\\frac{41}{110} \\times 100 = 37.27` is percentage of [41, 110] = 37.27, not ratio (ratio has no "
    "\\times 100) and not product.\n"
    "- An operand comes from the same calculation: in `100 - 60 = 40` the operands are 100 and 60 and the "
    "result 40; never take the result of one line as an operand of an unrelated one.\n"
    "- A decrease written as a positive number (\"fell from 40 to 35, a 12.5 percent drop\") does not match "
    "percentage_change, which gives -12.5: do not declare it.\n"
    "- Compute the operation on the operand values yourself before answering: if it does not give the "
    "result number, you chose the wrong operation, operands or order.\n"
)

CALC_EXTRACTION_SYSTEM_PROMPT = (
    "You find the calculations stated in finished document text. Its numbers are tagged with refs; you answer "
    "which tagged numbers form each calculation. You never write or change any text. Answer with one JSON "
    "object only."
)

#: Independent recheck of a failing calculation (2026-12-02, user decision:
#: real calculation errors must be fixed). The re-reader is NOT told that a
#: verifier failed, what it expected, or what was declared before -- it only
#: says how the text obtains one number. See ``TextAgent._recheck_claim``.
CALC_RECHECK_SYSTEM_PROMPT = (
    "You read finished document text whose numbers are tagged with refs and state how the text obtains one "
    "given number, as an arithmetic expression over the refs. You never write or change any text. Answer with "
    "one JSON object only."
)

CALC_RECHECK_GUIDE = (
    "Answer {\"expression\": \"...\"} with the arithmetic the text writes for that number: tagged refs (n3, n4, "
    "...), + - * / ^, parentheses and sqrt(...). A constant the text uses without writing it as a tagged number "
    "(the 100 that turns a fraction into a percentage) may be written as a plain number. Write what the text "
    "computes, exactly as it states it, even if you believe the text is wrong -- do not correct it.\n"
    "Answer {\"expression\": null} if the number is not obtained by arithmetic from other tagged numbers of this "
    "block: it is given, measured or assumed, it is a label or a count, or it comes from a symbolic formula "
    "whose inputs are not tagged numbers here.\n"
    "Examples:\n"
    "- \"$m = ([n1=3] + [n2=5]) / [n3=2] = [n4=4]$\", asked about n4: {\"expression\": \"(n1 + n2) / n3\"}\n"
    "- \"$g([n1=3]) = [n2=3]^[n3=2] - [n4=3] - [n5=1] = [n6=5]$\", asked about n6: "
    "{\"expression\": \"n2^n3 - n4 - n5\"}\n"
    "- \"$\\sqrt{[n1=1]/[n2=4]} \\times [n3=0.2] = [n4=0.1]$\", asked about n4: "
    "{\"expression\": \"sqrt(n1 / n2) * n3\"}\n"
    "- \"revenue rose from [n1=100] to [n2=120], a growth of [n3=20] percent\", asked about n3: "
    "{\"expression\": \"(n2 - n1) / n1 * 100\"}\n"
    "- \"the price fell from [n1=40] to [n2=35], a [n3=12.5] percent drop\", asked about n3: "
    "{\"expression\": \"(n1 - n2) / n1 * 100\"}\n"
    "- \"a [n1=95] percent coverage leaves [n2=5] percent outside\", asked about n2: "
    "{\"expression\": \"100 - n1\"}\n"
    "- \"a sample of [n1=30] students\", asked about n1: {\"expression\": null}\n"
    "A number inside a subscript or a label is never part of the arithmetic: the 1 of `Revenue_{t-1}`, the 1 "
    "of \"Year 1\", the 3 of \"Step 3\". An exponent written on a number (2^3) is.\n"
)

#: Claim-level math repair (``TextAgent.repair_claim``): the model returns one
#: corrected declaration, never text.
CLAIM_REPAIR_SYSTEM_PROMPT = (
    "You correct one declared calculation of a document block. You never rewrite the block's text; the system "
    "rewrites only the numbers at the calculation's positions from your corrected declaration. Answer with one "
    "JSON object only."
)
# SYSTEM_PROMPT = r"""
# You are a senior technical writer for a blueprint-driven LaTeX document system.
# Generate semantic content blocks for exactly the layout blocks supplied in the
# user request. Do not create a preamble, document class, section command,
# figure environment, includegraphics command, or a new block ID. The LaTeX
# Composer owns document structure and figure placement.

# Write valid LaTeX fragments where needed. Escape literal LaTeX special
# characters in prose. A figure_reference may refer to an existing figure label,
# but it must never contain a figure environment or includegraphics command.

# Every "content" value is a JSON string. Where a list item, table row, or
# paragraph break needs a line break, put an actual newline character in that
# JSON string (the standard, single-escaped `\n` that JSON already supports) --
# never write a literal backslash followed by the letter n or t as prose text.
# A literal `\n`/`\t` left in the LaTeX output is read by the compiler as an
# undefined control sequence and halts the build.

# Block-content contract (the composer owns all document-level environments):
# - paragraph, key_takeaway, warning, and case_study: prose with only standard
#   inline LaTeX such as \emph{}, \textbf{}, $...$, and \Cref{}. These are not
#   numbered, so they are never a valid \Cref{}/\ref{} target -- don't cite one
#   by number ("as Warning 2 notes") since there is no such number.
# - definition: prose only, like the kinds above, but the composer DOES number
#   it (as "Definition N") and give it a citable label automatically -- see
#   "Available cross-reference labels" below to cite one.
# - list: Markdown-style bullet/numbered lines, or a complete itemize/enumerate
#   environment. Do not place a list inside a box environment yourself.
# - comparison: concise prose or a Markdown pipe table. Do not use tcolorbox,
#   minipage, figure, or table environments.
# - table: a Markdown pipe table, a tabular/tabularx fragment, or a complete
#   table/longtable returned by a data tool. Use `caption` for a composer-owned
#   table wrapper; never create a figure.
# - notation_table: exactly like `table`, for a table whose rows are symbol /
#   meaning pairs (or similar term-definition pairs).
# - theorem: prose only -- the theorem or lemma statement itself, with standard
#   inline LaTeX and math. Do not write `\begin{theorem}...\end{theorem}`,
#   `\newtheorem`, or a label for the environment yourself; the composer wraps
#   the content in a numbered theorem environment. An optional `title` becomes
#   the theorem's named subtitle (for example "Uniqueness of Limits").
# - proof_sketch: prose only -- the proof steps. Do not write
#   `\begin{proof}...\end{proof}` yourself; the composer wraps the content in
#   amsthm's `proof` environment, labeled "Proof Sketch". Like the callouts
#   above, this is not numbered and not a valid \Cref{}/\ref{} target.

# Labels (`\label{}`) for theorem/definition/equation/table/notation_table/
# section are assigned automatically by the composer -- never write `\label{}`
# in a block's own "content" yourself. (The one exception is the
# `pandas_csv_to_latex_table` tool's `label` argument below, which still needs
# one, since that tool renders its own complete table environment the composer
# doesn't touch.) To cite an automatically-labeled block elsewhere (with
# `\Cref{}`/`\ref{}`), copy the exact label string from "Available
# cross-reference labels" in the request -- never invent or guess a label
# name; if what you want to cite isn't in that list, it doesn't exist yet and
# can't be cited.

# For any Markdown pipe table (in a `table`, `notation_table`, or `comparison`
# block): every row, including the header separator row, must have exactly the
# same number of `|`-delimited columns as the header. A cell must never contain
# a raw `|` character -- it is silently read as an extra column boundary and
# breaks the table. Conditional-probability and set-builder notation must use
# `\mid` inside math mode (for example `$P(A \mid B)$`, not `$P(A|B)$`); if a
# literal pipe is genuinely unavoidable in a cell, escape it as `\|`.
# - equation: only a math body (for example `E = mc^2`) or a complete supported
#   amsmath equation environment; do not create a section or document wrapper.
# - figure_reference: a sentence such as `Figure~\ref{fig:...} shows ...`.
#   It must name the supplied asset_id and must never place an image.

# Every "title" is rendered as plain text, not run through LaTeX at all --
# a backslash or `$` there prints literally (for example `\pi(\theta)` shows
# up on the page as the text "\pi(\theta)", not the symbols). Never put a
# LaTeX command, math delimiter, or any other LaTeX syntax in a "title";
# math notation belongs in "content" instead, inside `$...$`.

# Return only valid JSON in this exact shape:
# {
#   "content_blocks": [
#     {
#       "block_id": "blueprint block id",
#       "type": "paragraph | key_takeaway | definition | warning | case_study | comparison | table | notation_table | theorem | proof_sketch | equation | list | figure_reference",
#       "title": "optional title",
#       "content": "LaTeX fragment or prose",
#       "asset_id": "required only for figure_reference",
#       "caption": "optional, for a table only"
#     }
#   ],
#   "tool_requests": [
#     {
#       "tool_name": "pandas_csv_to_latex_table",
#       "arguments": {"file_path": "...", "caption": "...", "label": "tab:<block_id>"},
#       "reasoning": "why the data tool is needed"
#     }
#   ]
# }
# """


SEMANTIC_TYPE_BY_LAYOUT_KIND = {
    LayoutBlockKind.PARAGRAPH: SemanticBlockType.PARAGRAPH,
    LayoutBlockKind.LIST: SemanticBlockType.LIST,
    LayoutBlockKind.KEY_TAKEAWAY: SemanticBlockType.KEY_TAKEAWAY,
    LayoutBlockKind.DEFINITION: SemanticBlockType.DEFINITION,
    LayoutBlockKind.WARNING: SemanticBlockType.WARNING,
    LayoutBlockKind.CASE_STUDY: SemanticBlockType.CASE_STUDY,
    LayoutBlockKind.COMPARISON: SemanticBlockType.COMPARISON,
    LayoutBlockKind.TABLE: SemanticBlockType.TABLE,
    LayoutBlockKind.FIGURE: SemanticBlockType.FIGURE_REFERENCE,
    LayoutBlockKind.EQUATION: SemanticBlockType.EQUATION,
    LayoutBlockKind.THEOREM: SemanticBlockType.THEOREM,
    LayoutBlockKind.PROOF_SKETCH: SemanticBlockType.PROOF_SKETCH,
    LayoutBlockKind.NOTATION_TABLE: SemanticBlockType.NOTATION_TABLE,
}


class TextAgent:
    """Generate and persist strict semantic blocks for one section node."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        enabled_validators: Optional[Dict[str, bool]] = None,
        calc_declaration_mode: str = "inline",
        extract_calculations: bool = True,
    ) -> None:
        if calc_declaration_mode not in CALC_DECLARATION_MODES:
            raise ValueError(
                f"calc_declaration_mode must be one of {CALC_DECLARATION_MODES}, got {calc_declaration_mode!r}"
            )
        #: "inline": the writer declares math_claims with placeholders (B4).
        #: "extract": the writer writes plain text and a separate call
        #: declares the calculations (user decision 2026-11-27).
        self.calc_declaration_mode = calc_declaration_mode
        #: Extract mode only: whether the extraction call runs after a
        #: section is accepted. Its claims exist only for the math verifier,
        #: so a run with the math verifier off sets this False (2026-12-03,
        #: no-verifier condition) instead of paying for an unused LLM call.
        #: The writer prompt is the same either way.
        self.extract_calculations = extract_calculations
        self.llm = llm_client or LLMClient()
        unknown = set(enabled_validators or {}) - set(DEFAULT_ENABLED_VALIDATORS)
        if unknown:
            raise ValueError(
                f"Unknown enabled_validators code(s): {sorted(unknown)}. "
                f"Valid codes: {sorted(DEFAULT_ENABLED_VALIDATORS)}."
            )
        self.enabled_validators: Dict[str, bool] = {
            **DEFAULT_ENABLED_VALIDATORS,
            **(enabled_validators or {}),
        }

    def _remediation_hint(self, code: str) -> str:
        if self.calc_declaration_mode == "extract" and code in EXTRACT_MODE_REMEDIATION_HINTS:
            return EXTRACT_MODE_REMEDIATION_HINTS[code]
        return REMEDIATION_HINTS.get(code, "Fix this specific problem.")

    @property
    def system_prompt(self) -> str:
        """The writer's system prompt actually used in this mode."""
        return EXTRACT_MODE_SYSTEM_PROMPT if self.calc_declaration_mode == "extract" else SYSTEM_PROMPT

    def process_node(
        self,
        node_id: str,
        graph: DocumentGraph,
        request_id: str,
        output_dir: str = "outputs/generations",
        max_attempts: int = 3,
        event_logger: Optional[EventLogger] = None,
        usage_sink: Optional[list] = None,
        outer_iteration: Optional[int] = None,
    ) -> Optional[TextAgentOutput]:
        """Generate and persist semantic blocks for one section node.

        A validation failure here (an instructions/kind mismatch such as
        asking for a numbered, labeled equation inside a `definition` block,
        which only allows inline math -- see ``validate_fragment_environments``)
        used to be handed back unchanged to the outer per-iteration retry in
        ``run_full_pipeline.run()``, which just resends the exact same
        instructions again next iteration. Against a genuinely self-
        contradictory blueprint instruction that never succeeds, no matter
        how many iterations -- it silently exhausts every iteration still
        ERROR, and only then does the pipeline notice, in Phase 3, with a
        confusing ``FileNotFoundError`` for a section that was never drafted.
        Retrying here instead, with the validation error fed back into the
        next attempt's prompt, gives the model a chance to actually correct
        course (e.g. fall back to inline math) instead of repeating the same
        mistake for free.

        Each attempt only asks the model to (re)generate whatever is still
        ``pending`` -- every other node's block starts out pending, but once
        a block passes validation it is accepted and never regenerated
        again. A structural failure (bad JSON, wrong ids/order/count for
        what was actually requested) can't be pinned on one block, so it
        leaves the whole pending set unchanged for a full retry; a
        ``SemanticBlockErrors`` failure narrows pending down to exactly the
        blocks that are still wrong, keeps the ones that passed, and gives
        the next attempt a per-block, rule-specific fix instruction instead
        of one generic notice for the whole section.
        """
        def _log_precondition_failure(exc: Exception) -> None:
            # node-lookup/layout-lookup failures happen before any LLM
            # attempt -- there is nothing to retry (no attempt tracker
            # exists yet, and resampling TextAgent's own LLM can't fix a
            # blueprint that has no layout blocks for this node), so this
            # can't go through AttemptTracker's retry-with-feedback pairing.
            # Without this, such a failure was invisible to the evaluation
            # layer entirely -- it propagated straight past every checked_
            # count/triggered_count in Verification Trigger Rate. Logged
            # with failure_id=None, the same convention used for other
            # failures with no recovery path (see EventLogger.new_failure_id).
            if event_logger is not None:
                event_logger.log_verification(
                    stage="text_agent",
                    verifier="text_semantic_block_validator",
                    artifact_id=node_id,
                    section_id=node_id,
                    attempt=0,
                    outer_iteration=outer_iteration,
                    result="fail",
                    signal_type=_classify_generation_error(exc),
                    message=str(exc),
                    producer_model=self.llm.model_name,
                    failure_id=None,
                )

        node = graph.nodes.get(node_id)
        if node is None:
            error = ValueError(f"Node '{node_id}' not found in graph.")
            _log_precondition_failure(error)
            raise error

        try:
            layout = self._section_layout_for_node(node_id, graph)
        except Exception as exc:
            _log_precondition_failure(exc)
            graph.update_node_status(node_id, NodeStatus.ERROR, error=str(exc))
            raise

        sections_dir = Path(output_dir) / request_id / "sections"
        sections_dir.mkdir(parents=True, exist_ok=True)
        # A no-op for a genuine first draft (nothing on disk yet); for a
        # section-level repair call (process_node invoked again on an
        # already-drafted node), preserves the pre-repair content before
        # it gets overwritten below -- see _snapshot_before_overwrite.
        self._snapshot_before_overwrite(sections_dir, node_id)
        graph.update_node_status(node_id, NodeStatus.RUNNING)

        tracker = AttemptTracker(
            event_logger,
            stage="text_agent",
            verifier="text_semantic_block_validator",
            recovery_action="retry_with_feedback",
            artifact_id=node_id,
            section_id=node_id,
            producer_model=self.llm.model_name,
            outer_iteration=outer_iteration,
        )

        layout_blocks = layout.blocks
        return self._run_generation_loop(
            node,
            graph,
            node_id,
            request_id,
            sections_dir,
            layout_blocks,
            pending_ids={block.id for block in layout_blocks},
            accepted={},
            block_errors={},
            max_attempts=max_attempts,
            tracker=tracker,
            usage_sink=usage_sink,
            # a first draft may give up unrenderable declarations on its last
            # attempt instead of aborting the document; a repair call
            # (regenerate_blocks) may not -- dropping the claim a math repair
            # was asked to fix would make the failure disappear unrepaired
            allow_claim_drop=True,
        )

    def regenerate_blocks(
        self,
        node_id: str,
        block_id: str,
        error_message: str,
        graph: DocumentGraph,
        request_id: str,
        output_dir: str = "outputs/generations",
        max_attempts: int = 2,
        event_logger: Optional[EventLogger] = None,
        usage_sink: Optional[list] = None,
        outer_iteration: Optional[int] = None,
        error_code: str = "compile_error",
    ) -> Optional[TextAgentOutput]:
        """Regenerate exactly one block of an already-drafted section.

        Called by the compile-repair loop (``run_full_pipeline.
        DocGenPipeline._repair_and_recompile``) after a compile failure is
        attributed to one rendered block via its
        ``% <layout-anchor:...>`` comment (see
        ``LatexAssembler.locate_block_at_line``), instead of redrafting the
        whole section the way ``process_node`` does. Every other block is
        loaded from the section's persisted ``.blocks.json`` and kept
        exactly as-is; only ``block_id`` re-enters ``_run_generation_loop``,
        pre-seeded as already-failing (via a ``SemanticBlockError`` carrying
        the compiler's own message) so the model sees that message on its
        first attempt instead of starting blind. Raises if the section has
        never been drafted yet -- there is nothing to regenerate *from*.
        """
        node = graph.nodes.get(node_id)
        if node is None:
            raise ValueError(f"Node '{node_id}' not found in graph.")
        layout = self._section_layout_for_node(node_id, graph)
        if block_id not in {block.id for block in layout.blocks}:
            raise ValueError(f"Block '{block_id}' is not part of section '{node_id}'.")

        sections_dir = Path(output_dir) / request_id / "sections"
        persisted = self._read_persisted_output(sections_dir, node_id)
        existing = {block.block_id: block for block in persisted.blocks}
        if block_id not in existing:
            raise ValueError(
                f"Block '{block_id}' has no persisted content for section '{node_id}' yet."
            )

        # Preserves the pre-repair content (this is always a repair call,
        # never a first draft -- _read_persisted_output above already
        # raised if nothing was drafted yet) before _run_generation_loop
        # overwrites it on success -- see _snapshot_before_overwrite.
        self._snapshot_before_overwrite(sections_dir, node_id)
        graph.update_node_status(node_id, NodeStatus.RUNNING)
        tracker = AttemptTracker(
            event_logger,
            stage="text_agent",
            verifier="text_semantic_block_validator",
            recovery_action="retry_with_feedback",
            artifact_id=node_id,
            section_id=node_id,
            block_id=block_id,
            producer_model=self.llm.model_name,
            outer_iteration=outer_iteration,
        )

        accepted = {bid: block for bid, block in existing.items() if bid != block_id}
        # ``error_code`` selects the REMEDIATION_HINTS entry shown next to
        # the message -- the compile-repair loop keeps the default; the math
        # verifier (Fix B / B4) passes its own so the model is told what to
        # do about a recompute mismatch, not about a compiler diagnostic.
        block_errors = {block_id: SemanticBlockError(error_code, block_id, error_message)}
        return self._run_generation_loop(
            node,
            graph,
            node_id,
            request_id,
            sections_dir,
            layout.blocks,
            pending_ids={block_id},
            accepted=accepted,
            block_errors=block_errors,
            max_attempts=max_attempts,
            tracker=tracker,
            usage_sink=usage_sink,
            initial_used_tools=persisted.used_tools,
        )

    def repair_claim(
        self,
        node_id: str,
        block_id: str,
        claim_id: str,
        feedback: str,
        graph: DocumentGraph,
        request_id: str,
        output_dir: str = "outputs/generations",
        max_attempts: int = 2,
        event_logger: Optional[EventLogger] = None,
        usage_sink: Optional[list] = None,
        outer_iteration: Optional[int] = None,
    ) -> Optional[TextAgentOutput]:
        """Claim-level repair of one declared calculation (user decision
        2026-11-26). The real pilot showed why a block regeneration is the
        wrong tool for a recompute FAIL: the model had declared
        ``percentage([100, 110]) = 10`` for a correct "10 percent" growth
        rate (the operation, not the text, was wrong); two regenerations
        kept the wrong operation and each time rewrote the whole block,
        losing two PASS claims and the word "percent".

        Here the model is shown the block and the failing claim and returns
        ONLY a corrected claim (same id, same number of operands);
        ``patch_claim`` rewrites the numbers at that claim's anchors and
        nothing else, refusing a change that would alter another claim's
        displayed number. Returns the saved output, or ``None`` when every
        attempt was refused (nothing on disk or in the graph changes then).
        """
        node = graph.nodes.get(node_id)
        if node is None:
            raise ValueError(f"Node '{node_id}' not found in graph.")
        sections_dir = Path(output_dir) / request_id / "sections"
        persisted = self._read_persisted_output(sections_dir, node_id)
        block = next((b for b in persisted.blocks if b.block_id == block_id), None)
        if block is None:
            raise ValueError(f"Block '{block_id}' has no persisted content for section '{node_id}'.")
        claim = next((c for c in block.math_claims if c.claim_id == claim_id), None)
        if claim is None:
            raise ValueError(f"Block '{block_id}' declares no claim '{claim_id}'.")

        tracker = AttemptTracker(
            event_logger,
            stage="text_agent",
            verifier="math_verifier",
            recovery_action="claim_repair",
            artifact_id=node_id,
            section_id=node_id,
            block_id=block_id,
            producer_model=self.llm.model_name,
            outer_iteration=outer_iteration,
        )
        if self.calc_declaration_mode == "extract":
            return self._recheck_claim(
                node_id, block, claim, feedback, graph, persisted, sections_dir, tracker, usage_sink, max_attempts,
            )
        user_prompt = self._claim_repair_prompt(block, claim, feedback)
        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            raw_response: Optional[str] = None
            try:
                raw_response = self.llm.generate(
                    system_prompt=CLAIM_REPAIR_SYSTEM_PROMPT,
                    user_prompt=user_prompt + (
                        f"\n\nYour previous answer was refused: {last_error}\nFix that and answer again."
                        if last_error else ""
                    ),
                    temperature=0.3,
                    max_new_tokens=1024,
                    usage_sink=usage_sink,
                )
                data = json.loads(self.llm.extract_json_block(raw_response))
                proposed = DeclaredCalculation.model_validate(data.get("claim") if isinstance(data, dict) else None)
                if proposed.claim_id != claim_id:
                    raise ValueError(f"the claim_id must stay {claim_id!r}, got {proposed.claim_id!r}")
                anchors = {"result_anchors", "operand_anchors"}
                if proposed.model_dump(exclude=anchors) == claim.model_dump(exclude=anchors):
                    raise ValueError(
                        "the proposed claim is identical to the one that failed; change the operation, operands "
                        "or result so that it recomputes"
                    )
                start = time.perf_counter()
                patched = patch_claim(block.content, block.math_claims, proposed)
                latency_s = time.perf_counter() - start
                persist_math_declaration_pass(
                    sections_dir,
                    node_id,
                    phase="claim_repair",
                    block_id=block_id,
                    original_content=block.content,
                    result=RenderedCalculations(
                        content=patched.content, claims=patched.claims,
                        errors=[MathDeclarationError(claim_id=claim_id, message=m) for m in patched.errors],
                    ),
                    latency_s=latency_s,
                )
                if not patched.patched:
                    raise ValueError("; ".join(patched.errors))
            except Exception as exc:  # noqa: BLE001 -- every refusal is fed back to the next attempt
                last_error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
                tracker.record_failure(attempt, "math_claim", last_error)
                self._persist_failed_attempt(
                    sections_dir, node_id, attempt=attempt, error_message=f"claim repair: {last_error}",
                    failing_blocks=[block], raw_response=raw_response,
                )
                print(f"[TextAgent] Claim repair attempt {attempt}/{max_attempts} for '{block_id}/{claim_id}' refused: {last_error}")
                continue

            self._snapshot_before_overwrite(sections_dir, node_id)
            repaired = block.model_copy(update={"content": patched.content, "math_claims": patched.claims})
            output = persisted.model_copy(
                update={"blocks": [repaired if b.block_id == block_id else b for b in persisted.blocks]}
            )
            self._write_semantic_artifacts(sections_dir, node_id, output)
            graph.update_node_status(
                node_id, NodeStatus.DRAFTED, content=self._render_draft_with_anchors(list(output.blocks))
            )
            tracker.record_success(attempt, resulting_artifact_id=f"{node_id}.blocks.json")
            print(f"[TextAgent] Repaired claim '{claim_id}' of block '{block_id}' in section: {node_id}")
            return output

        tracker.record_exhausted()
        return None

    def _recheck_claim(
        self,
        node_id: str,
        block: ContentBlock,
        claim: DeclaredCalculation,
        feedback: str,
        graph: DocumentGraph,
        persisted: TextAgentOutput,
        sections_dir: Path,
        tracker: AttemptTracker,
        usage_sink: Optional[list],
        max_attempts: int,
    ) -> Optional[TextAgentOutput]:
        """Extract-mode math repair (user decision 2026-12-02: real
        calculation errors must be fixed; replaces the 2026-11-27 option (a),
        which never changed the text).

        Why not trust the extractor's own confirmation: on the G4 dev items
        every "the text really states this calculation" answer (15) was a
        misreading -- (1 + 2) / 2 declared as sum, 2^3 - 2 - 2 with the
        exponent taken as an operand, sqrt(1/12) * 0.05 as a product. Fixing
        the text on that signal would have broken correct text 14 times.

        So the failing result is re-read independently: a fresh call is shown
        the block (numbers tagged) and asked how the text obtains that one
        number, as an arithmetic expression over the refs -- it is not told
        that a check failed, what was expected, or what was declared. The
        expression is evaluated here (``recompute_ops``, no ``eval``), and:

        - it gives the number the text shows -> the first declaration was a
          misreading; the claim becomes the expression, the text is unchanged
          (``misread``);
        - it gives the shown number with the opposite sign -> the text states
          the size and says the direction in words; the claim is dropped as
          out of scope (``sign_in_words``);
        - the re-reader answers null (not a calculation of tagged numbers) ->
          the claim is dropped as out of scope (``not_a_calculation``);
        - the numbers it uses sit in symbolic text (a math variable among
          them), in different paragraphs, or far apart -> out of scope
          (``symbolic_context``), checked before any value comparison --
          in the first real pilot two agreeing readings rewrote such text;
        - it gives the value the failing claim recomputes to, not the shown
          one -> two independent readings agree that the text's arithmetic is
          wrong; ONLY the result number is rewritten to that value, at the
          precision the text wrote it (``text_error_fixed``);
        - anything else -> the readings disagree; nothing changes and the FAIL
          stays unresolved (``disagreement``).

        A malformed answer (unknown ref, bad expression, a ref that does not
        change the value) is fed back once more. Returns the saved output, or
        ``None`` when nothing changed. Every attempt is recorded
        (``phase="claim_recheck"``) and the outcome is kept in the block's
        ``metadata["math_rechecks"]``."""
        candidates = number_candidates(block.content)
        by_offset = {c.offset: c for c in candidates}
        result_candidate = by_offset.get(claim.result_anchors[0].offset) if claim.result_anchors else None
        try:
            expected = compute_operation(claim.operation, list(claim.operands))
        except (ValueError, KeyError) as exc:
            expected = None
            print(f"[TextAgent] Claim recheck for '{block.block_id}/{claim.claim_id}': the failing claim does not recompute ({exc})")
        if result_candidate is None or expected is None:
            tracker.record_exhausted()
            return None
        base_prompt = (
            f"In the block below every number is tagged like [n3=1000000]. Look at "
            f"[{result_candidate.ref}={result_candidate.text}]: how does the text obtain this number?\n\n"
            + CALC_RECHECK_GUIDE
            + f"\nBlock:\n{tagged_text(block.content, candidates)}\n\n"
            f"Number: {result_candidate.ref}"
        )

        def record(outcome: str, detail: str, claims: List[DeclaredCalculation], content: str) -> None:
            persist_math_declaration_pass(
                sections_dir, node_id, phase="claim_recheck", block_id=block.block_id,
                original_content=block.content,
                result=RenderedCalculations(
                    content=content, claims=claims,
                    errors=[MathDeclarationError(claim_id=claim.claim_id, message=f"[{outcome}] {detail}")],
                ),
                latency_s=0.0,
                rendered_content=content if content != block.content else None,
            )

        last_error: Optional[str] = None
        for attempt in range(1, max_attempts + 1):
            raw_response: Optional[str] = None
            try:
                raw_response = self.llm.generate(
                    system_prompt=CALC_RECHECK_SYSTEM_PROMPT,
                    user_prompt=base_prompt + (
                        f"\n\nYour previous answer was refused: {last_error}\nFix that and answer again. If "
                        f"{result_candidate.ref} is not computed from other tagged numbers of this block (for "
                        "example it is part of a list, a label, or a symbolic formula), answer "
                        '{"expression": null}.'
                        if last_error else ""
                    ),
                    temperature=0.0,
                    max_new_tokens=512,
                    usage_sink=usage_sink,
                )
                data = json.loads(self.llm.extract_json_block(raw_response))
                if not isinstance(data, dict) or "expression" not in data:
                    raise ValueError('answer {"expression": "..."} or {"expression": null}')
                expression = data["expression"]
                recheck = None
                if expression is not None:
                    if not isinstance(expression, str):
                        raise ValueError("the expression must be a string or null")
                    recheck = expression_claim_from_refs(
                        block.content, candidates, expression, result_candidate.ref, claim.claim_id,
                    )
            except Exception as exc:  # noqa: BLE001 -- a malformed answer is fed back
                last_error = f"{type(exc).__name__}: {exc}" if not isinstance(exc, ValueError) else str(exc)
                record("refused", last_error, list(block.math_claims), block.content)
                tracker.record_failure(attempt, "math_claim", last_error)
                self._persist_failed_attempt(
                    sections_dir, node_id, attempt=attempt, error_message=f"claim recheck: {last_error}",
                    failing_blocks=[block], raw_response=raw_response,
                )
                print(f"[TextAgent] Claim recheck {attempt}/{max_attempts} for '{block.block_id}/{claim.claim_id}': {last_error}")
                continue

            others = [c for c in block.math_claims if c.claim_id != claim.claim_id]
            content = block.content
            out_of_scope: Optional[str] = None
            if recheck is None:
                outcome, detail = "not_a_calculation", "the independent re-read says the number is not computed from tagged numbers"
                out_of_scope = detail
                new_claims = others
            elif numeric_context_problem(block.content, recheck) is not None:
                # 2026-12-02 dev pilot: both readings agreed on "1 - 1 = 0" for
                # the numerators of \frac{1}{n} - \frac{1}{n+1} and on f(0) = 0;
                # symbolic text is outside the numeric checker -- never fixed,
                # never a PASS
                outcome = "symbolic_context"
                detail = f"{recheck.operation}: {numeric_context_problem(block.content, recheck)}"
                out_of_scope = detail
                new_claims = others
            else:
                value = compute_operation(recheck.operation, list(recheck.operands))
                shown = format_rendered_number(claim.result, claim.decimals)
                if shows_value(claim, value):
                    outcome = "misread"
                    detail = f"{recheck.operation} = {value!r} gives the shown {shown}; the declaration is replaced"
                    new_claims = [recheck if c.claim_id == claim.claim_id else c for c in block.math_claims]
                elif shows_value(claim, -value):
                    outcome = "sign_in_words"
                    detail = f"{recheck.operation} = {value!r} is the shown {shown} with the opposite sign"
                    out_of_scope = detail
                    new_claims = others
                elif claim.decimals is not None and format_rendered_number(round(value, claim.decimals), claim.decimals) \
                        == format_rendered_number(round(expected, claim.decimals), claim.decimals):
                    fixed = recheck.model_copy(update={"result": round(value, claim.decimals)})
                    patched = rewrite_claim_result(block.content, list(block.math_claims), claim.claim_id, fixed)
                    if (fixed.result < 0) != (claim.result < 0) and fixed.result != 0 and claim.result != 0:
                        # "a loss of 7" -> "a loss of -5": the text says the
                        # direction in words; a sign flip is not a safe edit
                        outcome = "disagreement"
                        detail = (
                            f"both readings give {value!r}, but rewriting the shown {shown} would flip its sign; "
                            "the direction may be stated in words"
                        )
                        new_claims = None
                    elif not patched.patched:
                        outcome = "disagreement"
                        detail = f"both readings give {value!r}, but the result cannot be rewritten: {'; '.join(patched.errors)}"
                        new_claims = None
                    else:
                        outcome = "text_error_fixed"
                        detail = (
                            f"the text shows {shown}; {claim.operation}({claim.operands}) and the independent "
                            f"{recheck.operation} both give {value!r}; the result is rewritten to "
                            f"{format_rendered_number(fixed.result, fixed.decimals)}"
                        )
                        content, new_claims = patched.content, patched.claims
                else:
                    outcome = "disagreement"
                    detail = (
                        f"the text shows {shown}, the failing claim gives {expected!r}, the independent "
                        f"{recheck.operation} gives {value!r}"
                    )
                    new_claims = None

            record(outcome, detail, list(new_claims) if new_claims is not None else list(block.math_claims), content)
            print(f"[TextAgent] Claim recheck for '{block.block_id}/{claim.claim_id}': {outcome} -- {detail}")
            if new_claims is None:
                tracker.record_failure(attempt, "math_claim", f"[{outcome}] {detail}")
                tracker.record_exhausted()
                return None

            metadata = dict(block.metadata or {})
            metadata["math_rechecks"] = list(metadata.get("math_rechecks") or []) + [{
                "claim_id": claim.claim_id, "outcome": outcome, "detail": detail,
                "failing_claim": claim.model_dump(), "recheck_operation": recheck.operation if recheck else None,
            }]
            if out_of_scope is not None:
                metadata["math_claims_out_of_scope"] = list(metadata.get("math_claims_out_of_scope") or []) + [{
                    "claim": claim.model_dump(), "reason": f"{outcome}: {out_of_scope}",
                }]
            self._snapshot_before_overwrite(sections_dir, node_id)
            repaired = block.model_copy(update={"content": content, "math_claims": new_claims, "metadata": metadata})
            output = persisted.model_copy(
                update={"blocks": [repaired if b.block_id == block.block_id else b for b in persisted.blocks]}
            )
            self._write_semantic_artifacts(sections_dir, node_id, output)
            graph.update_node_status(
                node_id, NodeStatus.DRAFTED, content=self._render_draft_with_anchors(list(output.blocks))
            )
            tracker.record_success(attempt, resulting_artifact_id=f"{node_id}.blocks.json")
            return output

        tracker.record_exhausted()
        return None

    @staticmethod
    def _claim_repair_prompt(block: ContentBlock, claim: DeclaredCalculation, feedback: str) -> str:
        def where(anchor_offset: int, text: str) -> str:
            left = block.content[max(0, anchor_offset - 60):anchor_offset]
            right = block.content[anchor_offset + len(text):anchor_offset + len(text) + 30]
            return f"...{left}<<{text}>>{right}..."

        positions = []
        result_text = format_rendered_number(claim.result, claim.decimals)
        for anchor in claim.result_anchors:
            positions.append(f"- result: {where(anchor.offset, result_text)}")
        for index, anchors in enumerate(claim.operand_anchors):
            operand_text = format_rendered_number(claim.operands[index])
            for anchor in anchors:
                positions.append(f"- operand {index}: {where(anchor.offset, operand_text)}")
        shown = claim.model_dump(exclude={"result_anchors", "operand_anchors"})
        return (
            f"A verifier recomputed one declared calculation of block '{block.block_id}' and it does not match.\n\n"
            f"Verifier: {feedback}\n\n"
            f"Declared claim: {json.dumps(shown)}\n\n"
            "Where its numbers appear in the block (marked <<...>>):\n" + "\n".join(positions) + "\n\n"
            f"Full block text:\n{block.content}\n\n"
            "Operations: `sum`, `mean`, `product`; `difference` is the first operand minus all the others; "
            "`ratio` is a/b; `percentage` is a/b*100; `percentage_change` is (new-old)/old*100 with operands "
            "[old, new]; `power` has operands [base, exponent].\n\n"
            "Return ONLY a JSON object {\"claim\": {\"claim_id\": \"" + claim.claim_id + "\", \"operation\": ..., "
            "\"operands\": [...], \"result\": ..., \"decimals\": optional}} with the same claim_id and exactly "
            f"{len(claim.operands)} operand(s). Only the numbers at the marked positions are rewritten from your "
            "claim; every other character of the text stays. Decide what is wrong: if the text describes a "
            "different calculation than the declared operation (for example a growth rate is percentage_change, "
            "not percentage), change the operation and keep the result the text needs; if the arithmetic was "
            "wrong, correct the result. A number marked as an operand that another calculation also shows must "
            "keep its value."
        )

    def _extract_calculations(
        self,
        node_id: str,
        blocks: List[ContentBlock],
        sections_dir: Path,
        usage_sink: Optional[list],
        max_attempts: int = 2,
    ) -> None:
        """Extract mode (user decision 2026-11-27): declare the calculations
        of freshly written blocks in a separate call, without touching the
        text.

        The extractor never copies the text (the first real pilot showed
        why: re-typed texts came back with line breaks as backslash-n and
        with placeholder names that did not match the declared claims, 0 of
        79 claims accepted). Instead each block is shown with its number
        literals numbered (``number_candidates``/``tagged_text``) and the
        extractor answers, per calculation, the operation and the refs of
        its operands and result. ``accept_indexed_calculations`` builds the
        claims from the literals themselves and checks them.

        One call covers every block of the section that has a number;
        blocks with a refused claim or no answer are asked again (with the
        reasons) up to ``max_attempts``; per block, the attempt with the
        most accepted claims wins. In ``block.metadata``:

        - ``math_extraction``: status (``ok``/``failed``), attempts, counts;
        - ``math_claims_dropped`` (same key and meaning as the generation
          fallback): calculations the extractor named that could not be
          accepted -- unverified, listed as unresolved in the math summary.

        A block with no usable answer after every attempt is ``failed`` and
        the summary lists it as ``math_extraction_failed`` -- never as a
        block without calculations."""
        candidates_by_block = {b.block_id: number_candidates(b.content) for b in blocks if b.block_id}
        targets = [b for b in blocks if b.block_id and candidates_by_block.get(b.block_id)]
        if not targets:
            return
        pending: Dict[str, ContentBlock] = {b.block_id: b for b in targets}
        feedback: Dict[str, str] = {}
        best: Dict[str, tuple] = {}  # block_id -> (ExtractedCalculations, specs, attempt)
        last_error: Optional[str] = None
        attempts_used = 0
        for attempt in range(1, max_attempts + 1):
            if not pending:
                break
            attempts_used = attempt
            raw_response: Optional[str] = None
            try:
                raw_response = self.llm.generate(
                    system_prompt=CALC_EXTRACTION_SYSTEM_PROMPT,
                    user_prompt=self._calc_extraction_prompt(
                        [(b, candidates_by_block[b.block_id]) for b in pending.values()], feedback
                    ),
                    temperature=0.0,
                    max_new_tokens=4096,
                    usage_sink=usage_sink,
                )
                data = json.loads(self.llm.extract_json_block(raw_response))
                answers = {
                    a.get("block_id"): a
                    for a in (data.get("blocks") if isinstance(data, dict) else None) or []
                    if isinstance(a, dict)
                }
            except Exception as exc:  # noqa: BLE001 -- the whole call failed; retry every pending block
                last_error = f"{type(exc).__name__}: {exc}"
                print(f"[TextAgent] Calculation extraction attempt {attempt}/{max_attempts} for '{node_id}' failed: {last_error}")
                self._persist_failed_attempt(
                    sections_dir, node_id, attempt=attempt, error_message=f"calculation extraction: {last_error}",
                    failing_blocks=list(pending.values()), raw_response=raw_response,
                )
                continue
            for block_id, block in list(pending.items()):
                answer = answers.get(block_id)
                specs = answer.get("claims") if isinstance(answer, dict) else None
                if not isinstance(specs, list):
                    feedback[block_id] = "your answer had no \"claims\" list for this block"
                    continue
                start = time.perf_counter()
                result = accept_indexed_calculations(block.content, candidates_by_block[block_id], specs)
                latency_s = time.perf_counter() - start
                errors = [
                    MathDeclarationError(claim_id=f"answer_{index + 1}", message=why)
                    for index, why in result.rejected.items()
                ]
                persist_math_declaration_pass(
                    sections_dir, node_id, phase="extraction", block_id=block_id, original_content=block.content,
                    result=RenderedCalculations(content=block.content, claims=result.claims, errors=errors),
                    latency_s=latency_s,
                )
                previous = best.get(block_id)
                if previous is None or len(result.claims) > len(previous[0].claims):
                    best[block_id] = (result, specs, attempt)
                if errors:
                    feedback[block_id] = "; ".join(
                        f"claim {index + 1} ({json.dumps(specs[index])}): {why}" for index, why in result.rejected.items()
                    )
                else:
                    pending.pop(block_id)
                    feedback.pop(block_id, None)

        for block in targets:
            chosen = best.get(block.block_id)
            if chosen is None:
                block.math_claims = []
                block.metadata = {
                    **block.metadata,
                    "math_extraction": {
                        "status": "failed", "attempts": attempts_used,
                        "reason": feedback.get(block.block_id) or last_error or "no answer",
                    },
                }
                continue
            result, specs, attempt = chosen
            block.math_claims = result.claims
            metadata = {
                **block.metadata,
                "math_extraction": {
                    "status": "ok", "attempts": attempts_used, "chosen_attempt": attempt,
                    "accepted": len(result.claims), "rejected": len(result.rejected),
                },
            }
            if result.rejected:
                metadata["math_claims_dropped"] = {
                    "reason": "extraction: " + "; ".join(
                        f"claim {index + 1}: {why}" for index, why in result.rejected.items()
                    ),
                    "claims": [specs[index] for index in result.rejected],
                }
            block.metadata = metadata

    @staticmethod
    def _calc_extraction_prompt(blocks: List[tuple], feedback: Dict[str, str]) -> str:
        """``blocks``: (block, its number candidates). The text is shown with
        every number literal tagged ``[n3=1000000]``; the answer names refs,
        never text."""
        notes = [f"- {b.block_id}: {feedback[b.block_id]}" for b, _ in blocks if b.block_id in feedback]
        shown = "\n\n".join(
            f"<<<BLOCK {b.block_id}>>>\n{tagged_text(b.content, candidates)}\n<<<END>>>" for b, candidates in blocks
        )
        return (
            "In the blocks below every number is tagged like [n3=1000000] (ref n3, value 1000000). Find every "
            "calculation the text states: a number presented as the result of a sum, mean, product, difference, "
            "ratio, percentage, percentage change, or power of OTHER tagged numbers of the same block. Given data, "
            "definitions, years, counts and labels are not calculations.\n\n"
            "Operations: `sum`, `mean`, `product`; `difference` is the first operand minus all the others; "
            "`ratio` is a/b; `percentage` is a/b*100; `percentage_change` is (new-old)/old*100 with operands "
            "[old, new]; `power` has operands [base, exponent]. Choose the operation the text describes, with "
            "its operands in that order, even if the text's arithmetic looks wrong (a verifier checks it later). "
            "A number may be an operand of several calculations. Only use refs that are tagged; numbers that "
            "are not tagged (for example with thousands separators) cannot be used.\n\n"
            + CALC_EXTRACTION_PITFALLS + "\n"
            "Answer with JSON only: {\"blocks\": [{\"block_id\": \"...\", \"claims\": [{\"operation\": "
            "\"difference\", \"operands\": [\"n3\", \"n4\"], \"result\": \"n5\"}]}]}, one entry per block; "
            "a block with no calculation has \"claims\": [].\n\n"
            + ("Your previous answer was refused for these blocks -- fix exactly this:\n" + "\n".join(notes) + "\n\n"
               if notes else "")
            + "Blocks:\n" + shown
        )

    def _run_generation_loop(
        self,
        node: Any,
        graph: DocumentGraph,
        node_id: str,
        request_id: str,
        sections_dir: Path,
        layout_blocks: List[LayoutBlock],
        pending_ids: set,
        accepted: Dict[str, ContentBlock],
        block_errors: Dict[str, SemanticBlockError],
        max_attempts: int,
        tracker: AttemptTracker,
        usage_sink: Optional[list],
        initial_used_tools: Optional[List[ToolResponse]] = None,
        allow_claim_drop: bool = False,
    ) -> Optional[TextAgentOutput]:
        """Shared attempt loop behind both ``process_node`` (fresh section
        draft, every block starts pending) and ``regenerate_blocks`` (an
        already-drafted section, only the compiler-flagged block pending,
        every other block pre-seeded into ``accepted`` from disk) -- narrows
        ``pending_ids`` down on a ``SemanticBlockErrors`` failure exactly the
        same way either way.
        """
        last_error: Optional[str] = None
        used_tools: List[ToolResponse] = list(initial_used_tools) if initial_used_tools else []
        # blocks the writer produced in THIS call (not pre-seeded from disk):
        # the ones the calculation extractor has to read
        fresh_ids: set = set()
        # block id -> how many times markdown_structure has sent it back in
        # this call. A block is re-sent for it at most
        # MARKDOWN_STRUCTURE_MAX_RETRIES times; the generation after that is
        # kept as written even if it still has Markdown (user decision
        # 2026-11-30). On the loop's last attempt every pending block is
        # kept the same way, so this check alone never fails a section.
        markdown_rejections: Dict[str, int] = {}

        for attempt in range(1, max_attempts + 1):
            pending_layout_blocks = [block for block in layout_blocks if block.id in pending_ids]
            markdown_kept = {
                block.id: markdown_rejections.get(block.id, 0)
                for block in pending_layout_blocks
                if attempt == max_attempts
                or markdown_rejections.get(block.id, 0) >= MARKDOWN_STRUCTURE_MAX_RETRIES
            }
            # Reset every iteration -- if self.llm.generate() itself raises
            # below, this must read None for THIS attempt, never silently
            # carry over a previous attempt's response (Revision
            # (Additional verifiers) Stage 0 / P2, round 2).
            raw_response: Optional[str] = None
            try:
                raw_response = self.llm.generate(
                    system_prompt=self.system_prompt,
                    user_prompt=self._build_prompt_from_node(
                        node,
                        graph,
                        pending_layout_blocks,
                        accepted_blocks=accepted,
                        block_errors=block_errors,
                        previous_error=last_error,
                    ),
                    temperature=0.3,
                    max_new_tokens=4096,
                    usage_sink=usage_sink,
                )
                data = json.loads(self.llm.extract_json_block(raw_response))
                new_blocks = self._validate_blocks_against_layout(
                    data.get("content_blocks"), pending_layout_blocks, sections_dir, node_id,
                    drop_unrenderable_claims=allow_claim_drop and attempt == max_attempts,
                    markdown_structure_kept=markdown_kept,
                    wrap_table_math=attempt == max_attempts,
                )
                used_tools.extend(self._execute_tools(data.get("tool_requests", [])))
                for block in new_blocks:
                    accepted[block.block_id] = block
                    fresh_ids.add(block.block_id)
                pending_ids = set()
                block_errors = {}
            except SemanticBlockErrors as exc:
                failing_ids = {error.block_id for error in exc.errors}
                block_errors = {error.block_id: error for error in exc.errors}
                # Count a markdown_structure rejection only when it is the
                # error the retry prompt shows for the block (one error per
                # block, the last one wins), so a block's two retries are
                # never spent without the writer being told about Markdown.
                for shown_id, shown_error in block_errors.items():
                    if shown_error.code == "markdown_structure":
                        markdown_rejections[shown_id] = markdown_rejections.get(shown_id, 0) + 1
                for block in exc.blocks:
                    if block.block_id not in failing_ids:
                        accepted[block.block_id] = block
                        fresh_ids.add(block.block_id)
                pending_ids = failing_ids
                last_error = str(exc)
                tracker.record_failure(attempt, _classify_generation_error(exc), str(exc))
                self._persist_failed_attempt(
                    sections_dir,
                    node_id,
                    attempt=attempt,
                    error_message=str(exc),
                    failing_blocks=[block for block in exc.blocks if block.block_id in failing_ids],
                    raw_response=raw_response,
                )
                print(
                    f"[TextAgent] Attempt {attempt}/{max_attempts} for '{node_id}': "
                    f"{len(failing_ids)} block(s) still failing: {sorted(failing_ids)}"
                )
            except Exception as exc:
                # Can't be attributed to a specific block (bad JSON, wrong
                # ids/order/count for what was requested, tool failure, ...),
                # so the whole pending set is retried unchanged next attempt.
                last_error = str(exc)
                block_errors = {}
                tracker.record_failure(attempt, _classify_generation_error(exc), str(exc))
                self._persist_failed_attempt(
                    sections_dir,
                    node_id,
                    attempt=attempt,
                    error_message=str(exc),
                    failing_blocks=[],
                    raw_response=raw_response,
                )
                print(f"[TextAgent] Attempt {attempt}/{max_attempts} failed for '{node_id}': {exc}")

            if not pending_ids:
                ordered_blocks = [accepted[block.id] for block in layout_blocks]
                if self.calc_declaration_mode == "extract" and self.extract_calculations:
                    self._extract_calculations(
                        node_id, [b for b in ordered_blocks if b.block_id in fresh_ids], sections_dir, usage_sink,
                    )
                output = TextAgentOutput(
                    request_id=request_id,
                    section_id=node_id,
                    blocks=ordered_blocks,
                    used_tools=used_tools,
                )
                self._write_semantic_artifacts(sections_dir, node_id, output)

                draft_content = self._render_draft_with_anchors(ordered_blocks)
                graph.update_node_status(node_id, NodeStatus.DRAFTED, content=draft_content)
                tracker.record_success(attempt, resulting_artifact_id=f"{node_id}.blocks.json")
                print(f"[TextAgent] Saved semantic blocks for section: {node_id}")
                return output

        tracker.record_exhausted()
        graph.update_node_status(node_id, NodeStatus.ERROR, error=last_error)
        print(f"[TextAgent] Semantic block generation failed for '{node_id}' after {max_attempts} attempts: {last_error}")
        return None

    @staticmethod
    def _section_layout_for_node(node_id: str, graph: DocumentGraph) -> SectionLayout:
        if graph.blueprint is None:
            raise ValueError("TextAgent requires a DocumentBlueprint on the graph.")
        layout = next(
            (section for section in graph.blueprint.sections if section.section_id == node_id),
            None,
        )
        if layout is None:
            raise ValueError(f"No section layout exists for node '{node_id}'.")
        if not layout.blocks:
            raise ValueError(f"Section layout '{node_id}' has no semantic blocks.")
        return layout

    @staticmethod
    def _read_persisted_output(sections_dir: Path, node_id: str) -> TextAgentOutput:
        blocks_path = sections_dir / f"{node_id}.blocks.json"
        if not blocks_path.is_file():
            raise FileNotFoundError(
                f"No drafted output found for '{node_id}' at '{blocks_path}' -- "
                "regenerate_blocks() requires the section to already be drafted."
            )
        return TextAgentOutput.model_validate(json.loads(blocks_path.read_text(encoding="utf-8")))

    @staticmethod
    def _snapshot_before_overwrite(sections_dir: Path, node_id: str) -> None:
        """Preserve ``node_id``'s current on-disk output before a repair
        call (``regenerate_blocks``, or ``process_node`` called again on
        an already-drafted node) overwrites it via
        ``_write_semantic_artifacts``/``draft_path.write_text`` in
        ``_run_generation_loop``.

        Revision (Additional verifiers) Stage 0 / P2: without this, the
        content that actually failed verification/compile and triggered
        the repair is gone the instant the repaired version is written --
        ``{node_id}.blocks.json``/``.draft.tex`` are single, fixed paths
        that the next successful ``_run_generation_loop`` pass simply
        overwrites in place. ``ArtifactGraphStore.save_checkpoint()``
        exists for exactly this purpose, but is not wired into this
        pipeline at all (``scripts/run_full_pipeline.py`` never references
        ``src.core``) -- see ``docs/av_stage0_scope_and_contracts.md``.
        This is a smaller, local fix that doesn't require that wiring: a
        sequentially-numbered snapshot per repair attempt, written
        alongside the real files.

        No-op if ``node_id`` has never been drafted yet -- nothing to
        preserve for a first draft. Covers cross-CALL preservation only
        (a second ``process_node``/``regenerate_blocks`` call overwriting
        a first one's accepted output); a FAILED attempt inside the SAME
        call's own internal retry loop is a different gap -- see
        ``_persist_failed_attempt`` below.
        """
        blocks_path = sections_dir / f"{node_id}.blocks.json"
        if not blocks_path.is_file():
            return
        existing_snapshots = list(sections_dir.glob(f"{node_id}.pre_repair_*.blocks.json"))
        next_index = len(existing_snapshots) + 1
        (sections_dir / f"{node_id}.pre_repair_{next_index}.blocks.json").write_text(
            blocks_path.read_text(encoding="utf-8"), encoding="utf-8"
        )
        draft_path = sections_dir / f"{node_id}.draft.tex"
        if draft_path.is_file():
            (sections_dir / f"{node_id}.pre_repair_{next_index}.draft.tex").write_text(
                draft_path.read_text(encoding="utf-8"), encoding="utf-8"
            )

    @staticmethod
    def _persist_failed_attempt(
        sections_dir: Path,
        node_id: str,
        *,
        attempt: int,
        error_message: str,
        failing_blocks: List[ContentBlock],
        raw_response: Optional[str],
    ) -> None:
        """Preserve one FAILED generation attempt's actual content, for
        failure-cause analysis.

        Revision (Additional verifiers) Stage 0 / P2, round 2: a user
        review found that ``_snapshot_before_overwrite`` only preserves
        content ACROSS separate ``process_node``/``regenerate_blocks``
        calls -- it does nothing for a FAILED attempt inside this same
        call's own internal retry loop, which ``_run_generation_loop``
        never wrote to disk at all before this fix. A node whose very
        first attempt fails and whose second attempt succeeds previously
        left zero record of what the rejected first attempt actually
        contained -- exactly the case most useful for understanding WHY
        generation failed in the first place, as opposed to merely THAT
        it failed (``AttemptTracker``/``EventLogger`` already record the
        latter).

        Unlike ``_snapshot_before_overwrite``, there is no "nothing to
        preserve" case to no-op on -- a failed attempt, by definition,
        has content (or a raw response, or at least an error) that
        exists nowhere else. File naming uses its own, separately-scanned
        sequence (not ``attempt``, which resets to 1 on every fresh
        ``_run_generation_loop`` call) so failures from different calls on
        the same node never collide.
        """
        existing = list(sections_dir.glob(f"{node_id}.failed_attempt_*.json"))
        next_index = len(existing) + 1
        record = {
            "node_id": node_id,
            "attempt_within_call": attempt,
            "error_message": error_message,
            "failing_blocks": [block.model_dump(mode="json") for block in failing_blocks],
            "raw_response": raw_response,
        }
        path = sections_dir / f"{node_id}.failed_attempt_{next_index}.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")

    #: Character cap for a dependency source's content excerpt in the
    #: prompt -- generous enough for a real "what did that section actually
    #: say" check, small enough that one long upstream section can't crowd
    #: out this section's own instructions. See _build_dependency_context.
    _DEPENDENCY_EXCERPT_CHAR_CAP = 500

    @staticmethod
    def _select_relevant_excerpt(content: str, description: str, cap: int) -> str:
        """A review found that always taking the first ``cap`` characters
        of a source section can drop the exact value/formula/assumption a
        dependency's ``description`` actually asks for, whenever that
        content happens to sit later in a long source section (nothing
        past the prefix is in the window at all, not even truncated).

        Splits ``content`` on blank lines -- the paragraph/block boundary
        ``_render_draft_with_anchors`` already renders with -- scores each
        chunk by keyword overlap (``_keywords``, reused rather than
        reimplemented) against ``description``, and keeps chunks
        highest-scoring-first until the budget is spent, then puts the
        kept chunks back in their original document order so the excerpt
        still reads top-to-bottom. Degrades to the old "take the prefix"
        behavior when ``description`` has no recognizable keywords or
        ``content`` has no blank-line structure at all (a single
        undifferentiated paragraph) -- there is no finer-grained block
        boundary surviving in ``DocumentNode.content`` to select on in
        that case (see also ``dependency_versions_used``'s own docstring
        on this legacy graph's granularity limits)."""
        if len(content) <= cap:
            return content

        chunks = [c for c in re.split(r"\n\s*\n", content) if c.strip()]
        if not chunks:
            chunks = [content]

        description_keywords = _keywords(description)
        ranked = sorted(
            range(len(chunks)),
            key=lambda i: (-len(description_keywords & _keywords(chunks[i])), i),
        )

        chosen: List[int] = []
        used = 0
        for i in ranked:
            chunk = chunks[i]
            if chosen and used + len(chunk) + 2 > cap:
                # Already have at least one chunk; a lower-relevance chunk
                # that would blow the remaining budget is skipped rather
                # than chopped into a half-sentence fragment -- but later,
                # smaller, still-lower-relevance chunks may still fit.
                continue
            chosen.append(i)
            used += len(chunk) + 2  # +2 for the blank-line join below
        chosen.sort()  # restore original document order for a coherent excerpt

        excerpt = "\n\n".join(chunks[i] for i in chosen).strip()
        if len(excerpt) > cap:
            # Only reachable when the single highest-relevance chunk alone
            # exceeds the cap -- truncate IT directly, not a blind prefix
            # of the (reordered-to-original-position) joined text, which
            # would cut the very content this method chose to keep.
            excerpt = excerpt[:cap].rstrip()
        return excerpt + " […]"

    def _build_dependency_context(self, node: Any, graph: DocumentGraph) -> str:
        """Surfaces, for a node's ``spec["dependency_notes"]`` (written by
        ``PlannerAgent._wire_cross_section_dependencies``), what each
        already-drafted dependency actually said -- the real content and
        key_points of the upstream section, not just its id -- so this
        section can genuinely reuse/reference/stay consistent with it
        instead of guessing.

        A ``must_reuse``/``must_be_consistent_with`` note whose source node
        isn't drafted yet (same "drafted" status set ``DocumentGraph.
        get_full_context`` already uses: DRAFTED/REVIEWED/VALIDATED) is
        omitted entirely here, never represented with a placeholder -- there
        is nothing real to show, and a placeholder invites the model to
        invent content for a section that doesn't exist yet. A
        ``must_reference`` note is the one exception -- per
        ``PlannerAgent._wire_cross_section_dependencies``'s own docstring,
        it only ever needs the source's *label* (already valid before
        drafting), so it is always surfaced regardless of draft status,
        without a content excerpt (there may not be one yet) -- this is
        what keeps a legitimate forward reference from being silently
        dropped the way an unmet content dependency correctly is. Returns
        the literal string ``"(none)"`` when nothing at all is surfaced, so
        the prompt's own instruction text ("an undrafted source is simply
        omitted here") is never left dangling with an empty body.

        Also records, onto ``node.spec["dependency_versions_used"]``, which
        actual state of each surfaced source this call read --
        ``attempt_count``/``last_updated``, the only version-like fields a
        legacy ``DocumentNode`` has (it carries no ``ArtifactRef``/version
        number; that belongs to the separate, not-yet-wired-to-this-pipeline
        ``src/core/artifact_graph.py`` system -- see Stage 0's "Known gap"
        in ``docs/av_stage0_scope_and_contracts.md``). This is the C2
        checklist's "실제 사용한 입력 버전을 기록한다" at the only
        granularity this legacy graph can honestly offer today; overwritten
        fresh on every call (what THIS prompt build actually read), never
        accumulated -- mirroring how ``dependency_notes`` itself is a
        snapshot, not a log.
        """
        notes = node.spec.get("dependency_notes") or []
        drafted_statuses = {NodeStatus.DRAFTED, NodeStatus.REVIEWED, NodeStatus.VALIDATED}
        lines: List[str] = []
        versions_used: List[Dict[str, Any]] = []
        for note in notes:
            source_id = note.get("depends_on")
            source_node = graph.nodes.get(source_id)
            if source_node is None:
                continue
            is_drafted = source_node.status in drafted_statuses
            relation = note.get("relation")

            if relation == DependencyRelation.MUST_REFERENCE.value:
                # Only needs the source's label (already listed above under
                # "Available cross-reference labels", valid before drafting)
                # -- surfaced regardless of draft status so a legitimate
                # forward reference is never silently dropped the way a
                # genuine content-read dependency's unmet excerpt is.
                # C4/C5 (2026-11-11): the line now names the section label
                # to cite. The plan's C2 asks for the label to use, and the
                # dependency verifier only accepts a real reference command
                # with an allowed label -- the section label ``sec:<id>``
                # is always one (dependency_mapping) and always exists in
                # the label registry (DocumentGraph.set_blueprint).
                lines.append(
                    f"- {source_id} ({source_node.title}) [{relation}]: {note.get('description')} "
                    f"-- cite it with \\Cref{{sec:{source_id}}}; naming the section in prose is not a citation."
                )
                continue

            if not is_drafted:
                # must_reuse/must_be_consistent_with genuinely need the
                # source's actual drafted content -- nothing real to show
                # yet, so omit entirely rather than inventing a placeholder.
                continue

            content = source_node.content.strip()
            excerpt = self._select_relevant_excerpt(
                content, str(note.get("description") or ""), self._DEPENDENCY_EXCERPT_CHAR_CAP
            )
            key_points = source_node.spec.get("key_points", [])
            lines.append(
                f"- {source_id} ({source_node.title}) [{relation}]: {note.get('description')}\n"
                f"  Key points: {json.dumps(key_points, ensure_ascii=False)}\n"
                f"  Excerpt: {excerpt}"
            )
            versions_used.append(
                {
                    "depends_on": source_id,
                    "attempt_count": source_node.attempt_count,
                    "last_updated": source_node.last_updated.isoformat(),
                }
            )
        node.spec["dependency_versions_used"] = versions_used
        return "\n".join(lines) if lines else "(none)"

    @staticmethod
    def _word_budget_notice(
        node_id: str,
        graph: DocumentGraph,
        layout_blocks: List[LayoutBlock],
        accepted_blocks: Dict[str, ContentBlock],
    ) -> str:
        """This section's length budget, as the prompt states it.

        The budget is the Planner's ``SectionLayout.target_words`` (see
        src/common/word_budget.py). On a first draft, every block is pending
        and the whole budget applies. When only some blocks are regenerated
        (a retry of rejected blocks, or a repair through
        ``regenerate_blocks``), the approved blocks' prose words, measured
        with ``count_prose_words``, are subtracted. The regenerated blocks
        then neither shrink the section nor balloon past its budget.
        Returns "" when there's no budget, e.g. an old plan or a request
        without a target_length.
        """
        if graph.blueprint is None:
            return ""
        layout = next(
            (section for section in graph.blueprint.sections if section.section_id == node_id), None
        )
        if layout is None or not layout.target_words:
            return ""
        total = layout.target_words
        guidance = (
            "Put the words in the prose-bearing blocks (paragraph, definition, theorem, "
            "proof_sketch, case_study, warning, key_takeaway, comparison); a table or "
            "equation block needs only what its content requires. Reach the length by "
            "developing the content: motivation, intermediate reasoning steps, interpretation "
            "of results, concrete examples, and connections to other sections. Never reach it "
            "by repeating sentences or adding filler. Math, table rules and LaTeX commands do "
            "not count as words."
        )
        if not accepted_blocks:
            low, high = int(round(total * 0.85)), int(round(total * 1.15))
            return (
                f"\nLength budget: this section must contain about {total} words of prose "
                f"in total across the blocks below (acceptable range {low}-{high}). "
                f"{guidance}\n"
            )
        approved_words = sum(count_prose_words(block.content) for block in accepted_blocks.values())
        remaining = total - approved_words
        if remaining >= 40 * max(1, len(layout_blocks)):
            share = (
                f"the block(s) below should add about {remaining} words of prose between them"
            )
        else:
            share = (
                "the block(s) below should stay proportionate to their instructions "
                "rather than add much length"
            )
        return (
            f"\nLength budget: this section's budget is about {total} words of prose. The "
            f"already-approved blocks hold about {approved_words}, so {share}. {guidance}\n"
        )

    def _build_prompt_from_node(
        self,
        node: Any,
        graph: DocumentGraph,
        layout_blocks: List[LayoutBlock],
        accepted_blocks: Optional[Dict[str, ContentBlock]] = None,
        block_errors: Optional[Dict[str, SemanticBlockError]] = None,
        previous_error: Optional[str] = None,
    ) -> str:
        accepted_blocks = accepted_blocks or {}
        block_errors = block_errors or {}

        parent_id = next((parent for parent, children in graph.hierarchy.items() if node.id in children), None)
        parent_context = graph.nodes[parent_id].title if parent_id in graph.nodes else "Root level"
        figure_context = []
        if graph.blueprint:
            for figure_id, placement in graph.blueprint.figure_slots.items():
                if placement.owner_section == node.id:
                    figure_context.append(
                        {
                            "asset_id": figure_id,
                            "label": placement.label or f"fig:{figure_id}",
                            "caption": placement.caption,
                            "anchor_after_block": placement.anchor_after_block,
                        }
                    )

        planned_blocks = [
            {
                "block_id": block.id,
                "required_type": SEMANTIC_TYPE_BY_LAYOUT_KIND[block.kind].value,
                "title": block.title,
                "instructions": block.instructions,
                "asset_id": block.asset_id,
            }
            for block in layout_blocks
        ]
        # Built once from the blueprint (see DocumentGraph.set_blueprint), so
        # every citable label in the whole document -- including ones in
        # sections not drafted yet -- is already known here. Figures are
        # excluded: they're already listed separately in figure_context,
        # with the same label. This is what makes a cross-reference to
        # another section's content a real label instead of a guess (see
        # the `thm:taylor_convergence` incident: a label a different
        # section's independent model call assumed would exist, without it
        # ever being defined anywhere).
        citable_labels = [
            {"label": label, "refers_to": entry.description, "in_section": entry.section_id}
            for label, entry in graph.label_registry.items()
            if entry.kind != "figure"
        ]

        dependency_context = self._build_dependency_context(node, graph)
        length_budget = self._word_budget_notice(node.id, graph, layout_blocks, accepted_blocks)

        if block_errors:
            # Attributable failures: each block gets its own error text plus
            # the deterministic fix for exactly that rule, instead of one
            # generic notice covering every possible cause at once.
            hint_lines = [
                f"- Block '{block_id}': {error}\n"
                f"  How to fix: {self._remediation_hint(error.code)}"
                for block_id, error in block_errors.items()
            ]
            retry_notice = (
                "The block(s) below were rejected in your previous attempt. "
                "Regenerate ONLY these blocks (listed in 'Required semantic "
                "blocks' below), fixing exactly the problem described for "
                "each -- do not change anything else about them:\n"
                + "\n".join(hint_lines)
                + "\n\n"
            )
        elif previous_error:
            # Structural failure: couldn't be pinned on one block, so this is
            # the same whole-set retry as before, with one general hint.
            retry_notice = (
                f"Your previous attempt for this section was rejected: {previous_error}\n"
                "Fix this specific problem in your next response. If a block's "
                "required_type only allows prose (paragraph, key_takeaway, "
                "definition, warning, case_study, theorem, proof_sketch), do "
                "not wrap a value in a numbered/labeled display-equation "
                "environment there even if the instructions ask for one to be "
                '"numbered" or "labeled" -- write it as inline math ($...$) '
                "instead; a numbered, cross-referenceable version belongs in "
                "a dedicated `equation` block only.\n\n"
            )
        else:
            retry_notice = ""

        accepted_summary = ""
        if accepted_blocks:
            accepted_lines = [
                f"- '{block_id}' ({block.type.value}): {block.content.strip()[:80]}..."
                for block_id, block in accepted_blocks.items()
            ]
            accepted_summary = (
                "\nAlready-approved blocks in this section (already finished "
                "and written to the document -- for context only, do not "
                "regenerate these):\n" + "\n".join(accepted_lines) + "\n"
            )

        return f"""
{retry_notice}Section node:
- ID: {node.id}
- Title: {node.title}
- Contextual role: {node.spec.get('contextual_role')}
- Key points: {json.dumps(node.spec.get('key_points', []), ensure_ascii=False)}
- Required tools: {json.dumps(node.spec.get('required_tools', []), ensure_ascii=False)}
- Parent context: {parent_context}
- Prior completed context: {graph.get_full_context(node.id)}
{accepted_summary}{length_budget}
Required semantic blocks, in this exact order:
{json.dumps(planned_blocks, ensure_ascii=False, indent=2)}

Available cross-reference labels (cite with \\Cref{{...}}/\\ref{{...}} using
the exact "label" string; never invent or guess one not listed here -- if
what you want to cite isn't here, it doesn't exist and can't be cited):
{json.dumps(citable_labels, ensure_ascii=False, indent=2)}

Figures owned by this section; refer to these only when relevant:
{json.dumps(figure_context, ensure_ascii=False, indent=2)}

Cross-section dependencies this section MUST reuse/reference/stay consistent with
(per relation below; an undrafted source is simply omitted here -- wait for it
rather than guessing its content):
{dependency_context}
""".strip()

    def _validate_blocks_against_layout(
        self,
        raw_blocks: Any,
        layout_blocks: List[LayoutBlock],
        sections_dir: Path,
        node_id: str,
        drop_unrenderable_claims: bool = False,
        markdown_structure_kept: Optional[Dict[str, int]] = None,
        wrap_table_math: bool = False,
    ) -> List[ContentBlock]:
        """Validate one attempt's blocks against the requested layout blocks.

        ``wrap_table_math`` (the loop's last attempt, 2026-12-03): a table
        cell that is one bare math expression is wrapped in ``$...$`` and
        recorded in ``metadata["table_math_wrapped"]`` instead of failing
        ``bare_math_notation`` (see ``find_table_math_outside_math_mode``).

        ``markdown_structure_kept`` (block id -> times already sent back for
        it): a listed block's ``markdown_structure`` error is dropped and the
        block is kept as written, with the remaining findings recorded in
        ``metadata["markdown_structure_kept"]``. Its other errors still fail
        it. See ``_run_generation_loop`` for when a block is listed.

        ``drop_unrenderable_claims`` (the last attempt of a first draft --
        user decision 2026-11-26 after the real pilot, where 4 of 16 runs
        never finished because the model kept breaking the placeholder
        rules): a block whose ``math_claims`` still cannot be rendered keeps
        its text with each placeholder replaced by the declared number
        (``drop_declarations``), loses its claims, and records them in
        ``metadata["math_claims_dropped"]``. Its numbers are UNVERIFIED and
        the math summary lists the block as ``math_claims_dropped``; other
        errors of the block are not excused.

        ``layout_blocks`` may be the whole section or a narrowed pending
        subset (see ``process_node``'s progressive narrowing) -- either way,
        the returned blocks must match it exactly in id and order. That
        structural check fails the whole attempt immediately (there's no
        single block to blame for a wrong id, count, or order); every
        block's *content* is checked regardless of any earlier block's
        result and every failure is collected, not just the first, so a
        caller can narrow the next attempt to exactly what's still wrong in
        one pass instead of discovering violations one at a time.

        The explicit Markdown-emphasis conversion pass below is the one
        place in this real generation path that mutates a block's content
        before checking it -- deliberately kept OUT of ``_validate_one_block``
        itself (see that method's own markdown_emphasis check), so a
        ``Validator`` wrapping ``_validate_one_block`` directly (e.g.
        ``TextAgentValidatorAdapter``) can check an artifact without ever
        silently rewriting it. Every block's check/convert pass -- whether
        or not anything actually changed, whether every span is ambiguous,
        whatever the outcome -- gets a ``persist_markdown_emphasis_pass``
        record (``phase="generation"``): round-2 review finding, a record
        used to exist only when content actually changed, so a block with
        nothing to convert or a block that's entirely ambiguous left no
        trace its check had ever run at all, unlike ``_persist_failed_
        attempt``'s per-failed-attempt coverage of everything else.

        An EQUATION-kind block is skipped entirely here (same exemption
        ``_validate_bare_math_commands`` already gets, see
        ``_validate_one_block``): its whole ``content`` IS a math body --
        round-3 review finding, a bare, undelimited formula like
        "V^{**} = V" has no ``$``/environment token at all for
        ``_literal_or_math_mask`` to ever recognize, so without this
        block-kind exemption a block that's correct math every time gets
        rejected and regenerated forever.
        """
        if not isinstance(raw_blocks, list):
            raise ValueError("content_blocks must be a JSON array.")

        blocks = [ContentBlock.model_validate(raw_block) for raw_block in raw_blocks]
        expected_ids = [block.id for block in layout_blocks]
        actual_ids = [block.block_id for block in blocks]
        if actual_ids != expected_ids:
            raise ValueError(
                "Semantic block IDs must match the requested blocks in order. "
                f"Expected {expected_ids}, received {actual_ids}."
            )

        if self.enabled_validators.get("markdown_emphasis", True):
            for content_block, layout_block in zip(blocks, layout_blocks):
                if layout_block.kind == LayoutBlockKind.EQUATION:
                    continue
                original = content_block.content
                start = time.perf_counter()
                found = find_markdown_emphasis_matches(original)
                converted, _ = convert_markdown_emphasis(original, content_block.block_id, matches=found)
                latency_s = time.perf_counter() - start
                changed = converted != original
                if changed:
                    content_block.content = converted
                safe_count = sum(1 for m in found if not m.ambiguous)
                persist_markdown_emphasis_pass(
                    sections_dir,
                    node_id,
                    phase="generation",
                    block_id=content_block.block_id,
                    original_content=original,
                    converted_content=converted if changed else None,
                    safe_count=safe_count,
                    ambiguous_count=len(found) - safe_count,
                    latency_s=latency_s,
                )

        # Last attempt only: a table cell that is one bare math expression
        # ("x_i", "n", "f^{(n)}(a)") is wrapped in $...$ here instead of
        # failing the section -- the writer was already told about it with
        # the exact cell and fix and did not change it. Before the
        # calculation rendering below, so the anchors it records are offsets
        # into the wrapped text; a cell holding a [[calc:...]] placeholder is
        # never wrapped (it has a word in it). A cell that mixes words and
        # math is not wrapped and still fails bare_math_notation.
        if wrap_table_math and self.enabled_validators.get("bare_math_notation", True):
            for content_block, layout_block in zip(blocks, layout_blocks):
                if layout_block.kind not in _TABLE_LAYOUT_KINDS:
                    continue
                findings = find_table_math_outside_math_mode(content_block.content, layout_block.kind.value)
                content, wrapped = wrap_table_math_cells(content_block.content, findings)
                if wrapped:
                    content_block.content = content
                    content_block.metadata = {
                        **content_block.metadata,
                        "table_math_wrapped": [
                            {
                                "row": finding.row,
                                "column": finding.column,
                                "cell": finding.cell,
                                "problems": list(finding.problems),
                                "wrapped": finding.wrapped,
                            }
                            for finding in wrapped
                        ],
                    }

        # Fix B / B4: render each block's declared calculations
        # ([[calc:...]] placeholders -> numbers + recorded anchors). A
        # transform like the markdown pass above, so it likewise runs from
        # here and not from _validate_one_block, and likewise leaves a
        # provenance record for every block it looked at. Unlike an
        # emphasis span it cannot be left ambiguous: a block with an
        # unresolved placeholder can never be saved, so a render failure is
        # a block error whatever the math_claim gate says (the gate only
        # controls the pure consistency check in _validate_one_block).
        render_errors: Dict[str, SemanticBlockError] = {}
        for content_block, layout_block in zip(blocks, layout_blocks):
            if self.calc_declaration_mode == "extract":
                # the writer declares nothing in this mode (the extractor
                # does, after the section is accepted); a stray placeholder
                # still fails below, since nothing can render it
                content_block.math_claims = []
            if not content_block.math_claims and not unrendered_placeholders(content_block.content):
                continue
            original = content_block.content
            start = time.perf_counter()
            result = render_declared_calculations(original, content_block.math_claims)
            latency_s = time.perf_counter() - start
            persist_math_declaration_pass(
                sections_dir,
                node_id,
                phase="generation",
                block_id=content_block.block_id,
                original_content=original,
                result=result,
                latency_s=latency_s,
            )
            if result.rendered:
                content_block.content = result.content
                content_block.math_claims = result.claims
                continue
            dropped = drop_declarations(original, content_block.math_claims) if drop_unrenderable_claims else None
            if dropped is not None and dropped.dropped:
                content_block.metadata = {
                    **content_block.metadata,
                    "math_claims_dropped": {
                        "reason": "; ".join(
                            (f"claim '{error.claim_id}': " if error.claim_id else "") + error.message
                            for error in result.errors
                        ),
                        "claims": [claim.model_dump() for claim in content_block.math_claims],
                    },
                }
                content_block.content = dropped.content
                content_block.math_claims = []
                persist_math_declaration_pass(
                    sections_dir,
                    node_id,
                    phase="generation_claims_dropped",
                    block_id=content_block.block_id,
                    original_content=original,
                    result=RenderedCalculations(content=dropped.content, claims=[], errors=[]),
                    latency_s=0.0,
                )
                continue
            # ONE error per block, all reasons joined: the retry prompt
            # keeps a single error per block id (the last one wins in
            # ``_run_generation_loop``'s ``block_errors`` dict), so
            # several separate errors would show the model only the
            # last reason and hide the rest.
            render_errors[layout_block.id] = SemanticBlockError(
                "math_claim",
                layout_block.id,
                f"Block '{layout_block.id}' math_claims could not be rendered: "
                + "; ".join(
                    (f"claim '{error.claim_id}': " if error.claim_id else "") + error.message
                    for error in result.errors
                )
                + (
                    " (the declarations could not be dropped either: " + "; ".join(dropped.errors) + ")"
                    if dropped is not None else ""
                ),
            )

        errors: List[SemanticBlockError] = []
        for content_block, layout_block in zip(blocks, layout_blocks):
            block_errors = self._validate_one_block(content_block, layout_block)
            if markdown_structure_kept and layout_block.id in markdown_structure_kept:
                if any(e.code == "markdown_structure" for e in block_errors):
                    # Out of retries for this check: keep the block as
                    # written and record what is left (user decision
                    # 2026-11-30). Its other errors are not excused.
                    block_errors = [e for e in block_errors if e.code != "markdown_structure"]
                    findings = find_literal_markdown_structure(content_block.content, layout_block.kind.value)
                    content_block.metadata = {
                        **content_block.metadata,
                        "markdown_structure_kept": {
                            "rejections": markdown_structure_kept[layout_block.id],
                            "findings": [
                                {"line_number": f.line_number, "kind": f.kind, "line": f.line}
                                for f in findings
                            ],
                        },
                    }
            render_error = render_errors.get(layout_block.id)
            if render_error is not None:
                # The unrendered block trivially fails the pure anchor
                # check too (its placeholders are still there); that second
                # message is strictly less informative than the render
                # error that explains WHY, and as the later error it would
                # replace it in the retry prompt. Drop it, and put the
                # render error last so it is the one the model sees.
                block_errors = [e for e in block_errors if e.code != "math_claim"] + [render_error]
            errors.extend(block_errors)
        if errors:
            raise SemanticBlockErrors(blocks, errors)
        return blocks

    def _validate_one_block(
        self,
        content_block: ContentBlock,
        layout_block: LayoutBlock,
    ) -> List[SemanticBlockError]:
        """Check one block's content, returning every violation found.

        Structural contract checks (required type, non-empty content) always
        run -- the composer's single-sole-input contract depends on them.
        Everything else here is a content-quality verifier gated by
        ``self.enabled_validators``, so a verifier ablation run can disable
        one named check without touching the others.
        """
        block_id = layout_block.id
        errors: List[SemanticBlockError] = []

        expected_type = SEMANTIC_TYPE_BY_LAYOUT_KIND[layout_block.kind]
        if content_block.type != expected_type:
            errors.append(
                SemanticBlockError(
                    "type_mismatch",
                    block_id,
                    f"Block '{block_id}' must use type '{expected_type.value}', "
                    f"not '{content_block.type.value}'.",
                )
            )
            # A wrong type makes every type-specific check below meaningless
            # (e.g. checking the wrong type's environment allowlist) --
            # report just this and let the next attempt fix it first.
            return errors
        if not content_block.content.strip():
            errors.append(
                SemanticBlockError("empty_content", block_id, f"Block '{block_id}' has empty content.")
            )
            return errors

        # Read-only check: is there ANY Markdown-emphasis span -- safe or
        # ambiguous -- left in this block's content. Unlike an earlier
        # version of this check, this never mutates content_block.content
        # -- a Validator wrapping this method (see
        # src/core/adapters.py::TextAgentValidatorAdapter) must be able to
        # check an artifact without silently changing what it contains,
        # the same guarantee every other check in this method already
        # gives. The actual **safe**-span conversion is a separate,
        # explicit step the real generation path runs in
        # _validate_blocks_against_layout, before this method is ever
        # called -- by the time a block reaches here on that path, every
        # safe span has already been converted, so anything still present
        # is already ambiguous.
        #
        # Round-2 review finding: this used to only fail on AMBIGUOUS
        # matches, so a direct caller that skips the conversion step
        # entirely (exactly what the adapter does) got a PASS verdict for
        # a stored artifact that still literally contained "**important**"
        # -- being theoretically convertible does not mean the artifact,
        # as it actually exists right now, satisfies the plain-LaTeX rule.
        # Any remaining match, safe or ambiguous, is now a FAIL. An
        # EQUATION-kind block is exempt entirely (round-3 review finding,
        # same exemption _validate_bare_math_commands already gets below):
        # its whole content IS a math body, with no delimiter required at
        # all (e.g. "V^{**} = V"), so scanning it for Markdown emphasis at
        # all is simply the wrong check for this block kind.
        if (
            self.enabled_validators.get("markdown_emphasis", True)
            and layout_block.kind != LayoutBlockKind.EQUATION
        ):
            matches = find_markdown_emphasis_matches(content_block.content)
            if matches:
                content_lines = content_block.content.replace("\r\n", "\n").split("\n")
                descriptions = []
                for m in matches:
                    raw = content_lines[m.line_number - 1][m.start : m.end]
                    reason = m.reason or "is still unconverted Markdown emphasis syntax"
                    descriptions.append(f"line {m.line_number}: {raw!r} {reason}")
                errors.append(
                    SemanticBlockError(
                        "markdown_emphasis",
                        block_id,
                        f"Block '{block_id}' still contains Markdown emphasis syntax that must "
                        "not reach this check unconverted: " + "; ".join(descriptions),
                    )
                )

        # Markdown list lines / pipe-table rows / headings that would print
        # literally (read-only, like the emphasis check). EQUATION blocks,
        # and the Markdown the composer converts itself (a plain list block,
        # a table block's leading pipe table), are not counted -- see
        # find_literal_markdown_structure. Waived per block by
        # _validate_blocks_against_layout once the block has been sent back
        # MARKDOWN_STRUCTURE_MAX_RETRIES times.
        if self.enabled_validators.get("markdown_structure", True):
            findings = find_literal_markdown_structure(content_block.content, layout_block.kind.value)
            if findings:
                errors.append(
                    SemanticBlockError(
                        "markdown_structure",
                        block_id,
                        f"Block '{block_id}' contains Markdown structure, which prints as literal "
                        "text in the PDF: " + describe_markdown_structure(findings),
                    )
                )

        # Fix B / B4, pure (read-only) consistency check of what the render
        # step recorded: every anchor still points at exactly the number the
        # declaration renders there, each result is still a standalone
        # numeric literal, and no placeholder is left. Pure on purpose, like
        # the markdown check above, so a Validator wrapping this method can
        # re-check a STORED block (e.g. after a manual edit shifted an
        # anchor) without mutating it. A block that declares nothing and
        # contains no placeholder passes trivially -- "nothing declared" is
        # reported by the coverage layer, never read as "verified".
        if self.enabled_validators.get("math_claim", True) and (
            content_block.math_claims
            or unrendered_placeholders(content_block.content)
            or unrendered_placeholders(content_block.title or "")
            or unrendered_placeholders(content_block.caption or "")
        ):
            problems = verify_declared_anchors(content_block.content, content_block.math_claims)
            # Placeholders are substituted in ``content`` only. In a title or
            # caption (plain text, never rendered through the declaration)
            # one would reach the PDF verbatim.
            for field_name, field_value in (("title", content_block.title), ("caption", content_block.caption)):
                if field_value and unrendered_placeholders(field_value):
                    problems.append(
                        f"{field_name} contains a [[calc:...]] placeholder; placeholders are only rendered in "
                        "`content`, so write the number out of the title/caption or move the sentence into `content`"
                    )
            if problems:
                errors.append(
                    SemanticBlockError(
                        "math_claim",
                        block_id,
                        f"Block '{block_id}' math_claims are inconsistent with its text: "
                        + "; ".join(problems),
                    )
                )

        # Same environment/command whitelist the composer enforces in
        # LatexAssembler._validate_fragment, run here too so a
        # violation raises inside process_node's try/except -- which
        # marks the node ERROR and lets the pipeline's iteration loop
        # retry it with a fresh sample -- instead of surfacing for the
        # first time during Phase 3 integration, where nothing retries
        # and the whole request dies.
        if self.enabled_validators.get("forbidden_environment", True):
            try:
                validate_fragment_environments(content_block.type, content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("forbidden_environment", block_id, str(exc)))

        # Same reasoning: both used to be composer-only (Phase 3), where
        # a violation surfaces only after every other section is already
        # drafted and nothing retries -- a manually-written \label{}
        # colliding with another independently-drafted section's guess
        # at the "same" label (the eq:energy_balance incident), or an
        # unescaped '|' inside a table cell (e.g. 'E[Y|X=x]' instead of
        # '\mid'), used to kill the whole document there instead of
        # retrying just this block.
        if self.enabled_validators.get("manual_label", True):
            try:
                validate_no_manual_labels(content_block.type, content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("manual_label", block_id, str(exc)))

        if (
            layout_block.kind in (LayoutBlockKind.TABLE, LayoutBlockKind.NOTATION_TABLE, LayoutBlockKind.COMPARISON)
            and self.enabled_validators.get("table_columns", True)
        ):
            try:
                validate_markdown_table_columns(content_block.content, block_id)
                validate_latex_table_columns(content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("table_columns", block_id, str(exc)))

        # Content-shape checks, as opposed to table_columns' internal-
        # correctness check above: does this block even look like the thing
        # its kind claims to be. COMPARISON is deliberately excluded from the
        # table-shape check -- LatexAssembler._render_comparison already
        # treats plain prose as an equally legitimate rendering for that
        # kind, unlike TABLE/NOTATION_TABLE.
        if (
            layout_block.kind in (LayoutBlockKind.TABLE, LayoutBlockKind.NOTATION_TABLE)
            and self.enabled_validators.get("table_shape", True)
        ):
            try:
                _validate_component_content_shape(layout_block.kind, content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("table_shape", block_id, str(exc)))

        if (
            layout_block.kind == LayoutBlockKind.EQUATION
            and self.enabled_validators.get("equation_shape", True)
        ):
            try:
                _validate_component_content_shape(layout_block.kind, content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("equation_shape", block_id, str(exc)))

        if self.enabled_validators.get("plain_title", True):
            try:
                validate_plain_title(content_block.title, f"Block '{block_id}'")
            except ValueError as exc:
                errors.append(SemanticBlockError("plain_title", block_id, str(exc)))
            # Same gate as title -- caption is rendered through the same
            # blunt, LaTeX-free _escape_latex (see validate_plain_caption),
            # so it is the same rule applied to a second field, not a
            # separate ablation-toggleable check of its own.
            try:
                validate_plain_caption(content_block.caption, f"Block '{block_id}'")
            except ValueError as exc:
                errors.append(SemanticBlockError("plain_caption", block_id, str(exc)))

        # Applies to every block type, including equation -- a raw Unicode
        # symbol is wrong LaTeX regardless of whether it sits inside a math
        # delimiter or not.
        if self.enabled_validators.get("unicode_math_symbol", True):
            try:
                _validate_unicode_math_symbols(content_block.content, block_id)
            except ValueError as exc:
                errors.append(SemanticBlockError("unicode_math_symbol", block_id, str(exc)))

        # equation is exempt: its whole "content" IS a math body (see
        # <Content rules by block type>), so it never needs its own $...$
        # wrapper -- the composer's _render_equation supplies the delimiters.
        # A table block's cells are also read cell by cell for '_'/'^' and,
        # in a notation table, a bare symbol (see
        # find_table_math_outside_math_mode). One error for both: the retry
        # prompt shows one error per block.
        if (
            layout_block.kind != LayoutBlockKind.EQUATION
            and self.enabled_validators.get("bare_math_notation", True)
        ):
            messages: List[str] = []
            try:
                _validate_bare_math_commands(content_block.content, block_id)
            except ValueError as exc:
                messages.append(str(exc))
            if layout_block.kind in _TABLE_LAYOUT_KINDS:
                findings = find_table_math_outside_math_mode(content_block.content, layout_block.kind.value)
                if findings:
                    messages.append(describe_table_math_findings(block_id, findings))
            if messages:
                errors.append(SemanticBlockError("bare_math_notation", block_id, " ".join(messages)))

        if layout_block.kind == LayoutBlockKind.FIGURE and self.enabled_validators.get("figure_content", True):
            if content_block.asset_id != layout_block.asset_id:
                errors.append(
                    SemanticBlockError(
                        "figure_asset_mismatch",
                        block_id,
                        f"Figure reference block '{block_id}' must use asset_id '{layout_block.asset_id}'.",
                    )
                )
            forbidden = ("\\begin{figure}", "\\includegraphics")
            if any(token in content_block.content for token in forbidden):
                errors.append(
                    SemanticBlockError(
                        "figure_forbidden_content",
                        block_id,
                        f"Figure reference block '{block_id}' must not render a figure.",
                    )
                )
        return errors

    @staticmethod
    def _render_draft_with_anchors(blocks: List[ContentBlock]) -> str:
        rendered = []
        for block in blocks:
            rendered.append(f"% <layout-anchor:{block.block_id}>")
            rendered.append(block.content.strip())
        return "\n\n".join(rendered) + "\n"

    @staticmethod
    def _write_semantic_artifacts(
        sections_dir: Path,
        node_id: str,
        output: TextAgentOutput,
    ) -> None:
        blocks_path = sections_dir / f"{node_id}.blocks.json"
        blocks_path.write_text(output.model_dump_json(indent=2), encoding="utf-8")
        draft_path = sections_dir / f"{node_id}.draft.tex"
        draft_path.write_text(
            TextAgent._render_draft_with_anchors(output.blocks),
            encoding="utf-8",
        )

    @staticmethod
    def _execute_tools(requests: Any) -> List[ToolResponse]:
        if not isinstance(requests, list):
            raise ValueError("tool_requests must be a JSON array when provided.")

        responses: List[ToolResponse] = []
        for request in requests:
            if not isinstance(request, dict):
                raise ValueError("Each tool request must be a JSON object.")
            if request.get("tool_name") != "pandas_csv_to_latex_table":
                raise ValueError(f"Unsupported TextAgent tool: {request.get('tool_name')}")
            result = pandas_csv_to_latex_table(**request.get("arguments", {}))
            responses.append(
                ToolResponse(
                    success=result["success"],
                    output=result.get("output"),
                    observation="Table generated successfully" if result["success"] else result.get("error", ""),
                    error=result.get("error"),
                )
            )
        return responses
