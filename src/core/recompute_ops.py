"""Recompute operations, arity table, and number coercion for the
RECOMPUTE constraint family (Revision "Additional verifiers", Fix B / B2).

Moved verbatim out of ``constraint_checks.py`` into a dependency-free leaf
module in Stage 4 (B4): the generation side (``math_declarations``, called
from ``TextAgent``) must know exactly which operations/arities the checker
will accept, and importing ``constraint_checks`` for that would pull the
whole checker (and ``dependency_verifier`` -> ``latex_assembler``) into the
text agent. One definition, imported by both -- never a second copy of the
table that could drift from the checker's.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any, Dict, List, Optional


def _product(numbers: List[float]) -> float:
    result = 1.0
    for n in numbers:
        result *= n
    return result


def _mean(numbers: List[float]) -> float:
    return sum(numbers) / len(numbers)


def _difference(numbers: List[float]) -> float:
    return numbers[0] - sum(numbers[1:])


def _ratio(numbers: List[float]) -> float:
    return numbers[0] / numbers[1]


def _percentage(numbers: List[float]) -> float:
    return (numbers[0] / numbers[1]) * 100.0


def _percentage_change(numbers: List[float]) -> float:
    old, new = numbers
    return ((new - old) / old) * 100.0


def _power(numbers: List[float]) -> float:
    base, exponent = numbers
    return base ** exponent


# Revision (Additional verifiers) plan, Fix B checklist item B2: "기존 합계
# 재계산을 필요한 연산으로 확장" -- the plan's own 사칙연산/합계/비율·백분율
# table row, plus "power" for Gold Labeling's sample_001 (0.998^999
# miscalculated). Deliberately still one narrow, named set of concrete
# operations, never a general expression evaluator -- "값 대입" (value
# substitution) in the plan's text is satisfied by these operations
# themselves taking already-substituted source values, not by adding an
# arbitrary-formula eval path (which would be a real code-execution
# surface over source content, not a narrow deterministic tool). Any
# operation name not listed here is UNKNOWN/NOT_REPRESENTABLE, exactly
# like an unimplemented ConstraintKind. (2026-12-02: ``expr:`` claims are
# the one addition -- a whitelisted arithmetic AST interpreted node by
# node, never ``eval``; see the end of this module.)
RECOMPUTE_OPERATIONS = {
    "sum": sum,
    "mean": _mean,
    "product": _product,
    "difference": _difference,
    "ratio": _ratio,
    "percentage": _percentage,
    "percentage_change": _percentage_change,
    "power": _power,
}

# None = any length >= 1 (sum/mean/product: a reduction over the whole
# array). An explicit int = exactly that many operands -- ratio/
# percentage/percentage_change/power read as binary operations on
# [a, b] (percentage_change and power are order-sensitive: [old, new]
# and [base, exponent] respectively), not well-defined for any other
# arity, so a mismatched count is UNKNOWN/NOT_REPRESENTABLE ("입력 부족"),
# never silently padded/truncated or crashed on.
RECOMPUTE_OPERATION_ARITY: Dict[str, Optional[int]] = {
    "sum": None,
    "mean": None,
    "product": None,
    "difference": None,
    "ratio": 2,
    "percentage": 2,
    "percentage_change": 2,
    "power": 2,
}

# A hard bound on how many source numbers a single recompute call will
# read, not a preemptive wall-clock timeout -- every operation above is a
# single linear pass with no recursion, so the real risk this guards
# against is a pathologically large stored artifact, not a slow
# algorithm. Reported as UnknownReason.SOLVER_TIMEOUT (the plan's "실행
# 시간 한도") since that is the closest honest fit in the existing
# vocabulary; the docstring is deliberately exact about what is and isn't
# actually enforced, per this project's own standing rule against
# claiming a stronger guarantee than the literal code provides.
MAX_RECOMPUTE_INPUTS = 10_000

_FRACTION_PATTERN = re.compile(r"^[+-]?\d+/\d+$")


def coerce_recompute_number(raw: Any) -> float:
    """B2's "분수" handling: accepts a plain JSON number, a decimal
    string (``"3.5"``), or a simple ``"a/b"`` fraction string
    (``"3/4"``, ``"-1/2"``) -- never a percentage string (``"12%"``):
    whether that means ``0.12`` or ``12`` is genuinely ambiguous without
    more context than a source array gives, so it is deliberately left
    unparsed (a parse error, same as any other unsupported shape) rather
    than guessed; the ``"percentage"``/``"percentage_change"``
    *operations* exist instead for percentage computation. JSON
    booleans are explicitly rejected even though ``isinstance(True,
    int)`` is true in Python -- without this, a stray ``true``/``false``
    in the source array would silently become ``1.0``/``0.0``. NaN/
    Infinity are also rejected here (Python's ``json.loads`` accepts the
    bare tokens ``NaN``/``Infinity``/``-Infinity`` by default, and
    ``float("nan")``/``float("inf")`` happily parse too) -- a non-finite
    source value would otherwise silently poison every downstream
    comparison (see ``_recompute_verdict``'s own finiteness check for why
    that is dangerous, not just unusual)."""
    if isinstance(raw, bool):
        raise ValueError(f"boolean {raw!r} is not a recompute input")
    if isinstance(raw, (int, float)):
        value = float(raw)
    elif isinstance(raw, str):
        stripped = raw.strip()
        if _FRACTION_PATTERN.match(stripped):
            try:
                value = float(Fraction(stripped))
            except ZeroDivisionError as exc:
                # Fraction("1/0") raises ZeroDivisionError, not ValueError
                # -- re-raised as ValueError so every call site that
                # already catches (ValueError, TypeError) around this
                # function (never just the source-array parse path) gets
                # a clean UNKNOWN instead of an uncaught crash.
                raise ValueError(f"{raw!r} has a zero denominator") from exc
        else:
            value = float(stripped)
    else:
        raise ValueError(f"{raw!r} is not a number, decimal string, or 'a/b' fraction string")
    if not math.isfinite(value):
        raise ValueError(f"{raw!r} is not a finite number (NaN/Infinity are not valid recompute inputs)")
    return value


# ---------------------------------------------------------------------------
# Arithmetic expressions (2026-12-02)
# ---------------------------------------------------------------------------
# The named operations above cannot state "(1 + 2) / 2", "2^3 - 2 - 2" or
# "sqrt(1/12) * 0.05". In the G4 frozen run every "the text's arithmetic is
# wrong" confirmation on the dev items was such a calculation squeezed into a
# named operation (sum instead of mean, the exponent read as an operand) --
# the text was right each time. An expression claim states the calculation
# the text actually writes.
#
# This is still not an evaluator of arbitrary formulas, and it never calls
# ``eval``: the expression is parsed with ``ast`` and only the nodes below are
# interpreted -- number constants, the variables ``x0``, ``x1``, ... (the
# claim's operands, in order), ``+ - * / **``, unary ``+``/``-``, parentheses
# and ``sqrt(...)``. Every value is a float, so ``**`` cannot build a huge
# integer; an overflow or a complex result is an error, like a division by
# zero.
#
# The operation string of such a claim is ``"expr:" + expression`` (for
# example ``"expr:(x0 + x1) / x2"``), so every place that passes a claim's
# ``operation`` through (constraints, evidence, reports) carries the
# expression without a new field.

import ast as _ast

EXPRESSION_PREFIX = "expr:"
MAX_EXPRESSION_LENGTH = 300
MAX_EXPRESSION_NODES = 80
_VARIABLE = re.compile(r"^x(0|[1-9]\d{0,2})$")
_BINARY = {
    _ast.Add: lambda a, b: a + b,
    _ast.Sub: lambda a, b: a - b,
    _ast.Mult: lambda a, b: a * b,
    _ast.Div: lambda a, b: a / b,
    _ast.Pow: lambda a, b: a ** b,
}


def _expression_tree(expression: str) -> _ast.AST:
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("the expression is empty")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"the expression is longer than {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = _ast.parse(expression.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"the expression does not parse ({exc.msg})") from exc
    nodes = list(_ast.walk(tree))
    if len(nodes) > MAX_EXPRESSION_NODES:
        raise ValueError(f"the expression has more than {MAX_EXPRESSION_NODES} parts")
    for node in nodes:
        if isinstance(node, (_ast.Expression, _ast.Load)) or type(node) in _BINARY:
            continue
        if isinstance(node, (_ast.BinOp, _ast.UnaryOp, _ast.UAdd, _ast.USub)):
            if isinstance(node, _ast.BinOp) and type(node.op) not in _BINARY:
                raise ValueError("only + - * / ** are allowed")
            continue
        if isinstance(node, _ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"{node.value!r} is not a number")
            continue
        if isinstance(node, _ast.Name):
            if node.id != "sqrt" and not _VARIABLE.match(node.id):
                raise ValueError(f"unknown name {node.id!r}: use x0, x1, ... for the operands")
            continue
        if isinstance(node, _ast.Call):
            if not (isinstance(node.func, _ast.Name) and node.func.id == "sqrt" and len(node.args) == 1
                    and not node.keywords):
                raise ValueError("the only function is sqrt(one argument)")
            continue
        raise ValueError(f"{type(node).__name__} is not allowed in an expression")
    for node in nodes:
        if isinstance(node, _ast.Name) and node.id == "sqrt":
            parent_ok = any(isinstance(n, _ast.Call) and n.func is node for n in nodes)
            if not parent_ok:
                raise ValueError("sqrt must be called: sqrt(...)")
    return tree


def expression_variables(expression: str) -> List[int]:
    """The operand indices an expression uses, sorted, without repeats."""
    tree = _expression_tree(expression)
    return sorted({
        int(node.id[1:]) for node in _ast.walk(tree)
        if isinstance(node, _ast.Name) and node.id != "sqrt"
    })


def evaluate_expression(expression: str, operands: List[float]) -> float:
    """The value of ``expression`` with ``x<i>`` = ``operands[i]``. Raises
    ``ValueError`` for a malformed expression, a variable without an operand,
    or a result that is not a finite real number (also ``ZeroDivisionError``
    / ``OverflowError`` turned into ``ValueError``)."""
    tree = _expression_tree(expression)

    def value(node: _ast.AST) -> float:
        if isinstance(node, _ast.Expression):
            return value(node.body)
        if isinstance(node, _ast.Constant):
            return float(node.value)
        if isinstance(node, _ast.Name):
            index = int(node.id[1:])
            if index >= len(operands):
                raise ValueError(f"{node.id} has no operand ({len(operands)} given)")
            return float(operands[index])
        if isinstance(node, _ast.UnaryOp):
            inner = value(node.operand)
            return -inner if isinstance(node.op, _ast.USub) else inner
        if isinstance(node, _ast.BinOp):
            return _BINARY[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, _ast.Call):
            inner = value(node.args[0])
            if inner < 0:
                raise ValueError("sqrt of a negative number")
            return math.sqrt(inner)
        raise ValueError(f"{type(node).__name__} is not allowed in an expression")

    try:
        result = value(tree)
    except (ZeroDivisionError, OverflowError, TypeError) as exc:
        # TypeError: a negative base with a fractional exponent gives a
        # complex number, which sqrt's comparison then rejects
        raise ValueError(f"the expression is not a finite real number ({exc})") from exc
    if isinstance(result, complex) or not math.isfinite(result):
        raise ValueError("the expression is not a finite real number")
    return float(result)


def is_expression_operation(operation: Any) -> bool:
    return isinstance(operation, str) and operation.startswith(EXPRESSION_PREFIX)


def is_supported_operation(operation: Any) -> bool:
    """A named operation, or a well-formed ``expr:`` expression."""
    if is_expression_operation(operation):
        try:
            _expression_tree(operation[len(EXPRESSION_PREFIX):])
        except ValueError:
            return False
        return True
    return isinstance(operation, str) and operation in RECOMPUTE_OPERATIONS


def operation_arity(operation: str) -> Optional[int]:
    """Like ``RECOMPUTE_OPERATION_ARITY``; an expression takes exactly as
    many operands as the variables it uses (``x0``..``x<k-1>``, all used)."""
    if is_expression_operation(operation):
        used = expression_variables(operation[len(EXPRESSION_PREFIX):])
        return len(used)
    return RECOMPUTE_OPERATION_ARITY[operation]


def compute_operation(operation: str, operands: List[float]) -> float:
    """The one entry point for recomputing a claim, named or expression."""
    if is_expression_operation(operation):
        expression = operation[len(EXPRESSION_PREFIX):]
        used = expression_variables(expression)
        if used != list(range(len(operands))):
            raise ValueError(
                f"the expression must use x0..x{len(operands) - 1} for its {len(operands)} operand(s), uses "
                f"{['x%d' % i for i in used]}"
            )
        return evaluate_expression(expression, operands)
    return float(RECOMPUTE_OPERATIONS[operation](list(operands)))
