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
# like an unimplemented ConstraintKind.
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
