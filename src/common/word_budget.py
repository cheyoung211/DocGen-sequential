"""Section word budgets: the Planner splits a document's length across its
sections by importance, and TextAgent is told its own section's share.

Before this existed, the benchmark's length requirement reached generation
only as one sentence in the Planner's free-text ``global_context`` ("about
N-M words"). TextAgent never saw a per-section number and wrote about 200
words per section whatever the difficulty. Every advanced document in the
full v1 run (32/32) fell short of ``min_words``; see
docs/eval_full_run_v1_2026-11-29.md section 2.

``count_prose_words`` is the one measure used in three places: the remaining
budget TextAgent is told on a partial regeneration, the per-section
target-vs-actual record in the run metadata, and any later evaluation. Using
the same measure keeps those numbers comparable.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: Smallest budget a section can end up with after rescaling. Below this a
#: section cannot do anything useful (an introduction or summary still needs
#: a few sentences).
MIN_SECTION_WORDS = 60

_REF_COMMAND = re.compile(r"\\(?:C?ref|cref|eqref|autoref|nameref|pageref|label|cite[pt]?)\*?\{[^}]*\}")
_ENV_DELIMITER = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\{[^}]*\})?")
_MATH_ENVIRONMENT = re.compile(
    r"\\begin\{(equation|align|gather|multline|eqnarray)(\*?)\}.*?\\end\{\1\2\}", re.DOTALL
)
_DISPLAY_MATH = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]", re.DOTALL)
_INLINE_MATH = re.compile(r"(?<!\\)\$[^$]*\$|\\\(.*?\\\)", re.DOTALL)
_COMMAND = re.compile(r"\\[A-Za-z]+\*?(?:\[[^\]]*\])?")
_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")


def count_prose_words(text: str) -> int:
    """Number of prose words in a block's LaTeX/markdown content.

    Math (inline and display), cross-reference/label arguments and
    environment names are removed first. A formula is not prose, and a label
    like ``sec:sec_formal_definition`` would otherwise count as several
    words. The text argument of a formatting command (``\\textbf{word}``) is
    kept. Table cells count, since they are words the reader reads.
    """
    if not text:
        return 0
    text = _MATH_ENVIRONMENT.sub(" ", text)
    text = _DISPLAY_MATH.sub(" ", text)
    text = _INLINE_MATH.sub(" ", text)
    text = _REF_COMMAND.sub(" ", text)
    text = _ENV_DELIMITER.sub(" ", text)
    text = _COMMAND.sub(" ", text)
    return len(_WORD.findall(text))


def budget_target_total(min_words: int, max_words: int) -> int:
    """The total the Planner is asked to plan for: the middle of the
    requested range. Any planned total inside the range is accepted as is
    (see ``normalize_section_budgets``)."""
    return int(round((min_words + max_words) / 2))


def _round_to_ten(value: float) -> int:
    return max(MIN_SECTION_WORDS, int(round(value / 10.0)) * 10)


def normalize_section_budgets(
    planned: Mapping[str, Optional[int]],
    min_words: int,
    max_words: int,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    """Turn the Planner's per-section ``target_words`` into final budgets.

    The Planner's relative distribution is always kept. Only the scale
    changes, and only when it has to:

    - A missing or non-positive value is filled with the mean of the valid
      ones (or an equal share, if none are valid).
    - A total inside ``[min_words, max_words]`` is kept exactly as planned.
    - Otherwise every section is scaled by the same factor to
      ``budget_target_total`` (rounded to tens, floored at
      ``MIN_SECTION_WORDS``).

    Returns ``(budgets, record)``. ``record`` goes into
    ``DocumentBlueprint.word_budget``, so a run shows what was planned and
    what was changed.
    """
    section_ids: List[str] = list(planned)
    target_total = budget_target_total(min_words, max_words)
    record: Dict[str, Any] = {
        "min_words": min_words,
        "max_words": max_words,
        "target_total": target_total,
        "planned": {sid: planned[sid] for sid in section_ids},
        "planned_total": None,
        "final_total": 0,
        "adjustments": [],
    }
    if not section_ids:
        return {}, record

    valid = {
        sid: int(value)
        for sid, value in planned.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0
    }
    if len(valid) < len(section_ids):
        if valid:
            fill = sum(valid.values()) / len(valid)
            record["adjustments"].append("filled_missing_with_mean")
        else:
            fill = target_total / len(section_ids)
            record["adjustments"].append("all_missing_equal_split")
        budgets: Dict[str, float] = {sid: float(valid.get(sid, fill)) for sid in section_ids}
    else:
        budgets = {sid: float(valid[sid]) for sid in section_ids}

    planned_total = sum(budgets.values())
    record["planned_total"] = int(round(planned_total))
    if min_words <= planned_total <= max_words:
        final = {sid: max(MIN_SECTION_WORDS, int(round(value))) for sid, value in budgets.items()}
    else:
        factor = target_total / planned_total
        record["adjustments"].append("rescaled_to_target_total")
        record["scale_factor"] = round(factor, 4)
        final = {sid: _round_to_ten(value * factor) for sid, value in budgets.items()}

    record["final_total"] = sum(final.values())
    record["final"] = dict(final)
    return final, record
