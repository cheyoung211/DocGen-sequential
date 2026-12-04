"""Contract satisfaction from the final LaTeX source -- one rule set for every
condition (pipeline with or without verifiers, single-LLM baseline).

``contract_satisfaction.evaluate_contract`` reads the pipeline's own plan
(``plan.json``) and section artifacts: it cannot score a document that has
only a ``main.tex``, and its required-component check asks whether the PLAN
has a block of the matching kind. This module reads only the document
source (``main.tex`` with its ``\\input`` files), so the same rules apply to
all conditions. Section matching, required points, terminology and notation
reuse ``contract_satisfaction``'s own functions; only the source reading and
the component evidence rules are new (see ``COMPONENT_RULES``).

Environments the document defines for itself count like the built-in ones:
a ``\\newtcolorbox{riskbox}`` (or ``\\newmdenv``, or a ``\\newenvironment``
whose opening code draws a box) is a box, and ``\\newtheorem{dfn}{Definition}``
makes ``\\begin{dfn}`` a definition. A model writing the whole document in
one call defines its own environments; the pipeline's composer defines
fixed ones. Both are read from the preamble the same way.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.dataset.schemas import BenchmarkItem, ComponentType
from src.evaluation.metrics.contract_satisfaction import (
    _TOPIC_KEYWORD_WEIGHT,
    _keywords,
    _normalize_title,
    _point_is_evidenced,
    _score_notation,
    _score_terminology,
)
from src.evaluation.schemas import ContractCategoryDetail, ContractResult

_INPUT = re.compile(r"\\(?:input|include)\s*\{([^}]+)\}")
_COMMENT = re.compile(r"(?<!\\)%.*")
_HEADING = re.compile(r"\\(chapter|section)\*?\s*(?:\[[^\]]*\])?\s*\{")


def expand_source(project_dir: Path, name: str = "main.tex", depth: int = 0) -> str:
    """``name`` with every ``\\input``/``\\include`` replaced by the file's
    text (relative to ``project_dir``), comments removed."""
    path = Path(project_dir) / name
    if not path.suffix:
        path = path.with_suffix(".tex")
    if depth > 5 or not path.is_file():
        return ""
    text = "\n".join(_COMMENT.sub("", line) for line in path.read_text(encoding="utf-8", errors="replace").splitlines())
    return _INPUT.sub(lambda m: expand_source(project_dir, m.group(1).strip(), depth + 1), text)


def split_preamble(source: str) -> Tuple[str, str]:
    """(preamble, body). Without ``\\begin{document}`` everything is body."""
    start = source.find("\\begin{document}")
    if start == -1:
        return "", source
    body = source[start + len("\\begin{document}"):]
    end = body.find("\\end{document}")
    return source[:start], (body[:end] if end != -1 else body)


def document_body(source: str) -> str:
    return split_preamble(source)[1]


def _brace_group(text: str, start: int) -> Tuple[str, int]:
    """``text[start-1]`` is the opening brace; returns (inside, index after)."""
    depth, i = 1, start
    while i < len(text) and depth:
        if text[i] == "{" and text[i - 1] != "\\":
            depth += 1
        elif text[i] == "}" and text[i - 1] != "\\":
            depth -= 1
        i += 1
    return text[start:i - 1], i


def plain_title(title: str) -> str:
    title = re.sub(r"\$[^$]*\$", " ", title)
    title = re.sub(r"\\[A-Za-z]+\*?", " ", title)
    title = re.sub(r"[{}~]", " ", title)
    title = re.sub(r"^\s*(?:\d+(?:\.\d+)*|[IVX]+)[.):]?\s+", "", title)
    return " ".join(title.split())


def split_sections(body: str) -> List[Tuple[str, str]]:
    """Top-level units: every ``\\chapter``/``\\section`` (starred too) with
    the text up to the next one."""
    heads = []
    for m in _HEADING.finditer(body):
        title, end = _brace_group(body, m.end())
        heads.append((m.start(), end, plain_title(title)))
    sections = []
    for i, (start, end, title) in enumerate(heads):
        stop = heads[i + 1][0] if i + 1 < len(heads) else len(body)
        sections.append((title, title + "\n" + body[end:stop]))
    return sections


# --- environments the document defines --------------------------------------

_BOX_ENVS = r"tcolorbox|mdframed|framed|shaded|leftbar|fcolorbox|tcbraster"
_BOX_DRAWING = re.compile(r"tcolorbox|mdframed|\bframed\b|\\fbox|\\colorbox|\\fcolorbox|\\framebox|\\tcbox")
_CALLOUT_ENVS = r"remark|note|notes|warning|caution|important|callout|tip|attention|keypoint|insight|observation"

_NEW_BOX_ENV = re.compile(
    r"\\(?:newtcolorbox|renewtcolorbox|DeclareTColorBox|NewTColorBox|newmdenv|surroundwithmdframed)"
    r"\s*(?:\[[^\]]*\])?\s*\{([A-Za-z@]+)\*?\}"
)
_NEW_TCB_THEOREM = re.compile(r"\\newtcbtheorem\s*(?:\[[^\]]*\])?\s*\{([A-Za-z@]+)\}\s*\{([^}]*)\}")
_NEW_THEOREM = re.compile(r"\\newtheorem\*?\s*\{([A-Za-z@]+)\}\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
_NEW_ENVIRONMENT = re.compile(r"\\(?:re)?newenvironment\s*\{([A-Za-z@]+)\}\s*(?:\[[^\]]*\])*\s*\{")


@dataclass
class TexDocument:
    """The document body plus what its preamble says about environments."""

    body: str
    box_envs: Set[str] = field(default_factory=set)
    env_labels: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_source(cls, source: str) -> "TexDocument":
        preamble, body = split_preamble(source)
        box_envs = set(_NEW_BOX_ENV.findall(preamble))
        env_labels = {}
        for name, label in _NEW_TCB_THEOREM.findall(preamble):
            box_envs.add(name)
            env_labels[name] = plain_title(label).casefold()
        for name, label in _NEW_THEOREM.findall(preamble):
            env_labels[name] = plain_title(label).casefold()
        for m in _NEW_ENVIRONMENT.finditer(preamble):
            opening, _ = _brace_group(preamble, m.end())
            if _BOX_DRAWING.search(opening):
                box_envs.add(m.group(1))
        return cls(body=body, box_envs=box_envs, env_labels=env_labels)


def _envs(doc: TexDocument, names: str) -> List[str]:
    """Bodies of every ``\\begin{name}...\\end{name}`` (starred too) whose
    name matches ``names``."""
    out = []
    for m in re.finditer(r"\\begin\{(" + names + r")\*?\}", doc.body):
        end = doc.body.find("\\end{" + m.group(1), m.end())
        out.append(doc.body[m.start(): end if end != -1 else len(doc.body)])
    return out


def _used_envs(doc: TexDocument) -> Set[str]:
    return set(re.findall(r"\\begin\{([A-Za-z@]+)\*?\}", doc.body))


def _box_titles_and_heads(doc: TexDocument) -> List[str]:
    """Labels a reader sees as the start of a unit: headings, box titles,
    environment names with their printed label and optional title,
    bold/paragraph leads."""
    body = doc.body
    labels = [t for t, _ in split_sections(body)]
    labels += re.findall(r"\\(?:sub)*section\*?\s*\{([^}]*)\}", body)
    labels += re.findall(r"\\paragraph\*?\s*\{([^}]*)\}", body)
    labels += re.findall(r"title\s*=\s*\{([^}]*)\}", body)
    labels += [f"{m.group(1)} {doc.env_labels.get(m.group(1), '')} {m.group(2) or ''}"
               for m in re.finditer(r"\\begin\{([A-Za-z@]+)\*?\}(?:\[([^\]]*)\])?", body)]
    labels += re.findall(r"\\textbf\{([^}]*)\}", body)
    return [plain_title(label).casefold() for label in labels]


def _labels_with(doc: TexDocument, words: Sequence[str]) -> bool:
    return any(any(w in label for w in words) for label in _box_titles_and_heads(doc))


def _has_text_box(doc: TexDocument) -> bool:
    """A highlighted text box (not ``\\boxed{}``, which frames math): a
    built-in box environment, one the preamble defines, or an inline box
    command."""
    return (bool(_envs(doc, _BOX_ENVS)) or bool(_used_envs(doc) & doc.box_envs)
            or bool(re.search(r"\\(?:fbox|colorbox|fcolorbox|framebox|tcbox)\s*(?:\[[^\]]*\])?\{", doc.body)))


def _has_box(doc: TexDocument) -> bool:
    return _has_text_box(doc) or "\\boxed{" in doc.body


def _has_display_math(doc: TexDocument) -> bool:
    return bool(re.search(r"\\begin\{(equation|align|gather|multline|eqnarray|displaymath|flalign)\*?\}|\\\[|\$\$", doc.body))


def _has_aligned(doc: TexDocument) -> bool:
    return any("\\\\" in e for e in _envs(doc, r"align|aligned|eqnarray|gather|split|multline|flalign|alignat"))


# --- tables -------------------------------------------------------------------

_ANY_HEADING = re.compile(r"\\(?:chapter|(?:sub)*section|paragraph)\*?\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")


@dataclass(frozen=True)
class TexTable:
    context: str  # caption, nearest heading, bold lead/box title, header row
    text: str     # the whole table


def _tables(doc: TexDocument) -> List[TexTable]:
    """Each tabular/tabularx/longtable with the text a reader uses to tell
    what it is, lower-cased: its float caption, the nearest heading before
    it, a bold lead or box title just before it, and its header row."""
    body = doc.body
    out = []
    for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|longtable|tabulary)\}", body):
        end = body.find("\\end{" + m.group(1), m.end())
        table = body[m.start(): end if end != -1 else len(body)]
        before = body[max(0, m.start() - 600): m.start()]
        float_start = before.rfind("\\begin{table")
        float_text = before[float_start:] if float_start != -1 else ""
        if float_start != -1 and end != -1:
            float_end = body.find("\\end{table", end)
            float_text += body[end: float_end if float_end != -1 else end]
        caption = " ".join(re.findall(r"\\caption\*?\{([^}]*)\}", float_text))
        heads = _ANY_HEADING.findall(body[:m.start()])
        near = body[max(0, m.start() - 400): m.start()]
        leads = re.findall(r"\\textbf\{([^}]*)\}", near) + re.findall(r"title\s*=\s*\{([^}]*)\}", near)
        header_row = table.split("\\\\")[0] if "\\\\" in table else table[:300]
        context = " ".join([caption, heads[-1] if heads else "", " ".join(leads), header_row]).casefold()
        out.append(TexTable(context=context, text=table.casefold()))
    return out


def _table_with(doc: TexDocument, words: Sequence[str]) -> bool:
    return any(any(w in t.context for w in words) for t in _tables(doc))


_CLASSIFICATION_CUES = ("classif", "categor", "type", "taxonom")
_NAMED_CATEGORIES = re.compile(r"^(?:Define|Compare) the categories (.+?) in (?:a|the) ", re.IGNORECASE)


def named_categories(description: str) -> List[str]:
    """``Define the categories A, B, C in a terminology table.`` -> [A, B, C]."""
    m = _NAMED_CATEGORIES.match(description.strip())
    if not m:
        return []
    return [name.strip() for name in m.group(1).split(",") if name.strip()]


def _table_lists_categories(doc: TexDocument, names: Sequence[str]) -> bool:
    """Some table names at least half of ``names`` (rounded up)."""
    if not names:
        return False
    need = math.ceil(len(names) / 2)
    return any(sum(1 for n in names if n.casefold() in t.text) >= need for t in _tables(doc))


def _table_rule(type_cues: Sequence[str]):
    def check(doc: TexDocument, description: str) -> bool:
        if _table_with(doc, type_cues):
            return True
        # The benchmark labels some category-framework requests as
        # comparison tables ("Present the categorical framework in a
        # table ..."): the request, not the type name, says what the table is.
        if "categorical framework" in description.casefold() and _table_with(doc, _CLASSIFICATION_CUES):
            return True
        return False
    return check


def _terminology_table(doc: TexDocument, description: str) -> bool:
    """A table labeled as terms/glossary/concepts, a category-framework
    table when that is what the request asks for, or a table that names the
    categories the request asks to define."""
    return (_table_rule(("term", "glossary", "concept"))(doc, description)
            or _table_lists_categories(doc, named_categories(description)))


def _plain(check):
    return lambda doc, description: check(doc)


#: ComponentType -> (rule description, check(doc, component description)).
#: Generic LaTeX evidence, the same for every condition; a component is
#: satisfied when its evidence is anywhere in the document body. One
#: construct may satisfy several components (as in the plan-based check,
#: which tests for block kinds).
COMPONENT_RULES = {
    ComponentType.DEFINITION: ("definition env, or a heading/box/bold lead/env label starting a definition",
                               _plain(lambda d: bool(_envs(d, "definition|defn|dfn")) or _labels_with(d, ("definition",)))),
    ComponentType.THEOREM: ("theorem/lemma/proposition/corollary env, or a 'Theorem'/'Lemma' label",
                            _plain(lambda d: bool(_envs(d, "theorem|lemma|proposition|corollary|thm|lem|prop")) or _labels_with(d, ("theorem", "lemma")))),
    ComponentType.LEMMA: ("same as theorem", lambda d, desc: COMPONENT_RULES[ComponentType.THEOREM][1](d, desc)),
    ComponentType.PROOF_SKETCH: ("proof env, or a 'Proof' label", _plain(lambda d: bool(_envs(d, "proof")) or _labels_with(d, ("proof",)))),
    ComponentType.EQUATION: ("display math", _plain(_has_display_math)),
    ComponentType.ALIGNED_EQUATIONS: ("multi-line align/aligned/eqnarray/gather/split/multline", _plain(_has_aligned)),
    ComponentType.TABLE: ("any tabular", _plain(lambda d: bool(_tables(d)))),
    ComponentType.NOTATION_TABLE: ("tabular whose caption/heading/header mentions notation or symbol",
                                   _table_rule(("notation", "symbol"))),
    ComponentType.TERMINOLOGY_TABLE: ("tabular whose caption/heading/header mentions term(inology)/glossary/concept, "
                                      "or that names at least half of the categories the request lists",
                                      _terminology_table),
    ComponentType.COMPARISON_TABLE: ("tabular whose caption/heading/header mentions comparison/versus/vs/contrast/difference "
                                     "(classification cues when the request asks for the categorical framework)",
                                     _table_rule(("compar", "versus", " vs", "contrast", "differen"))),
    ComponentType.CLASSIFICATION_TABLE: ("tabular whose caption/heading/header mentions classification/category/type/taxonomy",
                                         _table_rule(_CLASSIFICATION_CUES)),
    ComponentType.WORKED_EXAMPLE: ("example env, or a heading/box/bold lead/env label with example/case study/worked/scenario/illustrative",
                                   _plain(lambda d: bool(_envs(d, "example|exmp|ex")) or _labels_with(d, ("example", "case study", "worked", "scenario", "illustrat")))),
    ComponentType.CALLOUT: ("a highlighted box (built-in or preamble-defined), or a remark/note/warning-type env",
                            _plain(lambda d: _has_text_box(d) or bool(_envs(d, _CALLOUT_ENVS)))),
    ComponentType.RISK_CALLOUT: ("same as callout", lambda d, desc: COMPONENT_RULES[ComponentType.CALLOUT][1](d, desc)),
    ComponentType.BOXED_RESULT: ("a highlighted box or \\boxed{}", _plain(_has_box)),
    ComponentType.FIGURE_PLACEHOLDER: ("figure env, \\includegraphics, or a tikz/pgfplots picture",
                                       _plain(lambda d: bool(re.search(r"\\begin\{(figure|tikzpicture|axis)\*?\}|\\includegraphics", d.body)))),
}


# --- scoring ------------------------------------------------------------------

def _match(req, sections: Sequence[Tuple[str, str]], claimed: Set[int], topic: Set[str]) -> Tuple[Optional[int], str]:
    """Tiers 2-3 of ``contract_satisfaction._match_required_section``
    (there are no plan section ids to compare in a bare document)."""
    want = _normalize_title(req.title)
    for i, (title, _) in enumerate(sections):
        if i not in claimed and _normalize_title(title) == want:
            return i, "title"
    req_keywords = _keywords(req.title) | _keywords(req.purpose)
    best, best_score = None, 0.0
    for i, (title, _) in enumerate(sections):
        if i in claimed:
            continue
        score = sum(_TOPIC_KEYWORD_WEIGHT if kw in topic else 1.0 for kw in req_keywords & _keywords(title))
        if score > best_score:
            best, best_score = i, score
    return (best, "keyword_overlap") if best is not None else (None, "unmatched")


def match_sections(sections: Sequence[Tuple[str, str]], item: BenchmarkItem) -> Dict[str, Tuple[Optional[int], str]]:
    """required section_id -> (index into ``sections`` or None, how matched),
    in contract order; a heading is claimed by at most one required section."""
    topic = _keywords(item.title)
    claimed: Set[int] = set()
    out: Dict[str, Tuple[Optional[int], str]] = {}
    for req in item.required_sections:
        index, via = _match(req, sections, claimed, topic)
        if index is not None:
            claimed.add(index)
        out[req.section_id] = (index, via)
    return out


def score_sections(sections: Sequence[Tuple[str, str]], item: BenchmarkItem):
    matches = match_sections(sections, item)
    details, scores = [], []
    for req in item.required_sections:
        index, via = matches[req.section_id]
        if index is None:
            details.append(ContractCategoryDetail(item_id=req.section_id, status="missing", reason="no matching heading", matched_via=via))
            scores.append(0.0)
            continue
        haystack = sections[index][1].casefold()
        if req.required_points:
            hit = sum(1 for p in req.required_points if _point_is_evidenced(p, haystack))
            coverage = hit / len(req.required_points)
        else:
            coverage = 1.0
        scores.append(coverage)
        details.append(ContractCategoryDetail(
            item_id=req.section_id, status="satisfied" if coverage >= 1.0 else "partially_satisfied",
            reason=f"heading {sections[index][0]!r} via {via}", matched_via=via, required_points_coverage=coverage,
        ))
    return (sum(scores) / len(scores) if scores else None), details


def score_components(doc: TexDocument, item: BenchmarkItem):
    details, satisfied, applicable = [], 0, 0
    for comp in item.required_components:
        rule = COMPONENT_RULES.get(comp.type)
        if rule is None:
            details.append(ContractCategoryDetail(item_id=comp.component_id, status="not_representable", reason=f"no rule for {comp.type.value}"))
            continue
        applicable += 1
        if rule[1](doc, comp.description):
            satisfied += 1
            details.append(ContractCategoryDetail(item_id=comp.component_id, status="satisfied", reason=comp.type.value))
        else:
            details.append(ContractCategoryDetail(item_id=comp.component_id, status="missing", reason=f"{comp.type.value}: no {rule[0]}"))
    return (satisfied / applicable if applicable else None), details


def evaluate_contract_tex(project_dir: Path, item: BenchmarkItem) -> ContractResult:
    """Null-filled result when there is no ``main.tex`` (nothing was written)."""
    source = expand_source(Path(project_dir))
    if not source.strip():
        return ContractResult()
    doc = TexDocument.from_source(source)
    sections = split_sections(doc.body)
    s_score, s_details = score_sections(sections, item)
    c_score, c_details = score_components(doc, item)
    t_score, t_details = _score_terminology(doc.body, item)
    n_score, n_details = _score_notation(doc.body, item)
    applicable = [s for s in (s_score, c_score, t_score, n_score) if s is not None]
    return ContractResult(
        overall=sum(applicable) / len(applicable) if applicable else None,
        required_sections=s_score, required_components=c_score, terminology=t_score, notation=n_score,
        details={"required_sections": s_details, "required_components": c_details,
                 "terminology": t_details, "notation": n_details},
    )
