"""G2 (Revision "Additional verifiers" §5): human gold label format.

What this module keeps apart, as G2 requires:
- ``GoldTask``: what the evaluator judges (criterion, target, the exact
  artifact version, where to look). The workbook shows only
  ``SHOWN_COLUMNS`` -- never the run id, sample id, condition, verifier name
  or verifier outcome (blind labeling, docs/stage1_experiment_design.md §2).
- ``GoldLabel``: one rater's judgment (``human_verdict``), read back from
  the workbook. A blank cell is "not labeled", never PASS.
- ``VerifierKeyEntry``: the verifier side (scope, whether it ran, its
  outcome), written to a separate JSON file the evaluator never opens.
- ``GoldComparisonRecord``: the two joined per task, for G5.

Two task types (plan §5 "두 평가의 분리"):
- document quality: the final document against the original benchmark
  requirements (Gold Labeling's format), one task per requirement target;
- verifier judgment: one task per verifier verdict, about the exact
  artifact version that verdict was about (from
  ``math_verification.json``'s ``checked_artifact_versions``).

Rubric: ``gold_rubric.py`` / ``docs/av_stage5_g1_g2_rubric_and_labels.md``.
This module produces no labels itself -- an AI cannot stand in for the
human rater (Stage 6 scope decision).
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.core.document_text import parse_content_blocks, section_text
from src.core.math_verifier import parse_math_constraint_id
from src.dataset.schemas import BenchmarkItem, DependencyRelation
from src.evaluation.gold_rubric import (
    CRITERIA,
    DEPENDENCY_CRITERION,
    DOCUMENT_CRITERIA,
    HARD_CONSTRAINT_CRITERION,
    JUDGING_RULES,
    RUBRIC_VERSION,
    CriterionUnit,
)

#: Excel's per-cell character limit is 32767; leave room for the marker
_CELL_LIMIT = 32000
_TRUNCATED = "\n[... 셀 길이 제한으로 잘림: 전체 원문은 files 열의 파일을 본다]"


class EvaluationType(str, Enum):
    DOCUMENT_QUALITY = "document_quality"
    VERIFIER_JUDGMENT = "verifier_judgment"


class HumanVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    NOT_APPLICABLE = "n/a"


class RaterRole(str, Enum):
    PRIMARY = "primary"
    SECOND = "second"


class VerifierScope(str, Enum):
    #: a verifier judges exactly this criterion and target
    IN_SCOPE = "in_scope"
    #: a verifier exists for the criterion but does not check this target
    #: (e.g. component-level citations, decision 2026-11-27)
    OUT_OF_SCOPE = "out_of_scope"
    #: no verifier judges this criterion at all
    NO_VERIFIER = "no_verifier"


class GoldTask(BaseModel):
    task_id: str
    rubric_version: str = RUBRIC_VERSION
    evaluation_type: EvaluationType
    #: blinded document code shown to the evaluator (D001, ...)
    document_code: str
    criterion_id: str
    unit: CriterionUnit
    target_id: str
    target_description: str
    question: str
    #: where to look -- the blinded materials folder, never the run folder
    files: str = ""
    artifact_id: Optional[str] = None
    artifact_version: Optional[int] = None
    #: verifier judgment only: the exact text judged, with line numbers
    content_shown: Optional[str] = None
    anchor_line: Optional[int] = None
    generated_section_hint: Optional[str] = None
    # hidden from the evaluator (key file only)
    run_id: str
    sample_id: str
    condition_code: str


#: the GoldTask fields written to the workbook, in order, with headers
SHOWN_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("task_id", "task_id"),
    ("document_code", "문서"),
    ("evaluation_type", "평가 종류"),
    ("criterion_id", "기준"),
    ("target_id", "대상"),
    ("target_description", "대상 설명"),
    ("question", "질문"),
    ("generated_section_hint", "생성 섹션(참고)"),
    ("artifact_id", "artifact"),
    ("artifact_version", "버전"),
    ("anchor_line", "표시한 줄"),
    ("files", "볼 파일"),
    ("content_shown", "원문"),
)
LABEL_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("human_verdict", "판정"),
    ("rationale", "사유"),
    ("evidence_location", "근거 위치"),
)
HIDDEN_TASK_FIELDS = ("run_id", "sample_id", "condition_code")


class GoldLabel(BaseModel):
    task_id: str
    rubric_version: str
    annotator_id: str
    rater_role: RaterRole
    human_verdict: HumanVerdict
    rationale: str = ""
    evidence_location: str = ""
    imported_at: datetime = Field(default_factory=datetime.now)


class VerifierKeyEntry(BaseModel):
    task_id: str
    run_id: str
    sample_id: str
    condition_code: str
    verifier: Optional[str] = None
    verifier_scope: VerifierScope
    verifier_executed: bool = False
    #: pass / fail / unknown as the verifier said; None when it did not run
    verifier_outcome: Optional[str] = None
    constraint_id: Optional[str] = None
    detail: str = ""
    #: the earliest verdict on this constraint in the run -- the one a
    #: repair (if any) reacted to, i.e. the pre-repair version
    first_verdict_for_constraint: bool = False


class GoldComparisonRecord(BaseModel):
    task_id: str
    criterion_id: str
    evaluation_type: EvaluationType
    #: None = not labeled (counted as such, never as PASS)
    human_verdict: Optional[HumanVerdict] = None
    verifier_scope: VerifierScope
    verifier_executed: bool
    verifier_outcome: Optional[str] = None


class LabelImport(BaseModel):
    labels: List[GoldLabel] = Field(default_factory=list)
    unlabeled_task_ids: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# task building
# ---------------------------------------------------------------------------


def _task_id(prefix: str, *parts: Any) -> str:
    digest = hashlib.sha1("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()[:10]
    return f"{prefix}-{digest}"


def _load_report(run_dir: Path) -> Optional[Dict[str, Any]]:
    path = run_dir / "math_verification.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _section_hints(report: Optional[Dict[str, Any]]) -> Dict[str, str]:
    mapping = (report or {}).get("dependency_mapping") or {}
    return {
        m["section_id"]: m["matched_section_id"]
        for m in mapping.get("section_mappings", [])
        if m.get("matched_section_id")
    }


def _latest_verdicts(report: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """constraint_id -> the last evidence logged for it (the final version's verdict)."""
    latest: Dict[str, Dict[str, Any]] = {}
    for item in (report or {}).get("evidence", []):
        latest[item["constraint_id"]] = item
    return latest


def build_document_quality_tasks(
    item: BenchmarkItem,
    run_dir: Path,
    *,
    run_id: str,
    document_code: str,
    condition_code: str,
    materials_dir: Optional[str] = None,
) -> Tuple[List[GoldTask], List[VerifierKeyEntry]]:
    """One task per requirement target of ``item``, about the final document
    in ``run_dir``. ``must_reuse`` obligations get no task (not judged)."""
    report = _load_report(run_dir)
    hints = _section_hints(report)
    latest = _latest_verdicts(report)
    files = materials_dir or "main.pdf, sections/*.tex"
    tasks: List[GoldTask] = []
    keys: List[VerifierKeyEntry] = []
    made: set = set()

    def add(criterion_id: str, unit: CriterionUnit, target_id: str, description: str,
            *, hint: Optional[str] = None, question: Optional[str] = None,
            key: Optional[Dict[str, Any]] = None) -> None:
        task_id = _task_id("DQ", run_id, criterion_id, target_id)
        if task_id in made:
            return  # a benchmark that lists the same target twice gets one task
        made.add(task_id)
        tasks.append(GoldTask(
            task_id=task_id, evaluation_type=EvaluationType.DOCUMENT_QUALITY, document_code=document_code,
            criterion_id=criterion_id, unit=unit, target_id=target_id, target_description=description,
            question=question or CRITERIA[criterion_id].question, files=files, generated_section_hint=hint,
            run_id=run_id, sample_id=item.sample_id, condition_code=condition_code,
        ))
        verifier = CRITERIA[criterion_id].verifier
        keys.append(VerifierKeyEntry(
            task_id=task_id, run_id=run_id, sample_id=item.sample_id, condition_code=condition_code,
            verifier=verifier,
            verifier_scope=(key or {}).get("scope", VerifierScope.NO_VERIFIER if verifier is None else VerifierScope.OUT_OF_SCOPE),
            verifier_executed=(key or {}).get("executed", False),
            verifier_outcome=(key or {}).get("outcome"),
            constraint_id=(key or {}).get("constraint_id"),
            detail=(key or {}).get("detail", "" if verifier is None else "the verifier judges this criterion per block, claim or obligation, not per document target"),
        ))

    for section in item.required_sections:
        hint = hints.get(section.section_id)
        add("SEC-PRESENT", CriterionUnit.SECTION, section.section_id, f"{section.title}: {section.purpose}", hint=hint)
        for index, point in enumerate(section.required_points, start=1):
            add("SEC-POINT", CriterionUnit.REQUIRED_POINT, f"{section.section_id}#p{index}",
                f"[{section.title}] {point}", hint=hint)

    components = {c.component_id: c for c in item.required_components}
    for component in item.required_components:
        label = f"{component.component_id} ({component.type.value}, 위치: {component.placement}): {component.description}"
        add("CMP-PRESENT", CriterionUnit.COMPONENT, component.component_id, label, hint=hints.get(component.placement))
        if component.reference_required:
            add("CMP-REF", CriterionUnit.COMPONENT, component.component_id, label, hint=hints.get(component.placement))
        for depends_on in component.depends_on:
            base = components.get(depends_on)
            base_label = f"{depends_on} ({base.type.value}: {base.description})" if base else depends_on
            add("CMP-DEP", CriterionUnit.COMPONENT_EDGE, f"{component.component_id}->{depends_on}",
                f"{label} / 의존 대상: {base_label}", hint=hints.get(component.placement))

    for constraint in item.hard_constraints:
        add(HARD_CONSTRAINT_CRITERION[constraint.type], CriterionUnit.HARD_CONSTRAINT, constraint.constraint_id,
            f"{constraint.description}" + (f" (적용 대상: {', '.join(constraint.applicable_to)})" if constraint.applicable_to else ""))

    titles = {s.section_id: s.title for s in item.required_sections}
    for dependency in item.cross_section_dependencies:
        criterion_id = DEPENDENCY_CRITERION[dependency.relation]
        if criterion_id is None:
            continue
        for target in dependency.target_sections:
            constraint_id = f"{dependency.dependency_id}::{target}"
            evidence = latest.get(constraint_id)
            key: Dict[str, Any] = {"constraint_id": constraint_id}
            if criterion_id in ("DEP-REF", "DEP-ORDER"):
                key["scope"] = VerifierScope.IN_SCOPE
                if evidence is not None:
                    key.update(executed=True, outcome=evidence["outcome"], detail=evidence.get("detail", ""))
                else:
                    key["detail"] = "no verdict for this obligation in math_verification.json"
            else:
                # the shared-value verifier compares declared symbol values
                # only; the human DEP-CONS question is wider
                key.update(scope=VerifierScope.NO_VERIFIER, detail="only the numeric part is checked, under CONS-VALUE")
            add(criterion_id, CriterionUnit.DEPENDENCY_TARGET, constraint_id,
                f"{dependency.relation.value}: source '{titles.get(dependency.source_section, dependency.source_section)}' "
                f"-> target '{titles.get(target, target)}'. {dependency.description}",
                hint=hints.get(target), key=key)

    for index, forbidden in enumerate(item.forbidden_content, start=1):
        add("FORBID", CriterionUnit.FORBIDDEN_ITEM, f"forbidden#{index}", forbidden)

    for criterion_id in DOCUMENT_CRITERIA:
        add(criterion_id, CriterionUnit.DOCUMENT, "document", "문서 전체")

    return tasks, keys


def _numbered(text: str) -> str:
    lines = text.replace("\r\n", "\n").split("\n")
    width = len(str(len(lines)))
    numbered = "\n".join(f"{index:>{width}}| {line}" for index, line in enumerate(lines, start=1))
    if len(numbered) > _CELL_LIMIT:
        return numbered[:_CELL_LIMIT] + _TRUNCATED
    return numbered


def _artifact_text(entry: Optional[Dict[str, Any]], block_id: Optional[str] = None) -> Optional[str]:
    if entry is None or entry.get("content") is None:
        return None
    content = entry["content"]
    if entry.get("kind") == "block":
        blocks = parse_content_blocks(content)
        if not blocks:
            return content
        chosen = [b for b in blocks if block_id is None or b.block_id == block_id] or blocks
        return chosen[0].content
    return section_text(content)


def build_verifier_judgment_tasks(
    run_dir: Path,
    *,
    run_id: str,
    sample_id: str,
    document_code: str,
    condition_code: str,
    item: Optional[BenchmarkItem] = None,
) -> Tuple[List[GoldTask], List[VerifierKeyEntry], List[str]]:
    """One task per verdict in ``math_verification.json``, about the exact
    artifact version the verdict was about. Returns (tasks, key, skipped):
    a verdict whose content was not saved (runs before the G2 report
    change), or whose criterion cannot be told, is listed in ``skipped``
    with the reason instead of becoming a task with the wrong content."""
    report = _load_report(run_dir)
    if report is None:
        return [], [], [f"{run_dir}: no math_verification.json"]
    versions = report.get("checked_artifact_versions")
    if versions is None:
        return [], [], [f"{run_dir}: report has no checked_artifact_versions (written before the G2 change)"]
    mapping = report.get("dependency_mapping") or {}
    obligations = {
        f"{o['dependency_id']}::{o['target_section_id']}": o for o in mapping.get("cross_section_obligations", [])
    }
    titles = {s.section_id: s.title for s in item.required_sections} if item is not None else {}

    tasks: List[GoldTask] = []
    keys: List[VerifierKeyEntry] = []
    skipped: List[str] = []
    seen_constraints: set = set()
    seen_tasks: set = set()
    for evidence in report.get("evidence", []):
        constraint_id = evidence["constraint_id"]
        ref = evidence["checked_artifact"]
        version_key = f"{ref['artifact_id']}@v{ref['version']}"
        first = constraint_id not in seen_constraints
        seen_constraints.add(constraint_id)
        task_id = _task_id("VJ", run_id, constraint_id, version_key)
        if task_id in seen_tasks:
            continue  # the same version re-checked: one task, its first verdict is the one kept
        anchor_line: Optional[int] = None
        parsed = parse_math_constraint_id(constraint_id)
        if parsed is not None:
            criterion_id, verifier, unit = "CALC-NUM", "math_recompute", CriterionUnit.CLAIM
            _artifact, block_id, claim_id = parsed
            anchor_line = next((f.get("line") for f in evidence.get("findings", []) if f.get("role") == "claim_result"), None)
            text = _artifact_text(versions.get(version_key), block_id)
            target_id = f"{ref['artifact_id']}#{claim_id}"
            where = f"{anchor_line}번째 줄" if anchor_line is not None else "표시 위치 없음"
            description = f"블록 {ref['artifact_id']} v{ref['version']}, {where}의 숫자"
            question = f"{where}의 숫자가 본문이 말하는 계산의 결과로 맞는가? 직접 다시 계산해서 판정한다."
        else:
            obligation = obligations.get(constraint_id)
            if obligation is None:
                skipped.append(f"{constraint_id}: not a math constraint and not in the saved dependency mapping")
                continue
            relation = DependencyRelation(obligation["relation"])
            source = titles.get(obligation["source_section_id"], obligation["source_section_id"])
            target = titles.get(obligation["target_section_id"], obligation["target_section_id"])
            text = _artifact_text(versions.get(version_key))
            target_id = constraint_id
            if relation == DependencyRelation.MUST_REFERENCE:
                criterion_id, verifier, unit = "DEP-REF", "must_reference", CriterionUnit.DEPENDENCY_TARGET
                description = f"target '{target}' 섹션 v{ref['version']}, 인용해야 할 source: '{source}'. {obligation['description']}"
                question = CRITERIA["DEP-REF"].question
            elif relation == DependencyRelation.MUST_PRECEDE:
                criterion_id, verifier, unit = "DEP-ORDER", "must_precede", CriterionUnit.DEPENDENCY_TARGET
                description = f"source '{source}' -> target '{target}'. {obligation['description']}"
                question = CRITERIA["DEP-ORDER"].question
            else:
                criterion_id, verifier, unit = "CONS-VALUE", "shared_value", CriterionUnit.SECTION_PAIR
                symbols = sorted({f["semantic_id"] for f in evidence.get("findings", []) if f.get("semantic_id")})
                description = (
                    f"source '{source}' / target '{target}' (v{ref['version']})"
                    + (f", 기호: {', '.join(symbols)}" if symbols else "")
                )
                question = CRITERIA["CONS-VALUE"].question
                source_texts = []
                for source_ref in evidence.get("input_versions", []):
                    source_text = _artifact_text(versions.get(f"{source_ref['artifact_id']}@v{source_ref['version']}"))
                    if source_text is not None:
                        source_texts.append(f"[source {source_ref['artifact_id']} v{source_ref['version']}]\n{source_text}")
                if text is not None and source_texts:
                    text = f"[target {ref['artifact_id']} v{ref['version']}]\n{text}\n\n" + "\n\n".join(source_texts)
        if text is None and criterion_id != "DEP-ORDER":
            skipped.append(f"{constraint_id} @ {version_key}: content of the judged version was not saved")
            continue
        seen_tasks.add(task_id)
        tasks.append(GoldTask(
            task_id=task_id, evaluation_type=EvaluationType.VERIFIER_JUDGMENT, document_code=document_code,
            criterion_id=criterion_id, unit=unit, target_id=target_id, target_description=description,
            question=question, files="main.pdf" if criterion_id == "DEP-ORDER" else "원문 열",
            artifact_id=ref["artifact_id"], artifact_version=ref["version"],
            content_shown=_numbered(text) if text is not None else None, anchor_line=anchor_line,
            run_id=run_id, sample_id=sample_id, condition_code=condition_code,
        ))
        keys.append(VerifierKeyEntry(
            task_id=task_id, run_id=run_id, sample_id=sample_id, condition_code=condition_code,
            verifier=verifier, verifier_scope=VerifierScope.IN_SCOPE, verifier_executed=True,
            verifier_outcome=evidence["outcome"], constraint_id=constraint_id, detail=evidence.get("detail", ""),
            first_verdict_for_constraint=first,
        ))
    return tasks, keys, skipped


def export_annotator_materials(run_dir: Path, dest: Path) -> Path:
    """Copy only what the evaluator may look at (the PDF and the rendered
    LaTeX) into ``dest``. Verifier reports, run results, logs and the
    draft/repair snapshots stay behind (REPAIR-DMG reviewers get those
    separately, after the blind labels)."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("main.pdf", "main.tex"):
        if (run_dir / name).is_file():
            shutil.copy2(run_dir / name, dest / name)
    sections = run_dir / "sections"
    if sections.is_dir():
        (dest / "sections").mkdir(exist_ok=True)
        for path in sections.glob("*.tex"):
            if path.name.endswith(".draft.tex") or ".pre_repair_" in path.name:
                continue
            shutil.copy2(path, dest / "sections" / path.name)
    return dest


def export_repair_snapshots(run_dir: Path, dest: Path) -> List[str]:
    """For REPAIR-DMG only, handed over AFTER the blind labels: the rendered
    pre-verification drafts (``<id>.draft.tex``) and pre-repair snapshots
    (``<id>.pre_repair_N.draft.tex``). Only ``.tex`` -- the ``.json``
    snapshots carry verifier declarations and stay behind. Returns the
    copied file names (empty, and no folder, when the run kept none)."""
    sections = run_dir / "sections"
    names = sorted(p.name for p in sections.glob("*.draft.tex")) if sections.is_dir() else []
    if names:
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy2(sections / name, dest / name)
    return names


# ---------------------------------------------------------------------------
# Excel workbook
# ---------------------------------------------------------------------------


def write_label_workbook(
    tasks: Sequence[GoldTask],
    path: Path,
    *,
    rater_role: RaterRole = RaterRole.PRIMARY,
    annotator_id: str = "",
) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    from openpyxl.worksheet.datavalidation import DataValidation

    workbook = Workbook()
    guide = workbook.active
    guide.title = "안내"
    guide.append(["rubric_version", RUBRIC_VERSION])
    guide.append(["rater_role", rater_role.value])
    guide.append(["annotator_id", annotator_id])
    guide.append([])
    guide.append(["판정 값", "pass / fail / unknown / n/a (빈칸 = 평가하지 않음)"])
    for rule_id, rule in JUDGING_RULES.items():
        guide.append([rule_id, rule])
    guide.column_dimensions["A"].width = 16
    guide.column_dimensions["B"].width = 120

    criteria = workbook.create_sheet("기준")
    criteria.append(["기준", "범주", "제목", "질문", "규칙"])
    for criterion in CRITERIA.values():
        criteria.append([criterion.criterion_id, criterion.category, criterion.title, criterion.question, ", ".join(criterion.rules)])

    sheet = workbook.create_sheet("라벨")
    headers = [header for _, header in SHOWN_COLUMNS] + [header for _, header in LABEL_COLUMNS]
    sheet.append(headers)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for task in tasks:
        row = []
        for field, _ in SHOWN_COLUMNS:
            value = getattr(task, field)
            row.append(value.value if isinstance(value, Enum) else value)
        sheet.append(row + [None] * len(LABEL_COLUMNS))
    verdict_col = len(SHOWN_COLUMNS) + 1
    letter = sheet.cell(row=1, column=verdict_col).column_letter
    validation = DataValidation(type="list", formula1='"pass,fail,unknown,n/a"', allow_blank=True)
    sheet.add_data_validation(validation)
    if tasks:
        validation.add(f"{letter}2:{letter}{len(tasks) + 1}")
    content_letter = sheet.cell(row=1, column=[f for f, _ in SHOWN_COLUMNS].index("content_shown") + 1).column_letter
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.column_dimensions[content_letter].width = 80
    sheet.freeze_panes = "B2"
    path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(path)
    return path


def read_label_workbook(path: Path, tasks: Sequence[GoldTask]) -> LabelImport:
    """Labels from a filled workbook, validated against ``tasks``."""
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True)
    meta = {row[0]: row[1] for row in workbook["안내"].iter_rows(min_row=1, max_row=3, values_only=True) if row and row[0]}
    result = LabelImport()
    annotator_id = str(meta.get("annotator_id") or "").strip()
    if not annotator_id:
        result.errors.append("'안내' sheet: annotator_id is empty")
    try:
        rater_role = RaterRole(meta.get("rater_role"))
    except ValueError:
        result.errors.append(f"'안내' sheet: unknown rater_role {meta.get('rater_role')!r}")
        rater_role = RaterRole.PRIMARY
    if meta.get("rubric_version") != RUBRIC_VERSION:
        result.errors.append(f"workbook rubric_version {meta.get('rubric_version')!r} != current {RUBRIC_VERSION!r}")

    known = {task.task_id: task for task in tasks}
    rows = list(workbook["라벨"].iter_rows(values_only=True))
    header = list(rows[0]) if rows else []
    try:
        id_col = header.index("task_id")
        verdict_col, rationale_col, location_col = (header.index(h) for _, h in LABEL_COLUMNS)
    except ValueError as exc:
        result.errors.append(f"'라벨' sheet: missing column ({exc})")
        return result

    seen: set = set()
    for line, row in enumerate(rows[1:], start=2):
        task_id = row[id_col]
        if task_id is None:
            continue
        if task_id not in known:
            result.errors.append(f"row {line}: unknown task_id {task_id!r}")
            continue
        if task_id in seen:
            result.errors.append(f"row {line}: duplicate task_id {task_id!r}")
            continue
        seen.add(task_id)
        raw = row[verdict_col]
        if raw is None or str(raw).strip() == "":
            result.unlabeled_task_ids.append(task_id)
            continue
        try:
            verdict = HumanVerdict(str(raw).strip().lower())
        except ValueError:
            result.errors.append(f"row {line}: verdict {raw!r} is not pass/fail/unknown/n/a")
            continue
        rationale = str(row[rationale_col] or "").strip()
        location = str(row[location_col] or "").strip()
        if verdict in (HumanVerdict.FAIL, HumanVerdict.UNKNOWN) and not rationale:
            result.errors.append(f"row {line}: {verdict.value} needs a rationale (R0)")
            continue
        if verdict == HumanVerdict.FAIL and not location:
            result.errors.append(f"row {line}: fail needs an evidence location (R0)")
            continue
        result.labels.append(GoldLabel(
            task_id=task_id, rubric_version=str(meta.get("rubric_version")), annotator_id=annotator_id,
            rater_role=rater_role, human_verdict=verdict, rationale=rationale, evidence_location=location,
        ))
    result.unlabeled_task_ids.extend(t for t in known if t not in seen)
    return result


# ---------------------------------------------------------------------------
# key file, comparison, second rater
# ---------------------------------------------------------------------------


def write_task_key(tasks: Sequence[GoldTask], keys: Sequence[VerifierKeyEntry], path: Path) -> Path:
    """The evaluator-hidden half: every task (with run/sample/condition) and
    the verifier side of each. Never hand this file to an evaluator."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "rubric_version": RUBRIC_VERSION,
        "tasks": [t.model_dump(mode="json") for t in tasks],
        "verifier_key": [k.model_dump(mode="json") for k in keys],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def read_task_key(path: Path) -> Tuple[List[GoldTask], List[VerifierKeyEntry]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return (
        [GoldTask.model_validate(t) for t in data["tasks"]],
        [VerifierKeyEntry.model_validate(k) for k in data["verifier_key"]],
    )


def compare(
    tasks: Sequence[GoldTask], labels: Sequence[GoldLabel], keys: Sequence[VerifierKeyEntry],
    *, rater_role: RaterRole = RaterRole.PRIMARY,
) -> List[GoldComparisonRecord]:
    by_task = {label.task_id: label for label in labels if label.rater_role == rater_role}
    key_by_task = {key.task_id: key for key in keys}
    records = []
    for task in tasks:
        key = key_by_task.get(task.task_id)
        label = by_task.get(task.task_id)
        records.append(GoldComparisonRecord(
            task_id=task.task_id, criterion_id=task.criterion_id, evaluation_type=task.evaluation_type,
            human_verdict=label.human_verdict if label is not None else None,
            verifier_scope=key.verifier_scope if key is not None else VerifierScope.NO_VERIFIER,
            verifier_executed=key.verifier_executed if key is not None else False,
            verifier_outcome=key.verifier_outcome if key is not None else None,
        ))
    return records


def coverage_summary(records: Iterable[GoldComparisonRecord]) -> Dict[str, Dict[str, int]]:
    """Per criterion: tasks, labeled / unlabeled, and the verifier side split
    into in-scope executed, in-scope not executed, verifier UNKNOWN, out of
    scope, no verifier -- nothing folded into PASS."""
    summary: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in records:
        row = summary[record.criterion_id]
        row["tasks"] += 1
        row["labeled" if record.human_verdict is not None else "unlabeled"] += 1
        if record.human_verdict is not None:
            row[f"human_{record.human_verdict.value}"] += 1
        if record.verifier_scope == VerifierScope.IN_SCOPE:
            if not record.verifier_executed:
                row["verifier_not_executed"] += 1
            elif record.verifier_outcome == "unknown":
                row["verifier_unknown"] += 1
            else:
                row["verifier_decided"] += 1
        else:
            row[f"verifier_{record.verifier_scope.value}"] += 1
    return {criterion: dict(row) for criterion, row in summary.items()}


def select_second_rater_tasks(
    tasks: Sequence[GoldTask], *, fraction: float = 0.2, min_per_criterion: int = 10, seed: int = 0,
) -> List[GoldTask]:
    """A per-criterion stratified subset for the second rater: ``fraction``
    of each criterion's tasks, at least ``min_per_criterion`` (or all of
    them when fewer exist). Deterministic for a seed."""
    rng = random.Random(seed)
    by_criterion: Dict[str, List[GoldTask]] = defaultdict(list)
    for task in tasks:
        by_criterion[task.criterion_id].append(task)
    chosen: List[GoldTask] = []
    for criterion_id in sorted(by_criterion):
        group = sorted(by_criterion[criterion_id], key=lambda t: t.task_id)
        size = min(len(group), max(min_per_criterion, round(len(group) * fraction)))
        chosen.extend(rng.sample(group, size))
    order = {task.task_id: index for index, task in enumerate(tasks)}
    return sorted(chosen, key=lambda t: order[t.task_id])


class AgreementRow(BaseModel):
    criterion_id: str
    both_labeled: int
    agreed: int
    agreement_rate: Optional[float] = None
    cohen_kappa: Optional[float] = None
    disagreements: List[str] = Field(default_factory=list)


def agreement(tasks: Sequence[GoldTask], primary: Sequence[GoldLabel], second: Sequence[GoldLabel]) -> List[AgreementRow]:
    """Primary vs second rater per criterion over tasks both labeled
    (percent agreement and Cohen's kappa over the four verdict values)."""
    first = {l.task_id: l.human_verdict for l in primary}
    other = {l.task_id: l.human_verdict for l in second}
    criterion_of = {t.task_id: t.criterion_id for t in tasks}
    pairs: Dict[str, List[Tuple[str, HumanVerdict, HumanVerdict]]] = defaultdict(list)
    for task_id in first.keys() & other.keys():
        pairs[criterion_of.get(task_id, "?")].append((task_id, first[task_id], other[task_id]))
    rows = []
    for criterion_id in sorted(pairs):
        items = pairs[criterion_id]
        n = len(items)
        agreed = sum(1 for _, a, b in items if a == b)
        observed = agreed / n
        expected = sum(
            (sum(1 for _, a, _b in items if a == v) / n) * (sum(1 for _, _a, b in items if b == v) / n)
            for v in HumanVerdict
        )
        kappa = None if expected >= 1.0 else (observed - expected) / (1.0 - expected)
        rows.append(AgreementRow(
            criterion_id=criterion_id, both_labeled=n, agreed=agreed, agreement_rate=observed, cohen_kappa=kappa,
            disagreements=sorted(t for t, a, b in items if a != b),
        ))
    return rows


__all__ = [
    "AgreementRow",
    "EvaluationType",
    "GoldComparisonRecord",
    "GoldLabel",
    "GoldTask",
    "HumanVerdict",
    "LabelImport",
    "RaterRole",
    "SHOWN_COLUMNS",
    "VerifierKeyEntry",
    "VerifierScope",
    "agreement",
    "build_document_quality_tasks",
    "build_verifier_judgment_tasks",
    "compare",
    "coverage_summary",
    "export_annotator_materials",
    "read_label_workbook",
    "read_task_key",
    "select_second_rater_tasks",
    "write_label_workbook",
    "write_task_key",
]
