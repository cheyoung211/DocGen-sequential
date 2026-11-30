"""G1 (Revision "Additional verifiers" §5): the human evaluation rubric, draft.

The criteria a human evaluator judges, their judging rules, and which
verifier (if any) judges the same criterion -- the single source the label
tooling (``gold_labels.py``) builds its tasks from. The prose version, with
the Gold Labeling cases each rule comes from, is
``docs/av_stage5_g1_g2_rubric_and_labels.md``; the two must stay in sync
(a test pins the ids).

User decisions in force (2026-11-30):
- section-level citation counts as citing a component in that section (R1);
- citing the equation label right next to an unlabeled result box counts as
  citing the box (R2);
- ``must_reuse`` is a marker that the source must be reused -- whether reuse
  actually happened is NOT judged by humans (no task is generated for it);
- labeling in Excel; one primary rater (the user) plus a second rater on a
  subset.

Finalized as v1 on 2026-11-30 with the user's answers to the draft's
questions: ``depends_on`` edges are judged on citation only (CMP-DEP);
a required point met in another section passes, with its location noted
(R3); CALC-NUM is one verdict per document; DEP-CONS covers value, meaning,
assumptions and scope; length is not human-judged; second rater: 20% of
each criterion's tasks, at least 10. Every label row carries
``RUBRIC_VERSION`` so a label can always be traced to the rule set it was
made under; a later rule change needs a new version.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel

from src.dataset.schemas import ConstraintType, DependencyRelation

RUBRIC_VERSION = "av_rubric_v1"
RUBRIC_FINALIZED = True


class CriterionUnit(str, Enum):
    """What one label is about."""

    DOCUMENT = "document"
    SECTION = "section"
    REQUIRED_POINT = "required_point"
    COMPONENT = "component"
    COMPONENT_EDGE = "component_edge"
    HARD_CONSTRAINT = "hard_constraint"
    DEPENDENCY_TARGET = "dependency_target"
    FORBIDDEN_ITEM = "forbidden_item"
    CLAIM = "claim"
    SECTION_PAIR = "section_pair"


class Criterion(BaseModel):
    criterion_id: str
    #: the plan's G1 split (형식·계산·수식·논리·참조·재사용·일관성) plus the
    #: contract-structure and repair-damage families Gold Labeling already used
    category: str
    title: str
    question: str
    rules: Tuple[str, ...] = ()
    #: the online verifier that judges the same criterion, or None
    verifier: Optional[str] = None


JUDGING_RULES: Dict[str, str] = {
    "R0": "빈칸은 '평가하지 않음'이다. PASS로 세지 않는다. fail·unknown에는 사유를, fail에는 근거 위치(파일·줄 또는 섹션·블록)를 적는다.",
    "R1": "섹션 단위 인용 인정: component가 있는 섹션을 \\Cref{sec:...}로 인용하면 그 component를 인용한 것으로 본다.",
    "R2": "인접 결과식 label 인정: label이 없는 결과 박스는 그 결과를 뒷받침하는 바로 옆 수식의 label을 인용하면 박스를 인용한 것으로 본다.",
    "R3": "required_point는 해당 섹션에 없더라도 문서의 다른 곳에서 충족되면 pass로 보고, 실제 위치를 사유에 적는다.",
    "R4": "용어: 대소문자·단복수 변주, 부가 설명으로 병기한 동의어는 위반이 아니다. 정해진 용어를 다른 말로 대체하면 위반이다.",
    "R5": "표기: 같은 대상을 다른 기호로 바꿔 쓰면 위반이다. 별개의 예제가 그 표기를 쓰지 않는 것은 위반이 아니다.",
    "R6": "계산: 평가자가 직접 다시 계산한다. fail이면 사유에 본문 값과 다시 계산한 값을 함께 적는다. 값이 맞고 표기만 깨졌으면 형식(FMT) 항목에서 판정한다.",
    "R7": "수식과 논리의 구분: 유도·식 변형의 오류나 핵심 단계 누락은 MATH-FORM, 증명·논증에서 전제를 바꾸거나 비약하는 것은 LOGIC이다.",
    "R8": "컴파일에 실패해 PDF가 없으면 FMT-RENDER는 fail이고, 다른 항목은 sections/*.tex로 평가한다.",
    "R9": "복구 손상: 복구 전 스냅샷(*.draft.tex, *.pre_repair_N.*)과 최종본을 비교해 정상 내용이 사라지거나 바뀌었으면 fail이다. 복구가 없었으면 n/a이다.",
    "R10": "verifier가 없거나 실행되지 않았다는 이유로 판정을 바꾸지 않는다. 평가 중에는 run_result.json, math_verification.json, 로그를 보지 않는다.",
    "R11": "Markdown 강조·목록·표가 PDF에 그대로 보이면 FMT-MD-* 항목에서 판정한다. forbidden_content의 'raw markdown code fences'는 코드 펜스(```)만 뜻한다.",
}


def _c(criterion_id: str, category: str, title: str, question: str, rules: Tuple[str, ...] = (), verifier: Optional[str] = None) -> Criterion:
    return Criterion(criterion_id=criterion_id, category=category, title=title, question=question, rules=("R0", "R10") + rules, verifier=verifier)


_CRITERIA_LIST: List[Criterion] = [
    # contract structure
    _c("SEC-PRESENT", "구조", "필수 섹션", "이 필수 섹션이 문서에 있고 내용이 채워져 있는가?"),
    _c("SEC-POINT", "구조", "required point", "이 required point의 내용이 문서에 있는가?", ("R3",)),
    _c("CMP-PRESENT", "구조", "필수 component", "이 component가 지정된 위치에 실제로 있는가?"),
    # reference
    _c("CMP-REF", "참조", "component 인용", "reference_required인 이 component를 다른 곳에서 LaTeX 참조 명령으로 인용하는가?", ("R1", "R2")),
    _c("CMP-DEP", "참조", "component 의존", "의존하는 component가 원래 component를 LaTeX 참조 명령으로 인용하는가? 내용만 다시 쓰고 인용하지 않으면 fail이다.", ("R1", "R2")),
    _c("DEP-REF", "참조", "must_reference", "target 섹션이 source 섹션(또는 그 안의 정의·결과)을 LaTeX 참조 명령으로 인용하는가?", ("R1", "R2"), verifier="must_reference"),
    _c("DEP-ORDER", "참조", "must_precede", "source 섹션이 target 섹션보다 앞에 배치되어 있는가?", (), verifier="must_precede"),
    # consistency
    _c("DEP-CONS", "일관성", "must_be_consistent_with", "target 섹션이 source 섹션과 같은 대상에 대해 값·의미·가정·범위를 일관되게 쓰는가?", ("R5",)),
    _c("CONS-VALUE", "일관성", "공유 값", "두 섹션에서 같은 대상을 가리키는 기호의 값이 일치하는가? 다른 예제·다른 범위의 값은 n/a이다.", ("R5",), verifier="shared_value"),
    _c("CONS-CONTENT", "일관성", "다른 섹션에 대한 서술", "다른 섹션을 언급하거나 요약하는 문장이 그 섹션의 실제 내용과 맞는가? (없는 내용을 지어내지 않는가)"),
    _c("HC-TERM", "일관성", "용어 일관성", "이 hard constraint의 용어를 문서 전체에서 일관되게 쓰는가?", ("R4",)),
    _c("HC-NOTA", "일관성", "표기 일관성", "이 hard constraint의 기호를 같은 대상에 일관되게 쓰는가?", ("R5",)),
    _c("HC-ORDER", "구조", "구조 순서", "이 hard constraint가 요구하는 섹션 순서를 지키는가?"),
    _c("HC-CAT", "일관성", "분류 일관성", "이 hard constraint의 분류·순서를 문서 전체에서 같게 유지하는가?"),
    _c("HC-HYPO", "내용", "가상 표시", "가상 사례·수치를 가상이라고 분명히 표시하는가?"),
    _c("HC-XREF", "참조", "교차 참조", "이 hard constraint가 요구하는 교차 참조를 지키는가?", ("R1", "R2")),
    _c("HC-OTHER", "구조", "기타 제약", "이 hard constraint를 지키는가?"),
    # content
    _c("FORBID", "내용", "금지 내용", "이 금지 내용이 문서에 나오지 않는가?", ("R11",)),
    # format
    _c("FMT-MD-EMPH", "형식", "Markdown 강조", "PDF에 Markdown 강조(**…**, __…__)가 그대로 보이지 않는가?", ("R11",), verifier="markdown_emphasis"),
    _c("FMT-MD-STRUCT", "형식", "Markdown 구조", "PDF에 Markdown 목록·pipe table·# 제목이 그대로 보이지 않는가?", ("R11",), verifier="markdown_structure"),
    _c("FMT-RENDER", "형식", "기타 렌더링", "PDF가 만들어졌고, 깨진 기호·?? 참조·잘못 해석된 $ 같은 렌더링 결함이 없는가?", ("R8",)),
    # calculation / formula / logic
    _c("CALC-NUM", "계산", "수치 계산", "본문의 수치 계산이 맞는가? (claim 과제: 표시한 줄의 숫자가 본문이 말하는 계산의 결과로 맞는가?)", ("R6",), verifier="math_recompute"),
    _c("MATH-FORM", "수식", "수식·유도", "수식 전개와 유도가 맞고 핵심 단계가 빠지지 않았는가?", ("R7",)),
    _c("LOGIC", "논리", "논증", "증명·논증의 단계가 타당한가? (전제 바꿔치기·비약이 없는가)", ("R7",)),
    # repair
    _c("REPAIR-DMG", "복구", "복구 손상", "복구 과정에서 정상 내용이 사라지거나 바뀌지 않았는가?", ("R9",)),
]

CRITERIA: Dict[str, Criterion] = {c.criterion_id: c for c in _CRITERIA_LIST}

HARD_CONSTRAINT_CRITERION: Dict[ConstraintType, str] = {
    ConstraintType.TERMINOLOGY_CONSISTENCY: "HC-TERM",
    ConstraintType.NOTATION_CONSISTENCY: "HC-NOTA",
    ConstraintType.STRUCTURAL_ORDERING: "HC-ORDER",
    ConstraintType.CATEGORY_CONSISTENCY: "HC-CAT",
    ConstraintType.HYPOTHETICAL_LABELING: "HC-HYPO",
    ConstraintType.CROSS_REFERENCE: "HC-XREF",
    ConstraintType.OTHER: "HC-OTHER",
}

#: None = deliberately not judged by humans (user decision 2026-11-30)
DEPENDENCY_CRITERION: Dict[DependencyRelation, Optional[str]] = {
    DependencyRelation.MUST_REFERENCE: "DEP-REF",
    DependencyRelation.MUST_BE_CONSISTENT_WITH: "DEP-CONS",
    DependencyRelation.MUST_PRECEDE: "DEP-ORDER",
    DependencyRelation.MUST_REUSE: None,
}

#: document-level criteria every document gets one task for
DOCUMENT_CRITERIA: Tuple[str, ...] = (
    "FMT-MD-EMPH", "FMT-MD-STRUCT", "FMT-RENDER", "CALC-NUM", "MATH-FORM", "LOGIC", "CONS-CONTENT", "REPAIR-DMG",
)

__all__ = [
    "CRITERIA",
    "Criterion",
    "CriterionUnit",
    "DEPENDENCY_CRITERION",
    "DOCUMENT_CRITERIA",
    "HARD_CONSTRAINT_CRITERION",
    "JUDGING_RULES",
    "RUBRIC_FINALIZED",
    "RUBRIC_VERSION",
]
