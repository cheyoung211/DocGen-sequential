# 순서 5 / G1·G2: 평가 rubric(v1)과 라벨 형식

날짜: 2026-11-30. 계획: Notion "Revision (Additional verifiers)" §5의 G1·G2.

- G1 rubric: **`av_rubric_v1`로 확정**(2026-11-30, `RUBRIC_FINALIZED = True`). 초안 v0.1(`av_rubric_v0.1_draft_2026-11-30`, 커밋 `94dee36`)에 §9의 답을 반영했다. run 기록(`AdditionalVerifierRunMetadata`)의 `rubric_version` / `rubric_finalized` 기본값도 이 값으로 바꿨다. 이후 규칙을 바꾸면 버전을 새로 올린다.
- G2 라벨 형식: 구현했다. 코드는 `src/evaluation/gold_rubric.py`, `src/evaluation/gold_labels.py`에 있다.
- G3–G5는 이번 범위가 아니다.

## 0. 사용자 결정 (2026-11-30)

| 항목 | 결정 |
|---|---|
| 섹션 단위 인용 인정 | 유지 (R1) |
| 인접 결과식 label 인정 | 유지 (R2) |
| `must_reuse` | 사람 평가에서 실제 재사용 여부를 **판정하지 않는다**. 과제를 만들지 않는다. |
| 라벨링 도구 | 엑셀 |
| 평가자 | 본인 단독, 일부만 2차 평가 (§6) |
| component `depends_on` (Q1) | **인용만 본다.** 내용만 다시 쓰고 인용하지 않으면 fail |
| 다른 섹션의 required point (Q2) | pass, 위치를 사유에 적는다 (R3 확정) |
| 2차 평가 수 (Q3) | 기준별 20%, 최소 10개 (초안 그대로). 2차 평가자는 아직 정하지 않았다 |
| 계산 정확성 단위 (Q4) | 문서당 한 번 판정한다 |
| DEP-CONS 범위 (Q5) | 값·의미·가정·범위를 모두 본다 |
| 길이 (Q6) | 사람 평가에서 뺀다 |
| 확정 (Q7) | 확정과 함께 run 기록의 rubric 버전도 바꾼다 → `av_rubric_v1` |

## 1. 두 가지 평가

계획 §5의 "두 평가의 분리"를 따른다.

| | 문서 품질 평가 | verifier 판정 평가 |
|---|---|---|
| 무엇을 보나 | 최종 문서(PDF, `sections/*.tex`) | verifier가 판정한 **바로 그 artifact 버전**. 수리가 있었다면 대개 수리 전 버전이다. |
| 기준 | 원래 benchmark 요구사항 | 같은 criterion의 질문 |
| 단위 | 요구사항 대상 하나 (섹션, required point, component, 제약, 의존 의무, 금지 내용, 문서) | verifier 판정 하나 (claim, 인용 의무, 공유값 쌍) |
| 쓰임 | 문서 품질 지표 | verifier precision/recall |
| 평가자에게 숨기는 것 | 실행 조건, run id, 자동 점수, verifier 결과 | 같음. 그리고 verifier가 읽은 연산·기대값도 숨긴다. |

두 평가를 섞지 않는다. 최종 문서의 gold를 이전 초안에 대한 verifier 판정과 비교하지 않는다.

## 2. 판정 값과 공통 규칙

판정 값은 `pass` / `fail` / `unknown` / `n/a` 넷이다. **빈칸은 "평가하지 않음"이다.** PASS로 세지 않는다.

| 규칙 | 내용 | Gold Labeling 근거 |
|---|---|---|
| R0 | 빈칸은 미평가다. `fail`과 `unknown`에는 사유를 적는다. `fail`에는 근거 위치(파일·줄 또는 섹션·블록)도 적는다. | 모든 샘플이 위치와 함께 기록됨 |
| R1 | **섹션 단위 인용 인정.** component가 있는 섹션을 `\Cref{sec:...}`로 인용하면 그 component를 인용한 것으로 본다. | sample_000 definition_core, sample_005 equation_core, sample_007 definition_core |
| R2 | **인접 결과식 label 인정.** label이 없는 결과 박스는, 그 결과를 뒷받침하는 바로 옆 수식 label을 인용하면 박스를 인용한 것으로 본다. | sample_002·003·004 boxed_result |
| R3 | required point가 해당 섹션에 없어도 문서의 다른 곳에서 충족되면 pass다. 실제 위치를 사유에 적는다. | sample_002 formal_setup (사용자 판단, Q2로 확정) |
| R4 | 용어: 대소문자·단복수 변주와, 부가 설명으로 병기한 동의어는 위반이 아니다. 정해진 용어를 다른 말로 대체하면 위반이다. | 위반: sample_000 "error term". 위반 아님: sample_001, 002, 008 |
| R5 | 표기: 같은 대상을 다른 기호로 바꿔 쓰면 위반이다. 별개의 예제가 그 표기를 쓰지 않는 것은 표기 위반이 아니다. | 위반: sample_003, 007(u/U), 008(Δ%/RG). 위반 아님: sample_002 |
| R6 | 계산은 평가자가 직접 다시 계산한다. `fail`이면 본문 값과 다시 계산한 값을 함께 적는다. 값은 맞고 표기만 깨졌으면 FMT 항목에서 판정한다. | sample_001, 005. 표기 문제: sample_009 |
| R7 | 유도·식 변형의 오류나 핵심 단계 누락은 MATH-FORM이다. 증명·논증에서 전제를 바꾸거나 비약하는 것은 LOGIC이다. | MATH-FORM: sample_002, 004. LOGIC: sample_000 |
| R8 | 컴파일에 실패해 PDF가 없으면 FMT-RENDER는 `fail`이다. 다른 항목은 `sections/*.tex`로 평가한다. | sample_009 |
| R9 | 복구 손상: 복구 전 스냅샷(`*.draft.tex`, `*.pre_repair_N.*`)과 최종본을 비교한다. 정상 내용이 사라지거나 바뀌었으면 `fail`이다. 복구가 없었으면 `n/a`다. | 손상: sample_004. 손상 없음: sample_002, 005, 006, 008 |
| R10 | verifier가 없거나 실행되지 않았다는 이유로 판정을 바꾸지 않는다. 평가 중에는 `run_result.json`, `math_verification.json`, 로그를 보지 않는다. | 계획 §5 "기존 label 보존" |
| R11 | Markdown 강조·목록·표가 PDF에 그대로 보이면 FMT-MD-* 항목에서 판정한다. forbidden_content의 "raw markdown code fences"는 코드 펜스만 뜻한다. | §5의 변경 1 |

## 3. 평가 기준

"verifier" 열은 같은 기준을 판정하는 온라인 검사다. 문서 품질 과제에서는 대부분 단위가 달라 비교 대상이 아니다(`out_of_scope`). 단, `must_reference`·`must_precede`는 최종 버전의 판정과 직접 비교한다.

| 기준 | 범주 | 단위 | 질문 | 규칙 | verifier | Gold Labeling 근거 |
|---|---|---|---|---|---|---|
| `SEC-PRESENT` | 구조 | 섹션 | 이 필수 섹션이 있고 내용이 채워져 있는가? | | — | 모든 샘플의 required_section |
| `SEC-POINT` | 구조 | required point | 이 required point의 내용이 문서에 있는가? | R3 | — | 불충족: sample_000 prerequisites(limits 누락), sample_004 derivation |
| `CMP-PRESENT` | 구조 | component | 이 component가 지정된 위치에 실제로 있는가? | | — | 불충족: sample_007 figure_or_timeline |
| `CMP-REF` | 참조 | component | reference_required인 component를 다른 곳에서 LaTeX 참조 명령으로 인용하는가? | R1, R2 | — (component 단위는 검사하지 않음, 11-27 결정) | sample_000, 002–005, 007 |
| `CMP-DEP` | 참조 | component 간선 | 의존하는 component가 원래 component를 LaTeX 참조 명령으로 인용하는가? 내용만 다시 쓰고 인용하지 않으면 fail이다. | R1, R2 | — | 불충족: sample_002 worked_example_1. sample_006은 Gold에서 내용 재사용으로 충족이었지만 v1에서는 인용이 없으므로 fail이다 (§5 변경 6) |
| `DEP-REF` | 참조 | 의존 의무 × target | target 섹션이 source 섹션(또는 그 안의 정의·결과)을 LaTeX 참조 명령으로 인용하는가? | R1, R2 | must_reference | 불충족: sample_005 summary |
| `DEP-ORDER` | 참조 | 의존 의무 × target | source 섹션이 target 섹션보다 앞에 있는가? | | must_precede | 사례 없음 (benchmark에도 0건) |
| `DEP-CONS` | 일관성 | 의존 의무 × target | target이 source와 같은 대상에 대해 값·의미·가정·범위를 일관되게 쓰는가? | R5 | — (수치만 CONS-VALUE로) | 충족: sample_004·007 limitations_consistent_with_scope |
| `CONS-VALUE` | 일관성 | 섹션 쌍 (verifier 과제) | 두 섹션에서 같은 대상을 가리키는 기호의 값이 일치하는가? 다른 예제·다른 범위의 값은 `n/a`다. | R5 | shared_value | sample_005 안전계수 2.67 vs 2.5 |
| `CONS-CONTENT` | 일관성 | 문서 | 다른 섹션을 언급·요약하는 문장이 그 섹션의 실제 내용과 맞는가? | | — | 불충족: sample_008 summary의 CAC 날조 |
| `HC-TERM` | 일관성 | hard constraint | 이 제약의 용어를 일관되게 쓰는가? | R4 | — | sample_000 위반 |
| `HC-NOTA` | 일관성 | hard constraint | 이 제약의 기호를 같은 대상에 일관되게 쓰는가? | R5 | — | sample_003, 007, 008 위반 |
| `HC-ORDER` | 구조 | hard constraint | 이 제약이 요구하는 섹션 순서를 지키는가? | | — | 전 샘플 위반 없음 |
| `HC-CAT` | 일관성 | hard constraint | 이 제약의 분류·순서를 문서 전체에서 같게 유지하는가? | | — | sample_005–007 위반 없음 |
| `HC-HYPO` | 내용 | hard constraint | 가상 사례·수치를 가상이라고 분명히 표시하는가? | | — | sample_008·009 위반 없음 |
| `HC-XREF` | 참조 | hard constraint | 이 제약이 요구하는 교차 참조를 지키는가? | R1, R2 | — | 사례 없음 |
| `HC-OTHER` | 구조 | hard constraint | 이 제약을 지키는가? | | — | 사례 없음 |
| `FORBID` | 내용 | 금지 내용 | 이 금지 내용이 문서에 나오지 않는가? | R11 | — | (Gold의 forbidden_content 기록은 Markdown 강조였다 → §5 변경 1) |
| `FMT-MD-EMPH` | 형식 | 문서 | PDF에 Markdown 강조가 그대로 보이지 않는가? | R11 | markdown_emphasis | sample_001–004, 006, 007, 009 |
| `FMT-MD-STRUCT` | 형식 | 문서 | PDF에 Markdown 목록·pipe table·`#` 제목이 그대로 보이지 않는가? | R11 | markdown_structure | sample_007·009의 대시 글머리 |
| `FMT-RENDER` | 형식 | 문서 | PDF가 만들어졌고, 깨진 기호·`??` 참조·잘못 해석된 `$` 같은 렌더링 결함이 없는가? | R8 | — | sample_007 `\nu` 깨짐, sample_009 컴파일 실패 |
| `CALC-NUM` | 계산 | 문서 (verifier 과제는 claim) | 본문의 수치 계산이 맞는가? 문서당 한 번 판정하고, 틀린 계산은 모두 사유에 적는다. | R6 | math_recompute | sample_001 `0.998^999`, sample_005 10배·25배 오류 |
| `MATH-FORM` | 수식 | 문서 | 수식 전개와 유도가 맞고 핵심 단계가 빠지지 않았는가? | R7 | — | sample_002 유도 불완전, sample_004 자기모순, sample_006 좌변 기호 |
| `LOGIC` | 논리 | 문서 | 증명·논증의 단계가 타당한가? | R7 | — (B6 범위) | sample_000 증명의 `T_n(x)` → `f(x)` 치환 |
| `REPAIR-DMG` | 복구 | 문서 | 복구 과정에서 정상 내용이 사라지거나 바뀌지 않았는가? | R9 | — | sample_004 손상 |

모든 기준에 R0과 R10이 적용된다.

## 4. 판정하지 않는 것

- `must_reuse`의 실제 재사용 여부. 사용자 결정에 따라 과제를 만들지 않는다.
- 자동채점(`contract_result`)의 오류. Gold Labeling 마지막 토글처럼 따로 기록하는 대상이며, 기준이 아니다.
- 길이. `word_budget_report`가 자동으로 잰다. 사람 평가 항목에서 뺐다 (Q6).
- verification event 자체(몇 번 실패했고 어떻게 복구됐는지). run 기록에 있는 사실이므로 사람이 판정하지 않는다. 사람은 그 결과로 생긴 손상만 판정한다(REPAIR-DMG).

## 5. Gold Labeling 이력과의 차이

기존 10개 라벨은 그대로 둔다(`gold_labeling_draft_2026-10-26`). 새 rubric으로 다시 채점하지 않는다.

1. **Markdown 강조의 분류를 바꿨다.** Gold에서는 forbidden_content 위반으로 적었다. 새 rubric에서는 FMT-MD-EMPH다. benchmark의 금지 항목은 "raw markdown code fences"(코드 펜스)라서 강조와 다르다. 또 같은 기준을 markdown_emphasis verifier가 판정하므로 기준을 맞춰야 precision/recall을 잴 수 있다.
2. **reuse 판정을 뺐다.** Gold의 cross_section_dependencies에서는 `reuse_core_definition`(must_reuse)을 충족/미충족으로 판정했다(sample_002·006·008 미충족). 사용자 결정으로 이 판정을 하지 않는다. sample_002의 "별개의 예제" 문제는 새 rubric에서 CMP-DEP(인용 없음)로 드러난다.
3. **calculation_accuracy를 셋으로 나눴다.** 계획 G1에 따라 CALC-NUM, MATH-FORM, LOGIC으로 나눴다.
4. **contents_consistency를 나눴다.** 다른 섹션 내용의 날조는 CONS-CONTENT, 용어·표기는 HC-*, 형식 결함은 FMT-*로 보낸다.
5. **error_caused_by_verification**에서는 REPAIR-DMG만 사람 판정으로 남겼다 (§4).
6. **component 의존(CMP-DEP)은 인용만 본다** (Q1). Gold에서는 내용을 재사용하면 인용이 없어도 충족으로 봤다(sample_006 worked_example_1). v1에서는 fail이다. `must_reuse`와 같은 방향으로, 실제 재사용 여부는 사람 판정 대상이 아니다.

## 6. 평가자 구성: 본인 단독 + 일부 2차 평가

- **1차 평가자(본인):** 모든 과제를 평가한다.
- **2차 평가자:** `select_second_rater_tasks`로 기준마다 층화해 고른 일부만 평가한다. 기본값은 기준별 20%, 최소 10개다 (Q3).
  - 1차 라벨이 없는 별도 workbook을 받는다.
  - 이 pipeline 개발이나 verifier 디버깅에 참여하지 않은 사람이어야 한다. (누가 맡을지는 아직 정하지 않았다.)
- **일치도:** 기준별 일치율과 Cohen's kappa를 낸다(`agreement`).
- **불일치 처리:**
  1. 두 원래 라벨을 모두 보존한다.
  2. 1차 평가자가 2차 평가자의 사유를 보고 다시 검토해 최종 판정을 남긴다.
  3. 다시 검토한 뒤에도 의견이 갈리면 그 과제는 미해결이다. precision/recall 분모에서 빼되, 개수는 따로 보고한다.
- **한계 (보고서에 명시):**
  - 실험 설계(`stage1_experiment_design.md` §2)는 2인 blind 평가와 조정자를 요구한다.
  - 같은 run의 verifier 디버깅에 참여한 사람은 평가에서 빼야 하는데, 1차 평가자는 그 조건을 충족하지 못한다.
  - 보완책:
    - 평가 화면에서 조건·run id·자동 점수·verifier 결과를 가린다.
    - 평가 자료 폴더에 verifier 파일을 넣지 않는다.
    - 2차 평가로 일치도를 잰다.
- AI는 평가자가 될 수 없다. 기존 revision 6단계에서 정한 원칙이다. 이 도구는 라벨을 만들지 않는다.

## 7. G2 라벨 형식 (구현)

### 7.1 흐름

1. **과제 만들기**
   - `build_document_quality_tasks(item, run_dir, run_id=, document_code=, condition_code=)`
     - benchmark 요구사항 대상마다 과제 하나를 만든다. `must_reuse`는 제외한다.
     - benchmark가 같은 target을 두 번 적은 경우(실제로 있다)에도 과제는 하나다.
   - `build_verifier_judgment_tasks(run_dir, ...)`
     - `math_verification.json`의 판정마다 과제 하나를 만든다. 판정한 그 버전의 원문을 줄 번호와 함께 보여 준다.
     - 원문이 저장되지 않은 판정은 과제로 만들지 않는다. 다른 버전의 원문으로 대신하지 않고 `skipped`에 사유를 남긴다.
2. **평가 자료:** `export_annotator_materials(run_dir, dest)`는 `main.pdf`, `main.tex`, `sections/<id>.tex`만 복사한다. verifier 보고서, run 결과, 로그, 초안·수리 스냅샷은 복사하지 않는다.
3. **엑셀 내보내기:** `write_label_workbook(tasks, path, rater_role=)`. 시트는 셋이다.
   - `안내`: rubric 버전, 평가자 역할, `annotator_id` 칸, 판정 값, 규칙 R0–R11
   - `기준`: 기준 목록
   - `라벨`: 과제 행. 판정 칸은 `pass,fail,unknown,n/a` 드롭다운이다.
4. **key 파일:** `write_task_key(tasks, keys, path)`. 평가자에게 주지 않는다.
   - 숨긴 열을 모두 담는다: run id, sample id, 조건.
   - verifier 쪽 정보를 담는다: `verifier_scope`(in_scope / out_of_scope / no_verifier), `verifier_executed`, `verifier_outcome`, constraint id, detail, `first_verdict_for_constraint`(수리 전 판정 여부).
5. **불러오기:** `read_label_workbook(path, tasks)`
   - 빈칸은 `unlabeled_task_ids`로 간다.
   - 다음 행은 라벨로 받지 않고 `errors`에 남긴다.
     - 알 수 없는 task id, 중복 행
     - 허용되지 않는 판정 값
     - 사유 없는 `fail`·`unknown`, 근거 위치 없는 `fail`
     - 비어 있는 `annotator_id`, 다른 rubric 버전
6. **비교:** `compare(tasks, labels, keys)` → `GoldComparisonRecord`
   - `human_verdict`와 `verifier_outcome`을 다른 필드로 둔다.
   - `coverage_summary`는 기준별로 미평가, verifier 미실행, verifier UNKNOWN, 범위 밖, verifier 없음을 따로 센다. 어느 것도 PASS로 채우지 않는다.

### 7.2 평가자에게 보이는 열

task_id, 문서 코드(D001 …), 평가 종류, 기준, 대상, 대상 설명, 질문, 생성 섹션(참고), artifact, 버전, 표시한 줄, 볼 파일, 원문. 이어서 판정, 사유, 근거 위치를 적는 칸이 있다.

- 보이지 않는 것: run id, sample id, 조건 코드, verifier 이름, verifier 결과·detail.
- claim 과제에는 verifier가 읽은 연산과 기대값을 보여 주지 않는다. 질문은 "표시한 줄의 숫자가 본문이 말하는 계산의 결과로 맞는가"이다. 그래야 추출 오독으로 생긴 FAIL이 사람 판정에서 `pass`로 드러난다.

### 7.3 보고서 변경 (`math_verification.json`)

생성·검사 동작은 바뀌지 않는다. 다음 두 필드만 추가했다.

- `checked_artifact_versions`: 판정마다 그 판정이 본 artifact 버전과, 판정이 읽은 source 버전의 원문.
  - 전에는 최종 블록 파일만 남았다. 그래서 FAIL을 받고 수리된 블록의 수리 전 원문을 판정 단위로 찾을 수 없었다.
- `dependency_mapping`: 검사에 쓴 요구사항 → 생성 섹션·블록 매핑 보고서.
  - 11-27 결정 문서가 G4 전에 하라고 권한 저장이다.

**이 변경 전의 run(11/29 전체 run 포함)으로는 verifier 판정 과제를 만들 수 없다.** 문서 품질 과제는 만들 수 있다. G4의 새 run은 이 형식으로 기록된다.

### 7.4 실제 문서로 확인

120개 run의 `math_probability_theory_0020` 하나로 돌려 보았다.
- 문서 품질 과제가 36개 나왔다.
- verifier 판정 과제는 0개였고, "written before the G2 change" 사유로 건너뛰었다.
- workbook과 평가 자료 폴더가 정상으로 만들어졌다.

이 benchmark 항목은 필수 섹션 4개, required point 8개, component 4개다. 긴 문서 항목은 대략 문서당 50–60행이 될 것이다.

### 7.5 의존성

`.xlsx` 읽기·쓰기에 `openpyxl==3.1.5`가 필요하다. agents 환경에 설치했고 `requirements.txt`에 추가했다.

## 8. 테스트

`test/test_gold_labels.py` (15개)
- 기준 registry: v1 확정 상태와 run 기록 기본값이 같다. CMP-DEP는 인용만 본다. 모든 매핑이 아는 기준을 가리킨다. `must_reuse`는 판정하지 않는다. 이 문서 §3의 기준 목록과 코드가 같다.
- 문서 품질 과제
  - 기준별 개수, 중복 target 1개로 합침, `must_reuse` 과제 없음, 생성 섹션 힌트
  - key 쪽: `must_reference`는 in_scope와 최종 판정, component는 no_verifier
  - task id는 다시 만들어도 같다.
- verifier 판정 과제: 실제 `DocGenPipeline.run`으로 확인한다. 틀린 합계 36이 35로 수리되는 run이다.
  - 보고서에 v1·v2 원문이 모두 있다.
  - 과제 2개가 나오고, 각각 자기 버전의 원문을 본다. 표시한 줄에 36과 35가 있다.
  - key는 fail/pass이고, 첫 판정 표시가 붙는다.
  - 변경 전 보고서는 건너뛴다.
- workbook
  - 숨긴 값(run id, 조건, sample id, verifier detail)이 어느 시트에도 없다.
  - 채운 라벨을 다시 읽는다: 정상 4행과 오류 3행(위치 없는 fail, 잘못된 값, 사유 없는 unknown), 대소문자 무시.
  - `annotator_id`가 없으면 오류다. key 파일을 왕복해도 같다.
- 비교·coverage: 미평가와 미실행을 따로 세고 PASS로 채우지 않는다.
- 2차 평가 표본: 결정적이고 모든 기준을 포함한다. 일치율과 kappa 값(손으로 계산한 값과 같음).
- 평가 자료: PDF와 렌더된 `.tex`만 복사한다.

## 9. 초안의 질문과 답 (2026-11-30)

| | 질문 | 답 |
|---|---|---|
| Q1 | component `depends_on`(CMP-DEP)은 인용 또는 사용? | 인용만 본다 |
| Q2 | required point가 다른 섹션에 있어도 pass? | pass, 위치를 사유에 적는다 |
| Q3 | 2차 평가 비율과 최소 개수 | 기준별 20%, 최소 10개 (초안 그대로) |
| Q4 | CALC-NUM 단위 | 문서당 한 번 |
| Q5 | DEP-CONS 범위 | 값·의미·가정·범위 모두 |
| Q6 | 길이를 사람 평가에서 빼는가? | 뺀다 |
| Q7 | 확정 이름과 run 기록 | `av_rubric_v1`, run 기록 기본값도 함께 바꿈 |

남은 것:
- **2차 평가자를 누가 맡을지**는 정해지지 않았다.
- 계산 recall(추출이 놓친 계산)은 문서당 CALC-NUM 판정의 사유로는 셀 수 없다. 측정하려면 표본 블록의 모든 계산을 표시하는 과제가 따로 필요하다. G4·G5에서 정한다.

## 10. 다음

- G3 분할에는 사용자 결정이 필요하다: 이미 본 샘플을 어떻게 처리할지, 분할 비율, graph 구조 구간을 어떻게 정의할지.
- G4: 설정을 고정하고 새 run을 모은 뒤 과제를 내보낸다.
