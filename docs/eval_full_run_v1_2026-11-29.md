# 전체 benchmark 실행 평가 — benchmark_v1 (120개), 2026-11-29

- 실행: `outputs/full_run_11271900_11271647/`
  - 코드는 10a8cec이고, 실행 중 작업 트리는 clean이었습니다.
  - 모든 설정이 기본값입니다: controller(rule), extract, image none, iterations 3.
  - Qwen3.6-35B-A3B를 사용했고, 8 shard로 약 44분 걸렸습니다.
- 기본 지표: `evaluation/foundation_metrics/full_run_11271900_11271647_foundation_metrics_eval.json` (`src/evaluation/aggregate.py`)
- 문서별 표(형태, 검증, 계약): scratchpad의 `doc_shape.py` 출력입니다. 아래 수치는 모두 이 두 결과에서 계산했습니다.

## 1. 완주 / 컴파일

| 결과 | 건수 |
|---|---|
| PDF 생성 성공 | **107 / 120 (89%)** |
| Planner 실패 — `comparison` 블록에 `tabularx`를 붙이는 같은 실수를 3번 반복 | 4 |
| Planner 출력 스키마 오류 (`spec`이 문자열, `type: EQUATION`) | 2 |
| 초안 실패 (빈 notation table을 3회 반복) | 1 |
| Pre-compile 실패: 정의되지 않은 label을 참조 | 4 |
| LaTeX 컴파일 실패 (`missing_math_delimiter`, `package_error`) | 2 |

- Pre-compile 실패 4건 중 2건은 `\Cref{def:a, def:b}`처럼 label 여러 개를 쉼표로 묶은 경우입니다.
- 나머지 2건은 없는 label을 참조했습니다(`sec:sec_formal_def`, `def:blo_algo`).
- 컴파일 단계까지 간 109건 중에서는 107건(98%)이 성공했습니다.
- 실패 13건 중 7건은 컴파일 전, 즉 planner 또는 label 단계에서 났습니다.

## 2. 문서 형태 — 목표 대비

| 난이도 | 목표 쪽수 | 목표 단어 | 실제 쪽수 (중앙값) | 실제 단어 (중앙값, 범위) | 최소 단어 미달 |
|---|---|---|---|---|---|
| basic (5절) | 4 | 1200–2200 | 4 | 1109 (706–1856) | 27 / 39 |
| intermediate (8절) | 7 | 2200–3800 | 7 | 1722 (1129–2952) | 27 / 36 |
| advanced (10절) | 10 | 3500–6000 | 7 | 1972 (1439–3493) | **32 / 32** |

- 절 수는 모든 문서가 요구 절 수와 정확히 같습니다.
- 표는 1–2개, display 수식은 0–4개, tcolorbox(정의, 사례, 경고, 요약)는 3–4개입니다.
- `\Cref` 교차참조는 문서당 중앙값 5, 12.5, 14.5개이고, 0개인 문서는 없습니다.
- PDF에 "??"(해결되지 않은 참조)는 한 건도 없습니다.
- 인용(`\cite`)은 0개입니다. benchmark가 "invented citations"를 금지하므로 의도된 결과입니다.

**길이 부족의 원인.**
- 단어 수를 절 수로 나누면 난이도와 상관없이 약 200단어/절입니다(222, 215, 197).
- benchmark에는 절별 `target_words`(240, 275, 350)가 있지만, 이 값은 planner와 text agent 어디에도 전달되지 않습니다.
- 전달되는 길이 정보는 `global_context`의 "approximately N–M words" 한 줄뿐입니다.
- 결과적으로 길이는 "절 수 × 200단어"로 정해집니다.
- advanced의 쪽수가 목표에 가까워 보이는 경우가 있는데, 이는 `report` class(52/107)가 장마다 새 쪽을 시작해 쪽수를 부풀리기 때문입니다.

**렌더링에서 확인한 문제** (PDF 이미지로 직접 확인)
- **처리되지 않은 markdown 목록**이 107개 중 66개 문서에 있습니다.
  - 예: `- Savings rate (s) = 0.2 - Depreciation ...`, `1. |1-L|<1 2. ...`
  - itemize 환경이 아니라서 한 문단에 이어 붙어 렌더링됩니다.
- 처리되지 않은 **markdown 표(`| a | b |`)**가 3개 문서에 그대로 출력됩니다.
- `*any*` 강조 표기가 남은 문서가 2개 있습니다.
- 정의가 `theorem` 블록으로 계획되어 "Theorem 3.1"로 렌더링되는 경우가 있습니다(예: math_real_analysis_0001).

## 3. 계약 충족 (Contract satisfaction, PDF 107건)

| 항목 | 평균 | 만점 문서 |
|---|---|---|
| overall | 0.88 | 1 |
| required_sections | 0.75 | 1 |
| required_components | 0.875 | 67 |
| terminology | 0.97 | 99 |
| notation | 0.94 | 73 / 82 |

- **required_sections 0.75는 과소추정입니다.**
  - 이 점수는 required_point의 핵심어 중 절반 이상이 문자 그대로 나오는지만 봅니다.
  - Summary의 "Restate the central definition, framework, or result established earlier" 같은 point는 `earlier`, `established`, `framework` 같은 단어가 있어야 통과합니다.
  - "0/2"로 잡힌 Summary 두 개를 직접 읽어 보니, 둘 다 정의를 다시 서술하고 `\Cref`로 앞 절을 참조하고 있었습니다.
  - 따라서 이 점수는 "의미상 누락"이 아니라 "어휘 불일치"로 읽어야 합니다.
- **required_components 누락 48건은 대부분 실제 문제입니다.**

  | 누락 유형 | 건수 | 내용 |
  |---|---|---|
  | terminology_table → `table` 블록 없음 | 24 | |
  | figure | 9 | image 생성을 끈 설정 때문이라 예상된 결과 |
  | comparison | 5 | |
  | warning | 5 | |
  | definition | 4 | theorem으로 계획됨 |
  | case_study | 1 | |

## 4. 추가 검증기 (math / dependency) 결과

- 계산 claim: 선언 590개 (PASS 382, **FAIL 208**, UNKNOWN 0). 81개 문서에 claim이 있습니다.
- 도메인별 FAIL: mathematics 145/267(54%), stats_ml 36/171, fin_econ 20/137, sci_eng 7/15.
- **FAIL은 대부분 오탐입니다.**
  - 무작위로 고른 FAIL 24건 중 판정할 수 있는 22건을 원문과 대조했습니다.
  - **실제 문서 오류는 1건**뿐이었습니다: fin_econ_macroeconomic_analysis_0025, (3.62)^0.3 = 1.471인데 본문은 1.44.
  - 나머지 21건은 extraction이 계산을 잘못 읽은 경우입니다.
    - 행렬곱을 스칼라곱으로 읽음
    - 분수 `17/12`를 `2×17`로 읽음
    - 구간 `[100,200]`이나 부등식 `0<L<2`를 뺄셈으로 읽음
    - −0.05를 −5%로 쓴 단위 표기 차이, 그리고 "10% 하락"의 부호 규약 차이
  - 표본이 작아 신뢰구간이 넓지만(1/22, 95% CI 약 1–22%), **현재 FAIL 판정의 precision은 낮다**고 봐야 합니다.
- PASS는 무작위 13건 중 약 12건이 실제 계산(조건부확률, t-통계량, 터미널 가치 등)을 맞게 확인했습니다.
- 재현율에도 빈틈이 있습니다. 같은 macro 문서의 k* = 2.5^1.4286 ≈ 3.70(본문 3.62)은 claim으로 잡히지 않았습니다.
- 수리(repair):
  - 시도 142회, 적용 22회.
  - 재선언 중 "본문 오류 확인"(`text_error_confirmed`)이 101회 나왔는데, 위 표본으로 보면 대부분 잘못 추출된 claim을 다시 확인한 것입니다.
  - **본문을 바꾼 math 수리(`math_repairs_changing_text`)는 0회입니다.**
- Controller 종료 사유: `resolved` 49, `unresolved_remaining` 58. 남은 미해결은 대부분 위의 오탐 FAIL과 dropped claim입니다.
- 의존성 검사:
  - reference 의무 68건이 모두 PASS했고, dependency 수리 4회는 모두 적용됐습니다.
  - 순서(order) 의무는 0건이었습니다.
  - shared-value 의무 228건은 선언된 값이 없어 검사되지 않았습니다.

## 5. 비용

- 문서당 중앙값: 토큰 31k / 47k / 57k, LLM 호출 11 / 16.5 / 19회, 실행 시간 111 / 167 / 217초 (basic / intermediate / advanced 순).
- 기존 지표 기준:
  - verification trigger rate는 0.105(event-level)입니다.
  - recovery success rate는 0.67이며, planner는 24/24, 초안은 79/131, 컴파일은 4/5입니다.

## 6. 우선순위 (판단)

1. **길이**: 절별 `target_words`가 생성 단계에 전달되지 않는 것이 가장 큰 격차입니다. 모든 advanced 문서가 최소 길이에 못 미칩니다.
2. **math FAIL 오탐**: 행렬, 분수, 구간 표기의 extraction 오류 때문에 controller가 의미 없는 수리 예산을 씁니다.
3. **처리되지 않은 markdown 목록/표**: 문서의 62%에서 보입니다.
4. **Planner의 kind–component 짝 오류**(`comparison`+`tabularx`)가 3회 반복되면 run 전체가 끝나 버립니다(4건).
   - 쉼표로 묶은 `\Cref` label은 pre-compile에서 run을 끝냅니다(2건).
5. **required_sections 지표**는 어휘 기반이라 과소추정합니다. 논문 표에 쓰기 전에 의미 기반 판정과 비교해 검증해야 합니다.

---

# 긴 문서 benchmark 실행 — benchmark_v2_long (160개), 2026-11-29

- 실행: `outputs/long_run_11291555_11291555/`
  - 코드는 10a8cec(clean)이고, 설정은 v1과 같은 기본값입니다.
  - 8 shard로 약 65분 걸렸습니다.
- 기본 지표: `evaluation/foundation_metrics/long_run_11291555_11291555_foundation_metrics_eval.json`
- 데이터 구성:
  - basic, intermediate, advanced 120개는 **v1과 내용이 완전히 같은 항목**입니다. 이 부분은 v1의 두 번째 실행으로 볼 수 있습니다.
  - 여기에 **extreme 40개**가 추가됩니다: 목표 12쪽, 5000–8000단어, 10절, 구성요소 6개.

## 1. 완주

| 난이도 | PDF | 문서당 시간 (중앙값) | 문서당 토큰 (중앙값) |
|---|---|---|---|
| basic | 40/40 | 118 s | 34k |
| intermediate | 37/40 | 160 s | 50k |
| advanced | 31/40 | 208 s | 56k |
| extreme | 32/40 | 212 s | 61k |
| 합계 | **140/160 (87.5%)** | | |

- 같은 120개 기준 PDF 성공은 v1 107개, v2 108개로 거의 같습니다.
- 실패는 어려운 문서에 몰려 있습니다: advanced 9, extreme 8, intermediate 3.

| 실패 원인 | 건수 |
|---|---|
| Pre-compile: 정의되지 않은 label | **9** |
| Planner 스키마 오류 | 3 |
| Planner kind–component 반복 | 2 |
| 초안 실패 (`table_columns` 2, `forbidden_environment` 1) | 3 |
| 컴파일 (`missing_math_delimiter` 2, 기타 1) | 3 |

- Pre-compile label 오류 9건은 이번에 쉼표 묶음이 아니었습니다.
- 대부분 접두사 없이 block id를 그대로 참조했거나(`blo_ex1_block`), 다른 접두사를 붙였거나, 존재하지 않는 대상(`thm:blo_theorem`)을 참조했습니다.

## 2. 문서 형태

| 난이도 | 목표 단어 | 실제 단어 (중앙값) | 최소 미달 | 단어/절 |
|---|---|---|---|---|
| basic | 1200–2200 | 1146 | 25/40 | 229 |
| intermediate | 2200–3800 | 1757 | 30/37 | 220 |
| advanced | 3500–6000 | 1966 | 31/31 | 197 |
| extreme | 5000–8000 | **2172** (1066–3455) | **32/32** | 217 |

- 길이 문제는 v1과 같습니다. 절당 약 200단어로 고정되어 있어, extreme도 목표 최소치의 약 43%에 그칩니다.
- extreme 문서의 쪽수(중앙값 9쪽)는 대부분 장 시작 쪽과 float로 생긴 여백 때문입니다.
  - fin_econ_market_structure_0034에서 직접 확인했습니다: 11쪽 중 2쪽이 거의 비어 있습니다.
- extreme에서만 늘어난 것은 표(중앙값 2개)와 교차참조(14.5개) 정도입니다.
- 처리되지 않은 markdown 목록이 있는 문서는 98/140(70%, v1은 62%)이고, 처리되지 않은 markdown 표가 있는 문서는 8개입니다.
- PDF에 "??"는 0건입니다.

## 3. 계약 / 검증

- 계약 충족(contract satisfaction):
  - overall 0.875, required_sections 0.77(어휘 기반이라 과소추정), required_components 0.86, terminology 0.99, notation 0.89.
  - 누락 상위: 표 36, figure 19(image 끔), warning 9, comparison 6.
- 계산 claim: 770개 선언, PASS 484, FAIL 285, UNKNOWN 1.
  - FAIL 비율은 mathematics 49%, stats_ml 44%로 높고, fin_econ은 19%로 낮습니다.
  - FAIL을 만드는 extraction 구조는 v1과 같아서 대부분 오탐일 것으로 봅니다. 이번 실행에서는 표본을 따로 대조하지 않았습니다.
- 수리:
  - 시도 211회, 적용 24회, `text_error_confirmed` 167회.
  - **본문을 바꾼 math 수리는 0회**입니다.
- Controller 종료: `resolved` 59, `unresolved_remaining` 81.
- Reference 의무 100건이 모두 PASS했습니다.
