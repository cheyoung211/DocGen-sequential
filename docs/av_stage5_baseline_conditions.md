# 방법론 효과 확인: 비교 조건 2개 (2026-12-03)

목적: 제안 방법(검증기 + controller를 갖춘 multi-agent pipeline)의 효과를 확인하려고, 같은 benchmark를 두 비교 조건으로 생성한다. 세 조건 모두 같은 데이터, 모델, 서버, seed를 쓴다.

## 1. 조건

| 조건 | 무엇을 하는가 | 산출물 |
|---|---|---|
| **Full** (제안 방법) | G4 재고정 run. 모든 검증기와 controller가 켜져 있다 | `outputs/g4_refreeze_12031059` (`5186f78`) |
| **No-verifier** | 같은 pipeline(planner → writer → composer)에서 검증·복구·controller를 모두 끈다 | `outputs/baseline_noverif_*` |
| **Single-LLM** | 한 번의 LLM 호출로 LaTeX 문서 전체를 쓴다 | `outputs/baseline_single_*` |

**공통:**
- 데이터: `dataset2/long_benchmark/benchmark_v2_long.jsonl` (160개)
- 모델: `qwen3.6-35b-a3b` (같은 vLLM 서버)
- seed 42, 컴파일러 tectonic(agents env)
- request id: `<sample_id>/sample_<index>` (세 조건이 같다)

### 1.1 No-verifier에서 끈 것

| 요소 | 설정 |
|---|---|
| controller (LangGraph) | `--execution-mode legacy` |
| 계산 검증기 | `--disable-math-verifier`. 계산 추출 호출도 하지 않는다 (§2) |
| 인용 의존 검증기 | `--disable-dependency-verifier` |
| compile 복구 | `--max-compile-repair-attempts 0` |
| TextAgent 검사기 12개 | `--disable-text-validator` 전부 (`bare_math_notation`, `equation_shape`, `figure_content`, `forbidden_environment`, `manual_label`, `markdown_emphasis`, `markdown_structure`, `math_claim`, `plain_title`, `table_columns`, `table_shape`, `unicode_math_symbol`) |
| Planner 검사기 4개 | `--disable-planner-validator` 전부 (`component_kind_pairing`, `leading_section_number`, `plain_title`, `required_sections`) |
| Assembler 검사기 9개 | `--disable-assembler-validator` 전부 (`document_frame`, `figure_asset_completeness`, `figure_single_use`, `forbidden_environment`, `layout_policy`, `manual_label`, `markdown_emphasis`, `reference`, `table_columns`) |

**끌 수 없어서 남는 것:** pipeline이 동작하는 데 필요한 구조 검사다.
- LLM 응답의 JSON 형식
- 블록 id·순서·종류, 빈 블록
- planner의 참조 무결성
- 이 검사가 실패하면 재시도한다(writer 기본 3회, `--iterations 3`).

**그대로 둔 것:** writer prompt(LaTeX-only 규칙, 단어 예산 포함), planner prompt, composer의 결정론적 렌더링.

이 조건은 `docs/stage1_experiment_design.md` §3의 "single-pass"(모든 validator off + `max_compile_repair_attempts=0`)에 계산·인용 검증기와 controller를 끈 것을 더한 것이다.

### 1.2 Single-LLM

`src/baseline_single_llm/single_llm.py`
- **prompt:** 기존 baseline의 system prompt를 그대로 쓴다("완전한 LaTeX 문서 하나만 출력"). 요청문은 pipeline과 같은 `natural_language_instruction`이다.
- **호출:** 항목당 1회, temperature 0.3, `--max-new-tokens 31000`.
  - 가장 긴 입력은 1,229 토큰이다. 서버 컨텍스트는 32,768이다.
  - 상한에서 잘리면 `truncated`로 기록하고 실패로 센다.
- **후처리:** 답 전체를 감싼 code fence 하나만 벗긴다(`fence_stripped`로 기록).
- **기록:** 항목마다 `baseline_result.json`(상태, 토큰, 시간, commit)을 남긴다.

## 2. 이번에 바꾼 코드

- **`TextAgent(extract_calculations=...)`:**
  - extract 모드의 계산 추출 호출을 끌 수 있다.
  - `DocGenPipeline`은 계산 검증기를 켤 때만 추출한다. 추출된 claim은 계산 검증기의 입력일 뿐이므로, 검증기를 끈 조건에서 쓰이지 않는 LLM 호출 비용을 내지 않게 했다.
  - 검증기가 켜진 Full 조건에서는 동작이 같다.
- **`single_llm.py`:** shard 분할, request id, 잘림 기록, fence 제거, `baseline_result.json`.
- **테스트:**
  - `test_calc_extraction.py`: 추출을 끄면 writer만 호출된다. pipeline이 계산 검증기 설정에 따라 추출을 켜고 끈다.
  - `test_single_llm_baseline.py`: fence 제거 범위.

Full 조건의 run(`5186f78`)과 이 커밋 사이의 차이는 위 변경과 문서뿐이다. 검증기가 켜진 pipeline의 동작은 같다.

## 3. 시험 실행 (basic 1개, math_real_analysis_0001)

| 조건 | 결과 | LLM 호출 | 토큰 | 시간 |
|---|---|---|---|---|
| No-verifier | PDF, 2117 단어 | 6 | 33.7k | 73초 |
| Single-LLM | PDF | 1 | 5.1k (출력 4,375) | 41초 |

No-verifier 기록에서 켜진 검사기는 0개다. `execution_mode=legacy`, 계산·인용 검증기는 꺼짐, 계산 추출 파일은 0개다.

## 4. 실행

두 조건을 차례로 실행한다. 동시에 돌리면 같은 서버를 나눠 써서 시간 비교가 흐려진다. 각 조건은 Full과 같이 8개 프로세스로 실행한다.

## 5. 결과

**실행:**
- No-verifier: 13:26–14:43 (1시간 17분)
- Single-LLM: 14:43–15:14 (31분)
- 출력 폴더: `outputs/baseline_noverif_12031326`, `outputs/baseline_single_1203`
- 두 조건의 기록 160개는 모두 commit `80cbc07`, `git_dirty=False`다.
- Single-LLM에는 잘린 응답이 없었다. 출력 토큰은 중앙값 7,303, 최대 11,438이고 상한은 31,000이다. 감싼 code fence를 벗긴 문서도 0개다.

**집계:**
- 집계 명령: `python scripts/compare_baseline_conditions.py outputs/g4_refreeze_12031059 outputs/baseline_noverif_12031326 outputs/baseline_single_1203 outputs/baseline_comparison_1203.json`
- 세 조건 모두 최종 `main.tex`·`main.pdf`와 run 기록에서 같은 방식으로 계산한다.
- Contract는 §6의 source 기반 평가기로 계산한다. 그래서 Full의 값이 G4 문서(plan 기반 0.899)와 다르다.

### 5.1 Compile 성공

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| **PDF** | **146/160 (91.3%)** | **103/160 (64.4%)** | **65/160 (40.6%)** |
| compile 단계 도달 | 152 | 137 | 160 |
| 첫 compile 성공 | 138 | 103 | 65 |
| basic / intermediate / advanced / extreme | 37 / 38 / 35 / 36 | 31 / 28 / 24 / 20 | 29 / 16 / 11 / 9 |

**짝지은 비교** (같은 항목에서 한쪽만 PDF를 낸 경우, exact McNemar):

| 비교 | 둘 다 | A만 | B만 | 둘 다 실패 | p |
|---|---|---|---|---|---|
| A=No-verifier, B=Full | 94 | 9 | 52 | 5 | 1.8e-8 |
| A=Single-LLM, B=Full | 63 | 2 | 83 | 12 | 1.9e-22 |
| A=Single-LLM, B=No-verifier | 46 | 19 | 57 | 38 | 1.5e-5 |

**No-verifier 실패 57건:** 원인은 Full에서 해당 검사기가 잡는 오류들이다.

| 실패 | 건수 | Full에서 이것을 잡는 검사 |
|---|---|---|
| 표 열 개수 오류 (`Extra alignment tab` 16, `Misplaced \noalign` 2) | 18 | `table_columns` |
| 수식 밖 수식 명령 (`Missing $` 12, `Extra }, or forgotten $` 1) | 13 | `bare_math_notation`, compile 복구 |
| 모델이 쓴 `\label` 중복 (composer 단계 11, compile 단계 2) | 13 | `manual_label` |
| 수식 블록 안의 산문과 `$` (composer 단계) | 10 | `equation_shape` |
| planner 스키마 오류 | 2 | planner 재시도 |
| 환경 짝 불일치 (`enumerate` ↔ `proof`) | 1 | compile 복구 |

**반대 방향:** Full이 실패하고 No-verifier가 성공한 9건의 Full 쪽 원인이다.
- 초안 반복 실패 4: 검사기가 같은 거부를 반복했다.
- 금액 `$` 2
- 기타 3

**Single-LLM 실패 95건:**
- 이미 있는 명령의 재정의 53건: `\newcommand{\beta}`, `\P`, `\ker` 등
- 정의하지 않은 매크로 10건: `\detA`, `\VaR` 등
- 수식 `$` 8건
- `tcolorbox` 라이브러리를 불러오지 않은 채 `breakable`을 씀 8건
- 기타 16건

모두 모델이 쓴 LaTeX의 오류이며, 환경 문제는 없었다. Single-LLM prompt에는 pipeline writer prompt에 있는 LaTeX 규칙이 없다.

### 5.2 Contract satisfaction (source 기반, §6)

**각 조건의 PDF 문서 평균:** 문서 집합이 조건마다 달라서, 비교는 아래의 짝지은 값으로 한다.

| | Full (146) | No-verifier (103) | Single-LLM (65) |
|---|---|---|---|
| overall | 0.930 | 0.939 | 0.884 |
| 필수 섹션 | 0.855 | 0.854 | 0.706 |
| 필수 component | 0.977 | 0.981 | 0.950 |
| 용어 | 0.984 | 0.987 | 0.990 |
| 기호 | 0.896 | 0.936 | 0.893 |
| 실패를 0으로 센 160개 평균 | 0.848 | 0.605 | 0.359 |

**짝지은 차이** (둘 다 PDF인 항목, B−A, bootstrap 95% CI):

| 비교 | n | overall | 섹션 | component | 용어 | 기호 |
|---|---|---|---|---|---|---|
| Full − No-verifier | 94 | −0.006 [−0.019, 0.008] | −0.003 [−0.027, 0.020] | 0.000 [0, 0] | −0.007 [−0.039, 0.025] | −0.015 [−0.047, 0.009] |
| Full − Single-LLM | 63 | +0.052 [0.031, 0.074] | +0.135 [0.096, 0.174] | +0.038 [0.013, 0.067] | −0.005 [−0.048, 0.032] | +0.031 [−0.056, 0.122] |
| No-verifier − Single-LLM | 46 | +0.048 [0.019, 0.077] | +0.097 [0.052, 0.143] | +0.045 [0.016, 0.080] | −0.007 [−0.065, 0.043] | +0.062 [−0.014, 0.162] |

**해석:**
- **Full과 No-verifier:** 둘 다 PDF를 낸 문서끼리는 contract 차이가 없다.
  - component는 두 조건 모두 그림을 빼고 전부 충족한다. 구조는 두 조건이 같이 쓰는 planner가 정한다.
  - 검증기의 효과는 contract보다 문서를 끝까지 만들어 내는 데(compile) 있다.
- **Single-LLM:** 섹션 제목은 모두 맞췄다. 그러나 섹션 본문이 짧아서 필수 요점의 핵심어가 덜 나온다(섹션 +0.135).

**component 누락** (PDF 문서):
- Full: 20/652. 모두 그림이다(이미지 생성 끔).
- No-verifier: 12/438. 모두 그림이다.
- Single-LLM: 16/242.
  - 결과 박스 5
  - 그림 4
  - risk callout 3: 상자 없이 `\section{Risk Considerations}`만 씀
  - 정렬 유도 2
  - 정의 2: 정의를 산문으로만 씀

### 5.3 길이와 비용

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| 단어 수 중앙값 (basic / inter. / adv. / extreme) | 2096 / 3701 / 5455 / 7175 | 1939 / 3859 / 5571 / 6603 | 1847 / 2654 / 3204 / 3398 |
| 목표 범위 안 / 미달 / 초과 (PDF 문서) | 85 / 10 / 51 | 58 / 5 / 40 | 40 / 18 / 7 |
| 문서당 토큰 중앙값 | 81.7k | 53.6k | 8.3k |
| 전체 입력 / 출력 토큰 | 10.3M / 3.2M | 5.9M / 2.4M | 0.15M / 1.12M |
| PDF 1개당 토큰 | 92.7k | 81.3k | 19.5k |
| LLM 호출 평균 | 22.7 | 9.3 | 1 |
| 문서당 시간 중앙값 (8개 병렬) | 266초 | 220초 | 91초 |

- 목표 범위: basic 1200–2200, intermediate 2200–3800, advanced 3500–6000, extreme 5000–8000단어.
- Single-LLM은 advanced와 extreme에서 목표 최소에 못 미친다. 응답이 상한에서 잘린 것은 아니다.

### 5.4 남은 결함 (PDF 문서)

- **Markdown 목록**(`1.`, `-`로 시작하는 줄)이 PDF에 그대로 남은 문서: Full 1, No-verifier 20, Single-LLM 15.
- **Markdown 굵게**(`**`): Full 0, No-verifier 2, Single-LLM 2.

### 5.5 주의점

- **run 횟수:** 조건마다 1회다. G4 재고정 때 직전 run과 비교하면 항목 25개의 성공/실패가 바뀌었다.
- **시간:** 각 조건을 따로, 8개 병렬로 실행했다.
- **Full의 commit:** Full은 `5186f78`이고 두 비교 조건은 `80cbc07`이다. 차이는 §2뿐이며, 검증기를 켠 동작에는 영향이 없다.
- **Full에 남은 결함:** 계산 검증기의 본문 손상 11건(G4 문서 §6)이 Full에 포함되어 있다. contract 지표는 이것을 보지 못한다.
- **평가기 규칙을 결과를 본 뒤 고쳤다(§6.2):** 세 조건에 같게 적용했고 결론은 바뀌지 않았다. 고치기 전 값도 함께 적었다.

## 6. Source 기반 contract 평가기

`src/evaluation/metrics/contract_tex.py`

**왜 새로 만들었나:** 기존 `contract_satisfaction.evaluate_contract`는 pipeline의 `plan.json`과 섹션 파일을 읽는다. 그래서 `main.tex`만 있는 Single-LLM 문서를 채점할 수 없다. component도 계획에 해당 종류의 블록이 있는지로 판단한다.

**새 평가기:**
- `main.tex`(`\input` 펼침, 주석 제거)만 읽어서 세 조건에 같은 규칙을 적용한다.
- 섹션 매칭, 필수 요점, 용어, 기호는 기존 함수를 그대로 쓴다.

### 6.1 규칙

| 대상 | 규칙 |
|---|---|
| 섹션 | `\chapter`/`\section` 제목. 제목이 같으면 매칭하고, 아니면 핵심어가 겹치는 섹션과 매칭한다 |
| component | LaTeX 증거로 판단한다(`COMPONENT_RULES`) |

component별 증거:
- **정의·정리·증명·예제:** 해당 환경, 또는 그 이름이 들어간 제목·상자 제목·굵은 머리말
- **수식:** display math
- **정렬 유도:** 여러 줄 align 계열
- **표:** 캡션·가장 가까운 제목·직전 굵은 머리말·첫 행에 종류를 나타내는 단어가 있는 표
- **callout·risk callout:** 강조 상자 아무것이나. 관대한 규칙이다.
- **결과 박스:** 강조 상자 또는 `\boxed{}`
- **그림:** figure, `\includegraphics`, tikz

### 6.2 결과를 보고 고친 규칙 (세 조건에 같게 적용)

1. **문서가 preamble에서 정의한 환경**
   - 인식하는 정의: `\newtcolorbox{riskbox}`, `\newmdenv`, 상자를 그리는 `\newenvironment`, `\newtheorem{dfn}{Definition}`
   - 이렇게 정의한 환경도 기본 환경처럼 센다.
   - Single-LLM은 상자를 직접 정의해서 쓰는데, 이전 규칙은 미리 정한 이름만 인식했다.
2. **표 요청문 반영**
   - **분류표 요청:** benchmark에는 type이 `comparison_table`인데 설명이 "Present the categorical framework in a table"인 항목이 12개 있다. 이 항목은 분류표의 단어도 받는다.
   - **용어표 요청:** "Define the categories A, B, C"인 용어표는 나열된 범주의 절반 이상(올림)을 담은 표도 인정한다.

**고치기 전과 후** (PDF 문서 overall, component):

| | 전 | 후 | 바뀐 판정 |
|---|---|---|---|
| Full | 0.922 / 0.952 | 0.930 / 0.977 | 비교표 6, 용어표 6 |
| No-verifier | 0.932 / 0.957 | 0.939 / 0.981 | 비교표 7, 용어표 7 |
| Single-LLM | 0.869 / 0.896 | 0.884 / 0.950 | 결과 박스 32, risk callout 26, callout 13, 비교표 5, 용어표 4 |

고치기 전 규칙에서도 짝지은 차이의 방향과 유의성은 같다.
- Full − No-verifier: −0.008 [−0.022, 0.007]
- Full − Single-LLM: +0.056 [0.030, 0.082]

**한계:**
- 필수 요점은 핵심어의 절반 이상이 나오는지로만 판단한다. 의미는 보지 않는다.
- callout은 내용과 상관없이 상자만 있으면 충족된다.
- 이 평가기를 사람 판정과 맞춰 본 적은 없다.

**테스트:** `test/test_contract_tex.py`
