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

(실행 뒤 기록)
