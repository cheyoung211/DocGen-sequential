# G4 재고정: 2026-12-03

날짜: 2026-12-03. 이전 고정: `g4-frozen-2026-11-30`(`519b0fa`, 문서 `docs/av_stage5_g4_frozen_run.md`).

## 0. 왜 다시 고정하는가

- 이전 G4 run에서 평가 표본을 만들다가 pipeline 결함이 여럿 발견됐다. 이후 고친 결함을 반영해 같은 설정으로 다시 생성한다.
- 이전 run의 평가 표본(16개 문서, `4e5771b`)은 고치기 전 생성물이다. 그래서 이 run에서 다시 뽑아야 한다(§5).

## 1. 고정한 것

| 항목 | 값 |
|---|---|
| 코드 | 브랜치 `additional_verifier`, 이 문서를 넣은 커밋. git tag **`g4-frozen-2026-12-03`** |
| 평가 rubric | `av_rubric_v1` (변경 없음) |
| 모델 | 모든 LLM 슬롯이 `qwen3.6-35b-a3b`(`Qwen/Qwen3.6-35B-A3B-FP8`) |
| 서버 | vLLM 0.19.1, port 8911, GPU 0·1, tensor parallel 2. 이전 run과 같은 서버 프로세스(2026-11-26 시작) |
| 서버 설정 | `--max-model-len 32768 --gpu-memory-utilization 0.90` |
| 실행 환경 | agents conda env: Python 3.11.14, openai 2.45.0, langgraph 1.2.16, pydantic 2.12.5 |
| 컴파일러 | tectonic 0.17.0 (agents env) |
| 프롬프트 hash | TextAgent(extract 모드) `e12169ff5f3fc584`, Planner `40f82a5471b24f7a` |
| 데이터 | `dataset2/long_benchmark/benchmark_v2_long.jsonl` (160개). 이전과 같다 |
| 데이터 sha256 | `4824f8a0578b3259ba4be2663809e44553532ac8b3ab6d727abef90a8b07dee0` |

- **pipeline 설정:** 이전과 같다. CLI 기본값 + `--seed 42`.
  - `controller` / `rule` / `extract`
  - 이미지 없음
  - iterations 3, compile repair 2, math repair 2
  - 모든 검사기 켜짐
- **TextAgent prompt hash 정의:** 이번부터 extract 모드 hash에 계산 재확인(recheck) prompt도 들어간다(`6aabb74`). 그래서 이전 run의 hash(`e78ce79aa48cbeb9`)와 정의가 다르다.
  - 두 run의 prompt가 다르다는 것은 커밋 기록으로도 확인된다.
- **재현성:** 이전과 같다. seed는 요청마다 전달되지만 8개 shard가 서버를 같이 쓰므로 출력이 완전히 같게 재현되지는 않는다.

## 2. 이전 고정 이후 바뀐 것

| 커밋 | 변경 | 문서 |
|---|---|---|
| `f12164a` | `\tau`, `\notin` 등 `\n`/`\t`로 시작하는 LaTeX 명령이 공백 문자로 바뀌던 결함 수정 (G4에서 24개 문서) | `av_stage5_escape_damage_fix.md` |
| `dddabc6`, `6297420`, `eff192b`, `b1a3930` | 실제 계산 오류 수정(FAIL claim의 독립 재확인), 검사 범위 밖과 미해결 분리, 요약 `status`, claim별 수리 예산 | `av_stage5_calc_recheck_and_scope.md` |
| `3056cc4` | 표 셀의 math mode 밖 수식 검사, 마지막 시도 감싸기, prompt 규칙 (G4 "Missing $" 4건) | `av_stage5_table_math_mode.md` |
| `6aabb74` | prompt hash에 재확인 prompt 포함 | 이 문서 §1 |

생성에 영향이 없는 커밋: `52c9ce3`(G4 결과 기록), `4e5771b`(평가 표본 추출), 문서 커밋.

## 3. 고치지 않고 고정한 알려진 문제

**이전 고정 때부터 있던 것:**
- planner kind–component 반복 실패
- 정의되지 않은 label
- 단어 예산이 범위 상단으로 계획되는 문제 (이전 run에서 최대 초과 55/145)
- 빈 표 블록
- 첫 계산 추출의 오독
  - 재확인은 FAIL claim에만 적용된다. 따라서 첫 판정의 FAIL에는 여전히 오독이 많다.

**이후 결정으로 남긴 것:**
- component 단위 인용 검사 (사용자 결정 2026-12-02: 일단 pass)
- 산문의 math mode 밖 첨자(`VaR\_alpha`처럼 글자 밑줄로 찍힘). 사용자 결정 2026-12-03: 산문에는 적용하지 않음.

**알고 있지만 고치지 않은 컴파일 실패 유형:**
- equation 블록 안의 산문 + `equation` 중첩
- `Misplaced \noalign`
- `Extra alignment tab`
- `align` 위치 오류
- `Bad math environment delimiter`

## 4. 실행

```bash
for s in 0 1 2 3 4 5 6 7; do
  python scripts/run_sharded_batch.py $s 8 \
    --dataset dataset2/long_benchmark/benchmark_v2_long.jsonl \
    --out-dir outputs/g4_refreeze --seed 42 > outputs/g4_refreeze_logs/shard_$s.log 2>&1 &
done
```

- 산출물: `outputs/g4_refreeze_<MMDDHHMM>/` (git에 넣지 않음).
- request id는 이전과 같은 `<sample_id>/sample_<index>`다. 그래서 두 run의 같은 항목을 바로 비교할 수 있다.

## 5. 다음 단계에 필요한 결정

- **평가 표본 다시 뽑기:** 이 run에서 다시 뽑아야 한다.
- **dev 항목 처리:** dev(`dev_debug.jsonl`, 16개)는 이 run에도 들어 있다.
  - 이전 표본에는 dev 항목이 4개 있었다: D006 math_discrete_mathematics_0037, D010 math_discrete_mathematics_0004, D012 stats_ml_bias_variance_tradeoff_0015, D013 sci_eng_computer_science_0029.
  - dev를 빼고 뽑을지는 사용자가 정한다(G3는 사용자 관리).

## 6. 결과 (`outputs/g4_refreeze_12031059`, 2026-12-03 10:59–12:48)

- 160개 모두 실행했다.
- run 기록 160개 모두 `code_commit=5186f78`, `git_dirty=False`, `rubric_version=av_rubric_v1`이다.
- `math_verification.json`이 있는 153개 모두 `checked_artifact_versions`·`dependency_mapping`을 가진다.

### 6.1 완주

| 난이도 | PDF (이전 G4) |
|---|---|
| basic | 37/40 (39) |
| intermediate | 38/40 (38) |
| advanced | 35/40 (35) |
| extreme | 36/40 (33) |
| 합계 | **146/160 (91.3%)** (145) |

- **항목별 비교:** 이전에 실패했다가 이번에 PDF가 나온 항목이 13개, 반대가 12개다. 순증 1개는 run 간 변동 범위 안이다.
  - 이전 G4에서 표 `$` 누락으로 실패한 3개(stats_ml_descriptive_statistics_0002, stats_ml_hypothesis_testing_0025, math_calculus_0015)는 모두 PDF가 나왔다.

| 실패 원인 | 건수 |
|---|---|
| 컴파일: `Missing $` -- 산문에 돈을 `$10`, `$1,000,000`처럼 씀 | 4 |
| 컴파일: composer가 `align*`에 `\label`을 넣음 (`Multiple \label's`) | 1 |
| 컴파일: 한 페이지보다 긴 사례 박스(minipage+tcolorbox)에서 tectonic 중단 | 1 |
| 초안 실패 (9회 모두 같은 검사): 표 열 수 | 2 |
| 초안 실패: `\times`/`\approx`가 `$` 밖 (기존 명령 검사) | 2 |
| 초안 실패: 빈 기호표 | 2 |
| Planner 스키마 오류 (`blueprint` 누락) | 1 |
| Pre-compile 미정의 label (`thm:blo_thm_mult`) | 1 |

- **표 `$` 누락은 0건이다.** 이전 G4에서는 4건이었다.
  - 최종 표에서 math mode 밖에 남은 셀: 17 → 0.
  - 새 표 검사가 시도를 거부한 것은 1회, 마지막 시도에서 감싼 셀은 0개다.
  - 초안 실패 6건의 시도 이력에는 새 표 검사가 한 번도 나오지 않는다.
- **새 `Missing $` 4건은 다른 원인이다.** 산문에 돈을 달러 기호로 썼다.
  - prompt는 금액을 단어로 쓰라고 하지만 이를 잡는 검사는 없다.
  - 최종 본문에서 돈을 `$`로 쓴 문서는 이전 G4 7개(블록 10개), 이번 13개(블록 18개)다. 13개 중 4개는 컴파일에 실패했고, 9개는 컴파일됐다. 컴파일된 9개에서는 두 `$` 사이의 문장이 수식으로 조판되었을 것이다.
  - 이번에 넣은 "수식은 `$...$` 안에" 규칙이 영향을 주었을 수 있다. 하지만 7 대 13은 run 간 변동과 구분되지 않는다.

### 6.2 escape 손상

- 최종 섹션 `.tex`의 "탭 + 글자": 213곳 → 0곳.

### 6.3 계산 검증 (PDF 문서)

| | 이전 G4 (145) | 이번 (146) |
|---|---|---|
| claim | 1088 | 879 |
| PASS / FAIL / UNKNOWN | 725 / 363 / 0 | 755 / 117 / 7 |
| 수리 시도 / 적용 | 308 / 36 | 423 / 275 |
| 요약 status | `verified` 4 (이전 정의) | `verified` 75, `unresolved` 41, `nothing_checked` 30 |

- **재확인 결과:** misread 121, not_a_calculation 81, symbolic_context 54, text_error_fixed 16(PDF가 없는 문서까지 포함하면 17).
- **범위 밖 항목:** claims_not_checkable 285, reuse_not_numeric 194, claim_out_of_scope 135, shared_value_not_checked 90.

### 6.4 본문 수정(`text_error_fixed`) 17건 판정

실제 run에서 처음으로 본문 숫자 수정이 일어났다. 17건 모두 원문과 대조했다.

| 판정 | 건수 | 내용 |
|---|---|---|
| 맞는 수정 | 5 | 반올림 마지막 자리 3 (−2.662→−2.661, 167460→167455, 0.08755→0.08756); 10배 오류 1 (5.323→53.229); 분모 합 오류 1 (5.6155→4.6155) |
| 손상 | 12 | 아래 |

**맞는 수정 중 1건의 문제:** 5.6155→4.6155(stats_ml_descriptive_statistics_0039)는 실제 오류를 고쳤다. 그런데 바로 뒤의 `\frac{16.15}{5.6155} ≈ 2.876`과 이후 반복 계산은 원래 값으로 남아, 식이 서로 어긋난다.

**손상 12건 (8개 문서, PDF가 나온 문서는 7개):**
- **분수 안의 숫자를 계산 결과로 읽음 (8건)**
  - math_probability_theory_0020: `\frac{10 \times 9}{2 \times 1}` → `2 \times 8`
  - math_probability_theory_0023: `\frac{49}{4}` → `\frac{12}{4}`
  - sci_eng_physics_0038: `\ln \frac{1}{2}` → `\ln \frac{0}{2}`
  - stats_ml_probability_distributions_0038: 맞는 식 `1/4 + 1/12 = 3/12 + 1/12 = 4/12 = 1/3`이 연쇄 5건의 수정 끝에 `1/4 + 0/12 = 1/12 + 1/12 = 2/12 = 1/3`이 되었다.
- **계산 결과가 아닌 숫자 (3건)**
  - fin_econ_corporate_financial_analysis_0039: 관용 표현 "1 + 1 = 3"을 2로 바꿨다. 이 문서는 컴파일에 실패했다.
  - fin_econ_risk_analysis_0022: 자본 대비 손실률 25%를 노출액 대비 50%로 바꿨다. 자본은 본문에 없다.
  - fin_econ_risk_analysis_0040: 원문의 단위 오류(166.67%를 16.67%로 씀)를 다른 오류(16.33 → 1.63 percent)로 바꿨다.
- **표 셀 (1건)**
  - stats_ml_experimental_design_0037: bandit 표에서 B를 고르지 않은 회차의 $\hat{\mu}_B$ 0.7을 0.8로 바꿨다.

**원인:**
- 수정 조건은 "실패한 claim의 계산값과 독립 재확인의 식이 일치"였다.
- 그런데 두 읽기는 같은 모델이 같은 숫자 표시(분수의 분자·분모, 계승의 일부)를 같은 방식으로 잘못 읽는다. 그래서 일치가 정답의 근거가 되지 못한다.
- `symbolic_context` 가드는 숫자 사이의 수식 문자만 보므로 `\frac{49}{4}` 같은 순수 숫자 분수를 막지 못한다.
- dev pilot 2–3에서는 본문 수정이 0건이었다. 160개 규모에서 처음 드러났다.

**수정 정밀도:** 5/17(29%). PDF가 나온 문서 7개에 pipeline이 만든 계산 오류가 들어 있다. 이 문서들은 평가 rubric의 REPAIR-DMG 대상이다.

### 6.5 그 밖

- **인용 의무:** 109건 중 PASS 102, FAIL 2. 인용 수리는 11회 시도해 11회 모두 적용됐다.
- **controller 첫 episode 종료:**
  - `resolved` 92, `unresolved_remaining` 41
  - 새 종료 사유 `repeated_action_detected` 13
  - 이전 G4는 59 / 86이었다.
- **`markdown_structure`:** 블록을 돌려보낸 횟수 40회, 그대로 둔 블록 1개.
- **길이:**
  - 최대 초과 44/146(30%, 이전 38%), 최소 미달 1/146.
  - 중앙값: basic 2048, intermediate 3639, advanced 5828, extreme 7310.
- **비용:** 문서당 토큰 중앙값 80k(이전 72k), 시간 중앙값 262초(이전 244초). 전체 실행 1시간 49분.

### 6.6 contract satisfaction과 복구 (2026-12-03 중간 결과용으로 추가 계산)

Notion 페이지 "중간 실험 결과: G4 재고정 run (2026-12-03)"(Multimodal Agents 아래)에 같은 내용이 있다.

- **compile 단계:**
  - compile까지 도달: 152/160
  - 첫 compile 성공: 138/152
  - compile 복구 후 성공: 146/152 (복구 8건, 모두 "Missing $")
- **contract satisfaction:** 현재 코드와 `benchmark_v2_long`으로 다시 계산했다.
  - PDF 146개: overall 0.899 (sd 0.084), 필수 섹션 0.864, 필수 component 0.860, 용어 0.982, 기호 0.896(120개 문서).
  - discovered 159개 전체: overall 0.897.
- **누락 component 88/652:**
  - 그림/타임라인 20/20 (이미지 생성 끔)
  - 용어표 28/32, 증명 10/17, worked example 11/109, 분류표 8/40, 비교 callout 5/20, 비교표 3/34, 정의 3/114
- **Table 4 (trajectory 그룹, 159개):**

| 그룹 | n | compile | contract |
|---|---|---|---|
| A | 42 | 100% | 0.895 |
| B | 47 | 100% | 0.908 |
| C | 55 | 89% | 0.894 |
| D | 15 | 53% | 0.880 |

- **작성 단계 검사기:**
  - 재작성 232회 중 152회 성공(101개 문서).
  - 코드별 거부(회복):

| 코드 | 거부 | 회복 |
|---|---|---|
| forbidden_environment | 76 | 71 |
| bare_math_notation | 53 | 41 |
| table_columns | 51 | 31 |
| markdown_structure | 46 | 46 |
| manual_label | 20 | 17 |
| equation_shape | 19 | 19 |
| empty_content | 18 | 0 |
| 응답 형식 | 31 | 30 |

- **planner 재작성:** 48회 중 41회 성공.
- **재생성:**

```bash
python src/evaluation/paper_tables.py --condition "All verifiers=outputs/g4_refreeze_12031059" \
  --benchmark dataset2/long_benchmark/benchmark_v2_long.jsonl
```

### 6.7 결정 필요

- **본문 숫자 수정:** 정밀도 29%로 맞게 고친 것보다 망가뜨린 것이 많다. 이 run을 그대로 고정본으로 쓸지, 수정 경로를 바꾼 뒤 다시 고정할지 정해야 한다.
- **산문의 돈 `$`:** 검사를 넣을지 정해야 한다.
- **평가 표본:** 위 결정 뒤에 뽑는다(§5).
