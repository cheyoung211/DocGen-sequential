# 순서 5 / G4: pipeline 설정 고정과 새 run

날짜: 2026-11-30. 계획: Notion "Revision (Additional verifiers)" §5 G4.

> 수정된 pipeline 설정을 고정한 뒤 새로운 run ID로 생성물을 수집한다.

G3(분할)는 사용자가 직접 관리한다(2026-11-30). 그래서 이번 run은 분할과 관계없이 benchmark 전체를 생성한다. 어떤 항목을 dev나 test로 쓸지는 사용자가 정한다.

## 1. 고정한 것

| 항목 | 값 |
|---|---|
| 코드 | 브랜치 `additional_verifier`, 이 문서를 넣은 커밋. git tag **`g4-frozen-2026-11-30`** |
| 평가 rubric | `av_rubric_v1` (run 기록의 `rubric_version`, `rubric_finalized=True`) |
| 모델 | 모든 LLM 슬롯이 `qwen3.6-35b-a3b`(`Qwen/Qwen3.6-35B-A3B-FP8`) |
| 서버 | vLLM 0.19.1, port 8911, GPU 0·1, tensor parallel 2 |
| 서버 설정 | `--max-model-len 32768 --gpu-memory-utilization 0.90` |
| 실행 환경 | agents conda env: Python 3.11.14, openai 2.45.0, langgraph 1.2.16, pydantic 2.12.5 |
| 컴파일러 | tectonic 0.17.0 |
| 프롬프트 hash | TextAgent(extract 모드) `e78ce79aa48cbeb9`, Planner `40f82a5471b24f7a` (run 기록에도 남는다) |
| 데이터 | `dataset2/long_benchmark/benchmark_v2_long.jsonl` (160개). 앞의 120개는 `benchmark_v2.jsonl`과 같은 항목이고, extreme 40개가 더 있다 |
| 데이터 sha256 | `4824f8a0578b3259ba4be2663809e44553532ac8b3ab6d727abef90a8b07dee0` |

**pipeline 설정:** CLI 기본값 그대로이고, seed만 추가했다.

| 옵션 | 값 |
|---|---|
| `--execution-mode` | `controller` |
| `--controller-policy` | `rule` |
| `--calc-declaration-mode` | `extract` |
| `--image-model` | `none` |
| `--iterations` | 3 |
| `--max-compile-repair-attempts` | 2 |
| `--max-math-repair-rounds` | 2 |
| `--math-time-budget-s` | 없음 |
| 검사기 | math verifier·dependency verifier 켜짐. TextAgent·Planner·Assembler 검사기도 모두 켜짐 |
| `--seed` | 42 |

seed는 vLLM Chat Completions 요청마다 전달된다. 하지만 8개 shard가 같은 서버를 동시에 쓰면 batch 구성이 실행마다 달라진다. 그래서 출력이 완전히 같게 재현되지는 않는다. 같은 설정으로 다시 돌릴 수 있다는 뜻으로만 고정한다.

**이전 전체 run(`10a8cec`) 이후 바뀐 것:**
- 섹션별 단어 예산 (`a173f6c`)
- LaTeX-only 작성 규칙 (`c35e04f`, `33d9cf9`)
- `markdown_structure` 검사 (`7face4f`)
- 평가용 보고서 필드 (`94dee36`)
- rubric v1 (`cd21cdc`)

이 변경들은 전체 benchmark로 처음 돌려 보는 것이다.

**고치지 않고 고정한 알려진 문제:** `Pipeline (ver.2026_1130)` §8에 정리되어 있다.
- planner kind–component 반복 실패
- 정의되지 않은 label
- 계산 추출 오독
- 단어 예산이 범위 상단으로 계획되는 문제
- 빈 표 블록

## 2. 실행

```bash
# 8개 shard, 같은 vLLM 서버. scripts/run_sharded_batch.py가 2026-11-27/29 run과 같은 방식으로 나눈다.
for s in 0 1 2 3 4 5 6 7; do
  python scripts/run_sharded_batch.py $s 8 \
    --dataset dataset2/long_benchmark/benchmark_v2_long.jsonl \
    --out-dir outputs/g4_frozen --seed 42 > outputs/g4_frozen_logs/shard_$s.log 2>&1 &
done
```

- 산출물: `outputs/g4_frozen_<MMDDHHMM>/` (git에 넣지 않음). request id는 `<sample_id>/sample_<index>`다.
- run마다 `math_verification.json`에 `checked_artifact_versions`와 `dependency_mapping`이 남는다. 따라서 문서 품질 과제와 verifier 판정 과제를 모두 만들 수 있다.

## 3. 결과 (`outputs/g4_frozen_11301513`, 2026-11-30 15:13–16:58)

- 160개 모두 실행했다.
- run 기록 160개 모두 `code_commit=519b0fa`, `git_dirty=False`, `rubric_version=av_rubric_v1`이다.
- `math_verification.json`이 있는 153개 모두 `checked_artifact_versions`·`dependency_mapping`을 가진다. 7개는 초안 전에 끝나 보고서가 없다.

### 3.1 완주

| 난이도 | PDF |
|---|---|
| basic | 39/40 |
| intermediate | 38/40 |
| advanced | 35/40 |
| extreme | 33/40 |
| 합계 | **145/160 (90.6%)** |

이전 같은 benchmark run(`long_run_11291555`, `10a8cec`)에서는 140/160이었다.

| 실패 원인 | 건수 |
|---|---|
| 컴파일: `Missing $ inserted` | 4 |
| 컴파일: `align` 위치 오류 | 1 |
| 컴파일: 표 열 수 초과 | 1 |
| 초안 실패 (블록 검사 3회 실패) | 3 |
| Planner 스키마 오류 (`blueprint` 누락 2, `spec`이 문자열 1) | 3 |
| Planner `comparison`+`tabularx` 반복 | 1 |
| Pre-compile 미정의 label (`eq:de_ratio`, 접두어 없는 `blo_sc_calc`) | 2 |

**새로 생긴 실패 유형: 기호표의 `$` 누락 (4건)**
- 작성 agent가 `notation_table`을 LaTeX `tabularx`로 직접 쓰면서 `x_i`, `b_j` 같은 셀을 `$` 없이 썼다.
- LaTeX-only 변경(`c35e04f`) 전에는 Markdown 표를 composer가 변환했다. 지금은 LaTeX 표를 쓴 그대로 쓴다.
- 이 셀은 아무 검사에도 걸리지 않는다.
  - `bare_math_notation`은 수식 전용 명령만 본다. `_`, `^`는 일부러 보지 않는다.
  - `table_columns`는 열 수만 본다.
- 컴파일 수리 2회로도 고쳐지지 않았다.
- 고정한 설정에 들어 있는 결함이므로 이번 run에서는 고치지 않았다.

### 3.2 길이 (PDF 문서, `word_budget_report.actual_total`)

| 난이도 | 목표 | 중앙값 (범위) | 최소 미달 | 최대 초과 |
|---|---|---|---|---|
| basic | 1200–2200 | 1985 (1389–2566) | 0/39 | 14/39 |
| intermediate | 2200–3800 | 3869 (2622–5003) | 0/38 | 20/38 |
| advanced | 3500–6000 | 5505 (3518–7641) | 0/35 | 11/35 |
| extreme | 5000–8000 | 7098 (4650–9959) | 3/33 | 10/33 |

- 이전 run에서는 advanced·extreme 문서가 모두 최소 길이에 못 미쳤다(extreme 중앙값 2172).
- 이번에는 최소 미달이 3/145이다.
- 대신 최대 초과가 55/145(38%)다. 단어 예산 pilot에서 본 "범위 상단 계획 + 작성 초과"와 같은 현상이다.

### 3.3 검증·형식 (PDF 145개)

- **계산 claim:**
  - 1088개 중 PASS 725, FAIL 363, UNKNOWN 0이다.
  - 수리: 시도 308회, 적용 36회.
  - 계산 요약이 `verified`인 문서는 4개다.
  - FAIL의 성격(추출 오독 비율)은 이번 run에서 표본 대조를 하지 않았다.
- **인용 의무:**
  - 106개 중 PASS 105, FAIL 0, UNKNOWN 1이다.
  - 인용 수리는 14회 시도해 14회 모두 적용됐다.
  - 순서 의무는 0건이다.
- **controller 종료:** 첫 episode 기준 `resolved` 59, `unresolved_remaining` 86이다.
- **`markdown_structure`:**
  - 블록을 돌려보낸 횟수는 49회다.
  - 2회 뒤에도 Markdown이 남아 그대로 둔 블록이 3개(3개 문서)다.
  - 이 값은 검출기 기준이다. 이전 run의 "목록이 남은 문서 70%"는 PDF 렌더링 기준이라 직접 비교할 수 없다.
- **비용:** 문서당 토큰 중앙값은 72k, 시간 중앙값은 244초다. 전체 실행에는 1시간 45분이 걸렸다.

### 3.4 G 다음 단계에 쓰일 것

- 이 run에서 문서 품질 과제와 verifier 판정 과제를 모두 만들 수 있다.
- dev와 test의 구분(G3)은 사용자가 관리한다.
- 평가할 문서 표본과 규모는 아직 정하지 않았다.
