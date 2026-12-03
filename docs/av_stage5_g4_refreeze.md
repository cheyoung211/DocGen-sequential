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

## 6. 결과

(실행 뒤 기록)
