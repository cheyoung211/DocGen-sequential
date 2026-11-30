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

## 3. 결과

(run이 끝나면 채운다.)
