# AV Stage 4 (순서 4의 두 번째 부분): B5 — MVP 검증

Notion "Revision (Additional verifiers)" §2 B5:

> 틀린 합계·비율, 본문과 표의 값 차이, inline 계산, 같은 계수의 섹션 간 불일치, 다른 scope의 정상 값,
> 추출 누락·미지원·timeout을 검증한다. source 변경 후 과거 PASS 무효화와 무관한 artifact 보존을 실제
> pilot에서 확인한다.

코드 기준: 브랜치 `additional_verifier`, `d647d57`(B4) 위.

**상태 요약**

- 시나리오 검증: 완료. 실제 `TextAgent`(스크립트 LLM) → `MathVerificationRuntime` → `ToolExecutor` →
  `MathVerifier` → `BasicConstraintChecker` 경로, 또는 실제 `ArtifactGraphStore` 위에서 실행했다.
  시나리오 중 셋이 B4 배선의 결함을 드러냈고 고쳤다 (§2).
- 실제 모델 pilot: **실행하지 못했다.** 하네스(`scripts/run_math_pilot.py`)는 만들고 테스트했다 (§4).
  막힌 이유와 실행 명령은 §5에 있다. 따라서 B5의 "실제 pilot에서 확인" 항목은 **아직 미완료**다.
  스크립트 LLM 테스트만으로 완료 처리하지 않는다 (I2와 같은 원칙).

이번 라운드에서 하지 않은 것: C4/C5 잔여, I1/I2, G1–G5, B6.
(C4/C5는 다음 라운드에서 실제 실행 경로에 연결했다: `docs/av_stage4_c4_c5_dependency_wiring.md`.)

## 1. 시나리오 ↔ 검증

전부 `test/test_math_mvp_scenarios.py`에 있다 (34개).

| B5 항목 | 검증 내용 | 결과 |
|---|---|---|
| 틀린 합계·비율 | 지원 연산 8개(sum/mean/product/difference/ratio/percentage/percentage_change/power) 각각 맞으면 PASS, 틀리면 FAIL + 기대값 + `claim_result` finding. 파이프라인 경로: 틀린 ratio → 그 블록만 수리, 맞는 형제 블록은 버전 유지. 끝내 안 고쳐지는 percentage → `math_fail` 미해결, `verified=False` | 통과 |
| 본문과 표의 값 차이 | (a) 표 블록의 합계 셀이 셀 합과 다름 → FAIL → **표 블록**이 수리됨 (Markdown pipe table, LaTeX `tabular` 둘 다). (b) 저장된 원자료(`SOURCE_DATA`)에서 재계산한 값과 본문/표 셀의 관측값 비교: 틀리면 FAIL, 맞으면 PASS. (c) metadata는 35인데 셀이 99면 UNKNOWN (anchor 게이트) | 통과 — **결함 #1 수정 후** |
| inline 계산 | Gold Labeling sample_001의 `0.998^{999}` 오계산을 `$...$` inline 수식에서 잡고 수리. `$`, `\(\)`, `$$`, `\[\]`, `equation` 환경, 본문 문장 끝 6가지 위치 모두 렌더·검증 | 통과 — **결함 #1 수정 후** (`\(`/`\[`/`equation`은 전에는 렌더 거부) |
| 같은 계수의 섹션 간 불일치 | 표 셀 안의 `n = 12` 재진술이 source의 `n = 10`과 다름 → FAIL → target 표 블록 수리. 단위가 있는 소수 계수 `g = 9.81` vs `9.18` → FAIL | 통과 — **결함 #1 수정 후** (전에는 표 셀의 재진술을 읽지 못해 UNKNOWN, 즉 조용히 놓침) |
| 다른 scope의 정상 값 | target이 다른 scope로 `use`한 `n = 12` → FAIL 아님, 수리 안 함, 버전 유지. 그렇다고 충족도 아님: `shared_value_not_checked` + 이유. 같은 scope의 다른 값은 여전히 FAIL. target이 자기 `n`을 `define`하거나 아무것도 선언하지 않으면 비교 안 함. 한 심볼이 다른 scope여도 다른 심볼의 실제 불일치는 가려지지 않음 | 통과 — **결함 #2, #3 수정 후** |
| 추출 누락 | 선언 없이 본문에 쓴 틀린 합계(12+15+8=36)는 **잡히지 않는다** (`claims_fail=0`). 대신 숫자 4개가 `uncovered_numeric_literals`로 나오고 `verified=False`. 일부만 선언한 블록도 빠진 숫자를 센다 | 통과 (한계를 고정한 테스트) |
| 미지원 | `sqrt` 선언 → 지원 목록과 함께 모델에게 되돌림. 모델이 선언을 포기하면 `claims_declared=0`, `verified=False` | 통과 |
| timeout | 시간 예산 초과 → 두 번째 claim은 UNKNOWN/`solver_timeout`, `latency_s=None`, `math_unknown` 미해결, 수리 호출 없음 | 통과 |
| source 변경 후 과거 PASS 무효화 / 무관한 artifact 보존 | src(n 정의)·tgt(n 사용)·other(무관한 합계) 3섹션. src를 n=11로 다시 쓰면 tgt의 이전 PASS는 live가 아니고, other는 버전·live 판정·CheckCall 수가 그대로. 재검증은 tgt 블록 하나만 모델에 보내고 other는 다시 검사·청구하지 않음. 새 PASS는 src의 새 버전을 input으로 가짐. 수리를 끄면 tgt는 `latest_version_unverified` (이전 PASS 재사용 없음), 재검사의 FAIL은 증거 로그에 남음 | 통과 (스크립트 LLM). **실제 pilot은 미실행** (§5) |

## 2. 시나리오가 찾은 결함 (B4에 있던 것)

### 결함 #1 — 표 셀과 수식 닫힘 뒤의 숫자를 확인하지 못함

`shared_value_registry._is_bare_literal_terminated`의 화이트리스트에 `|`, `&`, `\\`, `\)`, `\]`,
`\end{...}`가 없었다. 결과:

- `| Total | [[calc:tot]] |`, `Total & [[calc:tot]] \\`, `\[ ... = [[calc:p]] \]`,
  `\begin{equation} ... \end{equation}`에 결과를 놓으면 렌더가 "standalone 숫자가 아님"으로 거부했다.
  모델은 틀리지 않은 것을 고치라는 피드백을 받고, 표 합계는 아예 검증할 수 없었다.
- 표 셀 안의 `n = 12`는 재진술로 읽히지 않아 공유 값 불일치가 UNKNOWN이 됐다 — 탐지가 아니라 누락.

수정: **구조적 경계**를 받는다. 각각 숫자가 놓인 구조를 *끝내므로* 숫자를 더 큰 식으로 이어갈 수
없다.

- 숫자가 들어 있는 확인된 수식 span의 **자기 닫힘 기호**(`$$`, `\)`, `\]`, 같은 이름의 `\end{...}`).
  다른 span의 닫힘이나 다른 환경 이름은 받지 않는다.
- `&`(셀/정렬 구분), `\\`(행 끝), `\end{`(환경 끝).
- 수식 밖이면서 **Markdown 표 행**(첫 비공백 문자가 `|`)에 있는 `|`. 수식 안의 `|`는 절댓값
  (`|x - 3|`)이라 받지 않고, 일반 문장 줄의 `|`도 받지 않는다.
- `\%`는 **여전히 받지 않는다**. 프롬프트가 `[[calc:p]] percent`를 지시하고 B4 테스트가 그 선택을
  고정한다. 바꿀지는 pilot의 거부율을 보고 정할 문제다 (§6).

이것은 "parser를 계속 넓히지 않는다"는 round-11 지시와 충돌하는가: 화이트리스트 원칙(*확실히 숫자를
끝내는 것만*)은 그대로이고, 추가된 것은 모두 숫자를 **수정**하지 않고 **끝내는** 구조다. 반대로
`3'`(prime), `3°`, `3?` 같은 수정자는 계속 거부한다. `&`는 round 11 테스트가 "아무도 이름 붙이지 않은
문자"의 예로 썼던 것이라 그 목록에서 빼고 구조적 경계 테스트로 옮겼다 (테스트 주석에 이유).

부수 변경: `MATH_DECLARATION_RULE_VERSION` 1 → 2, 렌더 오류 문구·`math_claim` 수정 지침·프롬프트
`<Calculations>`가 표 셀/수식 닫힘을 허용 위치로 명시 (`text_agent_prompt_hash` 변경).

### 결함 #2 — 다른 scope를 선언한 값을 FAIL로 판정 (오탐)

B4의 `SharedValueDeclarationResolver`는 source의 `define` scope와 target의 `use` scope를 그대로
B3 레지스트리에 넘겼고, 레지스트리는 scope 차이를 FAIL로 보고한다. 그래서 계획서가 직접 예로 든
정상 사례("다른 예제의 n 값은 다를 수 있다")가 FAIL이 되고 맞는 블록이 수리로 보내졌다.

수정: 선언된 scope가 서로 다른 심볼은 **다른 대상**으로 보고 비교 대상에서 뺀다. 이유는
`resolver.not_compared`와 요약의 `declarations_not_compared`에 남는다. PASS도 FAIL도 아니며, 그 심볼이
유일했다면 의무는 UNKNOWN으로 남는다 (§결함 #3). unit/assumptions의 차이는 B3 의미 그대로 둔다
(같은 대상에 대한 다른 맥락 = 발견 사항).

프롬프트 `<Shared values>`에 `scope`를 언제 쓰는지 한 줄 추가.

### 결함 #3 — 비교하지 못한 공유 값 의무가 `verified`에 반영되지 않음

B4는 선언이 없는 MATCHED `must_reuse`/`must_be_consistent_with` 의무를
`shared_value_obligations_without_declarations`로 *세기만* 했다. 다른 claim이 하나라도 PASS면
`verified=True`가 됐다 — P3("미실행 … 판정을 종료 시 미해결 항목으로 보고")와 맞지 않는다.

수정: 그런 의무마다 `shared_value_not_checked` 미해결 항목을 만든다 (이유: 선언 없음 / scope 다름 /
선언 충돌). **결과로 `verified`는 훨씬 자주 False가 된다**: dev 샘플 12개 모두 `must_reuse`가 있고, 정의의
재사용처럼 숫자가 아닌 의무는 이 검증기로 확인할 수 없기 때문이다 (round-11 범위표의 "semantic reuse →
UNKNOWN + unsupported"). 이것이 의도한 정직한 의미다. 검증기가 실제로 판정한 것은 개별 카운트
(`claims_pass` 등)로 읽는다.

## 3. 테스트가 고정한 알려진 비검출

- **선언하지 않은 계산은 검사하지 않는다.** 본문에 직접 쓴 틀린 합계는 FAIL이 아니다. 보고서는 그
  숫자를 uncovered로 셀 뿐이다.
- standalone 숫자의 정의상 연산자 앞의 숫자(`12 + 15`의 12)는 세지 않는다. 그래서 `coverage`의 분모가
  작게 잡힌다. pilot은 별도로 `digit_runs`(모든 숫자열, 연도·절 번호 포함)를 거친 상한으로 함께 낸다.
  **둘 다 정확도가 아니다.**
- 같은 수량을 표와 본문에서 **따로 선언한 claim**의 operand가 서로 다르면(표는 14, 본문은 13), 각
  claim이 자기 안에서는 맞으므로 잡히지 않는다. 같은 claim의 placeholder를 쓰면 구성상 어긋날 수 없다.
- 레거시 경로에서 source가 바뀐 뒤 `finalize(repair=False)`는 stale target을 `latest_version_unverified`로
  보고한다. 재검사의 FAIL은 증거 로그에만 있다. 같은 경우 stale target의 공유 값 검사가 sweep에서 한 번 더
  돈다 (판정은 같고 CheckCall 비용만 1건 더).

## 4. pilot 하네스 — `scripts/run_math_pilot.py`

한 번 실행하면 샘플 × arm마다 실제 `DocGenPipeline`을 돌린다.

- `verifier`: 검증 trigger 켬. `no_trigger`: `--disable-math-verifier` — **같은 프롬프트·같은 렌더**,
  검사만 없음 (Stage 0 P4의 trigger-only 대조군). B4 이전 프롬프트와의 비교는 이전 커밋이 필요해 이
  스크립트가 만들 수 없다.
- 실행별 측정 (`analyze_run`, 실행 디렉터리만 읽음): 상태·컴파일·시간·LLM 호출·토큰, 블록 중 선언 비율,
  claim 수와 연산 분포, 렌더 시도·거부·**거부 사유 분류**, standalone 숫자 coverage와 `digit_runs` 상한,
  검증 요약과 미해결 종류. `pre_repair_N.blocks.json` 스냅샷은 제외한다 (작성 중 테스트가 잡은 버그:
  포함하면 수리된 claim이 두 번 세어짐).
- 사람용 점검표 (`spot_check_sheet`): 선언된 claim 전부와 판정, 그리고 선언되지 않은 숫자가 있는 줄을
  seed 고정으로 표본 추출. **검증기가 보지 못한 오계산 비율은 이걸로 사람이 추정해야 한다.**
- source 변경 실험 (`--source-change`): 끝난 실행의 `sections/`를 **복사**한 곳에서 새 runtime을 만든다
  (원본 산출물은 건드리지 않음, 테스트로 고정).
  1. 최종 산출물을 처음부터 다시 검증하고 실행 중 요약과 같은지 기록 (`baseline_reproduces_the_run`).
  2. 모델이 직접 선언한 공유 값 쌍이 있으면 그것을 쓰고 (`injected=false`), 없으면 실제 섹션 구조에
     문장 한 쌍을 주입한다 (`injected=true` — 자연 발생이 아니라고 표시, G5의 "자연 발생 실패와 주입
     실패를 분리").
  3. source 값을 +1 바꾸고, target의 이전 PASS가 무효화됐는지, 무관한 섹션의 버전·live 판정·CheckCall
     수가 그대로인지 기록. 대상이 없으면 `vacuous`로 표시해 성공처럼 읽히지 않게 한다.
  4. 재검증 (`--experiment-repair`면 수리까지 — 모델 호출 추가).
- 결과: `pilot_report.json`, `pilot_report.md`. arm 간 차이에는 "한 셀 1회 실행, 샘플링 잡음 미통제"
  주석이 붙는다.

`test/test_math_pilot.py`(10개)는 실제 `DocGenPipeline.run()`(planner·assembler·compiler만 stub)으로
이 하네스가 올바로 *측정*하는지 확인한다. pilot 자체가 아니다.

`DocGenPipeline` 변경: `last_run`(마지막 실행의 graph·runtime·benchmark item — 파이프라인은 읽지 않음),
`_build_math_runtime(output_dir=...)`(복사본 위의 runtime).

## 5. 실제 pilot — 미실행

> **2026-11-26 실행함.** 로컬 Qwen으로 16회 실행했다. 결과와 하네스 수정 3건은
> `docs/av_stage4_pilot_results.md`에 있다. 아래는 당시 기록이다.

2026-11-09 확인: 로컬 vLLM 서버(`qwen3.6-35b-a3b`, 포트 8911)가 내려가 있고, A6000 4장 모두 다른
사용자의 프로세스가 약 47GB씩 쓰고 있어 서버(FP8 가중치 약 35GB)를 다시 올릴 수 없다. 다른 사용자의
작업은 건드리지 않았다. API 모델로 돌리려면 비용·외부 전송이 생기므로 사용자 결정이 필요하다.

실행 명령 (모델만 바꿔서):

```bash
conda activate agents
python scripts/run_math_pilot.py \
  --ids fin_econ_corporate_financial_analysis_0001 stats_ml_bias_variance_tradeoff_0024 \
  --planner-model <model> --text-model <model> --integrator-model <model> \
  --source-change --out-dir outputs/math_pilot_b5
```

**C4/C5 이후 (2026-11-11)**: 같은 명령이 dependency 검사(`must_reference`/`must_precede`, 인용 수리)도
두 arm에 똑같이 켜고 돌린다 (`--dependency-verifier on`이 기본값). arm 간 차이는 여전히 math trigger
하나다. B5만 보던 설정을 재현하려면 `--dependency-verifier off`를 붙인다.
`docs/av_stage4_c4_c5_dependency_wiring.md` §6 참고.

pilot이 답해야 할 것: 모델이 `math_claims`/placeholder 규약을 지키는가(선언 비율, 렌더 거부율과 사유),
그로 인한 추가 호출·토큰(`verifier_minus_no_trigger`), 실제 수리 성공률, 미해결 종류 분포, 자연 발생
공유 값 쌍의 유무, 실제 산출물 위의 source 변경 무효화·무관 artifact 보존.

## 6. pilot 결과로 정할 것

- 렌더 거부의 대부분이 `result_not_standalone`(특히 `\%`)이면 `\%`를 허용할지.
- 규약을 계속 못 지키는 블록은 지금 재시도 → ERROR 경로를 탄다 (B4 §8). 이것이 실제로 문서 생성을
  중단시키는 빈도가 의미 있으면, 일정 횟수 후 선언을 버리고 "미검증"으로 생성을 계속하는 완화를 넣을지.
- `verified`가 거의 항상 False라면(결함 #3의 결과), 요약에 "검증기 범위 안에서 완결"을 따로 둘지.

## 7. 회귀

- 신규 62개: 시나리오 34, pilot 하네스 10, 레지스트리 구조적 경계 18 (`3&`를 미확인 목록에서 뺀 것 포함).
  기존 B4 테스트 42개는 수정 없이 통과.
- 변이 검사: 구조적 경계 제거 → 17개 실패, scope 제외 제거 → 2개, `shared_value_not_checked` 제거 → 2개,
  `pre_repair` 필터 제거 → 1개.
- 전체: **1381 passed / 50 failed**. 실패 50개는 B4 커밋 시점에 저장한 실패 목록과 테스트 id 단위로 동일.
  `pyflakes` clean.
