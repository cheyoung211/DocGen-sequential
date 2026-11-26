# 순서 4 실제 모델 pilot 결과 (B5 + C5)

실행일: 2026-11-26. 코드: 브랜치 `additional_verifier`, `721ed02`(C4-C5) 위 + 이 문서와 같은 커밋의 하네스 수정(§5).
모델: 로컬 `qwen3.6-35b-a3b` (vLLM 0.19.1, GPU 0,1, tensor-parallel 2). planner·text·integrator 모두 같은 모델.
API 모델은 쓰지 않았다.

명령 (out-dir만 다르게 4번):

```bash
python scripts/run_math_pilot.py \
  --ids fin_econ_corporate_financial_analysis_0001 stats_ml_bias_variance_tradeoff_0024 \
  --planner-model qwen3.6-35b-a3b --text-model qwen3.6-35b-a3b --integrator-model qwen3.6-35b-a3b \
  --source-change --out-dir outputs/math_pilot_b5{,_r2,_r3,_r4}
```

규모: 4 라운드 × 샘플 2 × arm 2 = **16 실행**. dependency 검사는 두 arm 모두 켬 (기본값).
arm 간 차이는 math trigger 하나다. 셀당 4회뿐이라 arm 간 차이에는 샘플링 잡음이 그대로 섞여 있다.
산출물은 `outputs/`(git 미추적)에 있다. r1은 §5의 하네스 수정 전, r2는 첫 수정 후, r3·r4는 두 수정 후.

## 0. 요약

- **문서 생성 중단: 16회 중 4회.** 모두 금융 샘플이고(8회 중 4회), arm마다 2회씩이다. 원인은 모두 같다.
  모델이 `math_claims` placeholder 규약을 3 attempt × 3 iteration 동안 지키지 못했고, 노드가 ERROR가 되어
  LaTeX 통합 전에 멈췄다. 렌더 검사는 두 arm에 같으므로 **검증기가 아니라 선언 규약이 원인이다.**
- 렌더 거부율: verifier 51/62 (82%), no_trigger 28/33 (85%). 거부 사유의 대부분은 operand placeholder 누락이다.
  `\%` 같은 standalone 위반은 일부다 (§2).
- 선언된 claim: verifier arm 블록 117개 중 9개에 claim 17개. 판정은 PASS 16 / **FAIL 1** / UNKNOWN 0.
  FAIL 1건은 선언 오류(연산 오선택, 본문 값은 맞음)였다. 수리로 고쳐지지 않았고 오히려 블록을 나쁘게 만들었다 (§3).
- **PASS가 내용이 맞다는 뜻은 아니다.** 산술이 맞는 claim이 "분산이 높다"면서 `1.2 - 4.5 = -3.3`(음수 분산)을
  쓴 경우가 있었다 (§3).
- 공유 값: 모델이 스스로 만든 쌍이 PASS/FAIL로 판정된 적은 0번이다 (UNKNOWN 2: 기호만 있고 숫자 정의가 없음).
  source 변경 실험은 주입한 쌍으로 4번 수행했다. 4번 모두 이전 PASS가 무효화되었고, 무관한 artifact가
  보존되었고, 재검사가 FAIL을 냈다 (재검사 FAIL은 r2부터 측정, §4).
- dependency: `must_reference` 4건 모두 PASS. FAIL이 없어 **인용 수리는 실제 모델로 한 번도 돌지 않았다.**
  `must_precede`와 unmapped 의무는 이 샘플에 없다.
- 비용 (verifier − no_trigger, 8회씩 합): LLM 호출 111 vs 101, 토큰 448k vs 409k, 시간 748s vs 699s.
  잡음을 통제하지 않았다.
- **이 상태로 G(순서 5)로 넘어가면 안 된다.** 금융류 샘플의 절반이 생성 단계에서 멈춘다. §6의 결정이 먼저다.

## 1. 실행별

| 라운드 | 샘플 / arm | 상태 | claim (P/F/U) | 렌더 거부/시도 | 비고 |
|---|---|---|---|---|---|
| r1 | fin / verifier | **생성 중단** | 0 | 9/9 | |
| r1 | fin / no_trigger | **생성 중단** | 0 | 9/9 | `define`을 연산으로 선언 |
| r1 | stats / verifier | 성공 | 6 (6/0/0) | 6/9 | 음수 분산 예시 (§3) |
| r1 | stats / no_trigger | 성공 | 0 | 0/0 | |
| r2 | fin / verifier | 성공 | 0 | 6/6 | 모델이 선언을 포기해서 통과 |
| r2 | fin / no_trigger | 성공 | 5 | 8/11 | |
| r2 | stats / verifier | 컴파일 실패 | 3 (3/0/0) | 4/5 | §7: `aligned`가 math 환경 밖 |
| r2 | stats / no_trigger | 컴파일 실패 | 0 | 0/0 | 같은 원인 |
| r3 | fin / verifier | 성공 | 1 (0/**1**/0) | 12/15 | 수리 2회, 미해결 (§3) |
| r3 | fin / no_trigger | 성공 | 1 | 1/2 | |
| r3 | stats / verifier | 성공 | 0 | 0/0 | |
| r3 | stats / no_trigger | 성공 | 0 | 0/0 | |
| r4 | fin / verifier | **생성 중단** | 5 (5/0/0) | 12/15 | 다른 섹션에서 중단 |
| r4 | fin / no_trigger | **생성 중단** | 0 | 9/9 | |
| r4 | stats / verifier | 성공 | 2 (2/0/0) | 2/3 | |
| r4 | stats / no_trigger | 성공 | 3 | 1/2 | |

no_trigger arm에도 claim이 있다. 같은 프롬프트로 선언은 하지만 검사하지 않기 때문이다 (B5 §4의 설계).
16회 중 `math_verification_summary.verified=True`는 0회다. 모든 실행에 `must_reuse`류 의무가 있는데
(정의 재사용 같은 비숫자 의무), 그것이 `shared_value_not_checked`로 남기 때문이다 (B5 §2의 예상 그대로).

## 2. 선언 규약 — 거부 사유 (16회 합)

| 사유 | verifier | no_trigger |
|---|---|---|
| `operand_never_placed` | 178 | 104 |
| `result_never_placed` | 54 | 40 |
| `operand_index_out_of_range` | 13 | 0 |
| `unsupported_operation` | 0 | 12 |
| `result_not_standalone` | 9 | 6 |
| `undeclared_placeholder` | 6 | 0 |

(한 번의 렌더 시도에 사유가 여러 개 붙을 수 있으므로 위 합이 거부 횟수보다 크다.)

실제 실패 시도를 읽은 결과 (r1 금융 verifier, 9회 전부):

- 같은 숫자가 두 claim의 operand이면, 모델은 한쪽 placeholder(`[[calc:rev_diff#0]]`)만 쓰고 다른 claim의
  `#0`, `#1`은 두지 않는다. 규약은 claim마다 자기 operand를 따로 배치하라고 요구한다. 그래서 같은 수를 두 번
  써야 하는데, 모델은 그렇게 쓰지 않는다. 이 사유가 거부의 대부분이다.
- 결과를 `\times 100 = [[calc:p]] \text{ percent}`처럼 쓴다 → `result_not_standalone`.
- 연산 의미를 틀린다: `percentage([100, 120]) = 20`, `percentage([1000000, 1250000]) = 25`.
  프롬프트는 `percentage`를 a/b*100, `percentage_change`를 (new-old)/old*100으로 정의한다.
  렌더가 먼저 거부해서 검사까지 가지 못했을 뿐, 렌더를 통과했다면 FAIL이었을 claim이다.
- no_trigger arm에서 `define`을 연산으로 선언한 경우도 있다 (`unsupported_operation`).

B5 §6의 첫 질문("`\%` 허용 여부")에 대한 답: `result_not_standalone`은 거부 사유 422건 중 15건(약 4%)이라 주된 원인이 아니다.
`\%`를 허용해도 중단은 줄지 않는다.

## 3. 판정과 수리

**실제 FAIL 1건 (r3 금융 verifier, `revenue_growth_example`).** 모델은 "100 → 110, 성장률 10 percent"를
`percentage([100, 110]) = 10`으로 선언했다. 본문의 10%는 맞다. 틀린 것은 연산 선택이다 (`percentage_change`가 맞음).
검증기는 기대값 91(= 100/110×100)을 계산해 FAIL을 냈다. 이 판정 자체는 정의대로 맞다.

- 수리 2회 (`math_recompute` 힌트에는 "operation/operands가 틀렸으면 그것을 고쳐라"가 들어 있다).
  두 번 모두 모델은 같은 선언(`percentage`, 10)을 유지했다. 그래서 `math_fail`과 `repair_budget_exhausted`로 남았다.
- 수리할 때마다 블록 전체가 다시 생성되면서 블록이 나빠졌다. 원래 블록에는 PASS claim이 2개 더 있었다
  (`pp_change`, `rate_rel_change`). 최종 버전에서는 둘 다 사라졌고, "10 percent increase"는 "a $10$ increase"가 되었다.
  (`sections/sec_revenue_growth.pre_repair_{1,2}.blocks.json`과 최종 `blocks.json`을 비교하면 보인다.)
- `repairs_succeeded=2`는 "수리 호출이 유효한 블록을 돌려줬다"는 뜻이다. FAIL이 해소되었다는 뜻이 아니다
  (`math_runtime._apply_route`: `regenerate_blocks`가 None이 아니면 증가). 이 실행에서는 FAIL이 그대로 남았으므로,
  이 이름은 보고서를 읽는 사람을 오해하게 한다.

**PASS인데 내용이 틀린 사례 (r1 stats verifier, `worked_examples/example_case2`).**
"The variance is high, calculated as the difference between the optimal degree 3 model's variance and the
degree 10 model's variance, which is $1.2 - 4.5 = -3.3$." `difference([1.2, 4.5]) = -3.3`은 산술로는 PASS다.
그러나 분산이 음수이고, bias·variance 계산 방식 자체가 틀렸다. 세 예시 블록(`example_case1-3`)의 claim 6개가 모두 이런 식이다.
검증기는 선언된 산술만 확인하므로 이것은 의도한 범위 밖이다. 다만 G의 gold label에서 "검증기 PASS"를
"수치가 맞음"의 대용으로 쓰면 안 된다는 근거가 된다.

**선언되지 않은 계산.** r1 통계 샘플 두 arm의 최종 블록에서 `숫자 연산자 숫자` 꼴의 식을 모두 뽑아 확인했다.
위 예시 말고 따로 틀린 산술은 찾지 못했다. 이것은 한 샘플·한 라운드뿐이다. 나머지 실행의 점검표
(`pilot_report.md`의 spot-check)는 사람이 읽지 않았다.

## 4. source 변경 실험

| 라운드 | 대상 | 쌍 | 이전 PASS 무효화 | 무관 artifact 버전·live 판정 보존 | 무관 artifact CheckCall 추가 | 재검사 FAIL | baseline 재현 |
|---|---|---|---|---|---|---|---|
| r1 | stats | 주입 | ✓ | ✓ (24개) | 0 | (미측정) | ✓ |
| r2 | fin | 주입 | ✓ | ✓ (7개) | 0 | ✓ `Kpilot: 11.0 vs 10.0` | ✓ |
| r2 | stats | — | 실행 안 됨: 모델 쌍(UNKNOWN, 기호 `x`)을 골랐다가 포기 (§5 수정 1) | | | | |
| r3 | fin | 주입 | ✓ | ✓ (5개) | 0 | ✓ | ✓ |
| r3 | stats | — | 실행 안 됨: 첫 edge의 target에 paragraph가 없음 (§5 수정 2) | | | | |
| r4 | stats | 주입 (모델 쌍 1개는 UNKNOWN이라 건너뜀, 기록됨) | ✓ | ✓ (21개) | 0 | ✓ | ✓ |

모든 실행이 주입한 쌍이다. 모델이 스스로 만든 숫자 공유 값 쌍 중 PASS가 된 것이 하나도 없었기 때문이다.
따라서 "실제 산출물 위에서 무효화가 동작한다"는 확인했다. 그러나 "모델이 만든 공유 값 불일치를 잡는다"는
실제 모델로 한 번도 관찰하지 못했다. 재검사는 수리 없이(report-only) 했다.

## 5. 이번에 고친 것 (pilot 하네스만, 파이프라인 동작은 그대로)

1. **재검사 판정을 기록.** 수리를 끄면 재검사의 FAIL은 요약에 나오지 않고(B5 §3: `latest_version_unverified`)
   증거 로그에만 남는다. 그래서 실험의 핵심 주장인 "바뀐 값을 잡았다"를 보고서가 측정하지 못했다.
   `reverification.obligation_rechecks`(판정·버전·detail)와 `mismatch_detected`를 추가했다.
2. **모델 쌍 선택 조건.** `inject=auto`가 live verdict가 있는 모델 쌍이면 아무것이나 골랐다. 그 판정이
   UNKNOWN이거나 source 값을 편집할 수 없으면 주입으로 넘어가지 않고 "not exercised"로 끝났다 (r2 stats).
   이제 live PASS가 있고 편집 가능한 `symbol = number`가 있는 쌍만 고른다. 건너뛴 쌍과 이유는
   `natural_pairs_skipped`에 남긴다.
3. **주입 edge 선택.** 첫 read edge 하나만 보고 포기했다 (r3 stats: target이 case_study 블록뿐이었음).
   게다가 source 쪽 추가가 성공한 뒤 target 쪽 추가가 실패하면, source에만 문장이 들어간 채로 남았다.
   이제 모든 edge와 순서쌍 중 양쪽 모두에 paragraph가 있는 첫 쌍을 고르고, 양쪽을 확인한 다음에만 쓴다.

테스트 (`test/test_math_pilot.py`, 10 → 12개): 수정 1은 기존 주입 테스트에 assertion을 추가했다.
수정 2는 target을 FAIL로 만든 모델 쌍이 주입으로 넘어가는지 본다. 수정 3은 target에 paragraph가 없는 edge를
건너뛰는지, 그리고 그 파일을 건드리지 않는지 본다. 변이 검사: 세 수정을 각각 되돌리면 해당 테스트가 실패한다.
전체: 1403 passed / 50 failed. 실패 50개는 B5 이후 목록과 테스트 id 단위로 같다. `pyflakes` clean.

## 6. 정해야 할 것 (G 전에)

> **2026-11-26 결정됨**: 1 선언 포기 후 계속, 2 placeholder 공유 허용, 3 claim 단위 수리, 4 해결 여부로 성공 측정,
> 6(인용 FAIL 샘플)은 보류. 구현과 재측정은 `docs/av_stage4_pilot_decisions.md`.

1. **선언 규약 실패가 문서를 중단시키는 문제** (B5 §6의 둘째 질문 — 답: 빈도가 의미 있다. 16회 중 4회, 금융 8회 중 4회).
   선택지: (a) 블록이 N번 렌더 거부되면 그 블록의 `math_claims`를 버리고 "미검증"으로 기록한 뒤 생성을 계속한다.
   (b) operand 배치 규칙을 완화한다 (아래 2). (c) 그대로 둔다.
   (a)는 r2 금융 verifier에서 모델이 스스로 한 것(선언 포기)을 파이프라인이 명시적으로 하게 만드는 것이다.
   그 경우 "검증된 계산 0개"가 보고서에 드러나야 한다.
2. **operand 배치 규칙.** 거부의 대부분은 "같은 숫자를 claim마다 따로 배치해야 한다"는 요구에서 나온다.
   같은 값의 operand placeholder 하나가 여러 claim에 쓰이도록 허용할지 정해야 한다. 허용하면 "페이지에 보이는
   operand가 선언과 다를 수 없다"는 성질이 유지되는지 따로 확인해야 한다.
3. **연산 오선택 FAIL의 수리.** 본문이 맞고 선언된 연산이 틀린 FAIL을 블록 전체 재생성으로 수리하면, 고쳐지지
   않으면서 같은 블록의 PASS claim과 문장을 잃는다 (§3). 선택지: 수리 피드백에 "결과를 바꾸지 말고 연산만 바꿀
   후보"(예: `percentage_change`이면 10)를 넣는다 / claim 단위로만 고친다 / FAIL 보고만 한다.
4. **`repairs_succeeded`의 의미.** 지금은 "재생성 완료" 횟수다. "FAIL 해소" 횟수를 따로 두거나 이름을 바꿀지.
5. **`verified`.** 16회 중 0회 True다 (B5 §6의 셋째 질문 — 답: 거의 항상 False가 맞다).
   요약에 "검증기 범위 안에서 완결"을 따로 둘지.
6. **dependency 검사의 실제 효과는 아직 모른다.** FAIL 0건이라 인용 수리가 실제 모델로 돈 적이 없다.
   샘플을 늘릴지(dev 12개 중 `must_reference`가 더 많은 것), 아니면 B5처럼 주입 실험을 추가할지.

## 7. 이 revision과 무관한 기존 문제

- r2 stats 두 arm: equation 블록 내용이 `\begin{aligned}...\end{aligned}`였는데, 이것이 math 환경 없이 그대로
  출력되어 `amsmath Error: \begin{aligned} allowed only in math mode`가 났다 (`sections/derivation.tex`).
  compile repair도 복구하지 못했다. 고치지 않았다.
- planner가 `comparison` kind에 `tabularx` component를 고르는 오류는 첫 attempt에서 자주 나고, 재시도로 해결된다.
