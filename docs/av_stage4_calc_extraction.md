# 작성과 선언의 분리 (계산 추출 단계)

날짜: 2026-11-27. 사용자 결정: "작성과 선언을 분리하는 방식은 좋습니다. 진행하세요."
앞 문서: `docs/av_stage4_decisions_2026_11_27.md`, `docs/av_stage4_pilot_decisions.md`.

## 0. 왜

재측정 16회(`math_pilot_d_r*`)에서 작성 agent가 계산 선언 규약을 지키지 못했다.

- 렌더 시도 63회 중 49회가 거부되었다.
  - placeholder를 하나도 쓰지 않음: 20회
  - 일부 placeholder만 씀(대부분 operand): 25회
  - 지원하지 않는 연산(`define`): 4회
- 마지막 attempt에서 선언을 포기한 claim은 39개다. 그중 실제로 규약을 어긴 것은 18개이고, 21개는 같은 블록이라서
  함께 버려졌다.

원인은 한 번의 호출에서 본문을 쓰면서 동시에 placeholder 규약까지 지켜야 한다는 점이다.

## 1. 설계

| 단계 | 누가 | 하는 일 |
|---|---|---|
| 작성 | LLM (TextAgent, 작성 프롬프트) | 본문을 평소처럼 쓴다. placeholder도 `math_claims`도 없다. 숫자 표기 규칙(§2)만 따른다. |
| 후보 번호 | 결정론적 (`number_candidates`) | 블록의 숫자 리터럴마다 `n1, n2, …` 번호를 붙인다. 후보를 나열하는 것뿐이고, 어떤 숫자가 계산인지는 정하지 않는다. 천 단위 구분자가 있는 숫자나 단어·점·쉼표에 붙은 숫자는 후보가 아니다. |
| 추출 | LLM (같은 모델, 별도 호출) | 섹션에서 새로 쓰인 블록 중 후보가 있는 블록을 한 번에 받는다. 본문은 `[n3=1000000]`처럼 번호가 붙은 채로 보인다. 계산마다 연산, operand 번호(순서대로), 결과 번호만 JSON으로 답한다. **본문은 베끼지도 쓰지도 않는다.** |
| 수용 | 결정론적 (`accept_indexed_calculations`) | claim을 본문의 리터럴로 직접 만든다. operand와 결과는 그 리터럴의 값이고, `decimals`는 결과가 쓰인 소수 자릿수, anchor는 리터럴의 위치다. 그다음 기존 검사를 통과해야 받는다(지원 연산·인자 수, operand 리터럴이 검사기의 표기와 같음, `verify_declared_anchors`). |
| 판정 | 결정론적 (기존 그대로) | 재계산, anchor 검사, PASS/FAIL. |
| 수리 | LLM (기존 그대로) | claim 단위 수리(`patch_claim`)와 결과 변경 거부(1(b)). |

선언값이 본문과 다를 수 없고, 추출 단계에서 본문은 바뀌지 않는다.

**처음 구현(커밋 `0d19bd1`)은 다른 방식이었다.** 추출 agent가 본문을 그대로 베끼면서 숫자 자리에 placeholder를 넣고,
코드가 "다시 채우면 원문과 정확히 같은지"를 확인했다. 실제 pilot 1라운드(`outputs/math_pilot_e_r1`)에서 받아들인
claim은 **0개**였다(거부 110건).
- 86건: 모델이 JSON 문자열 안에서 줄바꿈을 두 글자 `\n`으로 썼다. LaTeX의 `\nabla` 등과 구분되지 않아 되돌릴 수 없다.
- 12건: placeholder가 `$`까지 덮었다.
- 나머지: 본문의 placeholder 이름(`revenue#0`)과 선언한 claim 이름이 서로 달랐다.

구분자 형식으로 바꿔 같은 블록을 다시 넣어 보았다. 받아들인 claim은 16개가 되었다. 그래도 placeholder 이름 불일치와
천 단위 쉼표 때문에 거부가 많았다. 결국 "모델이 본문을 다시 쓰는" 단계를 없앤 것이 지금의 번호 방식이다.

### 1.1 재시도와 실패

- 추출은 최대 2회 시도한다. 거부된 claim이 있거나 답이 없는 블록만 사유를 붙여 다시 묻는다. 블록마다 받아들인 claim이
  가장 많은 시도를 쓴다.
- 끝내 거부된 claim은 `metadata["math_claims_dropped"]`(사유는 `extraction:`으로 시작, claim은 모델이 답한 그대로)에 남는다. 요약에서는 미해결
  `math_claims_dropped`로 나온다. 2026-11-26 결정 1의 "선언을 버리고 계속 생성"과 같은 취급이다.
- 추출 호출이 끝내 쓸 수 있는 답을 주지 못한 블록은 `math_extraction.status = "failed"`가 되고, 요약에서
  `math_extraction_failed`로 나온다. "계산이 없는 블록"으로 읽히지 않는다.
- 후보 숫자가 없는 블록은 추출을 호출하지 않는다.
- 기존 claim 선언 포기는 작성 쪽 장치였다. 이 모드에서는 작성 agent가 선언하지 않으므로 쓰이지 않는다.

### 1.2 수리와의 관계

- 계산 FAIL은 지금처럼 claim 단위로 수리한다. FAIL에는 두 경우가 있다.
  - 본문 산술이 틀린 경우: 결과 숫자를 고친다. 다른 연산으로 원래 결과가 재현되면 거부된다(1(b)).
  - 추출이 연산을 잘못 고른 경우: 연산을 고친다.
  두 경우 모두 같은 경로로 처리된다.
- 블록 재생성(인용 수리 등)으로 다시 쓰인 블록은 그 블록만 다시 추출한다. 디스크에서 그대로 가져온 블록은
  다시 추출하지 않는다.

### 1.3 두 arm

추출은 생성 단계이므로 verifier arm과 no_trigger arm 모두에서 똑같이 돈다. arm 간 차이는 지금처럼 math trigger 하나다.

## 2. 작성 프롬프트 변경 (extract 모드)

`<Calculations>` 절과 출력 schema의 `math_claims`를 빼고 `<Numbers>` 절을 넣었다.
1. 숫자는 천 단위 구분자 없이 쓴다(1250000). 지수 표기도 쓰지 않는다.
2. 계산된 백분율은 "25 percent"로 쓴다. "25\%"는 쓰지 않는다. 수식 안에서는 숫자로 끝내고 percent는 수식 밖에
   쓴다(`$0.25 \times 100 = 25$ percent`). `= 25 \text{ percent}$`처럼 쓰지 않는다.
3. 계산된 숫자를 쓰면 그 계산의 입력 숫자도 같은 블록에 보인다.

1·2는 수용 규칙의 한계 때문이다. 천 단위 구분자가 있는 숫자는 후보가 아니다. 결과 바로 뒤에 `\%`나 LaTeX 명령
(공백 뒤 `\text` 포함)이 오면 기존 terminator 규칙상 독립된 숫자가 아니다. 이 규칙은 넓히지 않았다(round 4에서 정한 것).
3은 재계산할 입력이 본문에 있어야 하기 때문이다. 이 규칙을 어겨도 블록이 거부되지는 않는다. 그 숫자의 계산이
선언되지 않을 뿐이다. 그래서 검증 적용 범위(coverage)가 줄어든다.

`<Shared values>`(기호 값의 define/use 선언)는 placeholder를 쓰지 않으므로 작성 agent에 그대로 남겼다.

## 3. 구성과 기록

- `TextAgent(calc_declaration_mode="inline" | "extract")`. 클래스 기본값은 `inline`이다. 기존 테스트와 B5 이전
  재현을 위해서다.
- `DocGenPipeline`과 두 CLI(`run_full_pipeline.py`, `run_math_pilot.py`)의 기본값은 `extract`다.
  옵션은 `--calc-declaration-mode`.
- run 기록: `AdditionalVerifierRunMetadata.calc_declaration_mode`.
  `text_agent_prompt_hash`는 extract 모드에서 작성 프롬프트 + 추출 system prompt + 추출 user prompt 틀을 hash한다.
- provenance: 추출 시도마다 블록별로 `phase="extraction"` 기록을 남긴다(원문, 받은 claim, 거부 사유). 실패한 호출은
  원응답까지 `failed_attempt`로 남긴다.
  pilot 하네스는 이것을 렌더 시도와 따로 센다: `extraction_passes`, `extraction_passes_clean`,
  `extraction_rejected_claims`, `extraction_rejection_reasons`, `blocks_extraction_failed`.

## 4. 알려진 한계

- **추출 agent가 놓친 계산은 아무도 모른다.** 작성 agent가 선언하지 않던 때와 같은 문제지만, 이제 recall의 핵심이다.
  평가(G)에서 사람이 표시한 계산과 비교해 재야 한다.
- 천 단위 구분자, 결과 뒤 `\%`·`\text{…}`, 검사기 표기와 다른 operand(`0.40`, `0.00`)는 받지 못한다. 작성 규칙으로만 줄인다.
- 추출 agent가 operand 순서를 틀리거나 다른 숫자를 고르면, 그 claim은 FAIL이 된다. 본문은 맞는데도 그렇다.
  그러면 claim 수리가 연산·순서를 바로잡을 수 있다. 다만 수리가 본문 숫자를 바꾸는 쪽을 택할 위험은 1(b)로만 막는다.
- LLM 호출이 섹션마다 1~2회 늘어난다.

## 5. 테스트

- `test/test_calc_extraction.py` (18개). 번호 방식으로 다시 썼다.
  - 후보·수용 7개: 리터럴로 claim 만들기, 공유 operand, 본문 산술 오류는 받음, 소수 자릿수, 쉼표 숫자 제외, 번호 표시,
    거부 사유 6종, 형식이 깨진 답
  - TextAgent 연결 9개: 프롬프트 분리, 재시도, 나쁜 재시도가 좋은 답을 덮지 않음, 거부 claim 보고, 추출 실패, 계산 없음,
    숫자 없는 블록, 작성 agent의 claim 무시, 알 수 없는 모드
  - runtime 경로 2개: 본문 산술 오류 → FAIL → claim 수리 → PASS, 재생성 블록만 다시 추출
  - 첫 작성 본문은 inline 규약에서 6번 거부된 실제 pilot 블록(`math_pilot_d_r4` no_trigger
    `rg_hypothetical_example`)을 extract 모드 숫자 표기로만 바꾼 것이다.
- `test_run_full_pipeline_additional_verifier_metadata.py` (+3): 모드별 hash, run 기록, CLI 기본값.
- 변이 검사 (번호 방식) 8개 모두 잡힌다: anchor 검사, operand 표기 검사, 결과=operand 거부, 소수 자릿수, 후보 경계,
  새 블록만 추출, 최선 시도 선택, 실패 보고.

## 6. 실제 Qwen pilot (번호 방식, 코드 `04fa933`)

같은 명령, 같은 샘플 2개 × arm 2개 × 4라운드 = 16회. 산출물 `outputs/math_pilot_f_r{1..4}`.
비교 대상은 inline 방식 재측정 `outputs/math_pilot_d_r*`(코드 `15115ac`)이다. 셀당 4회뿐이라 샘플링 잡음이 크다.

| 항목 | inline (`d`) | extract (`f`) |
|---|---|---|
| 완료 (verifier / no_trigger) | 6/8 / 7/8 | **8/8** / 5/8 |
| 판정까지 간 claim (verifier) | 19 (PASS 17, FAIL 2) | **38 (PASS 32, FAIL 6)** |
| claim 수 (no_trigger) | 17 | 40 |
| 계산 claim에 묶인 숫자 / 독립 숫자 (verifier) | 53/205 (26%) | 69/203 (34%) |
| 같은 지표 (no_trigger) | 45/200 (22%) | 81/212 (38%) |
| 버린 claim (verifier / no_trigger) | 17 / 22 | 88 / 78 (§6.2) |
| 계산 수리 applied / succeeded | 3 / 2 | 9 / 9 (§6.1) |
| LLM 호출, 토큰 (verifier) | 103, 407k | 165, 390k |
| source 변경 실험 수행 / 예전 PASS 무효화 | 8/8 / 8 | 8/8 / 8 |
| `verified=True` | 0 | 0 |

추출 거부 사유(두 arm 합): 없는 번호 112, 결과가 독립 숫자가 아님 97, 결과가 operand와 같음 45, operand 표기 12.

no_trigger의 미완료 3회는 원인이 서로 다르다. 셋 다 추출과는 무관하다.
- r3 금융: 작성 agent가 달러 금액을 `$0.30`처럼 이스케이프 없이 썼다(컴파일 실패).
- r4 금융: 표 블록이 3회 연속 빈 내용이었다.
- r4 통계: equation 블록에 `aligned` 뒤로 설명 문단까지 들어갔다. 3.3의 assembler 수정 이후로는 이것이 조립 단계 오류
  (수리 없음)로 끝난다. 그래서 같은 검사를 작성 단계로 옮겼다(§7).

### 6.1 claim 수리가 맞는 본문을 망가뜨렸다 — 결정 (a)로 처리 (`av_stage4_decisions_2026_11_27.md` §5.2)

본문 숫자를 바꾼 수리 7건이 **모두** 맞는 본문을 틀리게 만들었다. 모두 `repairs_succeeded`로 세어졌다.
- "increase from 50 to 55" → "50 to 60"
- `\times 100 \approx 37.27` → `4100.00`
- `$100 - 60 = 40` → `$40 - 60`
- "in Year 2" → "in Year 1100000"
- `\frac{18-20}{20} = -0.10` → `-10.00`

FAIL을 하나씩 보면 대부분 추출 agent의 오독이다. 연산 오선택(×100인데 `ratio`), 엉뚱한 숫자를 operand로 고름
("Year 2"의 2), operand 순서 오류 같은 것들이다. 확인한 것 중 본문 산술이 실제로 틀린 FAIL은 없었다.

inline 방식에서는 선언한 쪽과 본문을 쓴 쪽이 같은 agent였다. 그래서 claim 수리가 본문 숫자를 고치는 것이 곧
"자기 숫자를 고치는 것"이었다. extract 방식에서는 FAIL이 "추출이 틀렸다"일 가능성이 더 높다. 그런데 claim 수리가
그 오독에 맞춰 본문을 고친다. 1(b)는 결과 숫자 변경만, 그것도 다른 연산이 재현할 때만 막는다. operand 숫자를 바꾸는
수리는 막지 못한다.

### 6.2 "버린 claim"이 늘어난 이유

extract 방식에서 버린 claim은 "추출 agent가 이름은 댔지만 받아들이지 못한 계산"이다. 크게 두 부류다.
- 통계 샘플의 기호 유도식이 많다. 모델이 `\sigma`, `f(x) - \hat{f}(x)` 같은 식을 번호 대신 operand로 냈다.
  수치 검사 대상이 아니므로 거부가 맞다. 그런데 이것도 미해결로 집계되어 수치를 부풀린다.
- 나머지는 결과 선택 오류다. 지수의 2나 operand를 결과로 골랐다.

### 6.3 발견한 버그 (pilot 뒤 수정)

- **후보 정규식의 되돌아가기 버그.** `$400,000`에서 쉼표 그룹 때문에 숫자가 빠져야 하는데, 정규식이 되돌아가며
  `40`을 후보로 냈다. 수리가 그것을 고쳐 본문이 `$4000000,000`이 되었다. 오른쪽 조건에 "숫자가 뒤따르지 않음"을
  더해 고쳤다(회귀 테스트 포함). **이 pilot의 수치는 수정 전 코드로 잰 것이다.**
- **블록 id와 섹션 id 충돌 (기존 결함, 고치지 않음).** r3 no_trigger 금융에서 planner가 섹션 `gross_margin_analysis`
  안의 블록에 같은 id를 붙였다. 섹션과 블록이 저장소의 같은 id 공간을 써서 그 섹션의 검증이 실행되지 못했다
  (`check_not_executed`로 기록됨).

## 7. pilot 뒤 수정

- 후보 정규식 (§6.3).
- equation 블록 본문 검사를 작성 단계로 옮겼다. `latex_assembler.equation_body_problem`을 assembler와
  TextAgent(`equation_shape`)가 함께 쓴다. 수식 본문 밖에 `$`가 남으면 생성 중에 거부되고, 작성 agent가 사유를 받아
  다시 쓴다.
- §6.1: 사용자 결정 (a). 분리 방식에서 계산 FAIL 수리는 재선언만 하고, 본문은 바꾸지 않는다.
- 블록 id·섹션 id 충돌(§6.3): 사용자 결정에 따라 `sec_`/`blo_` 접두어로 구분한다.

## 8. 확인 pilot (결정 (a)·`align`·`sec_`/`blo_` 반영, 코드 `1be24ba`)

같은 조건으로 16회. 산출물 `outputs/math_pilot_g_r{1..4}`.

| 항목 | `f` (수리가 본문 수정) | `g` (재선언만) |
|---|---|---|
| 완료 (verifier / no_trigger) | 8/8 / 5/8 | 7/8 / **8/8** |
| 판정 claim (verifier) | 38 (PASS 32, FAIL 6) | 35 (PASS 22, FAIL 13) |
| 수리가 본문을 바꾼 횟수 | 7 (모두 맞는 본문을 망가뜨림) | **0** |
| 재선언: 받아들임 / 거부 / "본문 오류" 확인 | — | 2 / 12 / 12 |
| equation 블록 환경 | — | `align` 15, `equation` 4, `aligned` 0 |
| id 충돌 경고 | 1회 | 0 |

- 미완료 1회(r1 verifier 금융): 작성 agent가 문장 속 달러 금액을 `$0.40`처럼 이스케이프 없이 썼다. `f` r3에 이어
  두 번째이고, 두 번 모두 컴파일 수리로 고쳐지지 않았다. 이번 변경과는 무관하다.
- **본문 보호는 동작한다.** 그러나 오독 문제 자체는 반복된다. 남은 FAIL 13건을 보면 모두 추출 agent의 오독이다.
  "본문 산술이 틀렸다"고 확인한 경우도 실제로는 본문이 맞다.
  - 첨자 `Revenue_{t-1}`의 1, "Year 1"의 1을 operand로 집었다.
  - `20 percent increase ($\frac{120-100}{100} \times 100$)`를 `difference(120, 100) = 100`으로 읽었다.
  - "40에서 35로 12.5 percent 하락"은 본문이 맞다. 다만 `percentage_change`의 부호(-12.5)와 표기(12.5)가 다르다.
  - 같은 계산을 그대로 다시 답해 거부된 경우가 12번 있었다.
  그래서 FAIL은 이제 미해결로 남고, 그만큼 검증기의 정밀도(FAIL이 진짜 오류인 비율)가 낮다.
- 가능한 개선(미착수, 결정 필요):
  - 후보에서 첨자·위첨자 안의 숫자(`_{t-1}`, `^2`)와 "Year N" 같은 표기를 빼기 — 후보 찾기 규칙을 좁히는 것이다.
  - 부호만 다른 경우(하락을 양수로 쓴 것)를 FAIL 대신 UNKNOWN으로 두기.
  - 재선언 프롬프트에 흔한 오독 사례를 넣기.

## 9. 프롬프트 보강 뒤 pilot (금액은 단어로, 오독 사례; 코드 `9ca2aef`)

같은 조건으로 16회. 산출물 `outputs/math_pilot_h_r{1..4}`.

| 항목 (verifier arm) | `g` | `h` |
|---|---|---|
| 완료 | 7/8 | 7/8 |
| 판정 claim | 35 (PASS 22, **FAIL 13**) | **46 (PASS 43, FAIL 3)** |
| 계산에 묶인 숫자 / 독립 숫자 | 60/237 (25%) | **106/217 (49%)** |
| 버린 claim | 76 | 33 |
| 추출 거부 claim | 141 | 44 |
| 수리가 본문을 바꾼 횟수 | 0 | 0 |
| 재선언: 받아들임 / 거부 / "본문 오류" 확인 | 2 / 12 / 12 | 1 / 0 / 8 |
| LLM 호출, 토큰 | 190, 417k | 150, 408k |

no_trigger arm: 완료 8/8, claim 35, 버린 claim 105 → 29.

- **금액:** 본문에서 "dollars"가 61번 쓰였고, `\$`는 0번이었다. 달러 기호로 인한 컴파일 실패는 없었다.
  천 단위 쉼표는 여전히 35번 나온다. 작성 agent가 규칙을 다 지키지는 않는다. 그런 숫자는 후보가 아니어서
  검증 범위에서 빠진다.
- **오독:** FAIL이 13 → 3으로 줄었다. 남은 것도 오독이다.
  - operand 순서: 5에서 7로 오른 것을 `difference([5, 7])`로 선언했다.
  - 한 연산으로 표현되지 않는 식을 선언했다: `(1200000-1000000)/1000000 = 0.20`.
  - 기호 유도식 속의 0을 선언했다.
  추출 agent는 이 경우들에도 "본문 오류"라고 답했다(라운드에 걸쳐 8회). 본문은 바뀌지 않았다.
- **미완료 1회(r4 verifier 금융):** 표 블록이 3회 연속 빈 내용이었다(`blo_terminology_table`). `f` r4에 이어
  두 번째로 같은 원인이다. 작성 단계의 문제이고 추출과는 무관하다.
