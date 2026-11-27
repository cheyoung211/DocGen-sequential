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
| 작성 | LLM (TextAgent, 작성 프롬프트) | 본문을 평소처럼 쓴다. placeholder도 `math_claims`도 없다. 숫자 표기 규칙 3개만 따른다(§2). |
| 추출 | LLM (같은 모델, 별도 호출) | 섹션에서 새로 쓰인 블록 중 숫자가 있는 블록을 한 번에 받는다. 블록마다 claim 목록과 `annotated_content`를 돌려준다. `annotated_content`는 원문에서 계산에 쓰인 숫자만 placeholder로 바꾼 것이다. |
| 수용 | 결정론적 코드 (`accept_extracted_calculations`) | (1) `annotated_content`가 원문에서 숫자만 placeholder로 바꾼 것인지 정렬해 확인한다. 다른 글자가 하나라도 다르면 그 블록은 전부 거부한다. (2) claim을 하나씩 넣어 렌더한 결과가 **원문과 정확히 같을 때만** 받는다. 나머지 placeholder는 원래 숫자로 되돌려 둔다. 받은 claim의 anchor는 원문의 숫자 위치이고, 선언값은 그 숫자 자체다. |
| 판정 | 결정론적 (기존 그대로) | 재계산, anchor 검사, PASS/FAIL. |
| 수리 | LLM (기존 그대로) | claim 단위 수리(`patch_claim`)와 결과 변경 거부(1(b)). |

**본문은 추출 단계에서 한 글자도 바뀌지 않는다.** 렌더 규칙(결과는 독립 숫자, operand는 모두 배치 또는 공유)은
기존 것을 그대로 쓴다. 정렬 단계에서 placeholder 아래 원문에 허용하는 것은 `-?\d+(\.\d+)?` 하나다. 이것은 본문에서
숫자를 찾아 해석하는 규칙이 아니다. LLM이 표시한 자리에 숫자가 있는지만 확인하고, 맞지 않으면 거부한다.

### 1.1 재시도와 실패

- 추출은 최대 2회 시도한다. 거부된 블록만 사유를 붙여 다시 묻는다. 블록마다 받아들인 claim이 가장 많은 시도를 쓴다.
- 끝내 거부된 claim은 `metadata["math_claims_dropped"]`(사유는 `extraction:`으로 시작)에 남는다. 요약에서는 미해결
  `math_claims_dropped`로 나온다. 2026-11-26 결정 1의 "선언을 버리고 계속 생성"과 같은 취급이다.
- 추출 호출이 끝내 쓸 수 있는 답을 주지 못한 블록은 `math_extraction.status = "failed"`가 되고, 요약에서
  `math_extraction_failed`로 나온다. "계산이 없는 블록"으로 읽히지 않는다.
- 숫자가 없는 블록은 추출을 호출하지 않는다.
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
2. 계산된 백분율은 "25 percent"로 쓴다. "25\%"는 쓰지 않는다.
3. 계산된 숫자를 쓰면 그 계산의 입력 숫자도 같은 블록에 보인다.

1·2는 수용 규칙의 한계 때문이다. 천 단위 구분자가 있는 숫자와, 바로 뒤에 `\%`가 붙은 결과는 받을 수 없다.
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
- provenance: 추출 시도마다 블록별로 `phase="extraction"` 기록을 남긴다(원문, 받은 claim, 거부 사유).
  pilot 하네스는 이것을 렌더 시도와 따로 센다: `extraction_passes`, `extraction_passes_clean`,
  `extraction_rejected_claims`, `extraction_rejection_reasons`, `blocks_extraction_failed`.

## 4. 알려진 한계

- **추출 agent가 놓친 계산은 아무도 모른다.** 작성 agent가 선언하지 않던 때와 같은 문제지만, 이제 recall의 핵심이다.
  평가(G)에서 사람이 표시한 계산과 비교해 재야 한다.
- 천 단위 구분자와 결과 뒤 `\%`는 받지 못한다. 작성 규칙으로만 줄인다.
- LLM 호출이 섹션마다 1~2회 늘어난다.

## 5. 테스트

- `test/test_calc_extraction.py` (18개)
  - 수용 함수 8개
  - TextAgent 연결 8개: 프롬프트 분리, 재시도, 나쁜 재시도가 좋은 답을 덮지 않음, 거부 claim 보고, 추출 실패,
    숫자 없는 블록, 작성 agent의 claim 무시, 알 수 없는 모드
  - runtime 경로 2개: 본문 산술 오류 → FAIL → claim 수리 → PASS, 재생성 블록만 다시 추출
  - 첫 작성 본문은 inline 규약에서 6번 거부된 실제 pilot 블록(`math_pilot_d_r4` no_trigger
    `rg_hypothetical_example`)을 extract 모드 숫자 표기로만 바꾼 것이다.
- `test_run_full_pipeline_additional_verifier_metadata.py` (+3): 모드별 hash, run 기록, CLI 기본값.
- 변이 검사 8개 모두 잡힌다: 정확 재현 검사, 정렬 검사, 원래 숫자 되돌리기, 새 블록만 추출, 추출 호출, 실패 보고,
  최선 시도 선택, 작성 claim 무시. "최선 시도 선택"은 처음에 잡히지 않아서 테스트를 추가했다.
- 실제 Qwen pilot: §6.

## 6. 실제 Qwen pilot

(이 문서와 같은 날짜의 뒤 커밋에서 채운다.)
