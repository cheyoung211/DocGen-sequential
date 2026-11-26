# 순서 4 pilot 후속: 사용자 결정 4건 구현과 재측정

날짜: 2026-11-26. 앞 문서: `docs/av_stage4_pilot_results.md` (§6에서 결정을 요청한 항목).
코드: `15115ac`(결정 1-4) + 이 문서와 같은 커밋(§3의 operand 순서 교체 수정).

## 0. 사용자 결정

1. 선언 규약을 끝내 못 지키는 블록은 **선언을 버리고 생성을 계속**한다.
2. **placeholder 하나를 여러 claim이 같이 써도 된다.**
3. 계산 FAIL은 **claim 단위로 수리**한다.
4. `repairs_succeeded`는 **그 문제가 실제로 해결되었는지**로 센다.
5. 인용 검사 FAIL 사례를 위한 샘플 추가 — **나중으로 미룸** (이번에 하지 않음).

## 1. 구현

| 결정 | 위치 | 동작 |
|---|---|---|
| 1 | `TextAgent._validate_blocks_against_layout(drop_unrenderable_claims=)`, `math_declarations.drop_declarations` | **처음 작성할 때 마지막 attempt**에서만 동작. 렌더가 실패한 블록의 placeholder를 선언된 숫자로 채우고 `math_claims`를 비운다. 버린 claim과 사유를 `metadata["math_claims_dropped"]`에 남긴다. 요약에 `blocks_with_dropped_claims`, `claims_dropped`, 미해결 `math_claims_dropped`가 나오므로 `verified`는 False다. 블록의 다른 오류(금지 환경 등)는 면제하지 않는다. 선언되지 않은 claim을 가리키는 placeholder나 범위 밖 index처럼 채울 숫자가 없으면 버릴 수도 없어서 기존처럼 실패한다. **수리 중의 재생성(`regenerate_blocks`)에서는 버리지 않는다.** 버리면 수리해야 할 claim이 사라지는 것으로 FAIL이 "해결"되기 때문이다. |
| 2 | `render_declared_calculations` (규칙 버전 3), 프롬프트 `<Calculations>` | 같은 블록의 다른 placeholder가 operand의 렌더 문자열과 **정확히 같은** 문자열로 렌더되면, 그 operand는 배치된 것으로 보고 그 위치에 anchor를 둔다. 숫자 값만 같은 것은 안 된다(`20.0`과 `20`은 다름). result는 공유하지 않는다. 공유 위치는 두 claim 모두의 anchor가 되고, `verify_declared_anchors`가 각 claim 기준으로 다시 확인한다. |
| 3 | `TextAgent.repair_claim`, `math_declarations.patch_claim`, `math_runtime._apply_route` | `math_recompute` FAIL은 블록을 다시 생성하지 않는다. 모델은 블록 본문, 그 claim의 숫자 위치(`<<…>>`로 표시), 검증기 메시지, 연산 정의를 보고 **claim JSON 하나만** 돌려준다. `patch_claim`이 그 claim의 anchor 위치 숫자만 다시 쓰고 다른 claim의 anchor는 길이 차이만큼 옮긴다. 거부하는 경우: operand 수가 다름, 다른 claim과 공유한 위치의 숫자가 바뀜, 제안이 원래 claim과 동일, 결과가 standalone 숫자가 아님. 거부 사유는 다음 attempt에 그대로 전달된다(최대 2회). 공유 값 불일치(`math_inconsistent_value`)와 인용 누락 같은 나머지 경로는 지금처럼 블록 재생성이다. |
| 4 | `math_runtime._repairs_succeeded`, 요약 필드 | 수리마다 (계열, 판정 대상 artifact, constraint, 증거 로그 위치)를 기록한다. 그 뒤 **같은 constraint에 대한 첫 판정이 PASS일 때만** 성공으로 센다. 기존 의미("새 버전이 만들어졌다")는 `repairs_applied`로 따로 남긴다. math와 dependency 두 요약 모두 같다. |

pilot 하네스(`scripts/run_math_pilot.py`)도 새 기록 단계(`generation_claims_dropped`, `claim_repair`)를 렌더 시도로 세지 않고,
`blocks_with_dropped_claims`·`claims_dropped`·`claim_repair_accepted/refused`·`repairs_applied`를 따로 센다.

TextAgent의 `SYSTEM_PROMPT`가 바뀌었다 (hash `ae6c629aa19c5c6e` → `2c821cd9c93dee46`).

## 2. 테스트

- 새 파일 `test/test_pilot_decisions.py` (17개). pilot에서 본 사례를 재현하는 것은 docstring에 출처를 적었다.
  - 결정 1: 마지막 attempt에서만 버림, 버린 claim이 요약에 미해결로 나옴, 채울 숫자가 없는 placeholder는 여전히 실패,
    다른 오류는 면제 안 됨, 인용 수리 재생성에서는 버리지 않음.
  - 결정 2: 공유 operand가 anchor됨, 문자열이 정확히 같아야 함, result는 공유 불가. pilot r1 attempt 5의 블록이
    이제 렌더되어 검증기에서 FAIL로 판정됨.
  - 결정 3: pilot r3의 연산 오선택(`percentage` → `percentage_change`)이 본문과 다른 claim을 한 글자도 바꾸지 않고
    고쳐짐. 동일 제안은 거부 후 재질문, 공유 위치 변경 거부(안내 문구까지 확인), operand 수 변경 거부, 길이가 바뀌면
    뒤 claim의 anchor 이동, 공유 operand의 순서 교체(§3).
  - 결정 4: 인용을 끝내 넣지 못한 수리는 applied 2 / succeeded 0.
- 기존 테스트 13개는 계산 수리 응답을 claim JSON으로 바꿨다. 검사하는 성질은 그대로이고, `repairs_applied`/`succeeded`의
  구분을 더 단언한다. "math 수리가 인용을 지운 것을 잡는다"는 테스트는 claim 단위 수리에서는 일어날 수 없는
  상황이 되었다. 그래서 지금 실제로 있는 두 방향(math 수리는 인용을 보존 / 인용 수리가 계산을 깨면 math가 잡아서
  claim 단위로 고침)으로 바꿨다.
- 변이 검사 11개: 결정별 핵심 분기를 하나씩 되돌리면 모두 잡힌다. 처음에는 "공유 위치 보호"를 지운 변이가 잡히지
  않았다. 마지막 anchor 재검사가 같은 변경을 거부하기 때문인데, 이때 모델이 받는 메시지가 "값을 유지하라"는 안내가
  아니게 된다. 그래서 테스트가 안내 문구까지 확인하게 고쳤다.
- 전체: **1421 passed / 50 failed**. 실패 50개는 B5 이후 목록과 테스트 id 단위로 같다. `pyflakes` clean (바꾼 파일).

## 3. 재측정 (실제 Qwen, 16회) — 그리고 거기서 찾은 결함 1건

같은 명령, 같은 샘플 2개 × arm 2개 × 4라운드. 코드 `15115ac`. 산출물 `outputs/math_pilot_d_r{1..4}`.

| 항목 | 결정 전 (`math_pilot_b5*`) | 결정 후 (`math_pilot_d_r*`) |
|---|---|---|
| 생성 중단 | **4/16** | **0/16** |
| 컴파일 실패 | 2/16 | 3/16 (전부 `\begin{aligned}`가 math 환경 밖에 나온 기존 문제, §5) |
| 성공 | 10/16 | 13/16 |
| 렌더 거부율 (verifier / no_trigger) | 82% / 85% | 80% / 75% |
| 선언을 버린 블록 (claim 수) | — | verifier 5 (17), no_trigger 4 (22) |
| verifier arm 판정 P/F/U | 16 / 1 / 0 | 17 / 2 / 0 |
| 계산 수리 attempted / applied / succeeded | 2 / 2 / (해결 0) | 6 / 3 / 2 |
| source 변경 실험 수행 / 무효화 / 재검사 FAIL | 4/8 | **8/8** / 8 / 8 (하네스 수정 효과) |
| `must_reference` P/F | 4 / 0 | 4 / 0 |
| LLM 호출, 토큰 (verifier arm) | 111, 448k | 103, 407k |

`verified=True`인 실행은 여전히 0회다. 모든 실행에 비숫자 `must_reuse` 의무가 `shared_value_not_checked`로 남는다.

**결함: 공유 operand의 순서를 바꾸는 수리를 거부했다 (r3 금융).** 모델은 `percentage([500000, 200000]) = 40`을
선언했다(의도는 200000/500000). 올바른 수정은 operand 순서 교체다. 그런데 처음 구현한 `patch_claim`은 operand i를
원래 i번째 위치에 고정하고 그 위치의 숫자를 다시 쓰려 했다. 두 위치가 모두 다른 claim(`gross_profit`)의 숫자이기도
해서 "공유 위치 변경"으로 거부했고, 모델이 맞는 수정을 냈는데도 6번 모두 거부했다. 결정 2(공유 operand)와 결정 3이
겹치는 곳에서 생긴 문제다.

수정: 새 operand의 값이 같은 claim의 어느 operand 위치에 이미 그대로 보이면, 숫자를 다시 쓰지 않고 그 위치로
anchor를 옮긴다. 남은 operand만 아무도 쓰지 않은 위치에서 다시 쓴다. 순서 교체는 이제 본문을 전혀 바꾸지 않는다.
확인: 이 pilot에서 거부된 실제 모델 제안 7건을 고친 코드로 다시 넣었다. 동일 제안 2건을 뺀 5건이 모두 받아들여졌고,
본문은 그대로이며, 모두 재계산하면 맞다. 새 pilot은 다시 돌리지 않았다.

## 4. claim 단위 수리가 막지 못하는 것 — 실제 사례 (r2 금융)

같은 블록의 FAIL 2건이 모두 claim 단위로 "해결"되었다(`repairs_succeeded=2`). 내용은 이렇다.

- `gm_pct_base`: `ratio([400000, 1000000]) = 40` → 모델이 **연산을** `percentage`로 바꿨다. 본문 "40.00 percent"는
  그대로이고 맞다. 의도한 대로의 수리다.
- `gm_pct_current`: `ratio([400000, 1100000]) = 36.36` → 모델이 연산을 두고 **결과를** 0.36으로 바꿨다. 본문은
  "Gross Margin Percentage: **$0.36$ percent**"가 되었다. 산술은 맞으므로 PASS이고 succeeded로 세었지만,
  **문서는 틀려졌다.** 수리 프롬프트는 "본문이 다른 계산을 말하면 연산을 바꾸고 본문이 필요로 하는 결과를 유지하라"고
  안내하지만, 모델이 따르지 않았다.

claim 단위 수리는 본문의 나머지와 다른 claim을 지키는 데는 효과가 있었다(§2·§3). 그러나 **결과 숫자를 바꾸는
수리가 의미를 망가뜨리는 것**은 구조적으로 막지 못한다. `repairs_succeeded`는 "검증기 기준으로 해결"이지
"내용이 맞게 고쳐짐"이 아니다. 같은 operand로 다른 지원 연산을 계산했을 때 선언된 결과가 나오면(이 경우
`percentage`가 36.36), 그 사실을 피드백에 넣거나 결과 변경을 거부하는 방안이 있다. 이것은 사용자 결정이 필요하다.

## 5. 남은 것

- **컴파일 실패의 원인은 이제 하나뿐이다.** equation 블록 내용이 `\begin{aligned}…`일 때 assembler가 math 환경으로
  감싸지 않는다 (결정 전 2회, 결정 후 3회. 모두 통계 샘플이고 두 arm 모두에서 났다). 이 revision 밖의 기존 문제다.
- 선언을 버리는 경로가 자주 쓰인다: 16회 중 블록 9개, claim 39개. 판정까지 간 claim(19개)보다 많다.
  렌더 거부율은 75-80%로 거의 그대로다. 결정 2로 operand 누락 사유는 줄었지만(재렌더 실험에서 거부 79건 중 11건이
  새 규칙으로 통과), 모델이 여전히 result placeholder를 두지 않거나 숫자를 직접 쓰는 경우가 많다.
- §4의 결과 변경 수리 문제 (결정 필요).
- 결정 5 (인용 FAIL 샘플 추가): 미룸. 이번 16회도 `must_reference` FAIL은 0건이다.
