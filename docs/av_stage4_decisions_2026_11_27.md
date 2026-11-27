# 순서 4 이후 사용자 결정 기록 (2026-11-27)

앞 문서: `docs/av_stage4_pilot_decisions.md` (§4 결과 변경 수리, §5 남은 것).

## 1. 결정

| 항목 | 결정 | 상태 |
|---|---|---|
| 결과를 바꾸는 claim 수리 (pilot r2 금융 "0.36 percent") | **(b)**: 같은 operand로 다른 지원 연산을 계산해 선언된 원래 결과가 나오면, 결과 숫자를 바꾸는 수리 제안을 거부한다. 거부 사유에 그 연산을 적어 다음 attempt에 넘긴다. | 구현 (§3) |
| component 단위 인용 의무 | **verifier는 검사하지 않는다. 평가(G)에서 사람이 확인한다.** §2 참고. | 기록만 |
| LangGraph controller 모드 결과 | **필요하다.** I1(controller 모드에 검사를 연결하고 비용·재시도가 이중 집계되지 않게 하기)을 범위에 넣는다. | 미착수 |
| 재사용 의무의 `verified` | **재사용하는 쪽은 원본 요소의 검증 결과를 그대로 따른다.** 원본이 verified이면 재사용도 verified로 채운다. | 구현 (§3) |
| equation 블록의 `aligned` | **`align`을 쓸 이유가 없으면 `aligned`만 쓴다** (planner 지시 수정). | 구현 (§3) |
| 작성과 선언의 분리 | **진행한다.** 작성 agent는 placeholder 없이 쓰고, 별도 agent가 계산을 추출한다. 판정은 결정론적으로 유지한다. | 설계·구현 중 (§4) |

## 2. component 단위 인용 의무: verifier 범위 밖, 평가에서 확인

### 무엇이 있는가

- 벤치마크 항목의 `RequiredComponent`에는 `reference_required: bool`과 `depends_on: List[str]`이 있다
  (`src/dataset/schemas.py`).
- C1(`src/core/dependency_mapping.build_dependency_mapping_report`)이 이것을 다음 두 가지로 옮긴다.
  - `ComponentMapping`: component가 어느 생성 블록과 대응되는지와 `reference_required`.
    `reference_required`는 대응 상태와 관계없이 그대로 보존된다.
  - `ComponentDependencyObligation`: `depends_on` 간선 하나마다 하나씩 만든다. 양쪽 component가 대응된
    블록 id를 함께 담는다.

### 무엇을 하지 않는가

- **런타임에서 이 둘을 읽는 곳이 없다.** dependency verifier(C3-C5)가 검사하는 것은 섹션 단위
  `cross_section_dependencies`(`must_reference`, `must_reuse`)뿐이다.
- 그래서 math와 dependency 요약 어디에도 component 단위 인용은 나오지 않는다. 미해결 항목(`unresolved`)에도
  나오지 않으므로 **`verified=True`여도 이 의무는 범위 밖이다.**
- **이 보고서는 run 산출물에 저장되지 않는다.** `run_full_pipeline.py`의 `_build_math_runtime`이 실행 중에 만들어
  쓰고 버린다. pilot 하네스도 실험에 쓸 보고서를 따로 만든다.

### 평가(G)에서 할 일

- G2 schema에서 이 의무는 **verifier 검사 범위 없음(검사 안 함)** 으로 표시한다. 판정은 `human_verdict`만 둔다.
  `verifier_outcome`은 비워 둔다. 검사 안 함을 PASS로 세지 않는다.
- 평가자가 볼 대상:
  - `reference_required=True`인 component가 문서 어딘가에서 실제로 인용되는가.
  - `depends_on` 간선의 의존 component가 원래 component를 인용하거나 사용하는가.
- 평가에 필요한 입력은 component별 대응 블록, `reference_required`, 간선 목록이다. 지금은 run 뒤에
  benchmark item과 그 run의 문서 그래프로 `build_dependency_mapping_report`를 다시 실행해야 얻는다.
  **G4에서 새 run을 모으기 전에 이 보고서를 run 산출물에 저장하도록 바꾸는 것을 권한다.** 생성이나 검사 동작은
  바뀌지 않는다. 저장되지 않으면 평가 때 매핑 규칙이 그 사이 바뀌었을 경우 run 당시와 다른 대응이 나올 수 있다.
- 결정 5(인용 검사 FAIL 사례용 샘플 추가, 보류)는 섹션 단위 `must_reference`에 대한 것이다. 이 항목과는 별개다.

## 3. 구현 (결과 변경 거부, 재사용 상속, `aligned`)

### 3.1 결과를 바꾸는 claim 수리 거부 — (b)

- `math_declarations.operations_reproducing(claim)`은 지원 연산 8개 각각에 대해 계산한다. operand는 선언된 순서와,
  operand가 2개인 연산이면 순서를 바꾼 것까지 쓴다. 그중 본문이 보여 주는 결과(`decimals`로 반올림한 문자열)와
  정확히 같은 것을 모두 돌려준다. 0으로 나누기와 overflow는 건너뛴다.
- `patch_claim`은 제안이 결과 숫자를 바꾸고 이 목록이 비어 있지 않으면 거부한다. 거부 메시지는 다음과 같은 식이다.
  "do not change the result: the text shows 36.36, and percentage([400000, 1100000]) gives exactly 36.36. Keep
  result 36.36 and declare that operation (and operand order) instead"
  이 메시지는 기존 거부 사유와 같은 경로로 다음 attempt에 전달된다.
- 어떤 연산으로도 재현되지 않는 결과는 지금처럼 고칠 수 있다 (예: sum 36 → 35).
- **실제 사례로 다시 확인:** pilot `math_pilot_d_r2` 금융에서 실제 모델 제안(`ratio`, 결과 36.36 → 0.36)을
  그 시점의 본문·claim 그대로 넣었다. 이제 거부되고 본문은 바뀌지 않는다.

### 3.2 재사용 의무는 원본의 검증 상태를 따른다

- 대상: 값 선언이 없는 `must_reuse` 의무. 지금까지는 늘 `shared_value_not_checked`로 남던 것이다.
- 원본 섹션이 verified인 조건(최신 버전 기준):
  - 선언된 계산 중 PASS가 1개 이상 있다.
  - 그 섹션이나 그 블록에 대한 미해결 항목이 없다. 예: FAIL/UNKNOWN claim, 선언 포기, 실패한 수리, 실행되지 않은 검사.
  - 원본 자신도 다른 섹션을 재사용하면, 그 재사용도 verified다. 순환은 verified가 아니다.
- 원본이 verified이면 의무는 미해결에서 빠지고 요약의 `reuse_inherited`에 기록된다.
  기록 내용은 constraint, 대상, 원본, 원본 PASS 수, 그리고 "inherited from the source; the target's reuse itself is not
  checked"라는 주석이다.
- 원본이 verified가 아니면 `reuse_source_unverified`로 미해결에 남고, 원본의 사유가 붙는다.
- 요약을 만들 때의 live 상태로 계산한다. 그래서 원본이 나중에 수리되면 다음 요약에 반영된다.
- 적용하지 않는 경우:
  - `must_be_consistent_with`
  - 선언이 있지만 비교되지 않은 의무 (scope 불일치, 선언 충돌)
  - math 계열이 꺼진 실행 (계산 검증이 없으므로 원본이 verified일 수 없다)
- **이 상속이 말하지 않는 것:** 대상이 실제로 그 내용을 재사용했는지는 어떤 verifier도 보지 않는다. 평가에서 사람이 볼 항목이다.
- pilot 두 샘플에 대입하면 이렇다.
  - 금융 `reuse_core_definition`의 원본(`core_analysis` = revenue growth analysis)에는 계산 claim이 있다.
    원본이 PASS면 상속된다.
  - 통계의 원본(`formal_setup`)은 정의만 있고 계산이 없다. 그래서 `reuse_source_unverified`로 남는다.
  - 새 pilot은 아직 돌리지 않았다.

### 3.3 equation 블록의 `aligned`

- 원인: planner가 유도 과정을 "`align`/`aligned` 환경을 통째로" 쓰라고 지시했다. 그런데 `_render_equation`은
  `\begin{…}`이 하나라도 있으면 완결된 환경으로 보고 math 환경으로 감싸지 않았다. `aligned`·`split`·`cases`·행렬은
  math 모드 안에서만 쓸 수 있어서 컴파일이 실패했다 (재측정 16회 중 3회).
- 수정 1 (assembler): 본문이 display 환경(`DISPLAY_MATH_ENVIRONMENTS`: equation, align, gather, multline과 각 `*`)으로
  **시작할 때만** 그대로 둔다. 그 밖의 경우(내부 환경, 또는 내부 환경이 중간에 나오는 식)는 `equation`으로 감싸고
  label을 하나 붙인다.
- 수정 2 (지시): planner는 "lines as one `aligned` environment body, not `align`"으로, TextAgent 표는 "`aligned` 하나,
  `align`은 쓰지 말 것"으로 바꿨다. label은 composer가 블록당 하나만 붙이므로, 줄마다 번호를 다는 `align`이 필요한
  경우가 이 시스템에는 없다.
  - planner prompt는 raw string이 아니다. 처음에 `\begin`을 썼더니 `\b`가 backspace 문자로 바뀌었다. 테스트에서
    잡혔고, 역슬래시 없이 다시 썼다.
- TextAgent `SYSTEM_PROMPT` hash: `2c821cd9c93dee46` → `1a6c611af74bff00`.

### 3.4 테스트

- `test/test_equation_inner_environment.py` (새 파일, 8개): pilot의 실패 블록 본문을 그대로 넣어 tectonic으로 실제
  컴파일하는 테스트를 포함한다.
- `test/test_pilot_decisions.py` (+12개): 결과 변경 거부 5개(r2 실제 사례 재현, runtime 경로 포함), 재사용 상속 7개.
- `test_dependency_runtime.py`의 1개 테스트 기대값을 `shared_value_not_checked` → `reuse_source_unverified`로 바꿨다.
  원본에 계산이 없는 경우다.
- 변이 검사 6개 모두 잡힌다: 감싸기, 거부 조건, 항상 상속, PASS 조건, 연쇄, 상속 경로.
- 전체: **1441 passed / 50 failed**. 실패 50개는 변경 전과 테스트 id 단위로 같다.

## 4. 작성과 선언의 분리 — 설계

`docs/av_stage4_calc_extraction.md`.

## 5. 같은 날 두 번째 결정과 구현

| 항목 | 결정 | 구현 |
|---|---|---|
| equation 환경 | **`align`만 쓰고 `aligned`는 쓰지 않는다.** 스스로 수식 환경을 여는 명령만 쓴다. §3.3은 이 뜻을 반대로 이해해 `aligned`를 쓰라고 지시했고, 여기서 바로잡았다. | §5.1 |
| 분리 방식의 계산 FAIL 수리 | **(a)**: 본문은 바꾸지 않는다. 추출 agent가 계산을 다시 선언하게 하고, 그래도 FAIL이면 미해결로 둔다. 같은 문제가 반복되면 사용자에게 알린다. | §5.2 |
| 기호 유도식의 "버린 claim" | 수치 계산이 아니다. **나중에 해결한다.** 지금은 집계를 바꾸지 않는다. | 미착수 |
| 섹션 id와 블록 id | **같은 id를 쓰면 안 된다.** 섹션은 `sec_…`, 블록은 `blo_…`로 구별한다. | §5.3 |

### 5.1 `align`만 쓰기

- planner: 유도 과정은 "one complete `align` environment, which opens math mode itself; never `aligned`".
- TextAgent 표: equation 블록은 수식 본문이거나 스스로 수식을 여는 환경 하나(`align`, `gather`, `multline`,
  `equation`)다. 여러 줄은 `\begin{align}...\end{align}`으로 쓰고, `aligned`나 `split`은 쓰지 않는다.
  `forbidden_environment` 안내에도 같은 문장을 넣었다.
- 생성 단계 검사: `aligned`·`alignedat`·`gathered`·`split`(`INNER_ALIGNMENT_ENVIRONMENTS`)을 equation 블록의 허용
  환경에서 뺐다. 쓰면 생성 중에 거부되고, 메시지가 `align`을 쓰라고 알려 준다. `cases`와 행렬은 수식의 일부이므로
  그대로 허용한다.
- assembler: 본문이 display 환경으로 시작하지 않으면 `equation`으로 감싸는 동작(§3.3)은 안전장치로 남겼다.
  검사기를 끈 실행에서 `aligned`가 새어 들어와도 math 모드 밖으로 나가지 않는다.
- label 위치: `align`에 label을 `\begin{…}` **바로 뒤**에 넣는다. 이전에는 그 줄 끝에 넣었기 때문에, 한 줄짜리
  `\begin{align} x &= 1 \end{align}`이면 label이 환경 밖으로 나갔다.
- 테스트(`test/test_equation_inner_environment.py`, 12개): pilot 유도식을 `align`으로 쓴 것, 한 줄짜리 `align`,
  감싸기 안전장치 — 세 경우를 tectonic으로 실제 컴파일하고 `\eqref`가 해결되는지까지 확인한다.

### 5.2 (a) 본문을 바꾸지 않는 재선언

- 분리 방식에서 `repair_claim`은 `_redeclare_claim`으로 간다. 추출 agent는 다음을 받는다:
  번호가 붙은 블록, 실패한 계산(번호로 표시), 검증기 메시지.
  답은 둘 중 하나다:
  - 다른 계산: 연산 + 번호들. `accept_indexed_calculations`를 통과하고, 실패한 계산과 달라야 받는다.
  - `{"claim": null}`: "본문이 정말 이 계산을 말한다", 즉 본문 산술이 틀렸다는 뜻이다.
- 본문은 어느 경우에도 바뀌지 않는다. 재선언이 받아들여지면 claim만 바뀌고 다시 검증된다.
- `null`이거나 모든 시도가 거부되면 FAIL은 미해결로 남는다. 기록은 `phase="claim_redeclare"`로 남기고, `null`이면
  `[text_error_confirmed]` 표시를 붙인다. `null` 뒤에는 더 묻지 않는다. 다시 물으면 다른 오독을 유도할 뿐이다.
- inline 모드의 claim 수리(`patch_claim`, 1(b))는 그대로다.
- **반복 감시:** pilot 하네스에 `math_repairs_changing_text`를 넣었다. 수리가 본문을 바꾼 횟수이고, 분리 방식에서는
  0이어야 한다. 지난 pilot(`math_pilot_f`)에 적용하면 7이 나온다. 재선언 결과도 accepted / refused /
  text_error_confirmed로 따로 센다.

### 5.3 섹션은 `sec_`, 블록은 `blo_`

- `src/common/state.py`: `SECTION_ID_PREFIX`, `BLOCK_ID_PREFIX`, `section_id_for`, `block_id_for`.
- planner `_sanitize_plan_identifiers` → `_prefix_section_and_block_ids`.
  - 모든 SECTION/SUBSECTION id를 `sec_<id>`로, 모든 블록 id를 `blo_<id>`로 바꾼다. 이미 접두어가 있으면 그대로 둔다.
  - 같은 대응표로 hierarchy edge, blueprint의 `section_id`, figure slot의 `owner_section`·`anchor_after_block`을
    함께 고친다. 그림 같은 다른 노드의 id는 건드리지 않는다.
  - 모델에게 맡기지 않고 결정론적으로 하므로, 모델이 규칙을 어겨도 항상 구별된다.
- 필수 섹션 매칭(`_match_required_section`)의 정확한 id 단계는 benchmark id와 `sec_`가 붙은 id를 모두 받는다.
  그래서 `formal_setup`은 `sec_formal_setup`과 id로 바로 맞는다.
- 테스트(`test/test_section_block_ids.py`, 5개): pilot의 실제 충돌 형태(섹션 `gross_margin_analysis` 안의 같은 이름
  블록), 참조가 모두 따라 바뀌는지, 바뀐 plan이 검증을 통과하는지, 두 번 적용해도 같은지, 접두어가 붙은 섹션과의
  매칭과 cross-section dependency 연결.

## 6. 세 번째 결정 (pilot `g` 뒤)

| 항목 | 결정 | 구현 |
|---|---|---|
| 기호가 필요한 금액 | **최대한 단어로 쓴다** ("400000 dollars"). | 작성 프롬프트 공통 규칙(inline·extract 두 모드): "400000 dollars", "15 euros", "25 percent"로 쓰고 "$400000", "\$400000", "25\%"는 쓰지 않는다. 문장 속 `$`는 수식을 연다. `f` r3와 `g` r1에서 `$0.40`이 컴파일을 깨뜨렸고, 컴파일 수리로도 고쳐지지 않았다. |
| 추출 agent의 오독 | **우선 프롬프트에 오독 사례를 넣는다.** | `CALC_EXTRACTION_PITFALLS`를 추출 프롬프트와 재선언 프롬프트에 넣었다. 사례는 모두 pilot `f`/`g`에서 실제로 나온 것이다: 첨자·위첨자·"Year 1" 같은 label 숫자, "분수 × 100"은 한 계산(percentage_change/percentage), `100 - 60 = 40`의 operand, 하락을 양수로 쓴 경우는 선언하지 않음, 답하기 전에 직접 계산해 볼 것. 재선언 프롬프트에는 "`null`은 직접 계산해 확인한 뒤에만"을 더했다. |

- TextAgent `SYSTEM_PROMPT` hash: `1a6c611af74bff00` → `71186d59cb0796d2` (inline 모드 기준. extract 모드의 hash는 run 기록의
  `text_agent_prompt_hash`에 남는다).
- 테스트: `test/test_calc_extraction.py` +3 (두 작성 프롬프트의 금액 규칙, 추출·재선언 프롬프트의 사례).
  전체 1477 passed / 기존 50 failed 그대로.
