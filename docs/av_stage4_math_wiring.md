# AV Stage 4 (순서 4의 첫 부분): B4 — 도구·controller·복구 연결

Notion "Revision (Additional verifiers)" §4 권장 구현 순서 4단계("B4–B5, C4–C5: 전체 실행 연결")
중 **B4만** 구현한다. 코드 기준: 브랜치 `additional_verifier`, `74e0248`("stage3 revision11") 위.

**B5 이후 바뀐 것** (`docs/av_stage4_b5_mvp_validation.md` §2): 아래 §1의 렌더 제약(표 셀·`\)`·`\]`·
`\end{}` 앞의 결과 거부), §3의 scope 처리(다른 scope → 이제 비교하지 않음), §6의 선언 없는 의무(이제
`shared_value_not_checked` 미해결)는 B5에서 고쳤다. 이 문서의 해당 문장은 B4 시점의 기록이다.

**C4/C5 이후 바뀐 것** (`docs/av_stage4_c4_c5_dependency_wiring.md`): 같은 런타임이 dependency 검사도
돌린다. 복구 예산·카운터는 family별로 따로 센다 (§5의 "블록당 `max_repair_rounds`"는 이제 family마다).
요약은 두 개로 나뉜다 (`summary()`는 math, `dependency_summary()`는 dependency). 수리 루프가 라운드
한도에서 끝날 때도 `repair_budget_exhausted`를 남긴다.

**이번 라운드에 하지 않은 것** (사용자 지시: "먼저 B4"): B5(MVP 검증·실제 모델 pilot), C4/C5의
미완 항목, I1/I2(LangGraph 모드를 CLI에 연결, 실제 모델 pilot), G1–G5(gold·평가), B6.

## 0. B4가 요구한 것과 구현의 대응

| B4 체크리스트 | 구현 | 검증 |
|---|---|---|
| 기존 check 도구에 MathVerifier 연결 | `src/core/math_verifier.py::MathVerifier` — `Validator`. 모든 판정을 `BasicConstraintChecker`에 위임하고 지연·deadline·coverage만 더한다. `ToolExecutor(checker=MathVerifier(...))`로 그대로 꽂힌다 | `test/core/test_math_verifier.py` |
| ConstraintProvider가 실제 검증 입력을 공급 | `MathConstraintProvider`(저장된 `ContentBlock.math_claims` → RECOMPUTE 제약 + `context_for`), `SharedValueDeclarationResolver`(블록의 `shared_values` 선언 → B3 `relevant_symbols`/scope/unit), `CompositeConstraintProvider`. 기존 `repair_operations._context_for_check`가 이미 `context_for`를 duck-typing으로 읽으므로 호출 규약은 새로 만들지 않았다 | 〃 |
| 검사 비용·timeout·UNKNOWN을 공통 observation과 로그에 반영 | `Evidence.latency_s`(신규, 제약별 지연), `Evidence.findings`(신규, 위치 정보), `MathVerifier.time_budget_s`(제약 사이 협조적 deadline → 미도달 제약은 UNKNOWN/`SOLVER_TIMEOUT`), `ToolExecutor`의 기존 `tool_executor:check` CostRecord 1건, `math_verification.json` | 〃 + `test_math_runtime.py` |
| local 검사 / 최종 일관성 검사 / 수정 후 재검사를 실제 실행 경로에 연결 | `src/core/math_runtime.py::MathVerificationRuntime` + `scripts/run_full_pipeline.py` 배선 (§4) | `test/test_math_runtime.py` (`DocGenPipeline.run()` 포함) |
| FAIL은 관련 block 복구에, source 오류·모순은 상류 복구에 | `route_failure` (§5) | 〃 |
| 최신 버전에 대한 재검증을 완료 조건에 반영 | `MathVerificationRuntime.summary()` — live verdict만 읽는다 (§6) | 〃 |

## 1. 생성 쪽 구조화 (Stage 3 문서 §0 항목 3이 B4로 넘긴 것)

`docs/av_stage3_math_verifier.md` §5.11의 "알려진 한계"는 anchor가 *숫자가 문서에 있다*만 증명하지
*그 숫자의 역할*을 증명하지 못한다는 것이었다. 역할을 구성 단계에서 알려면 모델이 숫자를 직접 쓰지
않아야 한다.

- 블록이 `math_claims`(`DeclaredCalculation`: `operation`/`operands`/`result`/`decimals`)를 선언하고
  본문에는 `[[calc:id]]`(결과), `[[calc:id#i]]`(i번째 operand)만 쓴다.
  `src/core/math_declarations.py::render_declared_calculations`가 숫자를 치환하고 각 숫자의 위치
  (`MathAnchor`: line, 절대 offset)를 기록한다. 중괄호가 아니라 대괄호를 쓴 것은 `^{{{...}}}`처럼
  LaTeX 그룹과 충돌해 치환이 수식을 조용히 바꾸기 때문이다.
- **전부-아니면-전무**: 미선언 id, operand 인덱스 초과, 결과/operand가 본문에 한 번도 안 나옴, 미지원
  연산·arity, 결과가 standalone 숫자로 확인되지 않음, 잘못된 잔여 마커 중 하나라도 있으면 *원본을
  그대로* 돌려주고 오류 전체를 반환한다 — 반쯤 치환된 블록은 저장되지 않는다.
- **tolerance는 모델이 정하지 않는다** (`MathVerifierPolicy`: 상대 1e-9). 표시 자릿수를 쓰는 claim은
  `decimals`로 양쪽을 반올림해 비교한다.
- **이것이 검증하는 것의 정확한 범위**: *선언한 operand에서 선언한 연산으로 선언한 결과가 나오는가*
  (산술 정확성). operand는 같은 생성 단계가 선언한 것이므로 "독립 source data"가 아니다 — 저장된
  `SOURCE_DATA`에서 재계산하는 기존 source 모드는 그대로 따로 있고 섞어 쓰지 않았다. 닫힌 틈은 §5.11이
  지적한 것: 본문의 결과·operand가 모두 선언에서 렌더되므로 metadata와 페이지가 어긋날 수 없다.
- 검사기에는 세 번째 RECOMPUTE 모드(`operands` + `operation`, inline)가 생겼다. 기존 source 모드와
  `_expected_from_numbers`(크기 한도·arity·표현불가 처리)를 **한 곳에서 공유**하도록 추출했다
  (연산 표는 순환 import 없이 `TextAgent`가 쓰도록 `recompute_ops.py`로 *그대로 이동*).
- 본문 숫자 중 선언되지 않은 것은 coverage 보고서에 `uncovered_numeric_literals`로만 나온다.
  regex는 후보 탐색기로만 남고 PASS/FAIL로 번지지 않는다.

**렌더 제약 (프롬프트에 명시)**: 결과 placeholder 바로 뒤에는 `\%`, `^`, `_`, `/`, 글자, 숫자가 올 수
없다 (이전 라운드의 terminator whitelist 때문 — 이 라운드가 parser를 넓히지 않았다). 퍼센트는
`[[calc:p]] percent`로 쓴다. operand는 이 제약이 없다(`(0.998)^{999}`처럼 base 뒤에 `^`가 와도 된다 —
operand의 위치는 렌더가 알고 있고, 게이트가 요구하는 것은 *결과*의 standalone 확인뿐이다).

**TextAgent 변경**: `math_claim` 검증기 코드(기본 켜짐, `--disable-text-validator math_claim`),
프롬프트 `<Calculations>`/`<Shared values>` 절과 출력 스키마, `_validate_blocks_against_layout`의
렌더 패스(변환이므로 `_validate_one_block`이 아니라 여기 — markdown 변환과 같은 이유; 블록별
`{node}.math_declaration_pass_N.json` provenance, 실패한 시도도 기록), `_validate_one_block`의 순수
앵커 재검사(수정 후 앵커가 어긋나면 FAIL; title/caption의 placeholder도 거부 — PDF에 그대로 나가므로),
`regenerate_blocks(error_code=...)`와 `math_*` REMEDIATION_HINTS. **`text_agent_prompt_hash`가
바뀐다** — Stage 0 P4 원칙 1에 따라 프롬프트 변경·렌더·trigger는 Fix B 조건의 한 묶음이다 (§7).

## 2. `MathVerifier`가 하는 것과 하지 않는 것

- 위임: `check()`는 제약마다 `BasicConstraintChecker.check(artifact, [constraint], context)`를 한 번
  부른다 (제약 1개당 Evidence 1개 — `Validator` 계약의 "모든 제약에 답한다").
- 지연: `Evidence.latency_s`. 시간 예산 초과로 건너뛴 제약은 `None`(미측정) — `0.0`이 아니다.
- **비용 이중 집계 금지**: `ToolExecutor`가 이미 CheckCall 전체를 `tool_executor:check` CostRecord 1건으로
  청구한다. `latency_s`와 보고서 합계는 그 *내부 분해*이며 `store.record_cost`를 따로 부르지 않는다
  (테스트가 원장에 `tool_executor:check`가 정확히 1건임을 고정). Stage 0 P4 원칙 3의
  `recompute:numeric` 단계명은 이 이유로 **내보내지 않는다** — 같은 비용을 두 번 세게 된다.
- timeout의 정확한 의미: **제약 사이에서만 확인하는 협조적 deadline**. 한 제약은 입력 크기 한도
  (`MAX_RECOMPUTE_INPUTS`)로 묶일 뿐 선점되지 않는다 (모든 연산이 선형 1패스). hard wall-clock kill이라고
  부르지 않는다.
- coverage(`MathVerificationReport`): 선언 claim 수, 선언이 없는 블록, standalone 숫자 중 어떤 claim에도
  묶이지 않은 것(최대 20개 나열 + 총수). **claim 0개는 PASS가 아니다** — 증거가 0건이고 보고서가 0이라고
  말한다.
- `MathClaim.operands` 추가: operand를 가진 claim이 `externally_sourced_count`("source 없는 외부 사실")로
  잘못 집계되지 않도록.

## 3. 공유 값: 선언이 허용 목록이다

`NotationConstraint`로 `relevant_symbols`를 자동 채우지 않았다 — 실제 benchmark 생성기
(`instruction_builder.py`)는 모든 notation을 `scope="global"`, `meaning="as used for ..."`로 만들고 값이
없다. 이걸 허용 목록으로 쓰면 B3가 피하려던 "다른 예제의 `n`" 오탐을 정확히 재현한다.
대신 블록이 `shared_values`(`symbol`, `role=define|use`, `scope`, `unit`, `assumptions`)를 선언하고,
`SharedValueDeclarationResolver`가 *source가 define하고 target이 use한* 심볼만 의무로 만든다 — 양쪽이
명시적으로 동의한 것만. 한 쪽의 선언들이 scope/unit/assumptions에서 서로 어긋나면 레지스트리 설정이
obligation당 하나뿐이라 **심볼을 비교하지 않고** `conflicts`에 이유를 남긴다 (임의로 하나를 고르면 단위
불일치를 PASS시킬 수 있다). 심볼별 컨텍스트는 이 단계의 알려진 한계다.

`DependencyConstraintProvider`는 `extra_context_resolver`를 받는다 (context_for 시점에 *현재* 저장된
내용으로 평가). 호출자가 명시한 비어있지 않은 `relevant_symbols_by_dependency`가 resolver보다 우선한다.

**`document_text.py` — 기존 C4의 잠재 버그를 함께 고쳤다**: 실제 producer(`TextAgentProducer`/
`BlockPatchProducer`)는 SECTION/BLOCK 내용을 JSON 봉투로 저장하는데, 의존성 검사기는 그걸 텍스트처럼
스캔했다 (한 줄 JSON이라 줄 번호가 무의미하고 `\n`·`\\Cref`가 이스케이프됨). 모양으로 판별해
(`TextAgentOutput`/`ContentBlock`으로 파싱될 때만) 봉투를 풀고, 그 외(평문, 숫자 배열 source,
깨진 JSON)는 그대로 둔다. 기존 테스트 전부 불변.

## 4. 두 실행 모드 — 무엇이 공유되고 무엇이 아닌가

플랜 §4가 구분하라고 한 두 가지: *기존 CLI에서 새 검사가 실행되는가* / *LangGraph controller가 새
observation을 읽고 행동을 바꾸는가*.

- **공유(진짜로 같은 코드)**: `MathVerifier` → `BasicConstraintChecker`, provider들, `route_failure`,
  `ToolExecutor`의 observation·비용·tool-call 로그.
- **controller 모드** (`test_controller_episode_math_fail_then_repair_then_recheck_pass_then_resolved`):
  실제 `ControllerRuntime` + `RuleBasedController`가 `MathVerifier`+provider로 CHECK → FAIL →
  `FixedGraphAwareRepairPolicy`가 REPLAN → 재검사 PASS → COMPILE(실제 tectonic) → `finish:resolved`.
- **레거시 CLI 모드** (`DocGenPipeline.run()`): `MathVerificationRuntime`. `DocGenPipeline`에는
  `ArtifactGraphStore`가 없으므로 **미러**를 둔다 — BLOCK(`ContentBlock` JSON, `BlockPatchProducer`와 같은
  모양)·SECTION(`TextAgentOutput` JSON, `TextAgentProducer`와 같은 모양) 아티팩트, **내용이 바뀔 때만** 새
  버전. 그래서 건드리지 않은 블록의 판정은 유지되고 재생성된 블록의 이전 PASS는 live가 아니며, source의
  새 버전은 target의 shared-value 판정을 무효화한다 (저장소의 기존 규칙 그대로). 이것은 B4에 필요한 최소
  미러이지 I1(모든 producer의 artifact 저장, CLI에서 LangGraph 모드)이 아니다.
  - SECTION의 read input은 `node.dependencies`가 아니라 **TextAgent가 실제로 기록한
    `dependency_versions_used`** 에서 만든다. 레거시 그래프의 stale 판정(`find_stale_dependents`)이 보는 것이
    정확히 그것이라, 두 stale 개념이 어긋나 "스토어는 stale인데 파이프라인은 재작성하지 않는" 영구
    미검증이 생기는 것을 막는다 (테스트 작성 중 실제로 재현되어 고친 것).
  - **복구 *실행*은 모드마다 다르고, 공유한다고 주장하지 않는다**: 레거시는 `regenerate_blocks`를 직접
    호출 (compile 오류 복구가 이미 그렇게 한다), 이미 source로부터 작성된 dependent는 파이프라인의 기존
    `_redraft_stale_dependents_until_settled`로 다시 작성한다 (Fix C의 C2 정책). controller 모드는
    `RepairOperationExecutor`. 따라서 레거시에서 상류를 고치면 *스냅샷이 기록된* dependent는 통째로
    재작성된다 — "재검증 결과에 따라 필요한 block만 고친다"는 문장은 controller 모드의 cascade(재검사 →
    PASS면 reaffirm, FAIL일 때만 재생성)가 구현하고, 레거시 모드는 C2의 기존 정책을 따른다. 스냅샷이 없는
    dependent는 재작성 없이 새 source에 대해 재검증만 한다 (테스트로 고정).

배선 위치 (`run_full_pipeline.py`):

1. 각 섹션이 DRAFTED된 직후 `verify_and_repair_section` — dependent가 쓰이기 전에 로컬 검사·복구.
2. 모든 섹션이 DRAFTED된 뒤, 조립 **전에** `finalize()` — 공유 값 최종 일관성 + 마무리 sweep. 복구는 여기서만
   가능하다 (조립·컴파일 뒤의 변경은 PDF와 검증된 내용을 어긋나게 한다).
3. `_repair_and_recompile`에서 compile 복구가 블록/섹션을 다시 쓴 직후, stale dependent 재작성 직후 각각
   `verify_and_repair_section` — 재컴파일 전에 *최신* 버전을 검증.
4. compile 복구가 있었다면 마지막에 `finalize(repair=False)` — 재검증과 보고만, 복구 없음.

계측의 버그가 생성을 중단시키지 않도록 모든 호출은 `_guarded_math`로 감싼다. 하지만 **조용히 삼키지
않는다**: 출력하고 런타임에 `check_not_executed` 미해결 항목으로 기록해 요약이 `verified`로 읽히지 않는다
(테스트로 주입 확인). 런타임 생성 자체가 실패하면 "SKIPPED"를 출력하고 `math_verification_summary=None`.

CLI: `--disable-math-verifier`(trigger만 끔 — 선언 렌더는 그대로 켜져 있어 한 축만 바뀜),
`--max-math-repair-rounds`(블록당, 기본 2), `--math-time-budget-s`.

## 5. 복구 라우팅 (`route_failure`)

| 증거 | 복구 대상 |
|---|---|
| 수학 FAIL (`math::…` 제약) | claim이 있는 **블록** (`Evidence.findings`의 `claim_result`) |
| 공유 값 FAIL | 어긋난 값을 다시 쓴 **target 블록** (`target_usage` finding의 줄 → 앵커 주석으로 블록) — 단, 아래 두 경우는 **상류 먼저** |
| source 자신의 claim이 live FAIL | source의 그 블록 (target을 틀린 source에 맞추면 오류가 번진다) |
| source가 같은 심볼에 두 값을 말함 (UNKNOWN + `source_ambiguity`) | source의 블록: 다른 값보다 **적게 언급된 값**의 블록, 동수면 **나중** 블록 (정의 → 재진술 순서). 참/거짓을 판단하는 규칙이 아니라 *섹션 내부 일관성*을 맞추는 규칙이며 `reason`에 어떤 규칙을 썼는지 남기고, 피드백에 충돌하는 모든 진술을 나열한다 |
| 위치를 못 찾는 증거 | `None` — 블록을 추측하지 않고 미해결로 남긴다 |

블록당 복구 횟수는 `max_repair_rounds`로 묶인다. **복구 시도가 실패해도 (모델이 2번 연속 깨진 JSON 등)
다음 라운드를 쓴다** — 시도가 "건너뜀"(예산 소진)일 때만 멈춘다 (`_apply_route`의 3상태). 실패한
`regenerate_blocks`는 노드를 ERROR로 두는데 그대로면 이후 "never finished drafting"으로 런 전체가
중단되므로 이전 상태를 복원하고 `repair_not_carried_out`로 기록한다 (마지막 정상 `blocks.json`은 디스크에
그대로).

controller 모드의 한계: `FixedGraphAwareRepairPolicy`가 범위를 `evidence.checked_artifact`의 종류로만
정하므로, 상류 라우팅(공유 값 FAIL → source 블록)은 **레거시 런타임에만** 있다. controller 모드에서 수학 FAIL은
BLOCK이 추적 대상이면 `PATCH_BLOCK`, SECTION이면 `REGENERATE_SECTION`으로 간다.

## 6. 완료 조건과 요약 의미

`MathVerificationSummary`는 **live verdict만** 읽는다. 어느 하나라도 있으면 `unresolved`에 들어가고
`verified=False`:

- 복구 후에도 FAIL인 claim/공유 값, UNKNOWN, 최신 버전에 live 판정이 없음(`latest_version_unverified`),
- 복구 불가(`repair_not_carried_out`)·예산 소진(`repair_budget_exhausted`) — 단, **이 둘은 그 블록이 아직 PASS가
  아닐 때만** 센다. 첫 시도가 실패했다가 두 번째에 고쳐진 기록은 역사이지 현재 상태가 아니다 (자체
  리뷰에서 발견: 처음에는 영구히 `verified=False`로 만들었다),
- 검사 기구 자체의 실패(`check_not_executed`: 실행되지 않은 CheckCall, 못 읽은 blocks.json, 내부 오류)는
  **sticky** — 실행되지 않은 단계가 무엇을 가렸는지 모르기 때문이다.

`verified=True`는 미해결이 없고 **실제로 판정된(PASS/FAIL) claim 또는 공유 값 의무가 1개 이상**일 때만이다.
선언이 하나도 없으면 `verified=False`, `claims_declared=0`. 선언 없이 끝난 공유 값 의무는
`shared_value_obligations_without_declarations`로 센다 (충족으로 취급하지 않음, 모델도 호출하지 않음).
[B5: 세기만 해서 다른 PASS가 있으면 `verified=True`가 됐다 — 이제 의무마다 `shared_value_not_checked` 미해결.]
요약은 `run_result.json`의 `additional_verifier_metadata.math_verification_summary`와
`math_verification.json`(요약 + 모든 Evidence·latency·findings + coverage + tool-call 로그 + 비용)에 쓰인다.
`math_verifier_enabled`는 하드코딩이 아니라 파이프라인이 실제로 trigger를 켰는지 전달받는다.

**Foundation 지표와의 관계 (의도적 미연결)**: 수학 검증 이벤트는 `EventLogger`의 verification event
스트림에 넣지 않았다 — 새 verifier 이름이 Verification Trigger Rate·paper_tables 집계에 어떤 영향을 줄지는
G 단계(평가 갱신)의 결정이다. 다만 `regenerate_blocks`가 이미 로깅하는 TextAgent 시도는 compile 복구와
같이 generation attempt로 잡힌다.

## 7. Stage 0 P4 비교 조건 표의 Fix B 행 (TBD였던 것)

| 축 | Fix B 조건 |
|---|---|
| prompt | template hash **변경됨** (`<Calculations>`/`<Shared values>`/스키마) — 원칙 1에 따라 baseline 공통이 아니라 이 조건의 일부 |
| 생성 입력 | 모델이 숫자를 직접 쓰지 않고 선언 + placeholder (렌더는 trigger와 무관하게 항상 켜짐) |
| trigger | `math_verification_enabled` (`--disable-math-verifier`로 *단독* 분리 가능: 같은 프롬프트·렌더, 검사만 없음) |
| feedback | 증거 본문(기대값·관측값·권위 정의·충돌 진술)이 `regenerate_blocks`의 `error_message`로 전달 — 기존 내부 retry-with-feedback은 그대로 |
| repair scope | 레거시: 블록(+C2 stale dependent 재작성, 상류 라우팅). controller: 기존 정책. **Stage 0 원칙 2가 예고한 "범위 고정 예외"가 실제로 발생** — 상류 라우팅이 baseline의 "block/section 규칙"을 깬다 |
| 비용 | `tool_executor:check` 1건/CheckCall(토큰 0) + `Evidence.latency_s` 분해 + 렌더 `transform_latency_s`(provenance 파일) + 복구의 LLM 호출은 기존 `usage_sink` 경로 |

trigger-only 효과를 말하려면 같은 프롬프트로 `--disable-math-verifier` 대조군이 필요하다. 프롬프트가 바뀐
조건과 baseline을 비교하면 trigger 단독 효과를 주장할 수 없다 (Stage 0 4차 확인과 동일한 제한).

## 8. 한계와 아직 모르는 것 (정직한 목록)

- **실제 모델로 돌려보지 않았다.** 모든 검증은 스크립트된 LLM·fake producer다 (B5/I2의 몫). 특히 모델이
  `math_claims` 선언과 placeholder 규약을 지킬지, 렌더 제약(퍼센트 표기 등) 때문에 재시도가 얼마나 늘지는
  측정되지 않았다. 규약을 못 지키는 블록은 기존 재시도 → ERROR 경로를 탄다 (다른 검증기와 같은 방식).
  선언 필드 자체가 형식 오류이면 `ContentBlock.model_validate`가 응답 전체를 재시도시킨다 (블록 단위로
  귀속되지 않음 — 기존 스키마 오류와 같은 동작).
- 모델이 계산을 *선언하지 않으면* 아무것도 검사되지 않는다. coverage가 미선언 숫자를 세어 줄 뿐, 그것이
  오류라는 판정은 하지 않는다.
- operand가 같은 생성에서 나오므로 "원자료" 검증이 아니다 (§1). 표/저장된 SOURCE_DATA에서의 재계산을
  선언 claim과 연결하는 것은 하지 않았다.
- 공유 값은 B3의 리터럴 `symbol = number` 재진술만, obligation당 하나의 scope/unit 컨텍스트 (§3).
  `must_reuse`의 의미적 재사용, 표기 swap(`u` vs `U`) 탐지, 논리/증명 타당성은 여전히 범위 밖(B6).
- 상류 라우팅은 레거시 런타임에만 (§5). 레거시의 상류 수정은 C2 정책상 dependent를 통째로 재작성한다.
- 블록 id가 문서 전체에서 유일하다는 planner 검증(`duplicate block ID`)에 의존한다 (BLOCK 아티팩트 id).
- 이 라운드의 미러는 I1이 아니다. 이미지·표 도구·planner 산출물은 저장하지 않는다.

## 9. 작성 중 발견해 고친 문제 (리뷰 전에 스스로 잡은 것)

1. **재시도 프롬프트가 구체적 원인을 숨김** (테스트가 잡음): 렌더 오류와 순수 앵커 검사 오류가 같은
   블록에서 동시에 나는데 `_run_generation_loop`는 블록당 *마지막* 오류만 모델에게 보인다. 렌더 오류를
   블록당 하나로 합치고 중복되는 순수 검사 오류를 억제, 렌더 오류를 마지막에 둔다.
2. **미러와 레거시의 stale 개념 불일치** (테스트가 잡음): §4.
3. **실패한 복구를 재시도하지 않음** (자체 리뷰): 한 번 실패하면 같은 호출에서 `break` — "블록당
   `max_repair_rounds`회"라는 문서·CLI 설명과 달랐다. 시도/성공을 구분하도록 수정.
4. **지난 복구 실패가 영구히 `verified=False`** (자체 리뷰): §6.
5. **title/caption의 placeholder가 PDF에 그대로 노출** (자체 리뷰): 치환은 `content`에서만 일어난다.
6. **`latency_s=0.0`으로 건너뛴 제약을 "측정됨"처럼 표시** (자체 리뷰): `None`으로.

## 10. 회귀

- `test/core/test_math_verifier.py` 22개 (provider·verifier·coverage·timeout·비용 1건·composite·공유 값
  봉투·source 모순·source 변경 무효화·실제 controller episode), `test/test_math_runtime.py` 20개
  (실제 `TextAgent`+스크립트 LLM 위 국소 검사/복구/실패 복구/무선언/형제 블록 보존/렌더 거부·재시도/
  게이트/공유 값 target·상류·tie·failing-source/`repair=False`/미선언 의무/`DocGenPipeline.run()` 3종).
- 변이 검사: 앵커 게이트 제거 → 2개 실패, 봉투 미해제 → 1개, "복구 실패 시 중단" → 1개, "과거 이벤트
  미필터" → 1개, "title placeholder 검사 제거" → 1개 — 각 테스트가 실제로 해당 수정을 감시한다.
- 전체: **1319 passed / 50 failed** (이전 1277 + 신규 42). 실패 50개는 이 라운드 시작 시점(코드 변경 전)에 저장해 둔 기준선
  실패 목록과 **정확한 목록 비교**(개수가 아니라 테스트 id)로 동일. `pyflakes` clean.
