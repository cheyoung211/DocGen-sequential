# 순서 4 / I1: LangGraph controller 실행 모드 연결 — 설계

날짜: 2026-11-27. 상태: **설계 확정** (§5의 두 항목 모두 권장안으로 결정됨).

## 0. 요구사항 (계획 §4)

- I1. `run_full_pipeline.py` 등 실제 진입점과 **LangGraph 실행 모드**에 검사·artifact 저장·재검증을 연결한다.
  같은 입력에 대해 활성 검사와 적용 경로를 명시하고, 등록만 된 검사가 실행되지 않는 경우를 확인한다.
- "기존 CLI에서 새 검사가 실행되는지와 LangGraph controller가 새 observation을 읽고 행동을 바꾸는지는 별개다.
  공통 checker·입력 provider를 재사용하고, 각 실행 모드에서 검사·복구가 중복 수행되어 비용이나 retry가 이중
  집계되지 않도록 한다."
- C4 잔여: budget cutoff·resume 뒤에도 미해결 dependency를 유지하고, 재검증 없이 이전 PASS를 재사용하지 않는다.

## 1. 현재 상태 (조사 결과)

| | CLI 경로 (`DocGenPipeline` + `MathVerificationRuntime`) | LangGraph controller (`src/core/controller.py`) |
|---|---|---|
| 실제 진입점 | `run_full_pipeline.py`, `run_math_pilot.py` | **없음.** 테스트에서만 쓰인다. 기반 revision Stage 5에서 실제 Qwen pilot은 미뤄졌다. |
| 저장소 | `ArtifactGraphStore` mirror: BLOCK(계산 검사 단위), SECTION(인용·재사용 검사 단위). DOCUMENT artifact는 없다. | 같은 `ArtifactGraphStore`. 테스트는 섹션 하나를 문서처럼 쓴다(`document_ref=section_ref`). |
| 검사 | `ToolExecutor` → `MathVerifier`(안에 `BasicConstraintChecker`), `MathConstraintProvider` + `DependencyConstraintProvider` | 같은 클래스(공유) |
| 수리 범위 선택 | `route_failure` / `route_reference_failure`. 계산 FAIL → 그 claim의 블록, 공유값 FAIL → target 블록 또는 상류 source, 인용 누락 → 대상 섹션의 문단 블록 하나, `must_precede` → 수리하지 않고 미해결 | `FixedGraphAwareRepairPolicy`: 실패한 artifact 종류로 정한다(BLOCK → patch, SECTION → 섹션 재생성, 그 밖 → 문서 재생성) |
| 수리 실행 | `TextAgent.repair_claim`(분리 방식: 재선언만, 본문 불변), `regenerate_blocks`(오류 code별 안내) | `RepairOperationExecutor` → producer(`BlockPatchProducer` = `regenerate_blocks`, `TextAgentProducer` = `process_node`) |
| 종료 | 요약의 미해결 목록 | `FinishCall` + `_aggregate_unresolved` |
| 조립·컴파일 | pipeline Phase 3 (조립 + 컴파일 + 컴파일 수리) | `CompileCall`은 이미 조립된 `main.tex`를 컴파일만 한다 |

**그대로 연결하면 생기는 문제**

1. **수리 의미가 달라진다.** `FixedGraphAwareRepairPolicy`는 실패 artifact를 다시 생성한다.
   - 계산 FAIL의 블록이면 작성 agent가 블록을 새로 쓴다. 결정 (a)("본문은 바꾸지 않고 재선언")를 어긴다.
   - 인용 누락은 SECTION에 대한 FAIL이므로 섹션 전체를 다시 쓴다. "문단 블록 하나만 고친다"는 기존 경로와 다르다.
   - `must_precede` FAIL도 섹션 재생성을 시도한다. 섹션을 다시 써도 배치 순서는 바뀌지 않는다.
2. **문서 단위 검사가 없다.** `RuleBasedController`는 첫 단계에서 `document_ref` 하나를 CHECK한다. 그런데 provider는
   BLOCK·SECTION에만 제약을 낸다. DOCUMENT를 CHECK하면 아무것도 검사되지 않는다. 그렇다고 DOCUMENT에 모든 제약을
   몰아 주면, 판정이 DOCUMENT에 묶여 범위 선택이 "문서 재생성"으로 간다.
3. **mirror 동기화.** 블록을 고치면 그 블록이 속한 SECTION의 내용도 바뀐다. CLI 경로는 `sync_section`으로 둘을 함께
   갱신한다. controller의 수리 실행기는 고친 블록의 버전만 쓴다.

## 2. 설계

### 2.1 실행 모드

- `DocGenPipeline(execution_mode="legacy" | "controller")`, CLI `--execution-mode`.
  **기본값은 `legacy` 그대로** 두어 지금까지의 결과와 비교할 수 있게 한다.
  run 기록(`AdditionalVerifierRunMetadata`)에 `execution_mode`와 `controller_policy`를 남긴다.
- 두 모드에서 같은 것:
  - Phase 1 계획
  - Phase 2 초안 작성: 의존성 순서, readiness, 계산 추출 포함
  - Phase 3 조립·컴파일·컴파일 수리
- 다른 것: **검사·수리·재검증을 누가 정하는가**뿐이다.
  - legacy: 섹션마다 작성 직후 `verify_and_repair_section`을 돌리고, 끝에 `finalize`를 돌린다(지금과 같음).
  - controller: Phase 2 동안 runtime은 **mirror만** 한다(`sync_section`). 검사도 수리도 하지 않는다. 초안이 다 쓰이면
    controller episode 하나가 문서 전체의 검사·수리·재검증을 맡는다. FINISH 뒤에 Phase 3로 간다.
- 같은 검사를 두 번 돌리지 않으므로 검사·수리는 한 번씩만 일어난다(§2.5).

### 2.2 controller episode

- 저장소: runtime의 mirror store를 그대로 쓴다. 요약(`summary()`, `dependency_summary()`)이 같은 store를 읽는다.
  DOCUMENT artifact 하나를 추가한다(`document_ref`). 내용은 섹션 순서이고, 읽은 입력은 모든 SECTION이다.
- checker, provider: runtime의 것을 그대로 넘긴다(`MathVerifier`, math + dependency composite provider).
- policy: **`VerificationRuleController`** (새 규칙 기반 policy, `ControllerPolicy` 구현). 단계마다 action 하나를 고른다.
  1. 제약이 있는데 live 판정이 없는 artifact가 있으면 → 그 artifact를 CHECK한다(id 순서). 대상은 선언된 claim이
     있는 블록, 의무가 있는 target 섹션이다. 문서 하나를 통째로 CHECK하지 않으므로, 판정은 실제 블록·섹션 버전에
     묶인다.
  2. live FAIL이 있으면 → **공유 라우팅**(`route_failure` / `route_reference_failure`)이 정한 대상과 방식으로 수리한다.
     (family, 블록)마다 수리 횟수 상한(`max_repair_rounds`)은 legacy와 같다. 라우팅이 대상을 못 정하거나 상한에
     닿은 FAIL은 미해결로 남기고 다음으로 넘어간다.
  3. source가 바뀌어 stale이 된 SECTION → 그 섹션을 다시 작성한다. legacy의 `redraft_dependents`에 해당한다.
  4. 할 것이 없으면 → FINISH. 미해결이 없으면 `resolved`, 있으면 `unresolved_remaining`이고 목록이 붙는다.
     **COMPILE은 하지 않는다.** 조립·컴파일·컴파일 수리는 두 모드 공통인 Phase 3가 맡는다.
- 수리 실행: controller의 PATCH/REPLAN → `RepairOperationExecutor` → producer.
  - BLOCK: **`RoutedBlockRepairProducer`**. 그 블록의 live FAIL에서 공유 라우팅을 다시 계산하고, legacy
    `_apply_route`와 **같은 TextAgent 호출**을 실행한다.
    - 계산 FAIL → `repair_claim`. 분리 방식에서는 재선언이고 본문은 바뀌지 않는다.
    - 인용 누락·공유값 → `regenerate_blocks`. 오류 code별 안내가 붙는다.
    - 수리가 끝나면 그 섹션의 SECTION mirror만 갱신한다. BLOCK 버전은 수리 실행기가 쓴다(한 번).
  - SECTION: `TextAgentProducer`(`process_node`)로 다시 작성한 뒤 mirror를 동기화한다.
  - `must_precede`: 라우팅이 수리 대상을 내지 않으므로 수리하지 않는다. 미해결로 남는다(legacy와 같음).
- 가드: 기존 controller의 것을 그대로 쓴다. `max_steps`, 같은 action 반복 감지, budget, 실행되지 않은 필수 검사는
  미해결로 남긴다.

### 2.3 LLM controller (§5 질문 1)

기존 `LLMController`는 모델이 ToolCall을 직접 구성한다(제약 목록 포함). 대안이 하나 있다. `VerificationRuleController`가
매 단계 가능한 action 후보(CHECK 대상, 라우팅된 수리, FINISH)를 나열하고, LLM이 그중 하나를 고른다. 이렇게 하면
검사·수리의 의미는 공유 경로가 지키고, LLM은 "무엇을 먼저 할지·언제 멈출지"만 정한다.

### 2.4 checkpoint/resume (C4 잔여)

- controller는 단계마다 checkpoint를 남긴다(기존 기능). budget이 끊긴 episode를 `resume_from_checkpoint`로
  이어 가도 미해결 dependency가 그대로 남는지, 바뀐 artifact의 이전 PASS가 다시 쓰이지 않는지 테스트로 확인한다.
- 실제 run에서 resume을 쓰는 CLI 옵션은 이번 범위에 넣지 않는다.

### 2.5 이중 집계 방지

- controller 모드에서 검사·수리 비용과 횟수는 **controller의 `ToolExecutor` 기록 하나**에서만 센다. 요약의
  `checks_executed`, `repairs_attempted` / `applied` / `succeeded`, `check_latency_s_total`이 그 기록을 읽는다.
  runtime 자신의 executor는 이 모드에서 검사를 실행하지 않는다.
- LLM 토큰(수리·추출·재선언)은 지금처럼 run의 `usage_sink` 하나에 쌓인다.
- 테스트: 같은 입력을 두 모드로 돌려서 검사 횟수가 같은 정의로 세어지는지, controller 모드에서 runtime의 executor
  검사 수가 0인지 확인한다.

### 2.6 "등록만 되고 실행되지 않는 검사" 확인

episode가 끝날 때 provider가 낸 모든 (artifact, 제약)이 다음 셋 중 하나에 들어가는지 확인한다.
1. live 판정이 있다.
2. 미해결 목록에 있다.
3. 검사 대상이 아닌 이유가 기록되어 있다(math 계열이 꺼짐 등).

빠진 것이 있으면 `check_not_executed`로 남긴다. 요약에 `registered_checks` / `executed_checks`를 둔다.

## 3. 테스트 계획

- policy 단위: 판정 없음 → CHECK, FAIL → 라우팅된 수리, 상한 도달 → 미해결, stale 섹션 → 재작성, 끝 → FINISH.
- 수리 의미 보존: 분리 방식의 계산 FAIL은 controller 모드에서도 재선언이고 본문은 바뀌지 않는다. 인용 누락은 문단
  블록 하나만 고친다. `must_precede`는 수리하지 않는다.
- 두 모드 비교: 같은 scripted 입력을 legacy와 controller로 돌려 최종 판정과 미해결 목록이 같은지, 검사·수리가 한 번씩만
  세어지는지 확인한다.
- resume: budget cut → resume → 미해결 dependency 유지, 바뀐 artifact의 이전 PASS는 재사용하지 않음.
- 실제 Qwen pilot: `run_math_pilot.py --execution-mode controller`로 같은 샘플 2개 × arm 2개 × 4라운드를 돌리고
  legacy pilot(`math_pilot_h`)과 비교한다.

## 4. 범위 밖

- controller가 초안 작성 자체를 주도하는 것(최초 생성 scheduler). 계획도 readiness를 "최초 생성 전체를 제어하는
  scheduler로는 연결되어 있지 않다"고만 적고 있다.
- 병렬 실행.
- CLI의 resume 옵션.

## 5. 사용자 결정 (2026-11-27)

1. controller policy: **규칙 기반을 먼저** 한다. LLM controller(§2.3 방식)는 다음 라운드에 한다.
2. episode 범위: **검사·수리·재검증까지**만 맡는다. 조립·컴파일·컴파일 수리는 두 모드 공통인 Phase 3에 둔다.

## 6. 구현 (2026-11-27)

- `src/core/controller_mode.py` (새 모듈)
  - `RuntimeConstraintProvider`: `runtime.checked_constraints`를 그대로 내준다. legacy가 검사하는 제약 집합과 같다.
  - `VerificationRuleController`: §2.2의 규칙이다. 단계마다 action 하나를 고른다. 순서는 정지 → stale 섹션 재작성 →
    검사 → 라우팅된 수리 → FINISH이다. 같은 artifact 버전을 같은 family로 두 번 검사하지 않는다.
  - `RoutedBlockRepairProducer`, `SectionRedraftProducer`: 수리를 실행하고, 반대쪽 수준만 mirror한다.
  - `ControllerModeRunner`: DOCUMENT artifact, episode 실행, `ControllerEpisodeReport`.
- `MathVerificationRuntime`
  - `_apply_route`를 `carry_out_route`(수리 실행, 상한, 카운터, 미해결 기록)와 legacy 후처리(mirror, 의존 섹션 재작성)로
    나눴다. legacy 동작은 그대로다.
  - controller에 공개한 것: `checked_constraints`/`checked_context`, `constraint_family`, `route_for`,
    `repair_budget_left`, `redraft_section`, `block_content`/`section_content`, `section_source_refs`,
    `sync_section(mirror_blocks=, mirror_section=)`.
  - `absorb_tool_log(start)`: episode 동안 run log에 남은 CHECK를 family별 카운터에 더한다. 검사 횟수의 정의는 legacy와
    같다.
- pipeline (`run_full_pipeline.py`)
  - `execution_mode`(기본 `legacy`)와 `--execution-mode`를 추가했다.
  - controller 모드에서 Phase 2는 mirror만 한다(`_after_section_written`). 초안이 끝나면 episode "after drafting"을
    돌린다. 컴파일 수리 루프 안에서는 재조립 직전에 episode "after compile repair N"을 돌린다. 요약은
    `runtime.summary()`다.
  - run 기록: `execution_mode`, `controller_episodes`.
- pilot 하네스: `--execution-mode` 옵션, run과 arm별 `controller` 집계(episode 수, step, action 종류, finish 사유).

## 7. 테스트

`test/test_controller_mode.py` (11개):
- 틀린 합계: check → 라우팅된 patch → finish(resolved). 수리 1/1/1. 검사 수는 run log의 CHECK 수와 같다.
  블록의 새 버전은 하나다.
- 분리 방식: 재선언, 본문 불변. 본문 오류를 확인한 경우는 FAIL로 남고, 수리 상한 2회, `repair_budget_exhausted`.
- 수리 상한을 다 쓴 블록은 다시 patch하지 않는다.
- 인용 누락: target 섹션의 인용할 블록 하나만 patch한다. 다른 블록은 버전이 그대로다. 섹션 재생성은 없다.
- `must_precede` FAIL: 수리하지 않고 미해결로 남긴다.
- 수리된 source를 읽은 섹션은 다시 작성한다(SECTION patch).
- C4 잔여: `max_actions=1`로 끊긴 episode는 `budget_exhausted`로 끝나고 target을 미해결로 보고한다. 다음 episode는 target을
  **새 버전에서** 다시 검사하고 resolved로 끝난다.
- 두 모드 비교(`DocGenPipeline.run`):
  - 틀린 계산: 두 모드에서 판정, 수리 횟수, 검사 횟수, verified가 같다. 조립 전에 고쳐진다. controller 모드의 검사는
    episode 안에서만 일어난다.
  - 인용 누락: 두 모드에서 의존 요약의 주요 값이 같다.
- 실행되지 못한 검사: 무한 재시도하지 않는다. `check_not_executed`로 보고하고 끝난다.

변이 검사 8개 모두 잡힌다: 인용 라우팅, producer 중복 쓰기, 검사 미집계, 초안 작성 중 legacy 검사, stale 재작성,
수리 상한, 정지 무시, 같은 버전 재검사. 마지막 것은 처음에 잡히지 않아서 "검사 실패" 테스트를 추가했다.

## 8. 실제 Qwen pilot (controller 모드, 코드 `7e93694`)

같은 명령에 `--execution-mode controller`를 붙여 16회 돌렸다. 산출물 `outputs/math_pilot_ctl_r{1..4}`.
비교 대상은 legacy 모드 `outputs/math_pilot_h_r*`(코드 `9ca2aef`, 프롬프트 동일)이다.
run마다 새로 생성하므로 두 pilot의 문서는 서로 다르다. 같은 문서에 대한 두 모드의 일치는 §7의 테스트가 확인한다.

| 항목 (verifier arm) | legacy `h` | controller `ctl` |
|---|---|---|
| 완료 | 7/8 | 7/8 |
| 판정 claim: PASS / FAIL / 판정 없음 | 43 / 3 / 0 | 24 / 5 / 7 |
| 수리 attempted / applied / succeeded | 9 / 1 / 1 | 6 / 0 / 0 |
| 재선언: 받아들임 / 거부 / "본문 오류" 확인 | 1 / 0 / 8 | 0 / 4 / 4 |
| 수리가 본문을 바꾼 횟수 | 0 | 0 |
| 인용 의무 PASS | 4/4 | 4/4 |
| 검사 실행 (계산 / 인용) | 22 / 4 | 13 / 4 |
| LLM 호출, 토큰 | 150, 408k | 139, 384k |
| controller episode / step | — | 7 / 30 (check 17, patch 6, finish 7) |
| episode 종료 사유 | — | resolved 4, unresolved_remaining 3 |

no_trigger arm(계산 검사 꺼짐, 인용 검사 켜짐): 완료 8/8, episode 8개(check 4, finish 8), 모두 resolved.

- **controller가 실제 run에서 의도대로 동작했다.**
  - 초안 작성 중에는 mirror만 했다.
  - episode가 블록마다 한 번씩 검사했다.
  - FAIL이 나면 라우팅된 블록에 재선언을 시도했다. 블록마다 수리 상한 2회였다.
  - 끝나지 않은 것은 `unresolved_remaining`으로 보고하고 끝났다.
  - 반복 감지, 최대 step 같은 가드는 한 번도 걸리지 않았다.
  - 등록된 검사와 판정이 있는 검사 수가 모든 episode에서 같았다. 등록만 되고 실행되지 않은 검사는 없었다.
- **판정 없음 7개**는 모두 한 run(r2 verifier 금융)에서 나왔다. 이 run은 초안 작성 중에 중단되었다
  (`content_generation_error`). controller 모드는 초안이 다 쓰인 뒤에 검사하므로, 중간에 멈춘 run의 섹션은 검사되지
  않고 "최신 버전 미검증"으로 보고된다. legacy 모드는 섹션을 쓸 때마다 검사하므로, 같은 상황에서도 판정이 남는다.
  두 모드의 **실제 차이**이고, 빠뜨린 검사가 아니다.
- 남은 FAIL 5개는 지난 pilot들과 같은 성격이다. 추출 agent의 오독을 재선언으로 바로잡지 못한 경우다. 본문은 바뀌지 않았다.
- 반복 감시 항목(수리가 본문을 바꾼 횟수)은 두 모드 모두 0이다.

## 9. 라운드 2: LLM controller policy (2026-11-27)

### 9.1 사용자 결정

- 초안 작성 중에 멈춘 run(§8의 r2 금융): **검사 episode를 돌리지 않는다.** 그때까지 쓰인 섹션은 "최신 버전 미검증"으로
  보고되는 지금 동작을 유지한다.
- LLM controller는 §2.3 방식으로 한다. 규칙 policy가 매 단계 가능한 action 후보를 나열하고, LLM이 그중 하나를 고른다.

### 9.2 설계

- **후보 목록은 하나다.** `_VerificationPolicyBase.candidates(store, executor)`가 규칙 policy의 우선순위 순서로 후보를 낸다.
  1. 정지 상태 → FINISH 하나만
  2. stale 섹션 재작성(섹션마다 상한 2회)
  3. 판정이 없는 검사(artifact 버전과 family마다 한 번)
  4. 수리 상한이 남은, 라우팅된 수리(블록마다 하나)
  5. FINISH. 다른 후보가 남아 있는데 고르면 사유는 `stopped_with_pending_actions`이다.
- `VerificationRuleController`는 첫 후보(A1)를 고른다. 리팩터 전과 같은 동작이고, 기존 11개 테스트가 그대로 통과한다.
- `VerificationLLMController`는 같은 목록을 A1, A2, ... 로 보여 주고 `{"choice": "A<n>", "reason": ...}`를 받는다.
  - LLM이 정하는 것은 **순서와 멈출 시점**뿐이다. 검사 범위, 수리 대상과 방식(재선언, 블록 수정), 수리 상한은 공유 경로가 정한다.
  - 후보가 하나뿐이면 LLM을 부르지 않는다(`single_candidate`).
  - 응답을 못 쓰면 다시 묻는다(`max_attempts=2`). 형식 오류이거나 목록에 없는 id인 경우다. 그래도 안 되면 규칙의 선택(A1)을
    따르고 `fallback`으로 센다. LLM 호출이 실패해도 episode는 멈추지 않는다.
  - prompt에 들어가는 것:
    - 섹션 순서, stale 섹션
    - 검사된 제약 집계(PASS/FAIL/UNKNOWN/판정 없음)
    - PASS가 아닌 판정 각각: 검사기 메시지, 그 블록에 쓴 수리 횟수/상한
    - 최근 6단계
    - 후보 목록
  - A1이 언제나 규칙의 선택이므로 위치 편향이 있을 수 있다. 그래서 "규칙과 다른 선택"(`llm_differs_from_rule`)을 따로 센다.
- 비용: LLM 호출은 `tool_executor.run_generation`을 거친다. 실행기의 허가 검사를 받고, 비용 기록(stage
  `llm_controller_decision`)이 episode 장부에 남는다. 토큰은 run의 `usage_sink`에도 들어가므로 pilot의 LLM 호출·토큰
  집계에 포함된다. 결정 호출도 실행기의 action 수에 들어간다(`max_actions` 상한에 같이 걸린다).
- controller 모델은 작성 agent와 같은 client(`text_model`)다.
- 기록:
  - run 기록에 `controller_policy`를 남긴다. controller 모드일 때만 값이 있다.
  - episode report에는 `policy`, `llm_decision_counts`(llm / single_candidate / fallback / llm_differs_from_rule),
    `llm_decisions`(단계별 선택, 규칙의 선택, 이유, 오류)가 들어간다.
- 실행: `--execution-mode controller --controller-policy llm`. 기본값은 `rule`이다.

### 9.3 테스트

`test/test_controller_llm_policy.py` (9개)
- 매번 A1을 고르면 규칙 episode와 history, 판정, 수리, 검사 수가 같다. 마지막 FINISH 단계는 호출 없이 처리된다.
- 처음부터 FINISH를 고르면 그대로 끝난다(`stopped_with_pending_actions`). 실행되지 않은 검사가 registered 1 / 판정 0으로
  드러난다.
- A2를 고르면 두 번째 블록을 먼저 검사한다. 규칙과 다른 선택으로 기록된다.
- 형식 오류와 목록에 없는 id가 오면 규칙의 선택으로 진행하고 `fallback`으로 센다. 오류 메시지가 남는다.
- 호출마다 비용 기록이 남고, 토큰이 run의 usage sink에 들어간다.
- prompt에 후보, FAIL 메시지, 수리 횟수, 최근 단계가 들어간다.
- pipeline 경로: run 기록의 `controller_policy`와 episode의 결정 집계가 남는다. legacy run에는 policy가 없다.

변이 검사 3개 모두 잡힌다: LLM 선택 무시, 선택하지 않은 후보 commit, 후보 하나일 때도 호출.
전체: 1498 통과 / 50 실패. 실패 50개는 기존 기준선 목록과 같다.

## 10. 실제 Qwen pilot (LLM policy, 코드 `f7cf2af`)

§8과 같은 명령에 `--controller-policy llm`을 붙여 16회 돌렸다. 산출물 `outputs/math_pilot_llm_r{1..4}`.
비교 대상은 규칙 policy인 `math_pilot_ctl_r*`이다. run마다 문서가 새로 생성되므로 claim 수 같은 값은 직접 비교할 수 없다.
비교할 것은 controller의 행동이다.

| 항목 (verifier arm) | 규칙 `ctl` | LLM `llm` |
|---|---|---|
| 완료 | 7/8 | 8/8 |
| 판정 claim: PASS / FAIL / 판정 없음 | 24 / 5 / 7 | 29 / 6 / 8 |
| 등록된 검사 / 판정이 있는 검사 | 33 / 33 | **50 / 41** |
| episode 종료 사유 | resolved 4, unresolved_remaining 3 | resolved 3, unresolved_remaining 3, **stopped_with_pending_actions 2** |
| 재선언: 받아들임 / 거부 / "본문 오류" 확인 | 0 / 4 / 4 | 0 / 6 / 4 |
| 수리가 본문을 바꾼 횟수 | 0 | 0 |
| 인용 의무 PASS | 4/4 | 4/4 |
| controller step | 30 | 35 |
| LLM 결정 호출 | — | 33 (후보 하나라 부르지 않은 단계 15, fallback 0) |

- **형식 문제는 없었다.** fallback이 0이다. 33번 모두 목록에 있는 id를 JSON으로 답했다.
- **규칙과 다른 선택은 8번**이었다.
  - 6번은 남은 검사보다 수리를 먼저 고른 것이다. 같은 수리를 일찍 했을 뿐이고, 결과는 순서만 다르다.
  - 2번은 **검사가 남아 있는데 FINISH를 고른 것**이다. 판정 없는 9개는 모두 여기서 나왔다.
    - r1 금융: 수리 1번 뒤에 멈췄다. 이유는 "수리 상한을 다 썼고 다른 action으로 해결할 수 없다"였다.
      실제로는 상한이 1/2만 쓰인 상태였고, 검사 후보 4개가 남아 있었다. 검사 8개가 실행되지 않았다
      (등록 9 / 판정 1). 이 run의 claim 8개가 판정 없음으로 남았다.
    - r4 통계: 검사 1개를 남기고 멈췄다. 이유는 "남은 UNKNOWN에는 수리 경로가 없다"였다. 남은 것은 수리가 아니라
      검사 후보였다.
  - 두 번 모두 이유가 prompt의 사실과 맞지 않는다. 일찍 멈춘 것이 득이 된 경우는 없었다.
- 규칙과 같은 선택이 21번, 후보가 하나뿐이라 호출하지 않은 단계가 15번이다.
- 정리: 이 설정에서 LLM policy가 규칙 policy보다 나은 결정을 한 사례는 없다. 다르게 고른 것은 결과가 같은 순서 변경이거나,
  사실을 잘못 읽고 일찍 멈춘 것이다. 멈추는 판단을 LLM에 맡기면 "등록만 되고 실행되지 않은 검사"가 생긴다(§2.6에서 막으려던
  것). 보고서에는 그대로 드러난다(등록 50 / 판정 41, `stopped_with_pending_actions`).

## 11. 사용자 결정: 검사가 남아 있으면 FINISH를 내지 않는다 (2026-11-27)

- §10의 두 조기 종료 때문에 정했다. 검사 후보가 하나라도 있으면 후보 목록에 FINISH를 넣지 않는다.
  - stale 섹션은 판정이 live가 아니므로 검사 후보로 잡힌다. 그래서 같은 규칙에 포함된다.
  - 수리나 재작성만 남았을 때는 FINISH가 후보에 있다. LLM이 이것을 고르면 `stopped_with_pending_actions`로 끝나고,
    시도하지 않은 수리의 FAIL은 미해결로 보고된다.
- 이제 LLM이 정하는 것은 순서와 "남은 수리를 더 할지"뿐이다. 등록된 검사는 episode가 끝나기 전에 모두 실행된다.
- 규칙 policy의 동작은 바뀌지 않는다. 규칙은 다른 후보가 있을 때 FINISH를 고르지 않는다. 기존 11개 테스트가 그대로 통과한다.
- 부수 효과: 검사 후보만 있는 단계는 후보가 하나뿐이면 LLM을 부르지 않는다. §10 pilot에서 "검사 vs FINISH"였던
  단계들이 여기에 해당한다.
- system prompt의 FINISH 설명도 바꿨다. "검사가 남아 있으면 제시되지 않는다"는 내용이다.
- 테스트 (`test_controller_llm_policy.py`, 10개)
  - 검사가 남은 prompt에는 FINISH가 없다. episode가 끝날 때 등록 2 / 판정 2이다.
  - 수리가 남았을 때 FINISH를 고르면 수리 0회, 미해결로 끝난다.
  - 나머지 테스트는 호출 수를 고쳤다.
  - 변이 검사: 이 규칙을 없애면 6개가 실패한다. 처음에는 새 테스트의 `assertNotRegex`에 multiline 플래그가 없어서 이 변이를
    잡지 못했다. 고친 뒤에는 잡는다.
- 전체 1499 통과 / 50 실패. 실패 50개는 기준선과 같다.
- 견해: 지금 설정에서는 규칙 policy를 기본값으로 둔다. 검사 범위와 수리 방식이 고정되어 있고 예산 상한도 없다. 그래서
  LLM이 결과를 좋게 바꿀 수 있는 선택지가 거의 없다. LLM policy는 예산이 빠듯해 수리 대상을 골라야 하는 설정을 위한
  실험 옵션으로 남긴다.

## 12. 사용자 결정: controller 모드를 기본값으로 (2026-11-27)

- 기본 실행 모드를 `controller`로, 기본 policy를 `rule`로 바꿨다. §2.1에서는 legacy를 기본값으로 두었었다.
  - 바꾼 곳: `DocGenPipeline(execution_mode="controller")`, `__init__` 없이 만든 객체의 class 기본값,
    `run_full_pipeline.py --execution-mode`, `run_math_pilot.py --execution-mode`.
  - legacy는 `--execution-mode legacy`로 계속 쓸 수 있다.
- 기본값을 바꾸자 테스트 4개가 실패했다. 모두 legacy의 내부 순서나 함수를 전제한 테스트였다. 하나씩 확인했다.
  - pilot orchestration 테스트: scripted 응답이 legacy 순서였다. legacy는 섹션을 쓰자마자 수리하고, controller는 초안을
    다 쓴 뒤에 수리한다. 그래서 수리 응답이 다른 섹션의 초안으로 쓰였다. `_responses(mode=)`로 두 순서를 모두 낼 수 있게
    했고, 기본은 controller 순서다. controller 순서로 주면 수리·검증이 정상이다.
  - B4 pipeline 테스트 2개: run log에 CHECK만 있다는 것, `verify_and_repair_section`에 넣은 버그를 전제한다. legacy를
    고정하는 테스트이므로 `execution_mode="legacy"`를 명시했다.
  - legacy run에 policy가 기록되지 않는다는 테스트: legacy를 명시했다.
- 추가한 테스트 (`test_controller_mode.py::DefaultModeTest`)
  - 기본값이 controller/rule인지 확인한다.
  - controller episode가 예외로 죽어도 생성은 끝까지 가고, 요약은 미검증(`check_not_executed`)으로 남는지 확인한다.
    legacy의 같은 보장을 controller 모드에서 확인하는 테스트다.
- 전체 1501 통과 / 50 실패. 실패 50개는 기준선과 같다.
