# AV Stage 4 (순서 4의 세 번째 부분): C4–C5 — dependency 검사를 실제 실행 경로에 연결

Notion "Revision (Additional verifiers)" §3 C4·C5, §4 순서 4("B4–B5, C4–C5: 전체 실행 연결").
코드 기준: 브랜치 `additional_verifier`, `f325904`(B5) 위.

**상태 요약**

- C4·C5의 남은 부분을 레거시 CLI 실행 경로(`DocGenPipeline.run()` → `MathVerificationRuntime`)에
  연결했다. 시나리오는 실제 `TextAgent`(스크립트 LLM)에서 실제 checker까지 가는 경로로 확인했다 (§4).
- **실제 모델로는 돌리지 않았다.** C5의 "실제 실행에서 확인"과 I2는 B5 pilot과 같은 명령으로 GPU가 비면
  함께 돌린다 (§6). 그때까지 C5와 I2는 미완료로 둔다.
- 하지 않은 것: I1(LangGraph controller 모드를 CLI에 연결), G1–G5, B6.

## 0. 무엇이 비어 있었나

Stage 2(`docs/av_stage2_dependency_mapping.md` §5.1–5.2)가 C4/C5로 만든 것은 *controller 스택*이다.
`ConstraintKind.DEPENDENCY`, `DependencyConstraintProvider`, `_check_dependency`가 있고,
`ToolExecutor`·`FixedGraphAwareRepairPolicy`·checkpoint를 거치는 테스트도 있다. 그런데 실제로 쓰는
진입점인 `run_full_pipeline.py`는 이 검사를 한 번도 부르지 않았다.

- B4 런타임은 `must_reuse`/`must_be_consistent_with`(공유 값)만 검사했다.
- 레거시 경로에서 C2가 하던 일은 생성 순서와 프롬프트 문맥뿐이었다. 그래서 **필수 인용이 빠져도 실제 실행
  어디에서도 검출·복구·보고되지 않았다** (Gold Labeling sample_005: "summary에 Cref가 한 번도 없음").
- 매핑되지 않은 의무(UNMATCHED/AMBIGUOUS)는 B4 요약에서 아무 흔적 없이 빠졌다.
  `_declared_shared_value_obligations`가 MATCHED만 골랐기 때문이다.

## 1. C4 체크리스트 ↔ 구현

| C4 항목 | 구현 | 확인 |
|---|---|---|
| dependency 위반 evidence를 check·patch에 연결 | `MathVerificationRuntime._check_section_dependencies`가 B4와 **같은** mirror store·`ToolExecutor`·`DependencyConstraintProvider`·`_check_dependency`로 검사한다. 지역 단계(섹션 작성 직후)와 `finalize`에서 돈다 | §4 표 |
| 누락된 인용은 해당 target을 복구 | `route_reference_failure` → target 섹션의 산문 블록 **하나**를 `regenerate_blocks`로 수리한다. 피드백에 허용 label을 정확히 적는다 (`dependency_missing_reference` hint) | 〃 |
| 잘못된 공통 정의는 근거에 따라 source와 영향받는 target을 복구 | B4의 `route_failure` 상류 라우팅이 그대로 담당한다 (공유 값 FAIL → source 자체가 틀렸거나 모순이면 source 블록 → `_redraft_stale_dependents_until_settled`로 dependent 재작성). 이번 라운드에 바꾼 것 없음 | B4/B5 테스트 |
| source·target 버전에 evidence를 묶고, 변경 후 무효화 | 저장소 규칙 그대로: `_check_dependency`가 source 버전을 `input_versions`(아직 없으면 `missing_inputs`)에 기록하므로, target이나 source가 새 버전이 되면 이전 판정은 live가 아니다. 다시 검사한다 | `test_a_new_source_version_unlives_…` |
| budget cutoff·resume 뒤에도 미해결 유지, 재검증 없이 이전 PASS 재사용 금지 | 블록당 family별 `max_repair_rounds`. 소진하면 `reference_fail` + `repair_budget_exhausted`. checkpoint에서 복원한 store도 live FAIL을 그대로 가진다. 레거시 CLI에는 resume 기능 자체가 없다 (§5) | `test_a_citation_the_model_never_writes_…` |

**`must_precede`는 수리하지 않는다.** 판정 대상이 블루프린트의 섹션 순서이기 때문이다. 블록을 다시 써도
순서는 바뀌지 않고, 이 파이프라인에는 replan 단계가 없다. 그래서 `order_fail`로 미해결에 남기고 그 이유를
detail에 적는다. 블록 수리로 보내면 모델 호출만 쓰고 아무것도 고치지 못한다.

## 2. 설계 결정

1. **같은 런타임, 다른 family.** 새 런타임 클래스를 만들지 않았다. mirror store가 하나여야 source 버전이
   바뀔 때 두 검사의 무효화가 같은 사실을 본다. 대신 결과는 family별로 나눴다.
   - `math_checks_enabled` / `dependency_checks_enabled`: 각자의 trigger.
   - 요약 두 개: `summary()`는 math, `dependency_summary()`는 dependency.
   - 수리 예산 키 `(family, section, block)`: 인용을 한 번 고쳤다고 계산 수리 예산이 줄지 않는다.
   - 카운터와 미해결 항목의 `family`: 기구 자체의 실패(`check_not_executed` — 내부 오류, 못 읽은
     blocks.json)는 `all`이라 두 요약 모두에 나온다.
2. **의무는 한 번씩만 센다.**
   - dependency 요약: `must_reference`, `must_precede`, 매핑 실패(모든 relation).
   - math 요약: 공유 값 relation. dependency 요약은 그 개수만 `shared_value_obligations_in_math_summary`로
     알린다. math가 꺼져 있으면 dependency 요약에 `shared_value_not_checked`로 올라간다. 어느 쪽이든 빠지지
     않는다.
   - `DependencyVerificationSummary.scope`에 범위를 문장으로 적었다. 그래서 dependency `verified=True`가
     "재사용까지 확인"으로 읽히지 않는다.
3. **수리할 블록 선택 규칙** (`choose_citing_block`):
   - 산문 블록만 후보로 삼는다. 표·수식·그림·기호표에 문장을 넣으려고 재생성하면 틀리지 않은 블록이
     손상된다.
   - 후보 중 dependency 설명·source 제목과 겹치는 단어가 가장 많은 블록을 고른다. 동점이면 앞 블록이다.
   - 이것은 판정이 아니라 *문장을 어디에 넣을지*에 대한 선택이다. 수리 뒤 검사가 다시 판정한다.
     `RepairRoute.reason`에 어떤 규칙을 썼는지 남긴다.
4. **두 family의 상호작용.** 어느 쪽 수리든 블록을 다시 쓰므로 서로의 결과를 깰 수 있다(계산을 고치면서
   인용이 빠지는 경우 등).
   - `verify_and_repair_section`은 math → dependency 순으로 돈다. dependency 수리가 있었으면 math를,
     math가 바뀌었으면 dependency를 다시 돌린다. 최대 2회이고 family별 예산으로도 묶인다.
   - `finalize`에서 dependency 수리가 공유 값을 깨면 다시 수리하지 않는다. closing sweep이 *보고*한다.
5. **forward reference.**
   - target을 작성할 때 source가 아직 없으면 판정은 UNKNOWN(`missing_inputs`)이고 수리하지 않는다.
   - source가 저장되면 그 UNKNOWN은 live가 아니게 된다. `finalize`의 문서 전체 dependency 패스가 다시
     검사하고, FAIL이면 그때 수리한다.
6. **프롬프트(C2 보완).**
   - `_build_dependency_context`의 `must_reference` 줄에 인용할 label(`\Cref{sec:<source>}`)과 "산문 언급은
     인용이 아님"을 넣었다. C2 체크리스트가 요구한 "사용할 label"이 실제로는 빠져 있었다.
   - `sec:<id>`는 C1의 허용 label에 항상 들어 있고 label registry에도 항상 있다.
   - 이것은 호출마다 달라지는 생성 입력이고 template hash는 바뀌지 않는다 (Stage 0 4차의 구분).
   - `REMEDIATION_HINTS["dependency_missing_reference"]`를 추가했다.
7. **수리 루프가 라운드 한도에서 끝날 때도 `repair_budget_exhausted`를 남긴다.** math와 공유 값 루프에도
   적용했다. 전에는 다음 패스가 수리를 다시 시도해 "건너뜀"이 될 때만 기록됐다. 그래서 그런 패스가 없는
   경로(`finalize(repair=False)`)에서는 "왜 수리를 멈췄는지"가 사라졌다. FAIL 자체는 그 전에도 보고됐다.

## 3. 파이프라인·로그

- `DocGenPipeline(dependency_verification_enabled=True)`와 CLI `--disable-dependency-verifier`를 추가했다.
  런타임은 두 trigger 중 하나라도 켜지면 만든다.
- `AdditionalVerifierRunMetadata`:
  - `dependency_verifier_enabled`: Stage 0부터 하드코딩 `False`였다. 이제 실제로 적용한 trigger다.
  - `dependency_verification_summary`: 신규.
  - math가 꺼진 실행에서는 `math_verification_summary`가 이전처럼 `None`이다.
- `math_verification.json`에 `dependency_summary`를 추가했다. 증거 로그에는 두 family가 다 들어간다. 파일
  이름은 기존 독자(pilot 하네스)를 위해 유지했다.
- C2 쪽 생성 기능(프롬프트 문맥, 준비 순서)은 이 trigger와 무관하게 늘 켜져 있다. trigger를 끄면 검사와
  수리만 빠진다.

## 4. C5 시나리오 ↔ 테스트 (`test/test_dependency_runtime.py`, 20개)

| C5 항목 | 테스트 |
|---|---|
| 필수 인용 누락 | `test_a_missing_required_citation_is_repaired_in_one_prose_block_and_the_rest_is_kept` (형제 산문 블록·표 블록 바이트 동일, 수리 프롬프트에 label·요구사항 포함), `test_the_block_chosen_is_the_one_about_the_source_not_simply_the_first` |
| 잘못된 label | `test_a_citation_of_a_real_but_not_allowed_label_is_a_failure` (`\Cref{sec:other}`는 실재하는 label이지만 허용 목록 밖이므로 FAIL → 수리) |
| 허용된 section/블록 참조 | `test_an_allowed_section_or_block_label_passes_with_no_repair_and_no_model_call` |
| 인용만 있고 재사용은 없는 경우 | `test_a_citation_passes_the_reference_and_leaves_the_reuse_obligation_unchecked` (dependency PASS, math 요약에 `shared_value_not_checked`), `test_with_the_math_family_off_the_reuse_obligation_is_listed_in_the_dependency_summary` |
| 여러 target 중 하나만 누락 | `test_only_the_target_that_is_missing_the_citation_is_repaired` (인용한 target의 버전 불변) |
| source 내용과 다른 요약 | **검출하지 않는다** — `test_a_summary_that_misstates_its_source_is_not_claimed_as_checked`가 PASS의 의미가 "인용이 있음"뿐이라는 것과 요약 범위 표기를 고정 |
| 값 변경 (버전 묶음·무효화) | `test_a_new_source_version_unlives_the_targets_reference_pass_and_it_is_rechecked` (source 수리 → target PASS가 live에서 빠짐 → 재검사 PASS, input_versions 다름, 무관한 섹션 CheckCall 0) |
| forward reference | `test_a_forward_reference_is_not_failed_before_its_source_exists_and_is_checked_once_it_does`, `test_a_missing_forward_reference_is_repaired_at_finalize` |
| 순서 | `test_an_order_violation_is_unresolved_and_never_sent_to_a_block_repair` (모델 호출 0) |
| 매핑 실패 | `test_an_obligation_that_did_not_map_is_listed_not_dropped` + 실제 C1 매핑을 쓰는 파이프라인 테스트 |
| budget cutoff·resume | `test_a_citation_the_model_never_writes_ends_unresolved_within_the_budget` (호출 수 상한, 지역 단계에서 바로 `repair_budget_exhausted`, checkpoint 복원 후에도 live FAIL) |
| 두 family | `test_a_math_repair_that_drops_the_citation_is_caught_and_the_citation_restored`, `test_with_the_dependency_family_off_nothing_is_checked_or_repaired` |
| 실제 CLI 경로 | `PipelineRunTest` 2개: 실제 `BenchmarkItem` → 실제 `build_dependency_mapping_report` → `DocGenPipeline.run()` (planner·assembler·compiler만 stub). run_result 메타데이터·`math_verification.json`. trigger off면 호출 2회, 요약 `None` |
| 부품 | `choose_citing_block` 규칙, 프롬프트 줄의 label |

## 5. 한계 (정직한 목록)

- **실제 모델 미실행.** 모델이 수리 피드백대로 인용을 넣는지, 인용 수리가 블록의 다른 내용을 얼마나
  바꾸는지는 측정하지 않았다.
- **"source 내용과 다른 요약"(sample_008류)은 검출하지 않는다.** 의미 비교가 필요하다(B6 / 더 넓은 의미
  검토). `must_reuse`의 의미적 재사용도 마찬가지로 범위 밖이다.
- **component 수준의 `reference_required`/`depends_on`은 검사하지 않는다.** C1이 의무
  (`ComponentDependencyObligation`, `ComponentMapping.reference_required`)를 만들기는 하지만, Stage 2부터
  지금까지 어떤 검사기도 읽지 않는다. 이번 라운드도 섹션 단위 `cross_section_dependencies`만 다룬다.
  C5 목록이 섹션 단위 시나리오이므로 범위를 넓히지 않았고, 미해결 목록에도 아직 나오지 않는다.
  **다음에 정할 것.**
- **레거시 CLI에는 resume이 없다.** "budget cutoff·resume 뒤 미해결 유지"는 두 가지로만 확인했다: 예산
  소진 시 미해결로 남는 것, 그리고 store checkpoint를 복원해도 live FAIL이 유지되는 것. 실제 재개 경로는
  controller 모드 쪽이다 (Stage 2 §5.1 테스트).
- **controller 모드는 이번 라운드에 바뀌지 않았다.** 그쪽 수리 범위는 여전히 `FixedGraphAwareRepairPolicy`
  (checked_artifact 종류 기준)이고, 상류 라우팅과 인용 블록 선택은 레거시 런타임에만 있다. 두 모드를 한
  진입점에서 고르는 것은 I1이다.
- 레거시에서 인용 수리도 블록 수리라서, 그 섹션을 *읽은* dependent는 C2 정책대로 통째로 다시 작성된다.
  B4 §4와 같은 이유다.
- 블록 선택은 단어 겹침 규칙이다. 엉뚱한 블록을 고를 수도 있지만 판정은 매번 다시 하므로 틀린 PASS로
  이어지지는 않는다. 최악의 경우 예산을 쓰고 미해결로 남는다.

## 6. 실제 pilot (I2와 함께, 미실행)

B5 pilot 명령이 이제 dependency family도 측정한다. 기본값 `--dependency-verifier on`이고 두 arm에 똑같이
적용한다. arm 간 차이는 math trigger 하나다. `analyze_run`은 run마다 `dependency_verification`과
`dependency_unresolved_kinds`를 읽고, `summarize_arms`는 arm마다 `dependency` 합계를 낸다.

```bash
python scripts/run_math_pilot.py \
  --ids fin_econ_corporate_financial_analysis_0001 stats_ml_bias_variance_tradeoff_0024 \
  --planner-model qwen3.6-35b-a3b --text-model qwen3.6-35b-a3b --integrator-model qwen3.6-35b-a3b \
  --source-change --out-dir outputs/math_pilot_b5
```

pilot이 dependency 쪽에서 답해야 할 것:

- 실제 초안의 인용 누락률(첫 판정 FAIL 비율)과 수리 성공률.
- 수리 때문에 늘어난 호출 수.
- 매핑 실패 의무가 실제 샘플에서 얼마나 나오는가.
- 순서 위반이 실제로 생기는가.

## 7. 회귀

- 신규 20개 (`test/test_dependency_runtime.py`). 기존 테스트 수정은 세 곳이다:
  - `test_math_runtime.py`·`test_math_pilot.py`의 `__new__` 파이프라인 helper에
    `dependency_verification_enabled = False`를 명시했다 (B4/B5 범위 유지).
  - pilot 하네스 테스트에 `dependency` 필드 확인 1줄을 추가했다.
- 변이 검사: 아래 8개를 각각 되돌리면 해당 테스트가 실패한다.

  | 되돌린 것 | 실패한 테스트 수 |
  |---|---|
  | 지역 단계 dependency 패스 | 12 |
  | finalize 패스 | 1 |
  | must_precede를 수리로 보냄 | 1 |
  | 블록 선택 규칙을 "첫 산문 블록"으로 | 3 |
  | 매핑 실패 누락 | 2 |
  | 루프 끝 예산 기록 | 1 |
  | math off일 때 재사용 의무 목록화 | 1 |
  | 프롬프트 label | 1 |

  루프 끝 예산 기록은 처음엔 잡히지 않았다. finalize가 같은 이벤트를 다른 경로로 남겼기 때문이다.
  지역 단계 직후를 확인하는 단언을 추가해 이제 잡는다.
- 전체: **1401 passed / 50 failed**. 실패 50개는 이 라운드 변경을 stash한 HEAD(`f325904`)에서 실행한 목록과
  테스트 id 단위로 동일하다. `pyflakes` clean.
