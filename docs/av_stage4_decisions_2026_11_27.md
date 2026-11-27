# 순서 4 이후 사용자 결정 기록 (2026-11-27)

앞 문서: `docs/av_stage4_pilot_decisions.md` (§4 결과 변경 수리, §5 남은 것).

## 1. 결정

| 항목 | 결정 | 상태 |
|---|---|---|
| 결과를 바꾸는 claim 수리 (pilot r2 금융 "0.36 percent") | **(b)**: 같은 operand로 다른 지원 연산을 계산해 선언된 원래 결과가 나오면, 결과 숫자를 바꾸는 수리 제안을 거부한다. 거부 사유에 그 연산을 적어 다음 attempt에 넘긴다. | 미구현 |
| component 단위 인용 의무 | **verifier는 검사하지 않는다. 평가(G)에서 사람이 확인한다.** §2 참고. | 기록만 |
| LangGraph controller 모드 결과 | **필요하다.** I1(controller 모드에 검사를 연결하고 비용·재시도가 이중 집계되지 않게 하기)을 범위에 넣는다. | 미착수 |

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
