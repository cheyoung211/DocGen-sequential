# 순서 4 / I2 보완: pilot에 Fix A(Markdown 강조) 측정 추가

날짜: 2026-11-27. 계획 §4 순서 4의 I2는 "세 오류군의 실제 pilot"을 요구한다. 지금까지 pilot 하네스
(`scripts/run_math_pilot.py`)는 계산(Fix B)과 인용(Fix C)만 쟀다. 이번에 Fix A를 더했다.

## 1. 무엇을 세는가 (`analyze_markdown`, run의 `markdown` 항목, arm별 합계)

run 산출물에 이미 남아 있는 기록만 읽는다. 새로 돌릴 필요가 없다.

| 항목 | 출처 |
|---|---|
| `generation_passes`, `generation_blocks_with_matches`, `generation_safe_matches`, `generation_ambiguous_matches`, `generation_blocks_converted` | TextAgent가 생성 중에 남기는 `*.markdown_emphasis_conversion_*.json` (`phase="generation"`) |
| `generation_rejections` | 모호한 강조 구간 때문에 거부된 시도. `failed_attempt` 기록의 오류 code `markdown_emphasis` |
| `assembler_passes`, `assembler_residual_matches` | composer의 조립 직전 잔여 검사 (`assembler_residual_check`, `assembler_figure_caption_check`) |
| `final_tex_raw_markers`, `final_tex_marker_lines` | 최종 섹션 `.tex`에 글자 그대로 남은 `**`/`__` 수와 예시 줄. **Fix A 감지기와 무관한 단순 문자열 검사다.** 조립 직전 잔여 검사는 생성 단계와 같은 규칙을 쓰므로 독립적이지 않다. 수식 속 `x^{**}` 같은 정상 용례도 세므로 누출의 상한이다. |

Fix A는 trigger가 아니라 생성의 일부라서 두 arm 모두에서 같다.

## 2. 지난 pilot 전체에 적용한 결과 (실제 Qwen, 64회)

| pilot | run | 생성 검사 | 강조가 있던 블록 | 변환한 구간 | 모호 | 거부 | 조립 직전 잔여 | 최종 `.tex` 파일 | 남은 `**`/`__` |
|---|---|---|---|---|---|---|---|---|---|
| `d` | 16 | 293 | 6 | 22 | 0 | 0 | 0 | 120 | 0 |
| `f` | 16 | 259 | 8 | 29 | 0 | 0 | 0 | 109 | 0 |
| `g` | 16 | 253 | 4 | 28 | 0 | 0 | 0 | 120 | 0 |
| `h` | 16 | 217 | 3 | 10 | 0 | 0 | 0 | 115 | 0 |

- 제목·캡션의 마크업 거부(`plain_title`/`plain_caption`)도 0건이다.
- 변환 비용(결정론적 처리): run당 약 0.007초.
- 해석: Qwen은 블록의 1~3% 정도에 Markdown 강조를 쓴다. Fix A가 전부 안전하게 변환했고, PDF로 새어 나간 것은 없다.
  모호한 경우(수리 경로)는 한 번도 나오지 않았다. 그래서 **수리 경로 자체는 실제 모델에서 확인되지 않았다.**
  단위 테스트로만 확인된 상태다.
- Gold Labeling(다른 모델, 10개 샘플 중 7개에 결함)과 비교하면 발생 빈도가 훨씬 낮다. 모델 차이로 보이며,
  이 pilot만으로 결론 내리지는 않는다.

## 3. 테스트

- `test/test_math_pilot.py::MarkdownMeasurementTest`: 기록 종류마다(생성 변환, 모호, 없음, 조립 직전 잔여, 캡션,
  거부, 최종 `.tex`, `.draft.tex` 제외) 정확히 세는지 확인한다.
