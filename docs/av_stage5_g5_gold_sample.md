# 순서 5: 평가 표본과 라벨 세트 (G4 run)

날짜: 2026-12-01. 사용자 결정: 160개 중 **16개 문서**를 평가한다.

## 1. 표본

- **대상 run:** `outputs/g4_frozen_11301513` (`g4-frozen-2026-11-30`, [av_stage5_g4_frozen_run.md](av_stage5_g4_frozen_run.md))
- **층화:** benchmark는 도메인 4 × 난이도 4 = 16칸이고, 칸마다 10개 항목이 있다. 칸마다 1개씩 뽑아 16개다.
- **대상 조건:** `main.pdf`와 `math_verification.json`이 모두 있는 문서. 160개 중 145개가 해당한다.
  - PDF가 없는 15개는 읽을 수 없으므로 뽑지 않는다.
  - 완주율은 라벨이 아니라 run 기록으로 보고한다(G4 문서 §3.1).
  - 칸별 대상 수는 7–10개다. `key/manifest.json`의 `cells`에 있다.
- **추출:** `random.Random(20261201)`로 칸마다 하나를 뽑은 뒤, 16개의 순서를 섞어 D001–D016을 붙인다. 따라서 문서 코드로 도메인이나 난이도를 알 수 없다.
- **dev/test 구분(G3):** 사용자가 관리한다. 이 표본은 그 구분과 관계없이 run 전체에서 뽑았다.

명령 (`scripts/export_gold_sample.py`):

```bash
python scripts/export_gold_sample.py --run outputs/g4_frozen_11301513 \
  --dataset dataset2/long_benchmark/benchmark_v2_long.jsonl \
  --out outputs/gold_g4_frozen --seed 20261201
```

같은 seed로 다시 돌리면 같은 표본과 같은 과제가 나온다. 출력 폴더가 비어 있지 않으면 덮어쓰지 않고 멈춘다.

## 2. 과제 수

모두 937개다.
- 문서 품질 과제: 818개
- verifier 판정 과제: 119개 (CALC-NUM 107, DEP-REF 12)

| 기준 | 문서 품질 | verifier 판정 | 2차 평가 |
|---|---|---|---|
| SEC-POINT | 260 | | 52 |
| SEC-PRESENT | 132 | | 26 |
| FORBID | 88 | | 18 |
| CMP-PRESENT | 72 | | 14 |
| CMP-DEP | 35 | | 10 |
| CMP-REF | 33 | | 10 |
| HC-TERM | 16 | | 10 |
| HC-NOTA / HC-ORDER | 12 / 12 | | 10 / 10 |
| HC-CAT / HC-HYPO | 6 / 4 | | 6 / 4 |
| DEP-REF | 12 | 12 | 10 / 10 |
| DEP-CONS | 8 | | 8 |
| CONS-CONTENT | 16 | | 10 |
| CALC-NUM | 16 (문서당 1) | 107 (claim당 1) | 10 / 21 |
| MATH-FORM, LOGIC, FMT-MD-EMPH, FMT-MD-STRUCT, FMT-RENDER, REPAIR-DMG | 각 16 | | 각 10 |

- **문서별:** 문서 품질 과제는 32–61개(basic 32–35, extreme 61)다. verifier 판정 과제는 0–46개로 고르지 않다. D008이 46개, D002가 24개이고, D010은 0개다.
- **verifier 판정 과제의 verifier 결과(key에만 있음):**
  - CALC-NUM 첫 판정: PASS 39, FAIL 38
  - CALC-NUM 수리 뒤 재판정: PASS 8, FAIL 22
  - DEP-REF: PASS 12
- **건너뛴 판정:** 0건. 모든 판정의 원문이 보고서에 남아 있었다.
- **표본에 없는 기준:** HC-XREF, HC-OTHER, CONS-VALUE, DEP-ORDER. 이 기준들의 과제를 만들 요구사항이나 판정이 16개 문서에 없었다.

## 3. 2차 평가

- **방식:** 평가 종류마다, 그 안에서 기준마다 20%, 최소 10개를 뽑는다(Q3).
  - 평가 종류를 나눈 이유가 있다. CALC-NUM은 문서 품질(문서당 1개)과 verifier 판정(claim당 1개)이 기준 id를 같이 쓴다. 둘을 합쳐 뽑으면 2차 평가 표본이 claim 과제로 채워진다.
- **규모:** 299개. 16개 문서 모두에 걸쳐 있으며, 문서당 10–29개다.
- **배포:** 2차 평가자의 workbook에는 뽑힌 행만 들어 있다. 1차 라벨은 들어 있지 않다.

## 4. 출력 (`outputs/gold_g4_frozen/`, git에 넣지 않음)

| 경로 | 받는 사람 | 내용 |
|---|---|---|
| `evaluator/primary/D0xx_primary.xlsx` | 1차 평가자 | 그 문서의 모든 과제 |
| `evaluator/second/D0xx_second.xlsx` | 2차 평가자 | 뽑힌 과제만 |
| `evaluator/materials/D0xx/` | 두 평가자 | `main.pdf`, `main.tex`, `sections/*.tex` |
| `evaluator/README.txt` | 두 평가자 | 평가 순서 |
| `after_blind/repair_snapshots/D0xx/` | 두 평가자, **REPAIR-DMG를 평가하기 직전에** | `*.draft.tex`, `*.pre_repair_N.draft.tex` |
| `key/key.json`, `key/manifest.json`, `key/second_rater_task_ids.json` | **평가자에게 주지 않는다** | 숨긴 열, verifier 결과, 문서 코드 → sample 대응 |

**확인한 것**
- 32개 workbook 어디에도 run id와 sample id가 없다.
- 비어 있는 workbook을 `read_label_workbook`으로 불러왔다. 모든 행이 미평가로 들어오고, 비어 있는 `annotator_id`는 오류로 잡힌다.

**복구 스냅샷을 따로 둔 이유**
- R9(REPAIR-DMG)는 복구 전 스냅샷과 최종본을 비교해야 한다.
- 하지만 스냅샷을 먼저 보면 어느 블록이 고쳐졌는지 알게 되고, 다른 기준을 판정할 때 영향을 받는다. 그래서 평가 자료 폴더에 넣지 않았다.
- `export_repair_snapshots`는 `.tex` 스냅샷만 복사한다. `.json` 스냅샷에는 verifier 선언이 들어 있으므로 복사하지 않는다.
- 16개 문서 모두 스냅샷이 있다. 섹션마다 초안(`*.draft.tex`)이 남기 때문이다.

## 5. 평가 순서 (README.txt)

1. `annotator_id`를 적는다.
2. 문서 품질 행을 채운다.
3. verifier 판정 행을 채운다. `원문` 열에 보인 그 버전만 보고 판정한다.
4. 스냅샷 폴더를 받은 뒤 REPAIR-DMG 행을 채운다.

## 6. 테스트

`test/test_gold_labels.py::MaterialsExportTest::test_repair_snapshots_copy_only_draft_tex`를 추가했다.
- 확인하는 것: `.draft.tex`만 복사하는지, 스냅샷이 없는 run에서는 폴더를 만들지 않는지.
- mutation 확인: glob을 `*.tex`로 바꾸면 이 테스트가 실패한다.
