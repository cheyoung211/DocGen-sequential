# 표 셀의 `$` 누락으로 인한 컴파일 실패 수정

날짜: 2026-12-03. 커밋 `3056cc4`.

## 1. 증상

컴파일이 "Missing $ inserted"로 실패했다. G4 고정 run에서 5건, dev pilot에서 1건이다.

| run | 문서 | 위치 | `$`가 빠진 셀 |
|---|---|---|---|
| G4 | stats_ml_descriptive_statistics_0002 / sample_041 | 기호표 | `x_i`, `b_j` |
| G4 | stats_ml_hypothesis_testing_0025 / sample_064 | 기호표 | `p_{(i)}` |
| G4 | math_calculus_0015 / sample_014 | 기호표(prerequisites 섹션) | `f^{(n)}(a)` |
| dev pilot 1202b | stats_ml_descriptive_statistics_0001 / sample_002 | 기호표 | `x_i`, `s^2` |
| G4 | fin_econ_financial_statement_interpretation_0036 / sample_155 | equation 블록 | 다른 원인 (§6) |

- 같은 표의 다른 행은 `$\mu$`, `$\bar{x}$`처럼 올바르게 쓰여 있었다. 모델이 일부 행에서만 `$`를 빠뜨렸다.
- TeX는 문제의 셀이 아니라 표의 `\end{tabularx}` 줄에서 오류를 보고한다.

## 2. 원인

- **c35e04f 이후 표는 그대로 들어간다.** 이 커밋부터 writer는 표를 Markdown이 아니라 LaTeX `tabularx`로 쓴다. composer는 LaTeX 표를 쓰인 그대로 넣는다.
  - 이전의 Markdown 표는 셀마다 `_sanitize_prose`를 거쳤다. 그래서 맨 `x_i`는 `x\_i`가 되어 밑줄이 글자로 찍혔지만 컴파일은 됐다.
- **검사가 `_`/`^`를 보지 않았다.** `bare_math_notation`은 `\mu` 같은 math 전용 명령만 본다. `_`/`^`는 산문에서 sanitize가 처리하므로 일부러 제외했었다. 그래서 표의 `x_i`는 컴파일까지 갔다.
- **컴파일 복구가 고치지 못했다.** 실패한 G4 문서 3개 모두 복구 재생성(`regenerate_blocks`)을 2번 거쳤다. 그런데도 같은 표가 다시 나왔다(`pre_repair_1/2` 초안에 `x_i`가 그대로 남음).
  - 모델이 받은 메시지는 "Missing $ inserted" 한 줄뿐이었다. 어느 셀이 문제인지 알 수 없었다.

## 3. 수정

### 3.1 검사: `find_table_math_outside_math_mode` (`src/agents/text_agent.py`)

- **읽는 범위:** `tabular`, `tabularx`, `longtable`의 모든 셀.
  - math mode를 셀 안에서 직접 추적한다. `$...$` 안의 `&`와 `\\`(행렬)는 셀 구분으로 보지 않는다.
  - 읽지 않는 것: `array`(math mode 환경), 열 지정이 셀을 math mode로 만드는 표(`>{$}c<{$}`), `\ref`/`\Cref`/`\label`/`\cite`/`\url` 인자, `\_`/`\&`/`\%` 같은 이스케이프.

- **보고하는 것:**

| 종류 | 예 | 결과 | 적용 범위 |
|---|---|---|---|
| math mode 밖의 `_`, `^` | `x_i`, `s^2` | 컴파일 실패 | 모든 표 블록(table, notation_table, comparison)의 모든 셀 |
| math mode 밖의 math 전용 명령 | `\mu` | 컴파일 실패 | 같음 |
| `$` 없는 기호 | `n`, `f(x)`, `x1` | 컴파일은 되지만 수식 글꼴이 아닌 본문 글꼴로 찍힘 | notation_table의 첫 열만 |

- **"기호"의 정의:** 글자 하나 + 선택적인 숫자/프라임 + 선택적인 인자 목록. 예: `n`, `x1`, `f'`, `f(x)`, `P(A)`.
  - "Mean", "WACC", "TP" 같은 단어와 약어는 용어로 보고 보고하지 않는다.

- **연결 방식:** 기존 `bare_math_notation` 검사에 붙였다. 오류 코드와 ablation 스위치가 같다.
  - 재시도 prompt는 블록당 오류 하나만 보여 준다. 그래서 기존 명령 검사의 메시지와 하나로 합쳤다.
  - 메시지에는 셀마다 위치와 고친 형태가 있다. 예: `row 4, column 1: 'x_i' -> '$x_i$'`.

### 3.2 마지막 시도: 셀 전체가 수식 하나면 `$...$`로 감싼다

- **동작:** 재시도를 다 쓴 마지막 시도(`attempt == max_attempts`)에서만 일어난다. 셀 전체가 수식 하나인 경우만 코드가 `$...$`로 감싸고 `metadata["table_math_wrapped"]`에 기록한다.
  - "수식 하나"의 조건: `$` 없음, `\text…`/`\emph`/`\multicolumn` 같은 text mode 명령 없음, 명령 이름 밖에 두 글자 이상 단어 없음.
  - 그 전 시도에서는 모델이 직접 고치게 한다.
- **순서:** 계산 placeholder를 채우기 전에 감싼다. 그래서 claim anchor(본문 offset)는 감싼 뒤의 본문 기준으로 기록된다.
  - placeholder가 든 셀은 `calc`라는 단어가 있으므로 감싸지 않는다.
- **단어와 수식이 섞인 셀**(`VaR_\alpha`, `x_i or y_j`)은 감싸지 않는다. 마지막 시도에서도 남아 있으면 섹션이 실패한다.
  - 이것은 수정 전에도 컴파일 실패였다.
- **markdown 검사와의 차이:** markdown 구조 검사는 재시도 후 그대로 두었다(사용자 결정 2026-11-30). 이 경우는 그대로 두면 문서 전체의 컴파일이 실패한다. 그래서 의미가 분명한 경우만 감싼다.

### 3.3 Writer prompt

- 말씀하신 "plain text나 Markdown이 아니라 LaTeX로 쓴다"는 내용은 `<Output format: LaTeX only, never Markdown>` 절에 이미 있다("It is NOT plain text, and it is NOT Markdown").
  - 이번 실패는 Markdown 문제가 아니었다. LaTeX 표 안에서 일부 셀만 math mode를 빠뜨린 것이다.
  - 그래서 강조 문장을 더하는 대신, 빠져 있던 구체적인 규칙을 넣었다.
- 추가한 규칙:
  - `<Output format>`: 수식은 문장, 목록, 표 셀 어디에 있든 math다. 글자 하나도 `$...$` 안에 쓴다(`$n$`, `$x_i$`, `$s^2$`). math 밖의 `_`/`^`는 문서 컴파일을 멈춘다.
  - `<Content rules>`: notation_table의 기호 열은 모든 셀이 math다.
  - `<LaTeX tables>`: 표는 쓰인 그대로 컴파일되며 아무것도 대신 고쳐 주지 않는다. wrong/right 예시를 넣었다.
  - 기존 "셀 텍스트에서 `\_`로 이스케이프" 문장은 첨자를 `x\_i`로 쓰라는 뜻으로 읽힐 수 있었다. "단어 안의 밑줄은 `\_`"로 바꿨다.
- extract mode의 prompt도 같은 `SYSTEM_PROMPT`에서 만들어지므로 같은 규칙이 들어간다.

## 4. 확인

### 4.1 저장된 표 전체에 검사 적용

- **대상:** G4, dev pilot 4회, latex/budget pilot의 `.blocks.json`에 있는 표 블록.
  - 수리 전 스냅샷(`*.pre_repair_N.blocks.json`)을 포함하면 341개(셀 5,213개)이고, 같은 표가 여러 번 들어 있다.
  - 최종본만 세면 319개다.
- **결과:**

| | 최종본 | 스냅샷 포함 |
|---|---|---|
| 컴파일을 깨는 셀 (`_`/`^`) | 6 (4개 문서 = 컴파일에 실패한 4개 전부) | 25 |
| `$` 없는 기호 | 31 (13개 문서) | 55 |
| 그 밖에 보고된 셀 | 0 | 0 |

- 모두 notation_table 첫 열이다. 모두 셀 전체를 감쌀 수 있는 경우였다.
- (2026-12-03 정정: 처음 기록에는 스냅샷을 포함한 숫자만 적었다.)
- 보고되지 않은 첫 열의 예: "Value at Risk", "WACC", "TP"/"FN", "Nominal GDP".
- 초기 스캐너는 `\Cref{sec:sec_…}` 인자의 `_`를 잘못 세었다. 구현에서는 인자를 건너뛰며, 테스트로 고정했다.

### 4.2 실제 재컴파일

실패한 4개 문서(G4 3개 + dev 1개)를 복사해 tectonic으로 다시 컴파일했다.

- 고치기 전: 4개 모두 원래와 같은 "Missing $ inserted"로 실패했다.
- 해당 섹션의 표만 감싼 뒤: 4개 모두 return code 0으로 컴파일됐다.

### 4.3 테스트: `test/test_table_math_mode.py` (17개)

- **검사 함수:**
  - 실제 실패 표 3개에서 셀 위치, 문제 종류, 고친 형태를 확인한다.
  - 보고하지 않아야 하는 것: 단어, `\Cref`/`\cite` 인자, `\%`/`\&`/`\_`, `$...$` 안의 행렬, `\(...\)`.
  - 기호 규칙은 notation_table 첫 열에만 적용된다. `_`는 모든 표 종류에서 보고된다.
  - `array`와 math mode 열 지정은 읽지 않는다. `\\[2pt]`, `\hline`, `\addlinespace` 뒤에도 행 번호가 맞다.
- **감싸기:** 지목된 셀만 바뀐다. 섞인 셀은 그대로 둔다.
- **tectonic:** 실패 표 3개가 원래 형태에서는 "Missing $"로 실패하고, 감싼 뒤에는 컴파일된다.
- **writer 루프:**
  - 재시도 prompt에 셀과 고친 형태가 나온다. 모델이 고치면 그대로 저장된다.
  - 3번 모두 그대로 쓰면 마지막 시도에서 감싸고 기록한다.
  - 섞인 셀은 섹션이 실패한다. 검사를 끄면 쓰인 그대로 저장된다.
  - inline mode에서 감싼 뒤에도 claim anchor가 맞다.
- **prompt:** 두 mode의 prompt에 규칙이 있다.
- **변이 확인:** 11가지 변이를 모두 테스트가 잡는다.
  - 변이 목록: `_`/`^` 검사 제거, 기호 규칙 제거, `$` 추적 제거, `array` 읽기, 인자 건너뛰기 제거, 마지막 시도 감싸기 제거, 매 시도 감싸기, 섞인 셀 감싸기, 검증에서 제외, 메시지에서 셀 제거, 렌더링 뒤로 감싸기 이동.
- **전체 테스트:** 1616 passed / 50 failed. 실패 50개는 수정 전 목록과 테스트 id 단위로 같다.

### 4.4 dev pilot

- **조건:** 이전 pilot과 같은 dev 12개(`outputs/dev_pilot_1202_inputs/dev12.jsonl`), seed 42. 출력은 `outputs/dev_pilot_1203_12031033`.
- **결과:**

| pilot | 컴파일 성공 | 최종 표에 math mode 밖 수식이 남은 문서 |
|---|---|---|
| 1202b (수정 전) | 11/12 | 2 (1개는 "Missing $"로 실패: `x_i`, `s^2`; 1개는 `c`, `n`) |
| 1202c (수정 전) | 10/12 (다른 원인 2) | 1 (`n`) |
| 1203 (수정 후) | 12/12 | 0 |

- **세부:**
  - 최종 표 블록 17개 중 notation_table이 9개다. 처음 기록한 23개는 수리 전 스냅샷을 포함한 숫자였다.
  - 검사가 거부한 경우는 1건이다(stats_ml_bayesian_inference_0016). 모델이 행 끝 `\\`를 빠뜨렸고, 각 행 앞의 `\$`가 `$`를 글자로 만들어 `\pi(\theta)`가 math 밖에 있었다.
    - 기존 명령 검사와 열 개수 검사도 같은 시도를 거부했다. 따라서 이 건은 새 검사만의 효과가 아니다.
    - 세 번째 시도에서 올바른 표가 나왔다.
  - 마지막 시도에서 감싼 셀은 0개다.
- **해석 한계:** 12개 문서이고, 생성은 run마다 크게 다르다. 수정 전 pilot에서도 이 결함은 1–2개 문서에만 있었다. 그래서 이 pilot만으로 prompt 규칙의 효과를 추정할 수는 없다.
  - 확실한 근거는 §4.1–4.3이다: 저장된 실패 표 전부를 잡고, 감싸면 컴파일되며, 루프가 테스트대로 동작한다.
  - 이번 pilot은 새 검사가 정상 문서를 거부하거나 섹션을 실패시키지 않았다는 확인이다.

## 5. 하지 않은 것

- **산문의 같은 결함:** 산문 블록에서 `$` 없이 쓴 첨자는 sanitize가 `\_`로 바꾼다. 그래서 컴파일은 되지만 밑줄이 글자로 찍힌다.
  - G4에서 4개 문서에 있다. 예: `VaR\_alpha`, `(T\_c)`, `r\_e`, `WACC\_new`.
  - 이번 범위(기호표)가 아니라서 고치지 않았다.
  - 산문에서 재시도를 다 쓰면 섹션이 실패하므로 검사를 넣을지는 따로 정해야 한다. 지금은 컴파일되는 문서가 실패할 수 있다.
- **math 전용 명령 목록:** `MATH_ONLY_COMMANDS`에 `\bar`, `\hat`, `\mathbf` 등이 없다. 저장된 표와 산문에서 math mode 밖에 이 명령이 나온 경우는 없어서 넓히지 않았다.

## 6. 같은 오류 메시지의 다른 원인 (이번 수정 범위 밖)

- **G4 fin_econ_financial_statement_interpretation_0036:** equation 블록 내용에 산문 한 문장과 `\begin{equation}`이 한 번 더 들어갔다. 빈 줄이 display math 안에 생겨 "Missing $"가 났다.
- **다른 컴파일 실패:**
  - `Misplaced \noalign`(dev 1202c)
  - `Bad math environment delimiter`(dev 1202c)
  - `Extra alignment tab`(G4)
  - `\begin{align} allowed only in paragraph mode`(G4)
