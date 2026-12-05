# 순서 5 / 의미 판정: LLM 판정 기반 contract 평가 (2026-12-04)

기존 contract 평가는 키워드와 LaTeX 구조만 본다. 이 문서는 그 옆에 LLM 판정 기록을 더한 작업이다. 판정 대상은 계약을 내용상 지켰는지다. 기존 평가는 바꾸지 않았다.

## 0. 사용자 결정 (2026-12-04)

- 판정 모델은 생성 모델(Qwen3.6)과 **다른 계열**을 쓴다.
- 기존 결정적 평가(`contract_satisfaction`, `contract_tex`)는 그대로 둔다. LLM 판정은 따로 기록한다.
- 판정 기준은 네 가지다.
  - SEC-POINT
  - 섹션 목적(SEC-PURPOSE)
  - DEP-CONS
  - title·overview·document_purpose 부합(DOC-ALIGN, 새 기준)
- 판정 모델은 GPU 0·1에 올린다. 실험이 끝나면 내린다(2026-12-04 pilot 후 내림).

## 1. 왜 필요한가

`_point_is_evidenced`(`contract_satisfaction.py`)는 required point의 키워드(불용어 제외) 절반 이상이 섹션에 있으면 충족으로 센다. 실제로 돌려 본 예:

| required point | 섹션 본문 | 키워드 검사 | 실제 |
|---|---|---|---|
| State assumptions underlying any quantitative claim. | "we make no assumptions here; the claim follows directly." | 충족 | 미충족 |
| 같음 | "every input to the estimate (the 3% growth rate, the fixed exchange rate) is taken as given for this example." | 미충족 | 충족 |

`ContractResult`의 `content_coverage`와 `cross_section_dependency`는 처음부터 `not_implemented`였다. 생성 중에 도는 검사기도 내용의 의미는 보지 않는다. 사람 평가 rubric(`av_rubric_v1`)에는 의미 기준이 있지만 라벨이 아직 없다(937개 과제 중 0개).

## 2. 판정 모델 조사

조사는 Hugging Face 메타데이터(크기·라이선스·구조)와 웹 검색으로 했다. 마지막으로 설치된 vLLM 0.19.1(CUDA 12.9 드라이버 때문에 고정)에서 실제로 돌아가는지 확인했다.

### 2.1 판정 전용 모델

| 모델 | 크기·기반 | 공개 | 맞는 점 | 안 맞는 점 |
|---|---|---|---|---|
| Atla Selene-1-Mini | 8B, Llama-3.1 | 2025-01 | 자체 논문에서 작은 판정 모델 중 최고(Prometheus 2, Flow-Judge, Glider보다 높음). 사용자 rubric 지원 | 출력 형식이 "Reasoning/Result"로 고정. 원문 인용을 받아 확인할 수 없음. 짧은 응답 평가로 학습됨 |
| Prometheus 2 | 7B(Mistral) / 8x7B | 2024 | rubric 직접 평가·쌍대 비교의 기준 모델 | 2024년 기반 모델. 1–5점 척도 |
| Flow-Judge v0.1 | 3.8B, Phi-3.5-mini | 2024-09 | 작음 | **최대 문맥 8192 토큰**이라 문서 전체를 넣을 수 없음 |
| Patronus Glider | 3.8B, Phi-3.5-mini | 2024-12 | 작음, 다양한 rubric | 기반·학습 데이터가 짧은 응답 위주 |
| Bespoke-MiniCheck-7B, MiniCheck-Flan-T5 | 7B / 0.8B | 2024 | (문서, 주장) 근거 확인에 특화 | "주장이 근거 문서로 뒷받침되는가"만 판정. "요구를 수행했는가"(SEC-POINT·목적)에는 맞지 않음. 7B는 CC BY-NC |
| Granite Guardian 3.2 factuality | 8B | 2025 | 사실성·근거성 탐지 | 위와 같음 |
| ThinknCheck | 1B | 2026-07 논문 | 짧은 근거를 쓰고 판정하는 근거 확인 모델 | 가중치 공개를 확인하지 못함. 근거 확인 전용 |
| CompassJudger-2 | 7B/32B | 2026 | 범용 판정 모델 | Qwen 기반이라 **같은 계열**. 제외 |

### 2.2 판정에 많이 쓰는 범용 모델 (다른 계열, A6000 한 장에 올라감)

| 모델 | 크기 | 공개 | 근거 |
|---|---|---|---|
| **gpt-oss-20b** (OpenAI) | 21B MoE, 활성 3.6B, MXFP4 13.7GB | 2025-08, Apache-2.0 | 2026년 rubric 보상 논문에서 판정 모델로 쓰였다. 저자 두 명의 라벨 664개와 89.3% 일치, κ=0.76이다. 120b판은 다른 논문에서 사람 3인 다수결과 κ=0.78–0.84였다. 추론 강도를 low/medium/high로 고를 수 있다 |
| **Gemma 4 31B-it** (Google) | 31B dense, Google QAT w4a16 23GB | 2026-03, Apache-2.0 | 가장 최근의 Google 모델이다. thinking 모드가 있다. 판정 모델로서 사람과의 일치도를 보고한 연구는 찾지 못했다 |
| GLM-4.7-Flash, Nemotron 3.5, Mistral Small 3.2, Llama 3.3 70B | — | — | 대안. vLLM 0.19.1이 구조를 지원한다 |

### 2.3 선택

pilot에서는 **gpt-oss-20b(GPU 0)와 Gemma 4 31B(GPU 1)를 둘 다** 돌린다. 둘 다 Qwen과 다른 계열이고, 서로도 다른 계열이다.

- **판정 전용 모델을 주 판정 모델로 쓰지 않는 이유**
  - 대부분 2024년 기반 모델이다.
  - 짧은 응답 평가로 학습되었다. 이 과제의 입력은 섹션 전체 또는 문서 전체로, 최대 약 2만 토큰이다.
  - 출력 형식이 고정되어 있어 원문 인용을 받아 확인할 수 없다.
  - MiniCheck 계열은 DEP-CONS의 "주장이 source와 맞는가"에만 맞는다. 나중에 보조 판정으로 붙일 수 있다.
- **두 모델을 다 돌리는 이유:** 결과가 판정 모델에 얼마나 좌우되는지 보기 위해서다.
- **주 판정 모델을 고르는 기준(미리 정함):** 판정 품질만 본다. 무효 표본 비율, unknown 비율, 표본 간 일치율이다. 조건별 점수 차이는 고르는 기준에 넣지 않는다.

출처:
- [Selene 1 Mini 소개](https://huggingface.co/blog/AtlaAI/selene-1-mini), [Selene Mini 논문](https://arxiv.org/abs/2501.17195v1)
- [Flow-Judge 모델 카드](https://huggingface.co/flowaicom/Flow-Judge-v0.1/blob/main/README.md)
- [ThinknCheck](https://arxiv.org/html/2604.01652)
- [RubricEval](https://arxiv.org/pdf/2603.25133): 작은 판정 모델은 쉬운 rubric 사례에서도 balanced accuracy가 약 65%였다.
- [Step-wise Rubric Rewards](https://arxiv.org/pdf/2605.17291): gpt-oss-20b 판정, κ=0.76
- [Training AI Co-Scientists Using Rubric Rewards](https://arxiv.org/pdf/2512.23707)
- [Best LLM Judge Models in 2026](https://futureagi.com/blog/best-llm-judge-models-2026/)

## 3. 판정 기준

target id는 gold rubric에 같은 기준이 있으면 `gold_labels.py`의 과제 id를 그대로 쓴다. 그러면 사람 라벨과 같은 대상끼리 짝지을 수 있다.

| 기준 | 단위·target id | 판정 모델에게 보여 주는 것 | 질문 | 호출 없이 fail |
|---|---|---|---|---|
| SEC-POINT | required point, `<section_id>#p<n>` | 1단계: 매칭된 섹션. 2단계: 문서 전체 | 이 요구를 수행했는가? 1단계에서 통과하지 못한 point는 2단계에서 다시 묻고, 다른 곳에서 충족되면 pass다(R3, `elsewhere=True`) | 없음. 섹션이 없으면 2단계만 한다 |
| SEC-PURPOSE (새 기준) | required section, `<section_id>` | 매칭된 섹션 | 섹션 전체가 `purpose`를 수행하는가? | 매칭되는 제목이 없을 때 |
| DEP-CONS | `must_be_consistent_with` 대상, `<dependency_id>::<target>` | source 섹션과 target 섹션 | target이 source와 값·의미·가정·범위에서 일관된가? 제한을 빠뜨리거나 범위를 넘어 일반화하면 fail이다 | source나 target 섹션이 없을 때 |
| DOC-ALIGN (새 기준) | 문서 하나당 5–7개 | 문서 전체 | 아래 점검표 | 없음 |

**DOC-ALIGN 점검표.** benchmark의 overview는 모두 한 틀에서 만들어졌다: "A ⟨level⟩-level ⟨genre⟩ that explains ⟨title⟩ for ⟨audience⟩, covering ⟨c1⟩, ⟨c2⟩, ⟨c3⟩. ⟨document_purpose⟩ The document must be a compile-ready LaTeX document …". 160개 모두 이 틀로 나뉜다(테스트로 확인). 점검표는 LLM 없이 이 틀에서 만든다.

| target id | 항목 |
|---|---|
| `title` | 문서 전체가 제목의 주제를 다루고, 관계없는 주제로 벗어나지 않는다 |
| `cover#n` | overview가 다룬다고 한 개념마다 실질적으로 설명한다. 이름만 언급하면 안 된다 |
| `purpose` | `document_purpose` 문장의 모든 부분을 수행한다 |
| `audience` | overview의 장르·수준·독자에 맞게 쓰였다 |

overview의 마지막 문장(compile-ready LaTeX, 표기 일관성, 교차 참조)은 다른 평가가 맡으므로 점검표에서 뺐다.

**섹션 매칭**은 결정적 평가와 같은 `contract_tex.match_sections`를 쓴다. 이 함수는 원래 `score_sections` 안에 있던 코드를 꺼낸 것이다. 세 조건 문서 450개에서 결정적 점수가 이전과 모두 같음을 확인했다.

## 4. 판정 방식

- **입력:** `main.tex`(`\input` 포함)의 본문 LaTeX에서 주석과 preamble을 뺀 것이다. 실행 조건, run id, 자동 점수는 보여 주지 않는다. 다만 문체나 환경 이름으로 조건이 드러날 수는 있다.
- **인용 확인:** pass에는 원문 인용이 필요하다. DEP-CONS는 판정과 관계없이 target 인용이 필요하다. 인용은 다음 방식으로 확인한다(`evidence_found`).
  - 인용을 문장 끝, 말줄임표, " | ", 줄바꿈에서 나눈다. 세 단어 이상인 조각이 모두 원문에 있어야 한다. 판정 모델은 떨어진 두 문장을 이어 인용하는 일이 잦다.
  - 비교 전에 LaTeX 명령, 수식 기호, 문장부호, 대소문자, 한 글자 토큰(수식 변수)을 뺀다. 렌더링된 기호(ℒ(θ))로 옮긴 인용도 맞게 하기 위해서다.
  - 수식만 있는 인용은 공백을 뺀 원문 LaTeX와 글자 단위로 비교한다. 12자 이상이어야 한다.
  - 답 안에 남은 `\n`은 줄바꿈과 LaTeX 명령 두 가지로 모두 읽어 본다.
  - 필요한 인용이 원문에 없으면 그 표본은 **무효**다.
- **표결:** 대상마다 n=3 표본(temperature 0.7)을 받아 유효 표본의 다수결로 정한다. 동수이거나 유효 표본이 없으면 `unknown`이고, 점수에서 빼고 따로 센다.
- **추론:** gpt-oss는 `reasoning_effort=medium`, Gemma는 `enable_thinking=true`로 돌린다. vLLM reasoning parser가 추론 과정과 답을 나눈다. 답 길이 한도는 16384 토큰이다.
- **기록:** 문서마다 `SemanticContractResult`(`src/evaluation/schemas.py`) 하나를 남긴다. 위치는 `outputs/semantic_judge/<judge>/<condition>/<sample_id>.json`이다. 담는 내용은 다음과 같다.
  - 기준별 점수와 unknown 수
  - 대상별 판정, 근거 인용, 위치(섹션 제목), 표본별 판정·인용·유효 여부
  - 판정 모델 설정(모델, 프롬프트 버전 `sem_v1`, 프롬프트 지문, 표본 수, 온도)
  - 토큰 사용량

  같은 폴더의 `run_config.json`에는 코드 commit과 dirty 여부가 남는다. run 폴더는 읽기만 한다.

## 5. 실행 방법

판정 모델 서버는 저장소 밖 `/data1/home/chelsy211/judge_vllm/`에 있다. Qwen 서버와 같은 `qwen_vllm` 환경(vllm 0.19.1)을 쓴다.

```bash
bash /data1/home/chelsy211/judge_vllm/start_judge.sh gptoss   # gpt-oss-20b, GPU 0, port 8921
bash /data1/home/chelsy211/judge_vllm/start_judge.sh gemma    # gemma-4-31B-it QAT, GPU 1, port 8922
bash /data1/home/chelsy211/judge_vllm/stop_judge.sh gptoss

python scripts/judge_semantic_contract.py --run outputs/g4_refreeze_12031059 --condition full \
  --base-url http://localhost:8921/v1 --model gpt-oss-20b --reasoning-effort medium \
  --items dev --out outputs/semantic_judge/gpt-oss-20b
python scripts/judge_semantic_contract.py ... --base-url http://localhost:8922/v1 --model gemma-4-31b-it \
  --extra-body '{"chat_template_kwargs": {"enable_thinking": true}, "top_p": 0.95, "top_k": 64}' \
  --out outputs/semantic_judge/gemma-4-31b-it

python scripts/summarize_semantic_judge.py outputs/semantic_judge/summary_dev.json \
  outputs/semantic_judge/gpt-oss-20b outputs/semantic_judge/gemma-4-31b-it \
  --run full=outputs/g4_refreeze_12031059 --run noverif=outputs/baseline_noverif_12031326 \
  --run single=outputs/baseline_single_1203
```

`--items`에는 `all`, `dev`, `nondev`, 또는 sample id 목록을 줄 수 있다. 이미 같은 프롬프트로 판정한 문서는 건너뛰므로, 중단되면 이어서 돈다.

## 6. dev pilot (2026-12-04)

dev 16개 항목 × 세 조건 = 48개 문서를 판정했다(Full 문서 하나는 `main.tex`가 없어 47개). run 폴더는 Full `g4_refreeze_12031059`, No-verifier `baseline_noverif_12031326`, Single-LLM `baseline_single_1203`이다. 프롬프트 v1을 dev에서 고쳐 v2를 만들었으므로, **아래 수치는 개발용이고 test 결과가 아니다.**

### 6.1 gpt-oss-20b, 프롬프트 v1

같은 설정으로 두 번 돌렸다. run0은 `44254e5`, run1은 `01b9f47`이다. 두 run 모두 현재 인용 규칙(§6.2)으로 재채점했다. 아래 수치는 run1이다.

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| SEC-POINT | 0.975 | 0.975 | **0.857** |
| SEC-PURPOSE | 0.960 | 0.993 | 0.981 |
| DEP-CONS (대상 수) | 1.0 (3) | 0.75 (4) | 0.5 (4) |
| DOC-ALIGN | 0.967 | 1.000 | 0.990 |
| 무효 표본 | 6.1% | 5.0% | 3.3% |
| unknown 대상 | 0.7% | 0.2% | 0.2% |
| 유효 표본 만장일치 | 95.5% | 97.9% | 94.3% |
| 문서당 입력·출력 토큰 | 20.7k · 44.0k | 19.0k · 39.6k | 21.7k · 34.7k |

48개 문서를 A6000 한 장에서 약 24분에 판정했다(동시 9문서, 생성 초당 1.5–1.9k 토큰).

짝지은 차이(같은 항목, bootstrap 95% CI):
- **SEC-POINT**
  - Single − Full: −0.114 [−0.168, −0.060]
  - Single − No-verifier: −0.128 [−0.174, −0.084]
  - No-verifier − Full: +0.004 [−0.015, 0.025]
- **SEC-PURPOSE와 DOC-ALIGN:** 세 조건 모두 0.96 이상이라 이 표본에서는 조건을 구분하지 못한다. DEP-CONS는 대상이 3–4개뿐이다.

**키워드 검사와의 비교.** 매칭된 섹션의 required point 하나마다, 기존 `_point_is_evidenced`와 판정 모델의 최종 판정을 맞대었다.

| | 키워드 pass·판정 fail | 키워드 fail·판정 pass | 둘 다 fail |
|---|---|---|---|
| Full | 5 | 37 | 0 |
| No-verifier | 6 | 27 | 0 |
| Single-LLM | 11 | 49 | 24 |

- 키워드 검사는 다른 말로 충족한 point를 많이 놓친다.
- 반대 방향(키워드는 있는데 미충족)도 있다. 예: Single 문서는 "State the Ramsey number R(3,3) and prove that R(3,3)=6"의 키워드를 담고 있지만 R(3,3)=6을 진술·증명하지 않는다.
- 판정 모델이 문서 수준에서 찾은 결함도 있다. Full의 `math_discrete_mathematics_0004`는 제목이 "… and Venn Diagrams"인데 본문에 "Venn"이 3번 언급만 된다. overview의 "set cardinality"는 Full과 Single 모두 한 번도 나오지 않는다. 원문으로 확인했다.

**재실행 일치도(run0 대 run1).**
- 원시 일치율은 Full 97.4%, No-verifier 97.4%, Single 98.5%다.
- κ는 Full 0.55, No-verifier 0.25, Single 0.91이다. Full과 No-verifier는 pass 비율이 97% 안팎이라 κ가 낮게 나온다.
- 엇갈린 대상 27개는 대부분 요구 문장이 모호한 경우였다.
  - "Reference … explicitly": 내용을 다시 쓴 문장을 참조로 볼지
  - "listing every symbol": 일부가 빠지면 fail인지
  - "Label all figures as hypothetical"
  - 섹션 목적처럼 넓은 질문

  → v2의 읽기 규칙(§6.3)을 만든 근거다.

### 6.2 인용 확인 규칙의 변경 (개발 중 발견)

| 단계 | 규칙 | 결과 |
|---|---|---|
| 첫 시험 (`44254e5`) | 인용 전체가 원문에 순서대로 있어야 함 | 맞는 인용이 무효 처리됨. 원인: 답 안의 `\n` 줄바꿈 표기, 떨어진 두 문장의 연결, 렌더링된 기호 |
| `44254e5` 이후 | 문장 단위로 나눠 각각 확인, 한 글자 토큰 제외, 수식 인용은 글자 단위 비교 | 한 문서에서 무효 pass 10 → 4 |
| `01b9f47` | 정렬 수식(`&=`, `\\`)을 이은 인용 허용, id·판정 표기 관대하게 | — |
| `33fda9a` | **원문 일치, 또는 조각마다 3단어 연쇄의 80% 이상이 원문에 있으면 유효**("near"로 기록) | 무효 표본 9–11% → 3–6%, unknown 1–2.6% → 0.2–0.7% |

80%는 dev에서 정했다. 판정 모델이 느슨하게 옮긴 인용 312개의 60%를 받아들인다. 대조군은 같은 benchmark 항목의 다른 조건 문서로 만들었다(주제는 같고 글은 다른 문서). 거기서 가져온 인용은 3.5%만 받아들인다. 남은 무효는 대부분 판정 모델이 원문을 고쳐 쓴 인용이다.

무효 표본 처리에는 비대칭이 있다. pass에만 인용이 필요하므로, 무효 처리가 fail 쪽으로 기울 수 있다. 확인 결과, 무효 처리를 무시하고 다시 표결해도 바뀌는 판정은 unknown→pass 21건, fail→pass 1건이었다. 이 비대칭의 영향은 작다.

`scripts/rescore_semantic_judge.py`는 저장된 답을 판정 모델 호출 없이 현재 규칙으로 다시 확인한다. 각 결과에는 `judge.extra.evidence_rule`이 남는다.

### 6.3 프롬프트 v2 (`33fda9a`)

§6.1에서 재실행 때 판정이 엇갈린 요구 유형에 대해, 시스템 프롬프트에 읽는 규칙을 넣었다.
- **명시적 참조:** LaTeX 교차 참조, 또는 대상을 이름으로 가리키는 말("as defined in Section 2")이어야 한다. 대상이 든 섹션을 가리키는 것도 인정한다(rubric R1과 같은 기준). 내용만 다시 쓰면 참조가 아니다.
- **"every", "all", "each"는 문자 그대로 읽는다.** 전체를 덮는 문장 하나("all figures below are hypothetical")면 충분하다.
- **조건부 요구:** "where relevant", "if present", "any …" 요구는 조건이 생기지 않으면 `n/a`다. required point에만 허용하고, 점수에서 빼고 따로 센다(rubric의 n/a와 같다). 섹션에서 n/a로 판정된 point는 문서 전체로 다시 묻지 않는다.

### 6.4 Gemma 4 31B, 프롬프트 v1, 그리고 두 판정 모델의 비교

Gemma는 `01b9f47` 코드로 돌렸다. 처음에는 GPU 1 한 장이었고, 도중에 GPU 0·1 두 장(TP=2)으로 옮겼다. 끝난 문서는 건너뛰고 이어서 돌았다. 결과는 현재 인용 규칙으로 재채점했다.

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| SEC-POINT | 0.986 | 0.989 | **0.885** |
| SEC-PURPOSE | 0.987 | 1.000 | 0.948 |
| DEP-CONS (대상 수) | 0.667 (3) | 1.0 (4) | 1.0 (4) |
| DOC-ALIGN | 0.967 | 1.000 | 0.990 |
| 무효 표본 | 0.5% | 0.2% | 1.6% |
| unknown 대상 | 0% | 0% | 0.2% |
| 유효 표본 만장일치 | 97.9% | 99.3% | 95.6% |

**짝지은 차이**
- SEC-POINT
  - Single − Full: −0.095 [−0.150, −0.042]
  - Single − No-verifier: −0.112 [−0.156, −0.071]
  - No-verifier − Full: +0.011 [−0.009, 0.031]
- SEC-PURPOSE에서는 Gemma가 Single을 더 낮게 봤다. Single − Full이 −0.042 [−0.082, −0.007]이다.

**키워드 검사와의 비교**(키워드 pass·판정 fail / 키워드 fail·판정 pass): Full 2/36, No-verifier 2/26, Single 9/54.

**두 판정 모델의 일치도**(v1, 둘 다 pass/fail로 정한 대상):

| | 원시 일치율 | κ | 비교 기준: gpt-oss를 두 번 돌린 일치율 / κ |
|---|---|---|---|
| Full | 97.4% | 0.41 | 97.4% / 0.55 |
| No-verifier | 98.4% | 0.36 | 97.4% / 0.25 |
| Single-LLM | 95.2% | 0.68 | 98.5% / 0.91 |
| Single SEC-POINT | 93.7% | 0.73 | 97.5% / 0.90 |

- 두 판정 모델이 정한 조건 순서와 차이의 방향은 같다(Single이 SEC-POINT에서 약 0.1 낮다). 차이의 크기도 비슷하다.
- 판정 모델을 바꿨을 때의 차이는 Single에서 같은 모델을 다시 돌렸을 때보다 크다. 즉 판정 모델에 따른 차이가 있다.
- Full과 No-verifier는 거의 모두 pass라 κ로 비교하기 어렵다.
- DEP-CONS는 대상이 3–4개이고 두 모델이 자주 엇갈렸다. 이 표본으로는 판단할 수 없다.

**주 판정 모델.** §2.3에서 미리 정한 기준(무효 표본, unknown, 만장일치)에서는 Gemma가 셋 다 낫다. v2 결과까지 본 결정은 §6.6에 있다.

다만 Gemma가 더 정확하다는 뜻은 아니다. 무효 표본이 적은 것은 인용을 정확히 옮기기 때문이고, 정확도는 사람 라벨로만 알 수 있다. Gemma는 SEC-POINT를 gpt-oss보다 후하게 판정했다. 처리량은 gpt-oss가 높다.
- gpt-oss: A6000 한 장에서 문서당 약 30초
- Gemma: 두 장(TP=2)에서 문서당 약 70초. Gemma는 head_dim 512인 전역 attention 층 때문에 KV 캐시가 커서, 한 장에서는 2만 3천 토큰밖에 담지 못한다.

### 6.5 프롬프트 v2

**gpt-oss-20b** (`33fda9a`, 같은 dev 48개 문서):

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| SEC-POINT | 0.954 | 0.971 | 0.855 |
| SEC-PURPOSE | 0.938 | 0.972 | 0.955 |
| DEP-CONS (대상 수) | 0.667 (3) | 1.0 (4) | 0.75 (4) |
| DOC-ALIGN | 0.978 | 1.000 | 0.990 |
| 무효 표본 | 4.8% | 4.1% | 2.8% |
| unknown 대상 | 0% | 0.2% | 0.2% |
| 유효 표본 만장일치 | 95.0% | 96.0% | 93.0% |

- **짝지은 차이(SEC-POINT)**
  - Single − Full: −0.091 [−0.154, −0.031]
  - Single − No-verifier: −0.122 [−0.173, −0.074]
  - No-verifier − Full: +0.022 [−0.010, 0.049]
- **v1과의 일치:** 원시 일치율 96.7–98.6%다.
  - SEC-POINT의 κ는 Full 0.41, No-verifier 0.83, Single 0.85다.
  - v2에서는 Full의 SEC-POINT가 0.977에서 0.959로 내려갔다. "참조" 요구를 더 엄격하게 읽었기 때문이다.
- **n/a:** 표본 4개에서만 나왔고 최종 판정이 된 적은 없다. "where relevant", "if present", "any"가 들어간 point 103개는 pass 91, fail 11, unknown 1이었다. 판정 모델은 조건이 생겼다고 보고 pass나 fail로 판단했다.

**Gemma 4 31B** (`33fda9a`, GPU 1 한 장으로 시작해 두 장으로 옮김):

| | Full | No-verifier | Single-LLM |
|---|---|---|---|
| SEC-POINT | 0.962 | 0.975 | 0.892 |
| SEC-PURPOSE | 0.978 | 1.000 | 0.967 |
| DEP-CONS (대상 수) | 0.667 (3) | 1.0 (4) | 1.0 (4) |
| DOC-ALIGN | 0.956 | 1.000 | 0.990 |
| n/a로 정해진 point | 2 | 0 | 9 |
| 무효 표본 | 0.5% | 0.3% | 1.6% |
| unknown 대상 | 0% | 0% | 0.2% |
| 유효 표본 만장일치 | 96.9% | 99.1% | 95.6% |

- **짝지은 차이(SEC-POINT)**
  - Single − Full: −0.055 [−0.099, −0.011]
  - Single − No-verifier: −0.086 [−0.132, −0.036]
  - No-verifier − Full: +0.021 [−0.011, 0.050]
- **gpt-oss와의 일치(v2):** 원시 일치율 Full 96.0%, No-verifier 98.4%, Single 93.5%. Single의 SEC-POINT는 89.9%, κ 0.53으로 v1(93.7%, 0.73)보다 낮아졌다. Single의 SEC-POINT에서 엇갈린 33개는 다음과 같다.
  - **n/a 처리 9개:** v2 규칙대로 Gemma는 "숫자가 없으니 n/a"라고 했고, gpt-oss는 pass("vacuously satisfied") 또는 fail로 판정했다.
  - **R3 적용:** Gemma는 다른 섹션에서 충족된 point를 더 자주 pass로 봤다(Single에서 문서 전체로 다시 물어 통과한 point가 Gemma 21개, gpt-oss 10개). 사람 rubric의 R3와 같은 처리다.
  - **나머지:** 내용 판단이 달랐다. 예: "Compare failure-recovery approaches across replication strategies"를 충족했는지.

### 6.6 정리: 네 번의 판정에서 본 조건 차이 (dev, SEC-POINT)

| 판정 | Single − Full | No-verifier − Full |
|---|---|---|
| gpt-oss v1 | −0.114 [−0.168, −0.060] | +0.004 [−0.015, 0.025] |
| Gemma v1 | −0.095 [−0.150, −0.042] | +0.011 [−0.009, 0.031] |
| gpt-oss v2 | −0.091 [−0.154, −0.031] | +0.022 [−0.010, 0.049] |
| Gemma v2 | −0.055 [−0.099, −0.011] | +0.021 [−0.011, 0.050] |

- **결정적 contract 평가와 같은 방향이다.**
  - Single은 required point를 덜 충족한다.
  - 검증기를 켜고 끄는 것은 required point 충족에 차이를 만들지 않는다.
  - 다만 차이의 크기는 판정 모델과 프롬프트에 따라 0.055–0.114로 달라진다.
- **주 판정 모델은 Gemma 4 31B(v2)로 한다.** 미리 정한 기준(무효 표본, unknown, 만장일치)에서 v2에서도 Gemma가 셋 다 낫고, v2의 n/a 규칙도 따른다. gpt-oss-20b는 보조 판정 모델로 함께 보고한다.

### 6.7 전체 160개 판정 (Gemma 4 31B, v2, 2026-12-05–06)

dev pilot과 같은 설정(`sem_v2`, 프롬프트 지문 `fd8f3480c51f`, n=3, temperature 0.7)으로 160개 항목 × 세 조건을 판정했다. dev 16개는 6.5의 결과를 그대로 썼고 나머지 144개를 새로 판정했다. 코드는 `269017d`이다. No-verifier와 Single run의 `git_dirty=True`는 run 도중 새로 만든 분석 스크립트(untracked) 때문이며, 판정 코드는 같다. GPU 0·1(TP2)에서 약 10.5시간, 호출 4,741번, 입력 12.4M·출력 21.4M 토큰이 들었다. 집계는 `scripts/analyze_semantic_judge.py`와 `summarize_semantic_judge.py`로 했다.

**판정 대상.** 본문(`main.tex`)이 있는 문서만 판정한다. Full 153개(PDF 146), No-verifier 137개(PDF 103), Single-LLM 160개(PDF 65)다. 본문이 없는 문서(Full 7, No-verifier 23)는 `errors=["no main.tex body"]`로 남고 점수에서 빠진다.

**판정 모델 상태.** 무효 표본 0.4% / 0.4% / 1.0%, unknown 대상 0.0% / 0.0% / 0.1%, 유효 표본 만장일치 97.6% / 97.8% / 94.5%(Full / No-verifier / Single). 출력 길이 초과는 4번이다.

**조건별 점수 (문서 평균)**

| | Full (153) | No-verifier (137) | Single-LLM (160) |
|---|---|---|---|
| SEC-POINT | 0.960 | 0.965 | **0.869** |
| SEC-PURPOSE | 0.992 | 0.993 | 0.974 |
| DEP-CONS (대상 수) | 0.947 (76) | 0.986 (71) | 0.975 (80) |
| DOC-ALIGN | 0.984 | 0.988 | 0.996 |
| 전체 | 0.975 | 0.982 | 0.951 |
| n/a로 정해진 point | 13 | 9 | 68 |
| 문서 전체에서 충족(R3) | 22 | 27 | 231 |

dev가 아닌 144개 항목만 보아도 SEC-POINT, SEC-PURPOSE, DOC-ALIGN, 전체 점수는 0.003 이내로 같다(Full SEC-POINT 0.960, No-verifier 0.963, Single 0.867). DEP-CONS만 Full이 0.959로 0.012 오른다.

**짝지은 차이** (뒤 조건 − 앞 조건, 95% bootstrap CI)

| 비교 | 문서 | SEC-POINT | SEC-PURPOSE | DOC-ALIGN | 전체 |
|---|---|---|---|---|---|
| Full → No-verifier, 본문 모두 있음 | 131 | +0.007 [−0.003, 0.016] | +0.002 [−0.002, 0.008] | +0.004 [−0.006, 0.015] | +0.007 [−0.002, 0.017] |
| Full → No-verifier, PDF 모두 있음 | 94 | 0.000 [−0.010, 0.011] | +0.005 [−0.001, 0.011] | +0.004 [−0.009, 0.020] | +0.005 [−0.003, 0.015] |
| Full → Single, 본문 모두 있음 | 153 | **−0.089 [−0.106, −0.071]** | −0.019 [−0.028, −0.010] | +0.012 [0.002, 0.023] | −0.023 [−0.033, −0.013] |
| Full → Single, PDF 모두 있음 | 63 | **−0.071 [−0.095, −0.050]** | −0.026 [−0.041, −0.012] | +0.016 [0.000, 0.034] | −0.023 [−0.033, −0.013] |
| No-verifier → Single, 본문 모두 있음 | 137 | −0.090 [−0.108, −0.072] | −0.023 [−0.033, −0.013] | +0.007 [−0.002, 0.018] | −0.031 [−0.040, −0.022] |

- **결정적 평가(2026-12-03)와 같은 결론이다.** PDF가 모두 있는 문서에서 결정적 contract는 Full − No-verifier가 −0.006 [−0.019, 0.008], Full − Single이 +0.052였다. LLM 판정도 검증기 유무는 차이가 없고(0.000), Single은 required point를 덜 충족한다(−0.071).
- **dev pilot은 Single의 차이를 작게 잡았다.** dev Gemma v2는 −0.055였고, 전체에서는 −0.089다.
- **DEP-CONS는 조건 차이가 없다.** 대상이 71–80개이고 CI가 0을 포함한다. Full의 fail 4개는 Limitations에 없는 한계를 Limitations에서 왔다고 쓰거나(1), Limitations가 정한 범위·조건을 바꿔 쓴 경우(3)다.
- **DOC-ALIGN은 Single이 조금 높다.** Single 문서는 섹션 계약을 덜 지키지만 주제에서 벗어나지는 않는다. 차이(+0.012)는 작다.

**결정적 평가와의 관계 (SEC-POINT, 매칭된 섹션의 point)**

| | 키워드 pass·판정 fail | 키워드 fail·판정 pass | 키워드 fail·판정 fail |
|---|---|---|---|
| Full | 87 | 302 | 18 |
| No-verifier | 65 | 254 | 16 |
| Single-LLM | 128 | 548 | 218 |

- 키워드 검사가 fail로 본 point 중 판정 모델이 pass로 본 것이 Full 94%, Single 67%다. 키워드 검사는 다른 말로 쓴 내용을 많이 놓친다.
- 문서 단위 순위 상관(판정 SEC-POINT vs 결정적 `required_sections`, Spearman)은 Full −0.01, No-verifier 0.14, Single 0.22로 낮다. 두 지표가 문서를 다르게 줄 세운다. 어느 쪽이 사람과 맞는지는 gold label로만 알 수 있다.

**어디서 fail이 나는가**

- **"Present a notation table listing every symbol used in the document."** 한 문장이 Full SEC-POINT fail 105개 중 22개(No-verifier 81개 중 25개, Single 346개 중 21개)다. v2 읽기 규칙대로 "every"를 글자 그대로 읽어, 표에 없는 기호가 하나라도 있으면 fail로 본다. 판정 이유를 확인하면 실제로 빠진 기호(`L_1`, `\mathbb{R}`, 첨자 등)가 있다. 이 point를 빼면 SEC-POINT는 0.969 / 0.976 / 0.876이 되고 조건 차이는 그대로다. 사람이 이 요구를 얼마나 엄격하게 읽는지는 rubric에서 정해야 한다.
- **Single:** `limitations_and_assumptions`(57%), `comparative_interpretation`(50%), `further_results`(50%), `secondary_analysis`(46%) 같은 뒤쪽 분석 섹션의 point가 많이 빠진다. 다른 섹션에서 충족한 point(R3)가 231개로 많은 것도 Single이 계약의 섹션 구조를 따르지 않기 때문이다.
- **DOC-ALIGN fail은 Full과 No-verifier가 같은 항목에서 난다.** 예: `stats_ml_descriptive_statistics_0002`는 두 조건 모두 boxplot을 다루지 않는다(원문 확인, "boxplot"·"box plot"·"whisker" 0회). `stats_ml_hypothesis_testing_0034`, `math_real_analysis_0002`, `fin_econ_risk_analysis_0007`도 두 조건에서 같이 fail이다. 두 조건은 같은 planner를 쓰므로, 계획 단계에서 빠진 주제는 검증기가 되살리지 못한다.
- **난이도:** Single SEC-POINT는 basic 0.921 → extreme 0.831로 내려가고, Full은 0.972 → 0.944로 덜 내려간다.
- **도메인:** Full과 No-verifier 모두 math가 가장 낮다(0.925 / 0.923). "every symbol" notation table point는 math 항목(38개)에만 있고, Full에서 그중 22개가 fail이다. Single은 fin_econ이 가장 낮다(0.806).
- **PDF 유무:** No-verifier에서 PDF가 없는 문서의 SEC-POINT(0.979, 34개)는 PDF가 있는 문서(0.960)와 비슷하다. 컴파일 실패는 내용 충족과 거의 무관하다.

결과 파일: `outputs/semantic_judge/analysis_gemma_v2_all.json`, `summary_all_gemma_v2.json`.

## 7. 한계와 다음 단계

- **사람과 맞춰 보지 않았다.** 판정 모델의 정확도는 아직 모른다. 확인 방법은 다음과 같다.
  - SEC-POINT와 DEP-CONS는 gold 과제와 target id가 같으므로, 라벨이 생기면 기준별 κ와 fail 판정의 precision·recall을 바로 계산할 수 있다.
  - SEC-PURPOSE와 DOC-ALIGN은 `av_rubric_v1`에 없는 기준이다. 사람이 검증하려면 rubric에 기준을 더해야 하고(새 버전), 이것은 사용자가 정할 일이다.
  - 현재 gold 표본(`gold_g4_frozen`)은 refreeze 이전 Full run에서 뽑았고, 라벨은 0/937이다. 판정 모델 검증용 표본에는 세 조건이 모두 들어가야 한다.
- **천장 효과.** SEC-PURPOSE와 DOC-ALIGN은 세 조건 모두 0.94 이상이라 이 표본에서는 조건을 구분하지 못한다. 질문이 너무 너그러운지, 문서가 실제로 대부분 충족하는지는 사람 라벨로만 가릴 수 있다.
- **DEP-CONS 표본이 작다.** benchmark의 `must_be_consistent_with`는 80개 항목에 하나씩 있고, 모두 "Summary가 Limitations의 범위를 지키는가"다. dev에는 3–4개뿐이었다.
- **판정 모델에 따라 결과가 달라진다.** 조건 순서와 방향은 두 판정 모델이 같다. 개별 판정은 Single에서 6% 정도 엇갈린다. 주 판정 모델과 보조 판정 모델을 함께 보고하는 것을 권한다.
- **dev에서 만든 규칙이다.** 인용 규칙의 80% 기준, v2 읽기 규칙, 판정 모델 선택은 모두 dev 48개 문서를 보고 정했다. 2026-12-05에 Gemma v2로 전체 160개를 판정했고(§6.7), dev가 아닌 144개만 보아도 결과가 같다. gpt-oss-20b는 전체에 돌리지 않았다.
- **gold 세트와 문서 버전이 다르다.** gold 16개 문서는 `g4_frozen_11301513`에서 뽑았고, 판정은 `g4_refreeze_12031059`에 돌렸다. 사람 라벨과 짝지으려면 gold 문서에 따로 판정하거나 gold를 다시 뽑아야 한다. gold 16개 항목 중 4개는 dev 항목이다. Notion "Gold Labeling Sheets (av_rubric_v1)" 페이지에 주의로 기록했다(2026-12-05, 수정은 보류).
- **판정 모델 서버 환경.** Gemma 4는 `qwen_vllm`의 transformers 5.19와 맞지 않아, 별도 경로(`judge_vllm/pylib_gemma`)의 transformers 5.8.1 + tokenizers 0.22.2로 띄운다. Qwen 생성 서버의 환경은 바꾸지 않았다.

## 8. 결과 위치

`outputs/`는 git에 올리지 않는다.

| 폴더 | 판정 모델 | 프롬프트 | 코드 |
|---|---|---|---|
| `outputs/semantic_judge/gpt-oss-20b_v1_run0/` | gpt-oss-20b | v1 | `44254e5`, 재채점 |
| `outputs/semantic_judge/gpt-oss-20b_v1_run1/` | gpt-oss-20b | v1 | `01b9f47`, 재채점 |
| `outputs/semantic_judge/gemma-4-31b-it_v1/` | Gemma 4 31B | v1 | `01b9f47`, 재채점 |
| `outputs/semantic_judge/gpt-oss-20b_v2/` | gpt-oss-20b | v2 | `33fda9a` |
| `outputs/semantic_judge/gemma-4-31b-it_v2/` | Gemma 4 31B | v2 | dev `33fda9a`, 나머지 144개 `269017d` (dev run 설정은 `run_config_dev_20261204.json.bak`) |
| `outputs/semantic_judge/analysis_gemma_v2_all.json`, `summary_all_gemma_v2.json` | 전체 160개 집계 | | |
| `outputs/semantic_judge/summary_dev_v1.json`, `summary_dev_v2.json`, `summary_dev_gptoss_v2.json` | 집계 | | |

`run_config.json`의 `git_dirty=True`는 run 당시 아직 커밋하지 않았던 이 문서(untracked) 때문이다. 코드 파일은 기록된 commit과 같다.
