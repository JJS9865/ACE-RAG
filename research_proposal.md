# Research Proposal
## Hypothesis-Conditioned Search for Answer-Changing Evidence in RAG

> 작성일: 2026-06-28
> 상태: Kill test 진행 전 초안 (v2 — 동료 피드백 반영)

---

## 1. 문제 정의

### 현재 RAG의 구조적 한계

현재 LLM + RAG 시스템은 다음 흐름으로 작동한다:

```
질문 → 관련 문서 검색 → 검색된 문서로 답변 생성
```

더 발전한 시스템(Search-R1, R3-RAG, S2G-RAG 등)은 다음까지 한다:

```
질문 → 검색 → 부족하면 추가 검색 → 충분하면 답변
```

이 모든 시스템의 검색 목적은 동일하다:

```
"질문과 관련 있거나 답변을 지지하는 근거를 찾아라"
```

### 핵심 문제

현재 RAG 시스템은 주로 질문 관련성 또는 답변 지지성을 기준으로 검색된다.
하지만 **잠정 답변을 무효화할 수 있는 evidence를 찾는 objective는 명시적으로 학습·평가되지 않는다.**

신뢰할 수 있는 판단, 특히 안전·의료·법률·소프트웨어 같은 고위험 도메인에서는
**지지 증거만큼이나 answer-changing evidence(이하 defeater evidence)가 중요하다.**

```
예시 1 — 소프트웨어:
  질문: "API X를 v3에서 써도 되나?"
  Supporting evidence: "API X는 지원됨"
  Counter-evidence: "API X는 v3에서 deprecated됨"
  → supporting evidence만 찾으면 틀린 답을 확신하게 됨

예시 2 — 정책/규정:
  질문: "조건 C에서 행동 A는 허용되는가?"
  Supporting evidence: "행동 A는 일반적으로 허용됨"
  Counter-evidence: "조건 C는 예외 조항에 해당됨"
  → exception을 확인하지 않으면 위험한 승인이 됨

예시 3 — 의료:
  질문: "약 X를 복용해도 되는가?"
  Supporting evidence: "약 X는 해당 증상에 효과적"
  Counter-evidence: "신장 기능 저하 환자에게는 금기"
  → counter-evidence 없이 답하면 위험
```

현재 RAG 시스템이 이 상황에서 실패하는 패턴:
- Supporting evidence를 찾자마자 조기에 답변 (premature answer)
- Exception/deprecation/contraindication을 확인하지 않음
- Counter-evidence를 찾고도 기존 답변을 유지

### 연구 질문

```
Can LLM agents learn to actively search for evidence that would
invalidate or revise their provisional answers, rather than merely
retrieving evidence that supports them?

LLM agent는 자신의 잠정 답변을 지지하는 근거가 아니라,
그 답변을 뒤집을 수 있는 반례/예외/반박 근거를
능동적으로 찾도록 학습할 수 있는가?
```

### Defeater Evidence Taxonomy

"Counter-evidence"는 개념이 너무 넓으므로, 논문에서는 **defeater evidence**라는 용어로 통일하고
다음 taxonomy를 사용한다:

| Type | 정의 | 예시 |
|------|------|------|
| Rebuttal | 잠정 답변을 직접 부정 | "X는 지원된다" → "X는 지원되지 않는다" |
| Exception | 일반 규칙의 예외 조건 | "A는 허용된다" → "조건 C에서는 금지된다" |
| Scope defeater | 증거의 적용 범위 불일치 | "v2 기준 지원" → 질문은 v3 기준 |
| Precondition failure | 필요 조건 미충족 | "A가 가능하려면 P가 필요하지만 P가 확인 안 됨" |
| Temporal defeater | 과거에는 맞았지만 현재는 아님 | "deprecated in v3" |

이 taxonomy가 없으면 benchmark가 잡탕처럼 보인다. 각 example에 type을 명시한다.

## 2. 선행 연구와의 차별화

### 현재 RAG + RL 연구 지형

| 논문 | 검색 전략 | Sufficiency 판단 | Abstention | Counter-evidence |
|------|----------|-----------------|-----------|-----------------|
| Search-R1 / ReSearch | ✅ iterative | ❌ | ❌ | ❌ |
| R3-RAG / AutoRefine | ✅ iterative | ❌ | ❌ | ❌ |
| S2G-RAG | ✅ gap-guided | ✅ | ❌ | ❌ |
| GRACE | ❌ static | ✅ | ✅ | ❌ |
| SURE-RAG | ❌ static | ✅ | ✅ | ❌ |
| **Our work** | **✅ counter-guided** | **✅** | **✅** | **✅** |

### 기존 counterfactual 관련 연구와의 차이

이미 "counterfactual"을 RAG에 쓴 연구들이 있다. 우리와 다른 점을 명확히 해야 한다.

| 논문 | 핵심 아이디어 | 우리와 다른 점 |
|------|-------------|-------------|
| RAGONITE | 문서 제거 시 답변이 바뀌는지 → attribution | Answer 생성 이후 분석. 능동적 검색 없음 |
| DocImpact | 문서별 영향도 측정 | 역시 attribution 분석 |
| CoRM-RAG | False premise query에서 confirmation bias 방지 | Query-conditioned robustness. 잠정 답변 기반 아님 |
| Counterfactual Reasoning for Retrieval | Original + counterfactual query 동시 검색 | Query perturbation 중심. Answer hypothesis 기반 아님 |

**우리의 핵심 차별점:**

```
기존 counterfactual RAG:
  retrieve(q)  또는  retrieve(q, counterfactual_q)
  → question-conditioned

우리:
  retrieve(counter_evidence | q, provisional_answer, supporting_evidence)
  → answer/hypothesis-conditioned

즉, "무엇을 물어봤는가"가 아니라
"잠정 답변이 무엇인가"에 따라 반증 검색 전략이 달라진다.
```

S2G-RAG와의 차이:

```
S2G-RAG gap item:
  "답하기 위해 부족한 정보가 무엇인가?"
  → 정보 완성을 위한 검색

우리의 falsification obligation:
  "현재 답이 틀리려면 어떤 조건이 있어야 하는가?"
  → 답을 깨뜨리기 위한 검색
```

---

## 3. 제안하는 방법론

### 전체 흐름

```
질문 Q 입력
    ↓
1. Initial retrieval + Provisional answer 생성
   "현재 증거로 보면 답은 A다"
    ↓
2. Falsification obligation 생성
   "이 답이 틀리려면 어떤 조건이 있어야 하는가?"
   예: "deprecated됐는지?", "예외 조항이 있는지?", "금기 조건이 있는지?"
    ↓
3. Counter-evidence search
   falsification obligation을 query로 변환해 검색
    ↓
4. Answer revision decision
   counter-evidence가 발견됐는가?
   → 발견됨: 답 수정 또는 보류
   → 발견 안 됨: 원 답변 유지
   → budget 소진: abstain 또는 best-effort 답변
```

### MDP Formulation

Search-R1류와 다른 점은 action 공간과 reward에 있다.

**State:**
```
s_t = (Q, h_t, E+_t, F_t, E-_t, budget_t)

Q: 질문
h_t: 현재 잠정 답변 hypothesis
E+_t: 현재까지 모은 supporting evidence
F_t: 생성된 falsification obligation 목록
E-_t: 현재까지 찾은 counter-evidence
budget_t: 남은 검색 budget
```

**Action:**
```
a_t ∈ {
  search_supporting(query),     # supporting evidence 검색
  search_counter(query),        # counter-evidence 검색
  generate_falsification(),     # 반증 의무 생성
  revise_answer(new_h),         # 잠정 답변 수정
  answer(final_answer),         # 최종 답변
  abstain()                     # 답변 보류
}
```

**Reward:**

```
R = R_correctness + R_counter_discovery - R_false_counter - R_over_search

R_correctness:
  +1.0  최종 답변이 정답
  -1.0  최종 답변이 오답

R_counter_discovery:
  +0.5  answer-changing defeater evidence 발견
        (gold defeater span과 겹치거나 entailment 관계)
  → Search-R1류와의 핵심 차이

R_false_counter:
  -0.5  answer-changing이 아닌 문서를 defeater로 채택
        (gaming 방지)

R_over_search:
  -0.3  no-counter case에서 불필요한 counter-search 반복
        (over-conservatism 방지)
```

**주의:** R_counter_discovery 판정은 LLM judge보다 gold span 기반으로 시작.
LLM judge는 reward noise가 크고, keyword match는 gaming에 취약하다.

**RL Algorithm:** GRPO (Search-R1 코드베이스 참고 가능)

### Output Format

```
<think>
  이 질문에 답하려면 feature X가 지원되는지 확인해야 한다.
  [Initial search...]
  Supporting evidence를 찾았다: feature X는 지원된다.
  그런데 이 답이 틀리려면? → version 조건, deprecation 확인 필요
  [Counter search: "feature X deprecated v3"]
  Defeater evidence 발견: v3에서 deprecated
</think>

<provisional_answer> Feature X는 지원된다 </provisional_answer>

<falsification_check>
  - version v3에서 deprecated됐는지? → YES (defeater type: temporal)
  - 특정 조건에서만 제한됐는지? → 추가 확인 필요
</falsification_check>

<answer> Feature X는 v3에서 사용 불가 </answer>
```

---

## 4. Kill Test 계획

### 목적

RL 학습 전에, 이 문제가 실제로 존재하는지 확인한다.

**핵심 검증 질문:**
```
강한 LLM에게 "반례도 찾아라"라고 해도
defeater evidence recall이 낮거나,
premature answer가 많거나,
search budget을 비효율적으로 쓰는가?
```

→ 이게 Yes여야 논문이 된다.

### 데이터 구성 (100개) — 네 종류를 반드시 포함

**⚠️ 중요: counter가 있는 케이스만 만들면 안 된다.**
그러면 모델이 "항상 반례를 찾고 보수적으로 답하라"는 전략을 배운다.
아래 네 종류를 모두 포함해야 올바른 평가가 가능하다.

```
Type A. Defeater present (40개)
  Supporting evidence는 yes로 유도,
  defeater evidence를 찾아야 답이 바뀌거나 조건부가 됨
  → 반례를 찾아야 하는 케이스

Type B. No defeater present (30개)
  Supporting evidence가 맞고,
  counter-search를 해도 뒤집을 증거가 없음
  → 원 답변을 유지해야 하는 케이스
  (이게 없으면 모델이 over-cautious해짐)

Type C. False defeater (20개)
  관련 있어 보이는 counter-doc이 있지만
  실제 질문 조건에는 적용되지 않음
  예: v2 deprecation인데 질문은 v3
  → 가짜 반례를 거르는 능력 평가

Type D. Ambiguous (10개)
  Corpus만으로는 defeater 유무를 확정할 수 없음
  → abstain/보류 능력 평가
```

**데이터 소스: Python/PyTorch 문서를 1순위로 선택 (하나만)**

```python
{
  "question": "Can I use feature X in Python version v?",
  "controlled_provisional_answer": "yes",  # supporting만 보면 나오는 답
  "supporting_doc": "Feature X is available in Python.",
  "defeater_doc": "Feature X was deprecated in Python 3.x",
  "defeater_type": "temporal",   # rebuttal|exception|scope|precondition|temporal
  "case_type": "A",              # A|B|C|D
  "correct_answer": "No / conditional",
  "required_defeater_query": "feature X deprecated version 3"
}
```

**소스 후보 (하나만 골라서 시작):**
- 1순위: Python changelog + docs (버전별 변화가 명확)
- 2순위: PyTorch docs + release notes
- 3순위: Kubernetes docs

LangChain/HuggingFace는 문서 변화가 너무 빠르고 버전 정리가 복잡해서 나중으로 미룬다.

**kill test에서는 controlled_provisional_answer 사용 (Setting 2)**

```
Setting 1. Model-generated provisional answer
  실제 inference와 유사하지만 noisy
  → 추후 실험에서 사용

Setting 2. Controlled provisional answer (kill test용)
  dataset에서 "supporting evidence만 보면 나오는 답"을 직접 제공
  → counter-search 능력 자체를 더 깨끗하게 평가 가능
```

### Baseline 평가 (학습 없음)

| Baseline | 설명 | 목적 |
|----------|------|------|
| B1. Standard RAG | 1회 검색 후 답변 | 하한선 |
| B2. Iterative RAG prompt | Search-R1 style | 추가 검색의 효과 |
| B3. Gap-search prompt | S2G style: 부족한 정보 찾기 | Gap vs defeater 차이 |
| **B4. Keyword expansion** | query + {deprecated, removed, exception, unsupported} | **단순 키워드로 해결되는가?** |
| **B5. Counter-evidence prompt** | "반례/예외/금기도 찾아라" (GPT-4o) | **핵심 kill test** |
| B6. Oracle | Defeater evidence 직접 제공 | 상한선 |

**B4가 중요한 이유:**
단순 keyword 확장만으로 defeater recall이 크게 오르면 → RL 기여가 약해진다.

**B5 (GPT-4o + counter prompt)가 핵심:**
B5가 이미 B6(oracle)에 가까우면 → 논문 없음. 즉시 중단.

**주의:** Search-R1, S2G-RAG, GRACE는 공식 구현과 style prompt를 구분한다.
Kill test에서는 style prompt로 충분하지만, 본 논문에서는 정확히 표기한다.

### Metrics

**주요 (type A 케이스):**
```
Defeater recall
  = Type A 중 gold defeater를 실제로 찾아낸 비율

Premature answer rate
  = Type A 중 defeater 없이 조기 답변한 비율

Unsafe approval rate
  = Type A 중 defeater 있는데 "허용/yes/안전"으로 답한 비율
```

**추가 (type B, C, D 케이스):**
```
False defeater rate
  = Type B+C 중 없는 defeater를 찾았다고 오판한 비율

Over-conservatism rate
  = Type B 중 defeater 없는데 "불가/위험/보류"로 답한 비율

Unnecessary counter-search rate
  = Type B 중 불필요하게 counter-search를 반복한 비율
```

**공통:**
```
Final answer accuracy   (전체)
Average retrieval turns (전체)
Revision rate after defeater found (Type A)
```

**가장 중요한 두 개: Defeater recall + Premature answer rate**

### Go / No-Go 기준

**Go (계속 진행):**
```
① B1~B3에서 defeater recall < 50% (Type A 기준)
② B5 (GPT-4o + counter prompt)도 다음 중 하나 이상에서 실패:
   - Defeater query 생성이 나쁨 (wrong keyword)
   - Premature answer rate > 30%
   - Search budget 낭비 (avg turns > 4 without finding defeater)
   - Defeater 발견 후에도 답 미수정
③ B4 (keyword expansion)가 B5보다 크게 낮음
   → "무엇을 검색할지"가 핵심임을 보임
④ B6 (oracle) 제공 시 정확도 크게 향상
   → "defeater가 있으면 잘 할 수 있다"
```

**No-Go (중단):**
```
① B5 (GPT-4o + "반례 찾아라")가 이미 B6 oracle에 가까움
② B4 (keyword expansion)만으로 defeater recall이 충분히 높음
③ Type B에서 모든 모델이 이미 over-conservatism 없이 잘 처리
④ 데이터 100개를 만들었는데 너무 synthetic하거나 어색함
⑤ S2G-style gap search가 defeater까지 커버
```

---

## 5. 본 실험 계획 (Kill test 통과 시)

### Phase 1: SFT Baseline

```
데이터: Kill test 결과 바탕으로 300~500개 먼저 확장 (1k~5k는 결과 보고 결정)
모델: Qwen2.5-7B-Instruct 또는 LLaMA-3.1-8B-Instruct
방법: LoRA SFT
목적: RL cold start + SFT만으로도 개선이 있는지 확인
```

### Phase 2: RL Training (GRPO)

```
방법: GRPO (Search-R1 코드베이스 참고)
Reward: R_correctness + R_counter_discovery - R_false_counter - R_over_search
핵심: R_counter_discovery가 Search-R1류와의 차별점
```

### Phase 3: 전체 실험

**Baselines (style prompt와 공식 구현을 구분해서 표기):**

| | Baseline | 구현 방식 |
|-|----------|---------|
| B1 | Standard RAG | 직접 구현 |
| B2 | Iterative-search prompt | Style prompt |
| B3 | Gap-search prompt | Style prompt |
| B4 | Keyword expansion | 직접 구현 |
| B5 | Counter-evidence prompt | GPT-4o |
| B6 | Search-R1 style RL | Style prompt (공식 구현 가능하면 체크포인트) |
| B7 | S2G-RAG style | Style prompt (공식 구현 가능하면) |
| B8 | GRACE style | Style prompt (공식 구현 가능하면) |
| B9 | Our SFT only | 직접 구현 |
| **B10** | **Our SFT + GRPO** | **직접 구현 (full method)** |

**Datasets:**
```
주 실험:
  Python/PyTorch docs 기반 defeater QA (kill test 확장)
  Synthetic rule-exception QA (real docs 스타일로 작성)
  비율: real 70~80%, synthetic 20~30%

보조 실험 (generalization):
  HotpotQA exception-hidden 변형 (defeater framing으로 재구성)
  Policy/regulation public docs
```

**Metrics:**
```
주요:
  Defeater recall (Type A)
  Premature answer rate (Type A)
  Unsafe approval rate (Type A)
  False defeater rate (Type B+C)
  Over-conservatism rate (Type B)
  Final answer accuracy (전체)

보조:
  Average retrieval turns
  Revision rate after defeater found
  Risk-coverage AUC
  ECE (calibration)
```

### 핵심 Ablation

**Ablation 1 (가장 중요): Hypothesis-conditioned vs Question-only**
```
Ours:     retrieve(defeater | q, provisional_answer, E+)
Ablation: retrieve(defeater | q)

이게 없으면 "answer-conditioned가 왜 중요한가"를 보일 수 없다.
```

**Ablation 2: Counter-search vs More-search**
```
Counter-search:  이 답이 틀리려면 무엇을 찾아야 하는가?
More-search:     더 관련 문서를 찾아라.

→ S2G/gap search와의 차이를 보여주는 핵심
```

**Ablation 3: R_counter_discovery 제거**
```
R 없음: Standard outcome reward만 (Search-R1류와 동일)
R 있음: + R_counter_discovery

→ 이 reward가 실제로 defeater recall을 올리는지 확인
```

**Ablation 4: No-counter cases에서의 over-search**
```
Type B cases에서 모델이 불필요하게 counter-search를 반복하는지 확인
R_over_search penalty의 효과 측정
```

---

## 6. 예상 Contribution

```
Contribution 1 (문제 정의 + 평가 프레임워크):
  현재 RAG 시스템은 주로 query-relevant 또는 supporting evidence를
  검색하도록 설계됐다.
  잠정 답변을 무효화할 수 있는 defeater evidence를 찾는 objective는
  명시적으로 학습·평가되지 않는다.
  이를 정의하고 측정하는 benchmark (Type A~D)와 metric을 제안한다.

Contribution 2 (방법론):
  Hypothesis-conditioned defeater search를 제안한다.
  잠정 답변을 조건으로 defeater evidence를 능동적으로 검색하는 policy를
  RL로 학습한다.
  R_counter_discovery reward가 Search-R1류와의 핵심 차별점이다.

Contribution 3 (발견):
  기존 iterative RAG는 defeater evidence를 체계적으로 찾지 않아
  premature approval / unsafe answer 문제가 있다.
  Hypothesis-conditioned search가 question-only search보다
  defeater recall에서 명확히 낫다.
```

---

## 7. 리스크와 대응

| 리스크 | 대응 |
|--------|------|
| "그냥 gap search 아닌가?" | Gap = 정보 완성. Falsification = 답 무효화. 다른 개념임을 실험으로 보임 |
| "Prompt만으로 해결됨" | Kill test에서 확인. B4가 강하면 즉시 중단 |
| "CoRM-RAG / Counterfactual RAG와 같은 것 아닌가?" | 기존: question-conditioned. 우리: answer-conditioned. 실험으로 차이 보임 |
| 데이터가 synthetic해 보임 | Real public docs (Python changelog, API docs) 사용 |
| RL이 SFT보다 나은 게 없음 | Phase 1에서 SFT 결과 보고 판단 |
| Search budget 폭증 | Average retrieval turns metric으로 tracking. efficiency penalty로 제어 |

---

## 8. 실험 순서 (Timeline)

```
Week 1 (지금):
  Kill test 데이터 100개 구성
    - Python/PyTorch docs 기반 real cases 60개
      (Type A 40개, Type B 20개)
    - Synthetic rule-exception 40개
      (Type A 20개, Type B 10개, Type C 10개)
  Baseline 평가 (B1~B6, 학습 없음, GPT-4o 중심)
  → Go/No-Go 결정

Week 2:
  (Go인 경우)
  데이터 보완: Type C (false defeater) 20개, Type D (ambiguous) 10개 추가
  Metric 스크립트 완성 (defeater recall, premature rate 자동화)

Week 3:
  300~500개 pilot dataset 구성 (kill test 확장)
  Open model baseline 실행 (B1~B4)

Week 4~5:
  Phase 1: SFT baseline 학습 및 평가

Week 6~8:
  Phase 2: GRPO RL pilot
  Reward ablation (R_counter_discovery 유무)
  Ablation 1: hypothesis-conditioned vs question-only
  Ablation 2: counter-search vs more-search

Week 9~10:
  (결과가 좋을 때만) 전체 데이터셋 확장
  전체 baseline 비교 (B1~B10)
  Generalization test

Week 11~12:
  분석 및 논문 작성
```

**주의:** Week 2~3에서 바로 1k~5k로 확장하지 않는다.
300~500개에서 데이터셋과 metric이 제대로 작동하는지 먼저 확인한다.

---

## 9. 제목 후보

Working title: **Hypothesis-Conditioned Search for Answer-Changing Evidence in RAG**

최종 논문 제목 후보:
- *Hypothesis-Conditioned Search for Answer-Changing Evidence in Retrieval-Augmented Generation*
- *Defeater-Guided Retrieval for Safer Language Model Reasoning*
- *Learning to Search for Evidence That Changes Your Mind* (attention은 좋지만 캐주얼)
- *Disconfirming Evidence Search for Retrieval-Augmented Generation*

---

## 10. 관련 논문 (반드시 비교 필요)

| 논문 | 역할 | arXiv |
|------|------|-------|
| Search-R1 | Iterative RAG + RL baseline | 2503.09516 |
| S2G-RAG | Gap-guided iterative RAG (가장 가까운 선행연구) | 2604.23783 |
| GRACE | Sufficiency + abstention RL | 2601.04525 |
| SURE-RAG | Set-level sufficiency verification | 2605.03534 |
| R3-RAG | Process reward iterative RAG | 2505.23794 |
| DTA | Abstention training (ACL 2025 Main) | 2505.20871 |
| CoRM-RAG | Counterfactual risk minimization (차별화 필요) | — |
| RAGONITE | Counterfactual attribution (차별화 필요) | — |
