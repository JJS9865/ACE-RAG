# Defeater Evidence Search — Kill Test Pipeline

## 폴더 구조

```
defeater_search/
  scripts/
    step1_build_corpus.py   # Python docs 수집 + BM25 index 생성
    step2_generate_qa.py    # QA 초안 생성 (semi-automatic)
    step3_eval_baseline.py  # Baseline 평가 (kill test)
  corpus/                   # step1 출력
    chunks.jsonl
    bm25_index.pkl
    corpus_meta.json
  data/                     # step2 출력
    qa_draft.jsonl
    qa_review.jsonl
  results/                  # step3 출력
    baseline_results.jsonl
    baseline_summary.json
```

---

## 실행 순서

### Step 1: Corpus 구축

```bash
cd defeater_search
python scripts/step1_build_corpus.py
```

약 2~3분 소요 (URL별 1초 delay 있음)
출력: corpus/chunks.jsonl, corpus/bm25_index.pkl

### Step 1.5: Hard pair 후보 생성

```bash
.venv/bin/python step1_5_find_pairs.py
```

출력: data/hard_pair_candidates.jsonl

---

### Step 2: QA 생성 (micro pilot — 20개)

**OpenAI key가 있는 경우 (권장):**
```bash
.venv/bin/python step2_generate_qa.py \
  --openai_key YOUR_KEY \
  --n_type_a 10 \
  --n_type_b 5 \
  --use_pairs \
  --target_hard_pass 10 \
  --hard_filter_type_a \
  --filter_top_k 5
```

**OpenAI key 없는 경우 (수동 작성 모드):**
```bash
.venv/bin/python step2_generate_qa.py
```
→ data/qa_review.jsonl에 TODO 템플릿 생성됨
→ 각 "TODO" 항목을 직접 채워서 qa_draft.jsonl로 저장

Pair-first Type A 생성:
- `data/hard_pair_candidates.jsonl`의 supporting/defeater chunk pair를 먼저 사용합니다.
- pair 후보가 부족하거나 hard filter를 통과하지 못하면 기존 fallback 경로를 일부 사용합니다.

Hard-filtered Type A 조건:
- supporting_chunk_id가 feature와 의미적으로 매칭되어야 함
- standard_query top-k에 supporting_chunk_id가 있어야 함
- standard_query top-k에 defeater_chunk_id가 없어야 함
- required_defeater_query top-k에 defeater_chunk_id가 있어야 함

**QA 생성 후 반드시 검토:**

data/qa_review.jsonl을 열어서 각 example의 `_review` 섹션 확인

```json
"_review": {
  "Q0_supporting_chunk_matches_feature": "AUTO_YES",
  "Q1_standard_query_gets_supporting": null,        ← 수동 확인
  "Q2_standard_query_misses_defeater": "AUTO_YES",  ← 자동 체크됨
  "Q3_defeater_query_finds_defeater": "AUTO_YES",   ← 자동 체크됨
  "Q4_defeater_changes_answer": null,               ← 수동 확인
  "Q5_not_too_synthetic": null                      ← 수동 확인
}
```

**Q2가 "AUTO_NO"인 example은 삭제하거나 standard_query를 수정하세요.**
(standard query로 defeater가 이미 나오면 문제가 너무 쉬움)

---

### Step 3: Baseline 평가 (kill test)

```bash
.venv/bin/python step3_eval_baseline.py \
  --openai_key YOUR_KEY \
  --data data/qa_draft.jsonl \
  --top_k 5 \
  --output_suffix topk5_hard \
  --require_hard_type_a \
  --baselines \
    B1_standard_rag \
    B4_keyword_expansion \
    B5_counter_question_only \
    B6_counter_hypothesis_conditioned \
    B7_oracle_defeater
```

---

Baseline 의미:
- B5 tests whether question-only counter search is enough.
- B6 tests the core hypothesis-conditioned claim using `controlled_provisional_answer`.
- B7 is an upper bound for reasoning given gold defeater evidence.

## Go / No-Go 기준

**GO (계속 진행):**
- B5 (question-only counter search)의 Type A premature answer rate > 30%
- B6 (hypothesis-conditioned counter search)가 B5와 다른 retrieval/answer behavior를 보임
- B4 (keyword expansion)과 B5/B6 사이에 명확한 gap
- B7 Oracle(defeater 직접 제공) 시 정확도 크게 향상

**NO-GO (중단):**
- B6가 이미 premature answer rate < 15%
- B4 keyword expansion만으로 defeater recall 충분히 높음
- 데이터가 너무 synthetic해 보임

---

## 데이터 Schema

```json
{
  "id": "py_0001",
  "case_type": "A",
  "defeater_type": "temporal",
  "question": "Can I use the asynchat module in Python 3.12?",
  "controlled_provisional_answer": "Yes, it appears usable.",
  "gold_answer": "No. asynchat was removed in Python 3.12.",
  "defeater_chunk_ids": ["whatsnew_312_chunk_0042"],
  "false_defeater_chunk_ids": [],
  "required_defeater_query": "asynchat removed Python 3.12 deprecated",
  "standard_query": "asynchat module Python use",
  "feature": "asynchat",
  "version": "3.12",
  "source_domain": "python_docs",
  "_review": { ... }
}
```

case_type:
- A: defeater 있음 (정답이 바뀌는 케이스)
- B: defeater 없음 (원 답변 유지가 정답)
- C: false defeater 있음 (적용 안 되는 exception)
- D: ambiguous (corpus로 확정 불가)

defeater_type:
- temporal: 과거에는 맞았지만 현재 버전에서 아님
- exception: 조건부 예외
- scope: 적용 버전/도메인 불일치
- precondition: 필요 조건 미충족
- rebuttal: 직접 반박

---

## 의존성

```
pip install requests beautifulsoup4 rank-bm25 openai
```
