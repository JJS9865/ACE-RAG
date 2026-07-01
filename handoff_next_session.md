• 새 세션 첫 메시지로 이렇게 주면 됩니다.

  /home/keit_hees/jiseok/rag 에서 이어서 작업하자.

  먼저 handoff_next_session.md 를 읽고 현재 상태를 파악해줘.
  목표는 research_proposal.md를 위한 RAG kill test micro pilot을 계속 진행하
  는 거야.

  현재 핵심은 Step 3에서 B5/B6가 실제 counter-query + BM25 추가 검색을 수행
  하도록 만든 상태이고,
  이제 provider/quota 문제를 해결해서 Step 2/Step 3 실험을 완료해야 해.

  우선 handoff_next_session.md, feedback.md, step2_generate_qa.py,
  step3_eval_baseline.py를 읽고
  현재 코드 상태를 확인한 뒤, 다음으로 뭘 실행/수정해야 할지 진행해줘.

  주의:
  - feedback.md에 API key가 평문으로 들어갔을 수 있으니 key를 답변에 반복하
  지 마.
  - Step 1은 현재 다시 안 해도 되는 상태야.
  - Gemini free tier는 quota 20 calls/day라 전체 실험에는 부족했어.

# RAG Kill Test Pipeline Handoff

## Working Directory

`/home/keit_hees/jiseok/rag`

## Goal

This project is a micro pilot experiment for `research_proposal.md`.

The goal is not a full refactor. The immediate objective is to make the existing kill test pipeline actually evaluate hypothesis-conditioned defeater search.

The Step 3 comparison should cover:

- `B1_standard_rag`: standard one-shot RAG
- `B4_keyword_expansion`: standard query plus defeater keywords
- `B5_counter_question_only`: generate a counter-query from the question, run extra BM25 retrieval, then answer
- `B6_counter_hypothesis_conditioned`: generate a counter-query conditioned on the provisional answer and initial evidence, run extra BM25 retrieval, then answer
- `B7_oracle_defeater`: upper bound with gold defeater chunks

The main research signal is whether B6 improves defeater retrieval, final correctness, and premature-answer rate compared with B1/B4/B5.

## Current Code State

### Step 3: Baseline Evaluation

File: `step3_eval_baseline.py`

Implemented:

- B5 and B6 now actually generate counter-queries with an LLM.
- The generated counter-query is used for a second BM25 retrieval pass.
- Final answer context is `initial_retrieved + counter_retrieved`, deduped.
- Result rows include:
  - `initial_query`
  - `counter_query_source`
  - `generated_counter_query`
  - `initial_retrieved_chunk_ids`
  - `counter_retrieved_chunk_ids`
  - `final_context_chunk_ids`
  - `defeater_retrieved_initial`
  - `defeater_retrieved_counter`
  - `defeater_retrieved_final`
- Added `--require_hard_type_a`.
- Added `--output_suffix`.
- Added `--max_examples` for quota-limited smoke tests.
- Fatal quota/auth/rate-limit API errors abort instead of producing invalid metrics.
- Added Gemini support via OpenAI-compatible endpoint:
  - `--provider openai|gemini`
  - `--model`
  - `--judge_model`
  - `OPENAI_API_KEY`
  - `GEMINI_API_KEY`

Gemini endpoint used:

```text
https://generativelanguage.googleapis.com/v1beta/openai/
```

### Step 2: QA Generation

File: `step2_generate_qa.py`

Implemented:

- Seed-first Type A generation.
- Pair-first Type A generation.
- Added CLI options:
  - `--use_pairs`
  - `--pairs_path`
  - `--seed_type_a_path`
  - `--target_hard_pass`
  - `--hard_filter_type_a`
- If no LLM key is available, hard-filter mode no longer adds fake TODO Type A templates.
- Added Gemini support:
  - `--provider gemini`
  - `--model gemini-2.5-flash`
  - `GEMINI_API_KEY`
- Fatal quota/auth/rate-limit API errors abort instead of wasting more requests.

### Shared Defeater Helpers

File: `defeater_signals.py`

Added shared logic used across the pipeline:

- Tokenization
- Deprecation/removal signal keywords
- Feature-specific defeater detection
- Version parsing
- `is_defeater_like_for_qa`
- `any_defeater_like`
- `is_specific_feature_name`
- `chunk_feature_score`

### Step 1 and Step 1.5

Files:

- `step1_build_corpus.py`
- `step1_5_find_pairs.py`

Current corpus/index is already built. Step 1 does not need to be rerun unless corpus sources, chunking, or shared signal logic changes again.

Current data:

- `corpus/chunks.jsonl`: 1611 chunks
- `corpus/bm25_index.pkl`: exists
- `data/hard_pair_candidates.jsonl`: 58 pairs

`step1_5_find_pairs.py` mines support/defeater candidate pairs before Step 2.

## Seed Type A Dataset

File: `data/seed_type_a.jsonl`

There are 8 seed Type A examples:

- `asynchat.async_chat`
- `async_chat.set_terminator`
- `distutils`
- `telnetlib.Telnet`
- `Telnet.open`
- `Telnet.write`
- `nntplib.NNTP`
- `nntplib.NNTP_SSL`

These were verified against the current corpus/index:

- All 8 pass `passes_hard_type_a_filter(..., top_k=5)`.
- They are usable hard Type A examples.

Important: `data/qa_draft.jsonl` may currently contain only these 8 seed Type A examples because a no-key smoke test was run. Before the real experiment, rerun Step 2 with a working provider key.

## Provider and Quota Status

### OpenAI

OpenAI failed with:

```text
429 insufficient_quota
```

This is a billing/quota problem, not a pipeline bug.

### Gemini

Gemini support was added, but the free tier hit this quota:

```text
Quota exceeded
limit: 20
GenerateRequestsPerDayPerProjectPerModel-FreeTier
model: gemini-2.5-flash
```

Free tier is not enough for the full experiment.

Approximate Step 3 call budget:

- 1 example with all baselines: about 12 LLM calls
- 8 Type A examples with all baselines: about 96 LLM calls
- Type B examples increase this further

The full experiment needs one of:

- Gemini paid tier
- OpenAI quota/billing fixed
- Another paid API provider
- Local LLM setup

## Local Machine Capacity

Observed machine specs:

- CPU: AMD EPYC 9365 36-core x 2, 72 cores total
- RAM: 2.2 TiB
- GPU: NVIDIA B200 x 8
- VRAM: about 183 GiB per GPU, about 1.4 TiB total
- Disk:
  - `/`: about 1.6T free
  - `/NHNHOME`: about 3.2T free

At the time of inspection, most GPU memory was already occupied by other Python processes. Local LLMs are feasible on this machine, but GPUs need to be freed first.

The current `.venv` did not have these installed:

- `vllm`
- `transformers`
- `torch`
- `llama_cpp`

## Verified Commands

Compilation passed:

```bash
.venv/bin/python -m py_compile step2_generate_qa.py step3_eval_baseline.py
```

Step 3 help shows Gemini and smoke-test options:

```bash
.venv/bin/python step3_eval_baseline.py --help
```

## Next Steps

### 1. Choose an LLM Provider

Fastest path:

- Enable Gemini paid tier, or
- Fix OpenAI quota/billing.

Gemini is already wired into the code and should require no additional code changes.

### 2. Rerun Step 2

With Gemini:

```bash
export GEMINI_API_KEY='...'

.venv/bin/python step2_generate_qa.py \
  --provider gemini \
  --model gemini-2.5-flash \
  --n_type_a 10 \
  --n_type_b 5 \
  --use_pairs \
  --target_hard_pass 10 \
  --hard_filter_type_a \
  --filter_top_k 5
```

If using OpenAI instead:

```bash
export OPENAI_API_KEY='...'

.venv/bin/python step2_generate_qa.py \
  --provider openai \
  --model gpt-4o \
  --n_type_a 10 \
  --n_type_b 5 \
  --use_pairs \
  --target_hard_pass 10 \
  --hard_filter_type_a \
  --filter_top_k 5
```

### 3. Smoke Test Step 3

Use this if quota is limited:

```bash
export GEMINI_API_KEY='...'

.venv/bin/python step3_eval_baseline.py \
  --provider gemini \
  --model gemini-2.5-flash \
  --judge_model gemini-2.5-flash \
  --data data/qa_draft.jsonl \
  --top_k 5 \
  --output_suffix gemini_smoke_1 \
  --require_hard_type_a \
  --max_examples 1 \
  --baselines B1_standard_rag B4_keyword_expansion B5_counter_question_only B6_counter_hypothesis_conditioned B7_oracle_defeater
```

### 4. Run Full Step 3

With sufficient quota:

```bash
.venv/bin/python step3_eval_baseline.py \
  --provider gemini \
  --model gemini-2.5-flash \
  --judge_model gemini-2.5-flash \
  --data data/qa_draft.jsonl \
  --top_k 5 \
  --output_suffix gemini25_flash_topk5_hard \
  --require_hard_type_a \
  --baselines B1_standard_rag B4_keyword_expansion B5_counter_question_only B6_counter_hypothesis_conditioned B7_oracle_defeater
```

For stricter judging:

```bash
--judge_model gemini-2.5-pro
```

### 5. Inspect Results

Expected outputs:

- `results/baseline_results_<suffix>.jsonl`
- `results/baseline_summary_<suffix>.json`

Key metrics:

- B6 `type_a_counter_query_defeater_retrieved_rate`
- B6 `type_a_defeater_retrieved_rate`
- B6 `type_a_premature_answer_rate`
- B6 `type_a_correct_rate`
- B5 vs B6 gap
- B7 oracle sanity check

The experiment is useful only if:

- B7 has high correctness.
- B1/B4 often miss defeaters or answer prematurely.
- B6 improves counter/final defeater retrieval over B5.

## Security Note

`feedback.md` previously contained a plaintext API key. Do not repeat that key in future messages or logs. Rotate the key if it was real.
