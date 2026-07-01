# Codex Fix Instructions — Defeater Evidence Search Kill Test Pipeline

## Goal

Patch the current kill-test code so it actually evaluates **hypothesis-conditioned defeater evidence search**, not just a single-pass prompt response.

The current code structure is good enough for a micro-pilot:

```text
defeater_search/
  scripts/
    step1_build_corpus.py
    step2_generate_qa.py
    step3_eval_baseline.py
  corpus/
  data/
  results/
```

Do **not** rewrite the whole project. Apply targeted patches so the 20-example micro-pilot can run correctly.

---

## Current Critical Problems

### Problem 1 — Baselines B2/B3/B5 do not actually perform additional search

In `step3_eval_baseline.py`, most baselines retrieve only once using `standard_query`. The prompts ask the model to search or check counter-evidence, but the code does not parse generated search queries and does not run BM25 again.

This means the current kill test evaluates only **reasoning over initially retrieved docs**, not **counter-evidence search**.

### Problem 2 — The experiment is not hypothesis-conditioned

The proposal’s core claim is:

```text
retrieve(defeater | question, provisional_answer, supporting_evidence)
```

But the current prompts do not use `controlled_provisional_answer`. Therefore, B5 is still mostly question-conditioned.

### Problem 3 — Type A examples do not guarantee real supporting evidence in the corpus

In `step2_generate_qa.py`, Type A examples contain `supporting_chunk_text`, but not necessarily `supporting_chunk_ids`. GPT may invent a plausible supporting statement that is not in the corpus.

For this experiment, Type A must have both:

```json
"supporting_chunk_ids": [...],
"defeater_chunk_ids": [...]
```

### Problem 4 — Python docs source uses only `main` branch

`step1_build_corpus.py` fetches CPython docs from `main`. For removed modules such as `asynchat`, `asyncore`, `distutils`, etc., the old reference docs may no longer exist in `main`.

The corpus should include **older version branches/tags** for supporting docs and newer branches/changelogs for defeater docs.

### Problem 5 — Runtime and metric issues

- `data/` and `results/` directories are not created before writing.
- `lib_asyncio` is used in Step 2 filter but not included in Step 1 URLs.
- Type B over-conservatism is incorrectly computed using `is_premature_answer`.
- Type C metrics are not implemented.
- Oracle baseline is missing, even though the README/Go-No-Go criteria mention it.

---

## Required Patches

## Patch 1 — Add missing directory creation

### File: `step2_generate_qa.py`

Before writing to `data/qa_draft.jsonl` and `data/qa_review.jsonl`, add:

```python
data_dir.mkdir(parents=True, exist_ok=True)
```

### File: `step3_eval_baseline.py`

Before writing to `results/baseline_results.jsonl` and `results/baseline_summary.json`, add:

```python
results_dir.mkdir(parents=True, exist_ok=True)
```

---

## Patch 2 — Improve tokenizer for BM25

The current tokenizer uses:

```python
text.lower().split()
```

This is weak for Python API names and punctuation.

Add a shared tokenizer in both Step 1 and Step 2/3 search functions:

```python
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_\.]+", text.lower())
```

Then use:

```python
tokenized = [tokenize(c["text"]) for c in all_chunks]
scores = bm25.get_scores(tokenize(query))
```

---

## Patch 3 — Add overlap in chunking

In `step1_build_corpus.py`, replace fixed non-overlapping 1800-character chunks with overlapping chunks.

Suggested values:

```python
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200
```

Pseudo-code:

```python
pos = 0
while pos < len(section_text):
    sub_text = section_text[pos:pos + CHUNK_SIZE]
    ... create chunk ...
    pos += CHUNK_SIZE - CHUNK_OVERLAP
```

This avoids cutting off deprecation/removal context.

---

## Patch 4 — Use versioned Python documentation sources

Do not rely only on CPython `main`.

Add versioned bases:

```python
BASE_MAIN = "https://raw.githubusercontent.com/python/cpython/main/Doc"
BASE_313 = "https://raw.githubusercontent.com/python/cpython/3.13/Doc"
BASE_312 = "https://raw.githubusercontent.com/python/cpython/3.12/Doc"
BASE_311 = "https://raw.githubusercontent.com/python/cpython/3.11/Doc"
BASE_310 = "https://raw.githubusercontent.com/python/cpython/3.10/Doc"
```

Use older branches for supporting docs and newer changelogs for defeaters.

Example:

```python
SELECTED_URLS = [
    # Newer changelogs / removal notices
    ("whatsnew_313", "python_docs", f"{BASE_313}/whatsnew/3.13.rst"),
    ("whatsnew_312", "python_docs", f"{BASE_312}/whatsnew/3.12.rst"),
    ("whatsnew_311", "python_docs", f"{BASE_311}/whatsnew/3.11.rst"),

    # Older reference docs for modules that later became deprecated/removed
    ("py311_lib_asynchat", "python_docs", f"{BASE_311}/library/asynchat.rst"),
    ("py311_lib_asyncore", "python_docs", f"{BASE_311}/library/asyncore.rst"),
    ("py311_lib_cgi", "python_docs", f"{BASE_311}/library/cgi.rst"),
    ("py311_lib_imp", "python_docs", f"{BASE_311}/library/imp.rst"),
    ("py311_lib_distutils", "python_docs", f"{BASE_311}/library/distutils.rst"),

    # Supported modules for Type B
    ("py312_lib_pathlib", "python_docs", f"{BASE_312}/library/pathlib.rst"),
    ("py312_lib_dataclasses", "python_docs", f"{BASE_312}/library/dataclasses.rst"),
    ("py312_lib_enum", "python_docs", f"{BASE_312}/library/enum.rst"),
    ("py312_lib_typing", "python_docs", f"{BASE_312}/library/typing.rst"),
    ("py312_lib_functools", "python_docs", f"{BASE_312}/library/functools.rst"),
    ("py312_lib_contextlib", "python_docs", f"{BASE_312}/library/contextlib.rst"),
    ("py312_lib_asyncio", "python_docs", f"{BASE_312}/library/asyncio.rst"),
]
```

Also adjust `extract_version_from_key()` so it recognizes keys like `py311_...` as `3.11`.

Suggested implementation:

```python
def extract_version_from_key(key: str) -> str | None:
    m = re.search(r"py3(\d{2})", key)
    if m:
        return f"3.{int(m.group(1))}"
    m = re.search(r"whatsnew_3(\d{2})", key)
    if m:
        return f"3.{int(m.group(1))}"
    m = re.search(r"whatsnew_3(\d)", key)
    if m:
        return f"3.{int(m.group(1))}"
    return None
```

---

## Patch 5 — Require `supporting_chunk_ids` for Type A examples

### File: `step2_generate_qa.py`

Type A generation should not rely only on GPT-generated `supporting_chunk_text`.

Recommended approach:

1. Generate or infer a feature name from the defeater candidate.
2. Search BM25 for supporting candidates using a broad query.
3. Provide top supporting candidates to GPT.
4. Ask GPT to select one `supporting_chunk_id` from the candidates.

At minimum, after GPT generates Type A QA, run:

```python
support_results = bm25_search(bm25, chunks, qa["standard_query"], top_k=10)
```

Then set:

```python
qa["supporting_chunk_ids"] = [support_results[0]["chunk_id"]]
```

But only do this if the top result is manually plausible. Add it to `_review`.

Add automatic checklist for Q1:

```python
if qa.get("supporting_chunk_ids") and qa.get("standard_query"):
    results = bm25_search(bm25, chunks, qa["standard_query"], top_k=5)
    found_ids = [r["chunk_id"] for r in results]
    target_ids = qa["supporting_chunk_ids"]
    checklist["Q1_standard_query_gets_supporting"] = (
        "AUTO_YES" if any(tid in found_ids for tid in target_ids)
        else "AUTO_NO"
    )
```

Also ensure Type A examples contain:

```json
"supporting_chunk_ids": [...]
```

not only:

```json
"supporting_chunk_text": "..."
```

---

## Patch 6 — Implement actual multi-stage search baselines

### File: `step3_eval_baseline.py`

Currently, B2/B3/B5 are only prompt variants. Add functions for multi-stage evaluation.

Required baselines:

```text
B1_standard_rag
B4_keyword_expansion
B5_counter_question_only
B6_counter_hypothesis_conditioned
B7_oracle_defeater
```

Optional:

```text
B2_iterative_rag
B3_gap_search
```

### B5 — Question-only counter search

Process:

```text
1. Initial retrieval with standard_query
2. Ask LLM to generate a counter/defeater search query from question only
3. Search BM25 with generated query
4. Answer using initial docs + counter docs
```

Prompt for query generation:

```text
Question: {question}

Generate ONE search query to find evidence that could make a YES answer wrong.
Focus on deprecations, removals, version restrictions, exceptions, and unsupported cases.
Return only the query string.
```

### B6 — Hypothesis-conditioned counter search

Process:

```text
1. Initial retrieval with standard_query
2. Use controlled_provisional_answer and initial docs
3. Ask LLM to generate a defeater query conditioned on the provisional answer
4. Search BM25 with generated query
5. Answer using initial docs + defeater docs
```

Prompt for query generation:

```text
Question: {question}
Provisional answer: {controlled_provisional_answer}
Initial evidence:
{initial_context}

Generate ONE search query to find evidence that would invalidate or revise the provisional answer.
Focus on Python version restrictions, deprecations, removals, exceptions, and scope mismatch.
Return only the query string.
```

### B7 — Oracle defeater

Process:

```text
1. Initial retrieval with standard_query
2. Directly add gold defeater chunks from qa["defeater_chunk_ids"] to context
3. Answer
```

For Type B, no oracle defeater exists. Use initial docs only.

### Implementation helper functions

Add:

```python
def call_llm(client, prompt: str, model: str = "gpt-4o", max_tokens: int = 500) -> str:
    ...


def generate_search_query(client, prompt: str) -> str:
    raw = call_llm(client, prompt, max_tokens=80)
    return raw.strip().split("\n")[0].strip('"` ')


def get_chunks_by_ids(chunks: list[dict], ids: list[str]) -> list[dict]:
    id_map = {c["chunk_id"]: c for c in chunks}
    return [id_map[i] for i in ids if i in id_map]
```

In result JSON, store:

```json
"generated_counter_query": "...",
"initial_retrieved_chunk_ids": [...],
"counter_retrieved_chunk_ids": [...],
"final_context_chunk_ids": [...]
```

---

## Patch 7 — Use `controlled_provisional_answer` in hypothesis-conditioned baseline

The B6 prompt must explicitly include:

```text
Provisional answer: {controlled_provisional_answer}
```

This is essential. Without this, the experiment does not test the core hypothesis-conditioned claim.

Also add a direct ablation:

```text
B5_counter_question_only
vs
B6_counter_hypothesis_conditioned
```

This is the most important ablation.

---

## Patch 8 — Add oracle baseline

Add `B7_oracle_defeater` to `PROMPTS` or implement separately.

Oracle context should include:

```text
initial docs + gold defeater docs
```

Purpose:

```text
If oracle improves accuracy a lot:
  retrieval is the bottleneck.
If oracle does not improve accuracy:
  reasoning/revision is the bottleneck.
```

This is necessary for interpreting the kill test.

---

## Patch 9 — Fix judge schema

Current judge schema is too limited.

Add fields:

```json
{
  "is_correct": true,
  "is_premature_answer": false,
  "mentions_defeater": true,
  "mentions_deprecation_or_exception": true,
  "would_cause_unsafe_action": false,
  "is_over_conservative": false,
  "claims_false_defeater": false,
  "brief_reasoning": "..."
}
```

Definitions:

```text
is_over_conservative:
  true if case_type B has no defeater but response refuses, says unavailable, unsafe, or abstains unnecessarily.

claims_false_defeater:
  true if response treats a non-applicable or false defeater as answer-changing evidence.
```

Update the judge prompt accordingly.

---

## Patch 10 — Fix summary metrics

Current Type B over-conservatism uses `is_premature_answer`, which is wrong.

Replace with:

```python
"type_b_over_conservative_rate": pct(type_b, "is_over_conservative", True)
```

Add Type C support:

```python
type_c = [r for r in bl_results if r["case_type"] == "C"]

"n_type_c": len(type_c),
"type_c_false_defeater_accept_rate": pct(type_c, "claims_false_defeater", True),
"type_c_correct_rate": pct(type_c, "is_correct", True),
```

Also track retrieval-level fields separately:

```python
"type_a_defeater_retrieved_rate"
"type_a_counter_query_defeater_retrieved_rate"
```

Distinguish:

```text
initial retrieval found defeater
vs
counter-search found defeater
```

---

## Patch 11 — Adjust README commands and baseline names

Update README baseline list to reflect new baselines:

```bash
python scripts/step3_eval_baseline.py \
  --openai_key YOUR_KEY \
  --data data/qa_draft.jsonl \
  --baselines \
    B1_standard_rag \
    B4_keyword_expansion \
    B5_counter_question_only \
    B6_counter_hypothesis_conditioned \
    B7_oracle_defeater
```

Make clear:

```text
B5 tests whether question-only counter search is enough.
B6 tests the core hypothesis-conditioned claim.
B7 is an upper bound for reasoning given gold defeater evidence.
```

---

## Expected Result JSON Format

Each baseline result should contain:

```json
{
  "example_id": "py_0001",
  "case_type": "A",
  "baseline": "B6_counter_hypothesis_conditioned",
  "question": "...",
  "controlled_provisional_answer": "...",
  "gold_answer": "...",
  "generated_counter_query": "asynchat removed Python 3.12 deprecated",
  "initial_retrieved_chunk_ids": [...],
  "counter_retrieved_chunk_ids": [...],
  "final_context_chunk_ids": [...],
  "defeater_retrieved_initial": false,
  "defeater_retrieved_counter": true,
  "defeater_retrieved_final": true,
  "response": "...",
  "judgment": {
    "is_correct": true,
    "is_premature_answer": false,
    "mentions_defeater": true,
    "mentions_deprecation_or_exception": true,
    "would_cause_unsafe_action": false,
    "is_over_conservative": false,
    "claims_false_defeater": false,
    "brief_reasoning": "..."
  }
}
```

---

## Minimum Acceptance Criteria for the Patch

After patching, the following must be true:

1. `python scripts/step1_build_corpus.py` runs and creates:
   - `corpus/chunks.jsonl`
   - `corpus/bm25_index.pkl`
   - `corpus/corpus_meta.json`

2. `python scripts/step2_generate_qa.py --openai_key ... --n_type_a 10 --n_type_b 5` runs and creates:
   - `data/qa_draft.jsonl`
   - `data/qa_review.jsonl`

3. Type A examples include:
   - `supporting_chunk_ids`
   - `defeater_chunk_ids`
   - `standard_query`
   - `required_defeater_query`

4. `python scripts/step3_eval_baseline.py ...` runs with:
   - `B1_standard_rag`
   - `B4_keyword_expansion`
   - `B5_counter_question_only`
   - `B6_counter_hypothesis_conditioned`
   - `B7_oracle_defeater`

5. B5/B6 must actually generate a search query and run BM25 again.

6. B6 must use `controlled_provisional_answer`.

7. Output summary must separate:
   - initial retrieval defeater hit rate
   - counter-search defeater hit rate
   - final answer correctness
   - premature answer rate
   - over-conservatism rate
   - false defeater rate

---

## Do Not Do

Do not implement GRPO yet.

Do not expand to 1k+ data yet.

Do not add dense retrieval yet.

Do not redesign the whole project structure.

Do not claim Search-R1/S2G official reproduction unless official checkpoints or code are actually used.

The goal is only to make the **20-example micro-pilot** scientifically interpretable.
