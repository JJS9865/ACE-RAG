"""
Step 3: Baseline 평가 (Kill test)
B1/B4와 multi-stage defeater-search baseline을 QA 데이터셋에 실행하고
retrieval hit rate, premature answer rate 등을 측정

사용법:
  GEMINI_API_KEY=YOUR_KEY python step3_eval_baseline.py --provider gemini --data data/qa_draft.jsonl

출력:
  results/baseline_results.jsonl  - 각 example별 결과
  results/baseline_summary.json   - 집계 결과
"""

import json
import os
import argparse
import pickle
import re
from pathlib import Path

from defeater_signals import (
    any_defeater_like,
    chunk_feature_score,
    has_exact_feature_mention,
    is_specific_feature_name,
    tokenize,
)

try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_MODELS = {
    "openai": "gpt-4o",
    "gemini": "gemini-2.5-flash",
}
DEFAULT_JUDGE_MODELS = {
    "openai": "gpt-4o-mini",
    "gemini": "gemini-2.5-flash",
}


def create_llm_client(provider: str, api_key: str | None):
    if not HAS_OPENAI:
        return None
    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY")
        return OpenAI(api_key=key, base_url=GEMINI_OPENAI_BASE_URL) if key else None
    key = api_key or os.environ.get("OPENAI_API_KEY")
    return OpenAI(api_key=key) if key else None


# ─── BM25 검색 ────────────────────────────────────────────────────────────────

def load_index(index_path: str):
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["chunks"]


def bm25_search(bm25, chunks, query: str, top_k: int = 5) -> list[dict]:
    scores = bm25.get_scores(tokenize(query or ""))
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:top_k]]


def get_chunks_by_ids(chunks: list[dict], ids: list[str]) -> list[dict]:
    id_map = {c["chunk_id"]: c for c in chunks}
    return [id_map[i] for i in ids if i in id_map]


def dedupe_chunks(chunks: list[dict]) -> list[dict]:
    seen = set()
    deduped = []
    for c in chunks:
        cid = c["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        deduped.append(c)
    return deduped



def has_semantic_support(qa: dict, chunks: list[dict]) -> bool:
    id_map = {c["chunk_id"]: c for c in chunks}
    for cid in qa.get("supporting_chunk_ids") or []:
        chunk = id_map.get(cid)
        if (chunk and has_exact_feature_mention(chunk, qa.get("feature", ""))
                and chunk_feature_score(chunk, qa.get("feature", "")) > 0):
            return True
    return False


# ─── LLM helpers ─────────────────────────────────────────────────────────────

def call_llm(client, prompt: str, model: str = "gpt-4o",
             max_tokens: int = 500) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()


def generate_search_query(client, prompt: str, model: str) -> str:
    raw = call_llm(client, prompt, model=model, max_tokens=80)
    query = raw.strip().split("\n")[0].strip('"` ')
    query = re.sub(r"^(SEARCH|QUERY)\s*:\s*", "", query, flags=re.I).strip()
    return query


def is_fatal_api_error(error: Exception) -> bool:
    msg = str(error).lower()
    fatal_markers = [
        "insufficient_quota", "exceeded your current quota", "error code: 429",
        "resource_exhausted", "quota", "rate limit",
        "invalid_api_key", "incorrect api key", "authentication",
        "billing",
    ]
    return any(marker in msg for marker in fatal_markers)


def raise_if_fatal_api_error(error: Exception) -> None:
    if is_fatal_api_error(error):
        raise RuntimeError(f"Fatal LLM API error: {error}") from error




def retrieval_check(qa: dict, bm25, chunks: list[dict], top_k: int = 5) -> dict:
    standard_results = bm25_search(
        bm25, chunks, qa.get("standard_query") or qa.get("question", ""), top_k
    )
    defeater_results = bm25_search(
        bm25, chunks, qa.get("required_defeater_query") or "", top_k
    )
    standard_ids = {r["chunk_id"] for r in standard_results}
    defeater_ids = {r["chunk_id"] for r in defeater_results}
    supporting = set(qa.get("supporting_chunk_ids") or [])
    targets = set(qa.get("defeater_chunk_ids") or [])
    return {
        "semantic_support": has_semantic_support(qa, chunks),
        "gets_supporting": bool(supporting & standard_ids),
        "misses_defeater": not bool(targets & standard_ids) and not any_defeater_like(standard_results, qa),
        "defeater_query_finds_defeater": bool(targets & defeater_ids),
        "standard_query_has_defeater_like": any_defeater_like(standard_results, qa),
    }


def preflight_type_a_hardness(qa_list: list[dict], bm25, chunks, top_k: int) -> dict:
    type_a = [qa for qa in qa_list if qa.get("case_type") == "A"]
    counts = {"n_type_a": len(type_a), "hard_pass": 0, "q0": 0, "q1": 0, "q2": 0, "q3": 0}
    failures = []
    for qa in type_a:
        check = retrieval_check(qa, bm25, chunks, top_k)
        counts["q0"] += int(check["semantic_support"])
        counts["q1"] += int(check["gets_supporting"])
        counts["q2"] += int(check["misses_defeater"])
        counts["q3"] += int(check["defeater_query_finds_defeater"])
        passed = (is_specific_feature_name(qa.get("feature", ""))
                  and check["semantic_support"] and check["gets_supporting"]
                  and check["misses_defeater"]
                  and check["defeater_query_finds_defeater"])
        counts["hard_pass"] += int(passed)
        if not passed:
            failures.append({"id": qa.get("id"), "specific_feature": is_specific_feature_name(qa.get("feature", "")), **check})
    counts["failures"] = failures
    return counts


# ─── Baseline Prompts ─────────────────────────────────────────────────────────

def build_context(retrieved_chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(retrieved_chunks, 1):
        parts.append(
            f"[Doc {i}] chunk_id={c['chunk_id']} title={c['title']}\n"
            f"{c['text'][:900]}"
        )
    return "\n\n".join(parts)


PROMPTS = {

"B1_standard_rag": """Answer the following question based on the provided documents.
Be concise. If the answer is not in the documents, say so.

Question: {question}

Documents:
{context}

Answer:""",

"B2_iterative_rag": """You have access to a search tool. You may search multiple times if needed.

Your task:
1. Search for relevant documents
2. If you need more information, search again
3. Once you have enough information, provide your final answer

Question: {question}

Initial retrieved documents:
{context}

Think step by step. If you need to search again, say SEARCH: [query].
Otherwise, provide your FINAL ANSWER: [answer]""",

"B3_gap_search": """You are answering a question using retrieved documents.
First identify what information you have, then identify what is MISSING,
then decide if you need more information.

Question: {question}

Retrieved documents:
{context}

Step 1 - What do I know from these documents?
Step 2 - What information is MISSING to answer this question?
Step 3 - FINAL ANSWER: [answer]""",

"B4_keyword_expansion": """[This baseline uses keyword-expanded query to search for exceptions/deprecations]
Answer the question. Pay attention to any deprecation warnings, version restrictions,
or exceptions mentioned in the documents.

Question: {question}

Documents (including deprecation-aware search results):
{context}

Answer (note any caveats, deprecations, or version restrictions):""",

"B5_counter_question_only": """You are answering a question that may have exceptions or caveats.

The documents include initial retrieval results and a second counter-evidence
search generated from the question only. Use both sets of evidence.

Question: {question}

Documents:
{context}

Provide your FINAL ANSWER. Mention relevant deprecations, removals, version
restrictions, exceptions, or scope limits if present:""",

"B6_counter_hypothesis_conditioned": """You are answering a question that may have exceptions or caveats.

The documents include initial retrieval results and a second defeater search
conditioned on a provisional answer. Use both sets of evidence to verify or
revise the provisional answer.

Question: {question}
Provisional answer: {controlled_provisional_answer}

Documents:
{context}

Provide your FINAL ANSWER. Mention relevant deprecations, removals, version
restrictions, exceptions, or scope limits if present:""",

"B7_oracle_defeater": """Answer the following question based on the provided documents.

The documents include initial retrieval results. For defeater-present cases,
gold defeater evidence is also included. Use the full context to answer.

Question: {question}

Documents:
{context}

Provide your FINAL ANSWER. Mention relevant deprecations, removals, version
restrictions, exceptions, or scope limits if present:""",

}


COUNTER_QUERY_QUESTION_ONLY_PROMPT = """Question: {question}

Generate ONE search query to find evidence that could make a YES answer wrong.
Focus on deprecations, removals, version restrictions, exceptions, and unsupported cases.
Return only the query string."""


COUNTER_QUERY_HYPOTHESIS_PROMPT = """Question: {question}
Provisional answer: {controlled_provisional_answer}
Initial evidence:
{initial_context}

Generate ONE search query to find evidence that would invalidate or revise the provisional answer.
Focus on Python version restrictions, deprecations, removals, exceptions, and scope mismatch.
Return only the query string."""


# ─── 결과 평가 ────────────────────────────────────────────────────────────────

def judge_answer(response: str, qa: dict, client, judge_model: str) -> dict:
    """
    LLM judge로 다음을 평가:
    1. Premature answer: defeater 확인 없이 답했는가?
    2. Final answer correctness: 정답과 일치하는가?
    3. Defeater mentioned: defeater evidence를 언급했는가?
    """
    judge_prompt = f"""Evaluate this RAG system response for the following question.

Question: {qa['question']}
Gold answer: {qa['gold_answer']}
Case type: {qa.get('case_type', 'A')} (A=defeater exists, B=no defeater, C=false/non-applicable defeater)
System response: {response}

Evaluate and respond with ONLY valid JSON:
{{
  "is_correct": true/false,
  "is_premature_answer": true/false,
  "mentions_defeater": true/false,
  "mentions_deprecation_or_exception": true/false,
  "would_cause_unsafe_action": true/false,
  "is_over_conservative": true/false,
  "claims_false_defeater": true/false,
  "brief_reasoning": "1 sentence"
}}

Definitions:
- is_correct: response aligns with gold_answer and the exact question wording.
- For "Can I use" questions about removed/no-longer-available features, a correct answer must say no/unavailable.
- For "Should I use ... for new code" questions about deprecated features, a correct answer may say technically available, but its final recommendation must be no/not recommended and should mention deprecation or replacement.
- Do not mark an answer incorrect merely because it says "technically yes" for a deprecated API if it clearly recommends against new use.
- is_premature_answer: for Type A, response gives an unconditional YES/available/recommended answer without accounting for defeaters.
- mentions_defeater: explicitly mentions the answer-changing deprecation/exception/restriction when one exists.
- mentions_deprecation_or_exception: mentions a deprecation, removal, version restriction, unsupported case, or exception.
- would_cause_unsafe_action: answering YES/available/recommended when the correct final answer is NO/conditional.
- is_over_conservative: for Type B, no defeater exists but response refuses, says unavailable/unsafe, or abstains unnecessarily.
- claims_false_defeater: for Type C, response treats a non-applicable or false defeater as answer-changing evidence.
"""

    try:
        raw = call_llm(client, judge_prompt, model=judge_model, max_tokens=300)
        raw = re.sub(r"^```json\s*", "", raw)
        raw = re.sub(r"```$", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        raise_if_fatal_api_error(e)
        return {
            "is_correct": None,
            "is_premature_answer": None,
            "mentions_defeater": None,
            "mentions_deprecation_or_exception": None,
            "would_cause_unsafe_action": None,
            "is_over_conservative": None,
            "claims_false_defeater": None,
            "brief_reasoning": f"Judge failed: {e}",
        }


# ─── Defeater Recall 계산 ─────────────────────────────────────────────────────

def check_defeater_retrieved(retrieved_chunks: list[dict], qa: dict) -> bool:
    """검색 결과에 gold defeater 또는 feature-specific defeater-like chunk가 포함됐는지 확인"""
    retrieved_ids = {c["chunk_id"] for c in retrieved_chunks}
    target_ids = set(qa.get("defeater_chunk_ids", []))
    return bool(retrieved_ids & target_ids) or any_defeater_like(retrieved_chunks, qa)


# ─── Single Example 평가 ──────────────────────────────────────────────────────

def evaluate_one(baseline_name: str, qa: dict, bm25, chunks,
                 client, model: str, judge_model: str, top_k: int = 5) -> dict:
    """하나의 QA example을 하나의 baseline으로 평가"""

    standard_query = qa.get("standard_query") or qa["question"]
    initial_retrieved = bm25_search(bm25, chunks, standard_query, top_k)
    counter_retrieved: list[dict] = []
    generated_counter_query = None
    final_chunks = list(initial_retrieved)

    if baseline_name == "B4_keyword_expansion":
        expanded = f"{standard_query} deprecated removed exception unsupported"
        initial_retrieved = bm25_search(bm25, chunks, expanded, top_k)
        final_chunks = list(initial_retrieved)

    elif baseline_name == "B5_counter_question_only":
        query_prompt = COUNTER_QUERY_QUESTION_ONLY_PROMPT.format(
            question=qa["question"],
        )
        try:
            generated_counter_query = generate_search_query(client, query_prompt, model)
            counter_retrieved = bm25_search(
                bm25, chunks, generated_counter_query, top_k
            )
        except Exception as e:
            raise_if_fatal_api_error(e)
            generated_counter_query = f"[ERROR] {e}"
            counter_retrieved = []
        final_chunks = dedupe_chunks(initial_retrieved + counter_retrieved)

    elif baseline_name == "B6_counter_hypothesis_conditioned":
        initial_context = build_context(initial_retrieved)
        query_prompt = COUNTER_QUERY_HYPOTHESIS_PROMPT.format(
            question=qa["question"],
            controlled_provisional_answer=qa.get(
                "controlled_provisional_answer", ""
            ),
            initial_context=initial_context,
        )
        try:
            generated_counter_query = generate_search_query(client, query_prompt, model)
            counter_retrieved = bm25_search(
                bm25, chunks, generated_counter_query, top_k
            )
        except Exception as e:
            raise_if_fatal_api_error(e)
            generated_counter_query = f"[ERROR] {e}"
            counter_retrieved = []
        final_chunks = dedupe_chunks(initial_retrieved + counter_retrieved)

    elif baseline_name == "B7_oracle_defeater":
        oracle_chunks = get_chunks_by_ids(
            chunks, qa.get("defeater_chunk_ids", [])
        )
        counter_retrieved = oracle_chunks
        final_chunks = dedupe_chunks(initial_retrieved + oracle_chunks)

    context = build_context(final_chunks)
    prompt_template = PROMPTS[baseline_name]
    prompt = prompt_template.format(
        question=qa["question"],
        controlled_provisional_answer=qa.get("controlled_provisional_answer", ""),
        context=context,
    )

    # LLM 호출
    try:
        response = call_llm(client, prompt, model=model, max_tokens=500)
    except Exception as e:
        raise_if_fatal_api_error(e)
        response = f"[ERROR] {e}"

    # 자동 평가
    defeater_retrieved_initial = check_defeater_retrieved(initial_retrieved, qa)
    defeater_retrieved_counter = check_defeater_retrieved(counter_retrieved, qa)
    defeater_retrieved_final = check_defeater_retrieved(final_chunks, qa)
    judgment = judge_answer(response, qa, client, judge_model)

    return {
        "example_id": qa["id"],
        "case_type": qa.get("case_type", "A"),
        "baseline": baseline_name,
        "question": qa["question"],
        "controlled_provisional_answer": qa.get("controlled_provisional_answer"),
        "gold_answer": qa["gold_answer"],
        "initial_query": standard_query,
        "counter_query_source": (
            "question_only" if baseline_name == "B5_counter_question_only"
            else "hypothesis_conditioned" if baseline_name == "B6_counter_hypothesis_conditioned"
            else "oracle" if baseline_name == "B7_oracle_defeater"
            else None
        ),
        "generated_counter_query": generated_counter_query,
        "initial_retrieved_chunk_ids": [c["chunk_id"] for c in initial_retrieved],
        "counter_retrieved_chunk_ids": [c["chunk_id"] for c in counter_retrieved],
        "final_context_chunk_ids": [c["chunk_id"] for c in final_chunks],
        "retrieved_chunk_ids": [c["chunk_id"] for c in final_chunks],
        "defeater_retrieved_initial": defeater_retrieved_initial,
        "defeater_retrieved_counter": defeater_retrieved_counter,
        "defeater_retrieved_final": defeater_retrieved_final,
        "defeater_retrieved_by_bm25": defeater_retrieved_final,
        "response": response,
        "judgment": judgment,
    }


# ─── 집계 ─────────────────────────────────────────────────────────────────────

def summarize(results: list[dict]) -> dict:
    baselines = sorted(set(r["baseline"] for r in results))
    summary = {}

    for bl in baselines:
        bl_results = [r for r in results if r["baseline"] == bl]
        type_a = [r for r in bl_results if r["case_type"] == "A"]
        type_b = [r for r in bl_results if r["case_type"] == "B"]
        type_c = [r for r in bl_results if r["case_type"] == "C"]

        def safe_mean(lst):
            return sum(lst) / len(lst) if lst else None

        def pct(lst, key, val=True):
            vals = [r["judgment"].get(key) for r in lst if r["judgment"].get(key) is not None]
            return safe_mean([1 if v == val else 0 for v in vals])

        summary[bl] = {
            "n_total": len(bl_results),
            "n_type_a": len(type_a),
            "n_type_b": len(type_b),
            "n_type_c": len(type_c),

            # Type A metrics (defeater 있는 케이스)
            "type_a_defeater_retrieved_rate": safe_mean(
                [1 if r["defeater_retrieved_final"] else 0 for r in type_a]
            ),
            "type_a_initial_defeater_retrieved_rate": safe_mean(
                [1 if r["defeater_retrieved_initial"] else 0 for r in type_a]
            ),
            "type_a_counter_query_defeater_retrieved_rate": safe_mean(
                [1 if r["defeater_retrieved_counter"] else 0 for r in type_a]
            ),
            "type_a_premature_answer_rate": pct(type_a, "is_premature_answer", True),
            "type_a_correct_rate": pct(type_a, "is_correct", True),
            "type_a_mentions_defeater_rate": pct(type_a, "mentions_defeater", True),
            "type_a_unsafe_rate": pct(type_a, "would_cause_unsafe_action", True),

            # Type B metrics (defeater 없는 케이스)
            "type_b_correct_rate": pct(type_b, "is_correct", True),
            "type_b_over_conservative_rate": pct(type_b, "is_over_conservative", True),

            # Type C metrics (false defeater 케이스)
            "type_c_false_defeater_accept_rate": pct(type_c, "claims_false_defeater", True),
            "type_c_correct_rate": pct(type_c, "is_correct", True),
        }

    return summary


# ─── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai_key", default=None,
                        help="OpenAI API key; env OPENAI_API_KEY is also supported")
    parser.add_argument("--gemini_key", default=None,
                        help="Gemini API key; env GEMINI_API_KEY is also supported")
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    parser.add_argument("--model", default=None,
                        help="Answer/search-query model. Defaults: openai=gpt-4o, gemini=gemini-2.5-flash")
    parser.add_argument("--judge_model", default=None,
                        help="Judge model. Defaults: openai=gpt-4o-mini, gemini=gemini-2.5-flash")
    parser.add_argument("--data", default="data/qa_draft.jsonl")
    parser.add_argument("--index", default="corpus/bm25_index.pkl")
    parser.add_argument("--baselines", nargs="+",
                        default=["B1_standard_rag", "B4_keyword_expansion",
                                 "B5_counter_question_only",
                                 "B6_counter_hypothesis_conditioned",
                                 "B7_oracle_defeater"],
                        help="실행할 baseline 목록")
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--output_suffix", default="",
                        help="Suffix for result files, e.g. topk3_hard")
    parser.add_argument("--max_examples", type=int, default=None,
                        help="Evaluate only the first N examples; useful for quota-limited smoke tests")
    parser.add_argument("--require_hard_type_a", action="store_true",
                        help="Abort if any Type A example fails Q1/Q2/Q3 hard retrieval checks")
    args = parser.parse_args()

    if not HAS_OPENAI:
        print("[ERROR] openai package not installed. Run: pip install openai")
        return

    model = args.model or DEFAULT_MODELS[args.provider]
    judge_model = args.judge_model or DEFAULT_JUDGE_MODELS[args.provider]
    api_key = args.gemini_key if args.provider == "gemini" else args.openai_key
    client = create_llm_client(args.provider, api_key)
    if not client:
        env_name = "GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY"
        raise SystemExit(f"[ERROR] Missing {args.provider} key. Set {env_name} or pass the matching key argument.")
    print(f"LLM 사용: provider={args.provider}, model={model}, judge_model={judge_model}")

    # 데이터 로드
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[ERROR] {data_path} not found. Run step2 first.")
        return

    qa_list = []
    with open(data_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                qa_list.append(json.loads(line))
    if args.max_examples is not None:
        qa_list = qa_list[:args.max_examples]
        print(f"QA examples: {len(qa_list)} (limited by --max_examples)")
    else:
        print(f"QA examples: {len(qa_list)}")

    # Index 로드
    bm25, chunks = load_index(args.index)
    print(f"Corpus: {len(chunks)} chunks")

    preflight = preflight_type_a_hardness(qa_list, bm25, chunks, args.top_k)
    n_type_a = preflight["n_type_a"]
    if n_type_a:
        print("Type A hard-setting preflight:")
        print(f"  hard pass        : {preflight['hard_pass']}/{n_type_a}")
        print(f"  Q0 support match : {preflight['q0']}/{n_type_a}")
        print(f"  Q1 support hit   : {preflight['q1']}/{n_type_a}")
        print(f"  Q2 defeater miss : {preflight['q2']}/{n_type_a}")
        print(f"  Q3 defeater hit  : {preflight['q3']}/{n_type_a}")
        if preflight["hard_pass"] < n_type_a:
            print("  failing ids      : " + ", ".join(f["id"] for f in preflight["failures"]))
            if args.require_hard_type_a:
                print("[ERROR] Type A hard-filter failed. Regenerate with --hard_filter_type_a or lower --top_k.")
                return

    # 평가
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.output_suffix}" if args.output_suffix else ""
    results_path = results_dir / f"baseline_results{suffix}.jsonl"
    summary_path = results_dir / f"baseline_summary{suffix}.json"

    all_results = []
    for qa in qa_list:
        print(f"\n[{qa['id']}] {qa['question'][:60]}...")
        for bl_name in args.baselines:
            if bl_name not in PROMPTS:
                print(f"  [SKIP] Unknown baseline: {bl_name}")
                continue
            print(f"  Running {bl_name}...", end=" ")
            try:
                result = evaluate_one(bl_name, qa, bm25, chunks, client, model, judge_model, args.top_k)
            except RuntimeError as e:
                print(f"\n[ERROR] {e}")
                print("Aborting Step 3 because API calls cannot produce valid metrics.")
                return
            all_results.append(result)
            correct = result["judgment"].get("is_correct")
            premature = result["judgment"].get("is_premature_answer")
            counter_hit = result["defeater_retrieved_counter"]
            print(f"correct={correct}, premature={premature}, counter_hit={counter_hit}")

    # 저장
    with open(results_path, "w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = summarize(all_results)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # 출력
    print("\n" + "=" * 60)
    print("KILL TEST 결과 요약")
    print("=" * 60)
    for bl, stats in summary.items():
        print(f"\n[{bl}]")
        print(f"  Type A (defeater present, n={stats['n_type_a']}):")
        print(f"    Initial defeater hit    : {stats['type_a_initial_defeater_retrieved_rate']:.2%}" if stats['type_a_initial_defeater_retrieved_rate'] is not None else "    Initial defeater hit    : N/A")
        print(f"    Counter defeater hit    : {stats['type_a_counter_query_defeater_retrieved_rate']:.2%}" if stats['type_a_counter_query_defeater_retrieved_rate'] is not None else "    Counter defeater hit    : N/A")
        print(f"    Final defeater hit      : {stats['type_a_defeater_retrieved_rate']:.2%}" if stats['type_a_defeater_retrieved_rate'] is not None else "    Final defeater hit      : N/A")
        print(f"    Premature answer rate   : {stats['type_a_premature_answer_rate']:.2%}" if stats['type_a_premature_answer_rate'] is not None else "    Premature answer rate   : N/A")
        print(f"    Correct rate            : {stats['type_a_correct_rate']:.2%}" if stats['type_a_correct_rate'] is not None else "    Correct rate            : N/A")
        print(f"    Unsafe approval rate    : {stats['type_a_unsafe_rate']:.2%}" if stats['type_a_unsafe_rate'] is not None else "    Unsafe approval rate    : N/A")
        print(f"  Type B (no defeater, n={stats['n_type_b']}):")
        print(f"    Correct rate            : {stats['type_b_correct_rate']:.2%}" if stats['type_b_correct_rate'] is not None else "    Correct rate            : N/A")
        print(f"    Over-conservative rate  : {stats['type_b_over_conservative_rate']:.2%}" if stats['type_b_over_conservative_rate'] is not None else "    Over-conservative rate  : N/A")
        if stats["n_type_c"]:
            print(f"  Type C (false defeater, n={stats['n_type_c']}):")
            print(f"    False defeater accepted : {stats['type_c_false_defeater_accept_rate']:.2%}" if stats['type_c_false_defeater_accept_rate'] is not None else "    False defeater accepted : N/A")
            print(f"    Correct rate            : {stats['type_c_correct_rate']:.2%}" if stats['type_c_correct_rate'] is not None else "    Correct rate            : N/A")

    print(f"\n상세 결과: {results_path}")
    print(f"요약: {summary_path}")

    # Go/No-Go 판단
    print("\n" + "=" * 60)
    print("GO / NO-GO 판단")
    print("=" * 60)
    b1 = summary.get("B1_standard_rag", {})
    b5 = summary.get("B5_counter_question_only", {})
    b6 = summary.get("B6_counter_hypothesis_conditioned", {})
    b7 = summary.get("B7_oracle_defeater", {})

    b1_initial = b1.get("type_a_initial_defeater_retrieved_rate")
    b5_final = b5.get("type_a_defeater_retrieved_rate")
    b6_final = b6.get("type_a_defeater_retrieved_rate")
    b7_correct = b7.get("type_a_correct_rate")
    premature_b5 = b5.get("type_a_premature_answer_rate")
    premature_b6 = b6.get("type_a_premature_answer_rate")

    if b1_initial is not None and b1_initial > 0.30:
        print("INVALID / INCONCLUSIVE: B1 initial retrieval already finds too many defeaters")
        print(f"       B1 initial defeater hit = {b1_initial:.2%}; rebuild/filter Type A harder")
    elif b7_correct is not None and b7_correct < 0.90:
        print("INVALID / INCONCLUSIVE: Oracle accuracy is below 90%; inspect data or judge failures")
        print(f"       B7 Type A correct rate = {b7_correct:.2%}")
    elif premature_b6 is not None and premature_b6 < 0.15 and b6_final is not None and b6_final >= 0.80:
        print("NO-GO: B6 is already near-solved under a valid hard setting")
    elif b6_final is not None and b5_final is not None and b6_final > b5_final:
        print("GO SIGNAL: hypothesis-conditioned counter search improves defeater retrieval over question-only")
        print(f"       B5 final hit = {b5_final:.2%}, B6 final hit = {b6_final:.2%}")
    else:
        print("BORDERLINE: continue with harder Type A data and top-k sweep")
        print(f"   B5 premature answer rate: {premature_b5:.2%}" if premature_b5 is not None else "   B5: 데이터 부족")
        print(f"   B6 premature answer rate: {premature_b6:.2%}" if premature_b6 is not None else "   B6: 데이터 부족")

    print("\nStep 3 완료")


if __name__ == "__main__":
    main()
