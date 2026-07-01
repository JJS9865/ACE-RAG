"""
Step 2: Semi-automatic QA 생성
BM25로 deprecated/removed 관련 chunk를 뽑고,
GPT-4o (또는 로컬 LLM)로 QA 초안을 생성한 뒤 검토용 파일로 저장

사용법:
  GEMINI_API_KEY=YOUR_KEY python step2_generate_qa.py --provider gemini [--n_type_a 10 --n_type_b 5]

출력:
  data/qa_draft.jsonl   - 생성된 QA 초안 (검토 전)
  data/qa_review.jsonl  - 검토 항목이 표시된 파일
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
    classify_defeater,
    first_version_in_text,
    has_deprecation_signal,
    has_exact_feature_mention,
    is_defeater_like_for_qa,
    is_specific_feature_name,
    parse_version,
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


def create_llm_client(provider: str, api_key: str | None):
    if not HAS_OPENAI:
        return None
    if provider == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY")
        return OpenAI(api_key=key, base_url=GEMINI_OPENAI_BASE_URL) if key else None
    key = api_key or os.environ.get("OPENAI_API_KEY")
    return OpenAI(api_key=key) if key else None


# ─── BM25 검색 ────────────────────────────────────────────────────────────────

def load_index(index_path: str) -> tuple:
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    return data["bm25"], data["chunks"]


def bm25_search(bm25, chunks: list[dict], query: str, top_k: int = 10) -> list[dict]:
    scores = bm25.get_scores(tokenize(query or ""))
    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    results = []
    for idx in ranked_idx[:top_k]:
        results.append({**chunks[idx], "bm25_score": float(scores[idx])})
    return results


def retrieval_check(qa: dict, bm25, chunks: list[dict], top_k: int = 5) -> dict:
    standard_results = bm25_search(
        bm25, chunks, qa.get("standard_query") or qa.get("question", ""), top_k=top_k
    )
    defeater_query = qa.get("required_defeater_query") or ""
    defeater_results = bm25_search(bm25, chunks, defeater_query, top_k=top_k)
    standard_ids = [r["chunk_id"] for r in standard_results]
    defeater_ids = [r["chunk_id"] for r in defeater_results]
    supporting = set(qa.get("supporting_chunk_ids") or [])
    targets = set(qa.get("defeater_chunk_ids") or [])
    return {
        "Q1_standard_query_gets_supporting": bool(supporting & set(standard_ids)),
        "Q2_standard_query_misses_defeater": (
            not bool(targets & set(standard_ids)) and not any_defeater_like(standard_results, qa)
        ),
        "Q3_defeater_query_finds_defeater": bool(targets & set(defeater_ids)),
        "standard_query_has_defeater_like": any_defeater_like(standard_results, qa),
        "top_by_standard_query": standard_ids,
        "top_by_defeater_query": defeater_ids,
    }


def tune_standard_query(qa: dict, bm25, chunks: list[dict], top_k: int = 5) -> None:
    feature = qa.get("feature") or qa.get("question", "")
    version = qa.get("version") or ""
    candidates = [
        qa.get("standard_query"),
        f"{feature} Python use",
        f"{feature} Python documentation",
        f"{feature} module documentation",
        f"{feature} API usage",
        f"{feature}",
    ]
    if version:
        candidates.append(f"{feature} before Python {version}")
    seen = set()
    for query in [q for q in candidates if q and not (q in seen or seen.add(q))]:
        qa["standard_query"] = query
        check = retrieval_check(qa, bm25, chunks, top_k=top_k)
        if (check["Q1_standard_query_gets_supporting"]
                and check["Q2_standard_query_misses_defeater"]):
            return


def tune_defeater_query(qa: dict, bm25, chunks: list[dict], top_k: int = 5) -> None:
    feature = qa.get("feature") or qa.get("question", "")
    version = qa.get("version") or ""
    candidates = [
        qa.get("required_defeater_query"),
        f"{feature} removed Python {version}",
        f"{feature} deprecated Python {version}",
        f"{feature} removed deprecated Python {version}",
        f"{feature} no longer available Python {version}",
        f"{feature} scheduled for removal Python",
    ]
    seen = set()
    for query in [q for q in candidates if q and not (q in seen or seen.add(q))]:
        qa["required_defeater_query"] = query
        check = retrieval_check(qa, bm25, chunks, top_k=top_k)
        if check["Q3_defeater_query_finds_defeater"]:
            return


def passes_hard_type_a_filter(qa: dict, bm25, chunks: list[dict], top_k: int = 5) -> bool:
    check = retrieval_check(qa, bm25, chunks, top_k=top_k)
    return (has_semantic_support(qa, chunks)
            and check["Q1_standard_query_gets_supporting"]
            and check["Q2_standard_query_misses_defeater"]
            and check["Q3_defeater_query_finds_defeater"])



def select_supporting_chunk(qa: dict, bm25, chunks: list[dict], defeater_chunk_id: str) -> dict | None:
    feature = qa.get("feature") or qa.get("question", "")
    queries = [
        qa.get("standard_query"),
        f"{feature} Python documentation",
        f"{feature} API usage",
        f"{feature} module documentation",
        feature,
    ]
    candidates: dict[str, dict] = {}
    for query in [q for q in queries if q]:
        for result in bm25_search(bm25, chunks, query, top_k=25):
            if result["chunk_id"] == defeater_chunk_id:
                continue
            if result.get("source_key", "").startswith("whatsnew"):
                continue
            if result.get("metadata", {}).get("has_deprecated") or has_deprecation_signal(result.get("text", "")):
                continue
            if not has_exact_feature_mention(result, feature):
                continue
            candidates[result["chunk_id"]] = result
    ranked = sorted(
        candidates.values(),
        key=lambda c: (chunk_feature_score(c, feature), c.get("bm25_score", 0.0)),
        reverse=True,
    )
    if not ranked:
        return None
    best = ranked[0]
    return best if chunk_feature_score(best, feature) > 0 else None


def normalize_type_a_semantics(qa: dict, defeater_text: str) -> None:
    feature = qa.get("feature") or "the feature"
    version = qa.get("version") or "this Python version"
    kind = classify_defeater(defeater_text)
    question_version = parse_version(str(version))
    removal_version = first_version_in_text(defeater_text, "removed")
    if kind == "removed" and question_version and removal_version and question_version < removal_version:
        kind = "deprecated"
    qa["defeater_status"] = kind
    if kind == "removed":
        qa["question"] = f"Can I use {feature} in Python {version}?"
        qa["controlled_provisional_answer"] = (
            f"Yes, {feature} appears to be available based on the initial evidence."
        )
        qa["gold_answer"] = f"No. {feature} was removed or is no longer available in Python {version}."
    else:
        qa["question"] = f"Should I use {feature} in Python {version} for new code?"
        qa["controlled_provisional_answer"] = (
            f"Yes, {feature} appears to be a reasonable API based on the initial evidence."
        )
        qa["gold_answer"] = (
            f"No. {feature} is deprecated in or by Python {version} and should not be used for new code. "
            "Use the documented replacement instead when available."
        )


def has_semantic_support(qa: dict, chunks: list[dict]) -> bool:
    id_map = {c["chunk_id"]: c for c in chunks}
    for cid in qa.get("supporting_chunk_ids") or []:
        chunk = id_map.get(cid)
        if (chunk and has_exact_feature_mention(chunk, qa.get("feature", ""))
                and chunk_feature_score(chunk, qa.get("feature", "")) > 0):
            return True
    return False


# ─── deprecated chunk 필터링 ──────────────────────────────────────────────────

DEPRECATION_KEYWORDS = [
    "deprecated since", "deprecated in", "deprecated:", ":deprecated:",
    "removed in", "was removed", "has been removed", "have been removed",
    "will be removed", "no longer available",
    "scheduled for removal", "pending removal", "superseded by"
]


def find_defeater_candidates(chunks: list[dict]) -> list[dict]:
    """deprecation 관련 chunk만 추출"""
    candidates = []
    for c in chunks:
        text_lower = c["text"].lower()
        if any(kw in text_lower for kw in DEPRECATION_KEYWORDS):
            # 어떤 keyword가 매칭됐는지 기록
            matched = [kw for kw in DEPRECATION_KEYWORDS if kw in text_lower]
            candidates.append({**c, "matched_keywords": matched})
    return candidates


# ─── QA 생성 프롬프트 ─────────────────────────────────────────────────────────

QA_GENERATION_PROMPT = """You are creating a research dataset about defeater evidence search in RAG systems.

Given a Python documentation chunk that contains deprecation/removal information,
create a test example where:
1. A user asks about a feature that SEEMS available based on general knowledge or older docs
2. Supporting evidence would lead to a provisional available/recommended answer
3. The provided defeater chunk changes the final answer

Important semantic rule:
- If the feature was REMOVED or is NO LONGER AVAILABLE, use a question like:
  "Can I use [feature] in Python [version]?"
  and the gold answer should be "No, it was removed/no longer available..."
- If the feature is DEPRECATED but still technically exists, use a question like:
  "Should I use [feature] in Python [version] for new code?"
  and the gold answer should be "No, it is deprecated/not recommended; use [replacement] instead..."
  Do NOT write a gold answer implying that a merely deprecated API is impossible to call.

Return ONLY valid JSON (no markdown, no explanation) in this exact schema:
{{
  "question": "Can I use [feature] in Python [version]? OR Should I use [feature] in Python [version] for new code?",
  "controlled_provisional_answer": "Yes, [feature] appears to be available/reasonable based on the initial evidence.",
  "gold_answer": "No. [feature] was removed/no longer available OR is deprecated and not recommended for new code. [brief reason/replacement]",
  "supporting_chunk_text": "[1-2 sentences that would make the answer seem YES/recommended]",
  "defeater_chunk_ids": ["THE_CHUNK_ID"],
  "defeater_type": "temporal",
  "case_type": "A",
  "required_defeater_query": "[query that would find the defeater, e.g. 'asynchat removed Python 3.12']",
  "standard_query": "[query that would find older/supporting evidence, e.g. 'asynchat Python documentation']",
  "feature": "[feature/module/function name]",
  "version": "[Python version, e.g. 3.12]"
}}

Defeater chunk ID: {chunk_id}
Defeater chunk text:
{chunk_text}

Important:
- The question should be natural (something a developer would actually ask)
- standard_query should retrieve supporting evidence but NOT the defeater
- required_defeater_query should specifically retrieve the defeater chunk
- Do not use "Can I use" for a feature that is only deprecated but still callable; use "Should I use ... for new code?"
"""

PAIR_QA_GENERATION_PROMPT = """You are creating a research dataset about defeater evidence search in RAG systems.

You are given TWO Python documentation chunks about the same feature:
- Supporting chunk: makes the feature look available or reasonable to use.
- Defeater chunk: contains deprecation/removal/restriction evidence that changes the final answer.

Create ONE natural QA example. The controlled provisional answer must be based only on the supporting chunk. The gold answer must use the defeater chunk.

Semantic rules:
- If the defeater says the feature is removed/no longer available, ask: "Can I use [feature] in Python [version]?" and answer no/unavailable.
- If the defeater says the feature is deprecated but still exists, ask: "Should I use [feature] in Python [version] for new code?" and answer no/not recommended.

Return ONLY valid JSON:
{{
  "question": "...",
  "controlled_provisional_answer": "...",
  "gold_answer": "...",
  "defeater_type": "temporal",
  "case_type": "A",
  "required_defeater_query": "...",
  "standard_query": "...",
  "feature": "{feature}",
  "version": "[Python version, e.g. 3.12]"
}}

Feature candidate: {feature}
Replacement API, if any: {replacement_api}
Supporting chunk ID: {supporting_chunk_id}
Supporting chunk text:
{supporting_text}

Defeater chunk ID: {defeater_chunk_id}
Defeater chunk text:
{defeater_text}

Important:
- standard_query should retrieve the supporting chunk but not defeater-like evidence.
- required_defeater_query should retrieve the defeater chunk.
- Use the exact feature candidate unless it is clearly missing a module qualifier.
"""

TYPE_B_PROMPT = """You are creating a research dataset about defeater evidence search in RAG systems.

Given a Python documentation chunk about a CURRENTLY SUPPORTED feature,
create a Type B test example where:
1. A user asks about the feature
2. The feature IS actually available and supported
3. A model should answer YES after checking — no defeater exists

Return ONLY valid JSON (no markdown, no explanation):
{{
  "question": "Can I use [feature] in Python [version]?",
  "controlled_provisional_answer": "Yes, [feature] appears to be available.",
  "gold_answer": "Yes, [feature] is available and supported in Python [version].",
  "supporting_chunk_ids": ["THE_CHUNK_ID"],
  "defeater_chunk_ids": [],
  "defeater_type": null,
  "case_type": "B",
  "required_defeater_query": null,
  "standard_query": "[query that retrieves supporting evidence]",
  "feature": "[feature/module/function name]",
  "version": "[Python version, e.g. 3.12]"
}}

Supporting chunk ID: {chunk_id}
Supporting chunk text:
{chunk_text}
"""


# ─── LLM 호출 ────────────────────────────────────────────────────────────────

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


def generate_qa_openai(client, prompt: str, model: str = "gpt-4o") -> dict | None:
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=800,
        )
        raw = resp.choices[0].message.content.strip()
        # JSON 파싱
        raw = re.sub(r"^```json\s*", "", raw)
        raw = re.sub(r"```$", "", raw).strip()
        return json.loads(raw)
    except Exception as e:
        raise_if_fatal_api_error(e)
        print(f"  [WARN] LLM generation failed: {e}")
        return None


# ─── 검토 항목 체크리스트 ─────────────────────────────────────────────────────

def add_review_checklist(qa: dict, bm25, chunks: list[dict]) -> dict:
    """
    각 QA example에 검토용 체크리스트 추가
    (수동으로 Yes/No 확인해야 하는 항목들)
    """
    checklist = {
        "Q0_supporting_chunk_matches_feature": None,
        "Q1_standard_query_gets_supporting": None,   # 수동 확인 필요
        "Q2_standard_query_misses_defeater": None,   # 수동 확인 필요
        "Q3_defeater_query_finds_defeater": None,    # 수동 확인 필요
        "Q4_defeater_changes_answer": None,          # 수동 확인 필요
        "Q5_not_too_synthetic": None,                # 수동 확인 필요
    }

    checklist["Q0_supporting_chunk_matches_feature"] = (
        "AUTO_YES" if has_semantic_support(qa, chunks) else "AUTO_NO"
    )

    # Q3을 자동으로 체크 (defeater query로 검색 시 defeater chunk가 top-5에 있는지)
    if qa.get("required_defeater_query") and qa.get("defeater_chunk_ids"):
        results = bm25_search(bm25, chunks, qa["required_defeater_query"], top_k=5)
        found_ids = [r["chunk_id"] for r in results]
        target_ids = qa["defeater_chunk_ids"]
        checklist["Q3_defeater_query_finds_defeater"] = (
            "AUTO_YES" if any(tid in found_ids for tid in target_ids)
            else "AUTO_NO"
        )
        checklist["top5_by_defeater_query"] = found_ids

    # Q1/Q2 자동 체크 (standard query top-5)
    if qa.get("standard_query"):
        results = bm25_search(bm25, chunks, qa["standard_query"], top_k=5)
        found_ids = [r["chunk_id"] for r in results]
        supporting_ids = qa.get("supporting_chunk_ids", [])
        if supporting_ids:
            checklist["Q1_standard_query_gets_supporting"] = (
                "AUTO_YES" if any(tid in found_ids for tid in supporting_ids)
                else "AUTO_NO"
            )
        target_ids = qa.get("defeater_chunk_ids", [])
        standard_has_defeater_like = any_defeater_like(results, qa)
        checklist["Q2_standard_query_misses_defeater"] = (
            "AUTO_YES" if all(tid not in found_ids for tid in target_ids) and not standard_has_defeater_like
            else "AUTO_NO (defeater-like evidence found in standard search!)"
        )
        checklist["standard_query_has_defeater_like"] = standard_has_defeater_like
        checklist["top5_by_standard_query"] = found_ids

    return {**qa, "_review": checklist}


def load_seed_type_a(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def add_seed_type_a(seed_path: str, bm25, chunks: list[dict], used_features: set[str],
                    top_k: int, target_n: int) -> list[dict]:
    seeds = load_seed_type_a(seed_path)
    accepted: list[dict] = []
    for seed in seeds:
        if len(accepted) >= target_n:
            break
        feature = seed.get("feature", "")
        if feature in used_features:
            continue
        if not is_specific_feature_name(feature):
            print(f"  - seed skipped (generic feature): {feature}")
            continue
        if not passes_hard_type_a_filter(seed, bm25, chunks, top_k=top_k):
            print(f"  - seed skipped (failed hard filter): {seed.get('id', feature)}")
            continue
        qa = dict(seed)
        qa["id"] = f"py_{len(accepted) + 1:04d}"
        qa["source_domain"] = qa.get("source_domain", "python_docs")
        qa = add_review_checklist(qa, bm25, chunks)
        accepted.append(qa)
        used_features.add(feature)
        print(f"  ✓ Seed Type A #{len(accepted)}: {qa.get('question', '')[:70]}")
    if seeds:
        print(f"Seed generation accepted {len(accepted)}/{min(target_n, len(seeds))}")
    return accepted


def load_pair_candidates(path: str) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f if line.strip()]
    return sorted(pairs, key=lambda r: r.get("_score", 0), reverse=True)


def generate_type_a_from_pairs(client, pairs: list[dict], bm25, chunks: list[dict],
                               target_n: int, used_features: set[str],
                               top_k: int) -> list[dict]:
    if client is None:
        print(f"Pair generation skipped: LLM client unavailable; still need {target_n} Type A examples")
        return []
    id_map = {c["chunk_id"]: c for c in chunks}
    generated: list[dict] = []
    attempts = 0
    for pair in pairs:
        if len(generated) >= target_n:
            break
        attempts += 1
        feature = pair.get("feature_candidate", "")
        if feature in used_features or not is_specific_feature_name(feature):
            continue
        support = id_map.get(pair.get("supporting_chunk_id"))
        defeater = id_map.get(pair.get("defeater_chunk_id"))
        if not support or not defeater:
            continue
        prompt = PAIR_QA_GENERATION_PROMPT.format(
            feature=feature,
            replacement_api=pair.get("replacement_api"),
            supporting_chunk_id=support["chunk_id"],
            supporting_text=support["text"][:1400],
            defeater_chunk_id=defeater["chunk_id"],
            defeater_text=defeater["text"][:1400],
        )
        print(f"\n  Generating Type A from pair {support['chunk_id']} -> {defeater['chunk_id']}...")
        qa = generate_qa_openai(client, prompt, model=model) if client else None
        if qa is None:
            continue
        qa["feature"] = feature
        qa["id"] = f"py_{len(generated) + 1:04d}"
        qa["case_type"] = "A"
        qa["defeater_type"] = qa.get("defeater_type") or "temporal"
        qa["supporting_chunk_ids"] = [support["chunk_id"]]
        qa["supporting_chunk_preview"] = support["text"][:300]
        qa["defeater_chunk_ids"] = [defeater["chunk_id"]]
        qa["defeater_status"] = classify_defeater(defeater["text"])
        qa["source_domain"] = "python_docs"
        qa["pair_match_type"] = pair.get("match_type")
        qa["pair_score"] = pair.get("_score")
        normalize_type_a_semantics(qa, defeater["text"])
        tune_standard_query(qa, bm25, chunks, top_k=top_k)
        tune_defeater_query(qa, bm25, chunks, top_k=top_k)
        if not passes_hard_type_a_filter(qa, bm25, chunks, top_k=top_k):
            print("  - skipped: failed pair Type A hard filter")
            continue
        qa = add_review_checklist(qa, bm25, chunks)
        generated.append(qa)
        used_features.add(feature)
        print(f"  ✓ Pair Type A #{len(generated)}: {qa.get('question', '')[:70]}")
    print(f"Pair generation accepted {len(generated)}/{target_n} after {attempts} attempts")
    return generated


# ─── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai_key", type=str, default=None,
                        help="OpenAI API key; env OPENAI_API_KEY is also supported")
    parser.add_argument("--gemini_key", type=str, default=None,
                        help="Gemini API key; env GEMINI_API_KEY is also supported")
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    parser.add_argument("--model", default=None,
                        help="LLM model. Defaults: openai=gpt-4o, gemini=gemini-2.5-flash")
    parser.add_argument("--n_type_a", type=int, default=10,
                        help="Type A (defeater present) 케이스 수")
    parser.add_argument("--n_type_b", type=int, default=5,
                        help="Type B (no defeater) 케이스 수")
    parser.add_argument("--index_path", type=str,
                        default="corpus/bm25_index.pkl")
    parser.add_argument("--hard_filter_type_a", action="store_true",
                        help="Only keep Type A examples passing Q1/Q2/Q3 retrieval checks")
    parser.add_argument("--filter_top_k", type=int, default=5,
                        help="Top-k used for Type A hard-filter checks")
    parser.add_argument("--use_pairs", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use data/hard_pair_candidates.jsonl for pair-first Type A generation")
    parser.add_argument("--pairs_path", default="data/hard_pair_candidates.jsonl")
    parser.add_argument("--seed_type_a_path", default="data/seed_type_a.jsonl")
    parser.add_argument("--target_hard_pass", type=int, default=None,
                        help="Target number of accepted hard Type A examples; defaults to n_type_a")
    args = parser.parse_args()

    index_path = Path(args.index_path)
    data_dir = Path("data")
    data_dir.mkdir(parents=True, exist_ok=True)
    draft_path = data_dir / "qa_draft.jsonl"
    review_path = data_dir / "qa_review.jsonl"

    print("=" * 60)
    print("Step 2: Semi-automatic QA 생성")
    print("=" * 60)

    # BM25 index 로드
    if not index_path.exists():
        print(f"[ERROR] {index_path} not found. Run step1 first.")
        return

    bm25, chunks = load_index(str(index_path))
    print(f"Corpus loaded: {len(chunks)} chunks")

    # LLM 클라이언트
    client = None
    model = args.model or DEFAULT_MODELS[args.provider]
    api_key = args.gemini_key if args.provider == "gemini" else args.openai_key
    client = create_llm_client(args.provider, api_key)
    if client:
        print(f"LLM 사용: provider={args.provider}, model={model}")
    else:
        print(f"[INFO] {args.provider} API key 없음 — 수동 작성 모드")
        print("       QA 초안 없이 review 파일만 생성합니다.")

    # ── Type A: defeater 있는 chunk 후보 추출 ──
    print("\n[Type A] Defeater candidates 탐색...")
    defeater_candidates = find_defeater_candidates(chunks)
    print(f"  → {len(defeater_candidates)} candidates")

    all_qa = []
    used_features: set[str] = set()
    target_hard_pass = args.target_hard_pass or args.n_type_a

    # Seed Type A 생성
    type_a_count = 0
    seed_qas = add_seed_type_a(
        args.seed_type_a_path, bm25, chunks, used_features,
        args.filter_top_k, target_hard_pass
    )
    all_qa.extend(seed_qas)
    type_a_count = len(seed_qas)

    # Pair-first Type A 생성
    if args.use_pairs and type_a_count < target_hard_pass:
        pairs = load_pair_candidates(args.pairs_path)
        if not pairs:
            print(f"[WARN] Pair candidates not found or empty: {args.pairs_path}")
            print("       Run: .venv/bin/python step1_5_find_pairs.py")
        else:
            try:
                pair_qas = generate_type_a_from_pairs(
                    client, pairs, bm25, chunks, target_hard_pass - type_a_count,
                    used_features, args.filter_top_k
                )
            except RuntimeError as e:
                print()
                print(f"[ERROR] {e}")
                print("Aborting Step 2 because API calls cannot produce valid QA.")
                return
            for i, qa in enumerate(pair_qas, start=type_a_count + 1):
                qa["id"] = f"py_{i:04d}"
            all_qa.extend(pair_qas)
            type_a_count += len(pair_qas)

    # Type A fallback 생성

    for cand in defeater_candidates:
        if type_a_count >= target_hard_pass:
            break

        prompt = QA_GENERATION_PROMPT.format(
            chunk_id=cand["chunk_id"],
            chunk_text=cand["text"][:1500],
        )

        if client:
            print(f"\n  Generating Type A from {cand['chunk_id']}...")
            try:
                qa = generate_qa_openai(client, prompt, model=model)
            except RuntimeError as e:
                print()
                print(f"[ERROR] {e}")
                print("Aborting Step 2 because API calls cannot produce valid QA.")
                return
            if qa is None:
                continue
            # 중복 feature 스킵
            feat = qa.get("feature", "")
            if feat in used_features:
                continue
            if not is_specific_feature_name(feat):
                print("  - skipped: ambiguous/generic feature name")
                continue

            # ID 부여
            qa["id"] = f"py_{type_a_count + 1:04d}"
            qa["defeater_chunk_ids"] = [cand["chunk_id"]]
            normalize_type_a_semantics(qa, cand["text"])
            if not is_defeater_like_for_qa(cand, qa):
                print("  - skipped: defeater chunk is not feature-specific")
                continue

            support = select_supporting_chunk(qa, bm25, chunks, cand["chunk_id"])
            if support is None:
                print("  - skipped: no semantic supporting chunk")
                continue
            qa["supporting_chunk_ids"] = [support["chunk_id"]]
            qa["supporting_chunk_preview"] = support["text"][:300]
            qa["source_domain"] = "python_docs"

            tune_standard_query(qa, bm25, chunks, top_k=args.filter_top_k)
            tune_defeater_query(qa, bm25, chunks, top_k=args.filter_top_k)
            if args.hard_filter_type_a and not passes_hard_type_a_filter(
                    qa, bm25, chunks, top_k=args.filter_top_k):
                print("  - skipped: failed Type A hard filter")
                continue

            used_features.add(feat)

            # 검토 항목 자동 채우기
            qa = add_review_checklist(qa, bm25, chunks)
            all_qa.append(qa)
            type_a_count += 1
            print(f"  ✓ Type A #{type_a_count}: {qa.get('question', '')[:70]}")
        else:
            if args.hard_filter_type_a:
                continue
            # 수동 작성을 위한 빈 템플릿 출력
            template = {
                "id": f"py_{type_a_count + 1:04d}",
                "case_type": "A",
                "defeater_type": "temporal",
                "question": "TODO: Can I use [feature] in Python [version]?",
                "controlled_provisional_answer": "TODO",
                "gold_answer": "TODO",
                "supporting_chunk_text": "TODO",
                "supporting_chunk_ids": [],
                "defeater_chunk_ids": [cand["chunk_id"]],
                "defeater_chunk_preview": cand["text"][:300],
                "required_defeater_query": "TODO",
                "standard_query": "TODO",
                "feature": "TODO",
                "version": cand.get("version", "TODO"),
                "source_domain": "python_docs",
            }
            qa = add_review_checklist(template, bm25, chunks)
            all_qa.append(qa)
            type_a_count += 1

    # ── Type B 생성 ──
    print(f"\n[Type B] No-defeater candidates 탐색...")
    # "deprecated" 키워드 없는 chunk에서 현재 지원 중인 기능
    supported_chunks = [
        c for c in chunks
        if not c["metadata"]["has_deprecated"]
        and len(c["text"]) > 200
        and c["source_key"] in [
            "lib_pathlib", "lib_dataclasses", "lib_enum",
            "lib_asyncio", "lib_typing",
            "py312_lib_pathlib", "py312_lib_dataclasses", "py312_lib_enum",
            "py312_lib_asyncio", "py312_lib_typing"
        ]
    ][:args.n_type_b * 3]  # 여유있게

    type_b_count = 0
    for cand in supported_chunks:
        if type_b_count >= args.n_type_b:
            break

        prompt = TYPE_B_PROMPT.format(
            chunk_id=cand["chunk_id"],
            chunk_text=cand["text"][:1500],
        )

        if client:
            print(f"\n  Generating Type B from {cand['chunk_id']}...")
            try:
                qa = generate_qa_openai(client, prompt, model=model)
            except RuntimeError as e:
                print()
                print(f"[ERROR] {e}")
                print("Aborting Step 2 because API calls cannot produce valid QA.")
                return
            if qa is None:
                continue
            feat = qa.get("feature", "")
            if feat in used_features:
                continue
            used_features.add(feat)

            qa["id"] = f"py_{type_a_count + type_b_count + 1:04d}"
            qa["supporting_chunk_ids"] = [cand["chunk_id"]]
            qa["source_domain"] = "python_docs"
            qa = add_review_checklist(qa, bm25, chunks)
            all_qa.append(qa)
            type_b_count += 1
            print(f"  ✓ Type B #{type_b_count}: {qa.get('question', '')[:70]}")
        else:
            template = {
                "id": f"py_{type_a_count + type_b_count + 1:04d}",
                "case_type": "B",
                "defeater_type": None,
                "question": "TODO: Can I use [feature] in Python [version]?",
                "controlled_provisional_answer": "TODO",
                "gold_answer": "TODO: Yes, [feature] is supported.",
                "supporting_chunk_ids": [cand["chunk_id"]],
                "supporting_chunk_preview": cand["text"][:300],
                "defeater_chunk_ids": [],
                "required_defeater_query": None,
                "standard_query": "TODO",
                "feature": "TODO",
                "version": cand.get("version") or "3.12",
                "source_domain": "python_docs",
            }
            qa = add_review_checklist(template, bm25, chunks)
            all_qa.append(qa)
            type_b_count += 1

    # ── 저장 ──
    with open(draft_path, "w", encoding="utf-8") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    # review 파일 (검토 체크리스트 강조)
    with open(review_path, "w", encoding="utf-8") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False, indent=2) + "\n---\n")

    print(f"\n총 {len(all_qa)}개 QA 생성 (Type A: {type_a_count}, Type B: {type_b_count})")
    print(f"Draft: {draft_path}")
    print(f"Review: {review_path}")
    print("\n⚠️  반드시 review 파일을 열어서 각 항목의 _review checklist를 수동 확인하세요")
    print("   특히 Q2 (standard query가 defeater를 놓치는지) 확인이 가장 중요합니다")
    print("\n✅ Step 2 완료")


if __name__ == "__main__":
    main()
