"""
Step 1.5: Find hard supporting/defeater chunk pairs before QA generation.

Usage:
  python step1_5_find_pairs.py

Output:
  data/hard_pair_candidates.jsonl
"""

import json
import re
from pathlib import Path
from collections import defaultdict

from defeater_signals import (
    chunk_feature_score,
    has_deprecation_signal,
    has_exact_feature_mention,
    is_specific_feature_name,
    normalize_feature_name,
)

PAIR_PATH = Path("data/hard_pair_candidates.jsonl")

USE_INSTEAD_RE = re.compile(
    r"(?:use|using)\s+(:[a-z]+:`[^`]+`|``[^`]+``|[A-Za-z_][\w\.]+)\s+instead|"
    r"superseded by\s+(:[a-z]+:`[^`]+`|``[^`]+``|[A-Za-z_][\w\.]+)|"
    r"replaced by\s+(:[a-z]+:`[^`]+`|``[^`]+``|[A-Za-z_][\w\.]+)",
    re.I,
)

DIRECTIVE_NAME_RE = re.compile(
    r"\.\.\s+(?:data|class|method|function|attribute|exception|classmethod|staticmethod|property)::\s+([^\n]+)"
)

GENERIC_API_NAMES = {
    "library", "test", "expr", "suite", "__name__", "fields", "field",
    "object", "objects", "data", "type", "types", "file", "files",
}


def load_chunks(path: str = "corpus/chunks.jsonl") -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_module(source_key: str) -> str:
    m = re.search(r"lib_(.+)$", source_key or "")
    return m.group(1) if m else source_key


def source_version_tuple(source_key: str) -> tuple[int, ...] | None:
    m = re.search(r"py3(\d{1,2})", source_key or "")
    if m:
        return (3, int(m.group(1)))
    return None


def clean_replacement(raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip().strip("`")
    raw = re.sub(r"^:[a-z]+:`!?([^`]+)`$", r"\1", raw)
    raw = raw.replace("!", "")
    return normalize_feature_name(raw)


def replacement_api(text: str) -> str | None:
    m = USE_INSTEAD_RE.search(text or "")
    if not m:
        return None
    for group in m.groups():
        cleaned = clean_replacement(group)
        if cleaned:
            return cleaned
    return None


def api_names_for_chunk(chunk: dict) -> set[str]:
    names: set[str] = set()
    api = chunk.get("metadata", {}).get("api_name")
    if api:
        names.add(normalize_feature_name(api))
    for m in DIRECTIVE_NAME_RE.finditer(chunk.get("text", "")):
        raw = m.group(1).strip().split()[0]
        names.add(normalize_feature_name(raw))
    return {n for n in names if is_specific_feature_name(n) and n.lower() not in GENERIC_API_NAMES}


def qualified_feature(module: str, api: str) -> str:
    if "." in api:
        return api
    if module and module not in api:
        return f"{module}.{api}"
    return api


def pair_record(match_type: str, feature: str, support: dict, defeater: dict,
                score: int, replacement: str | None = None) -> dict:
    module = source_module(support.get("source_key", ""))
    feature = qualified_feature(module, feature)
    return {
        "source_key": support.get("source_key"),
        "defeater_source_key": defeater.get("source_key"),
        "match_type": match_type,
        "feature_candidate": feature,
        "replacement_api": replacement,
        "supporting_chunk_id": support["chunk_id"],
        "supporting_text_preview": support.get("text", "")[:500],
        "defeater_chunk_id": defeater["chunk_id"],
        "defeater_text_preview": defeater.get("text", "")[:500],
        "_score": score,
    }


def is_clean_support(chunk: dict, feature: str) -> bool:
    text = chunk.get("text", "")
    return (
        has_exact_feature_mention(chunk, feature)
        and chunk_feature_score(chunk, feature) > 0
        and not has_deprecation_signal(text)
        and not chunk.get("metadata", {}).get("has_deprecated")
    )


def is_feature_defeater(chunk: dict, feature: str) -> bool:
    return (
        has_exact_feature_mention(chunk, feature)
        and chunk_feature_score(chunk, feature) > 0
        and has_deprecation_signal(chunk.get("text", ""))
    )


def build_pairs(chunks: list[dict]) -> list[dict]:
    records = []
    api_index: dict[str, list[dict]] = defaultdict(list)
    module_api_index: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for c in chunks:
        for api in api_names_for_chunk(c):
            api_index[api].append(c)
            module_api_index[(source_module(c.get("source_key", "")), api)].append(c)

    # Strategy B: same module/API, separate support and defeater chunks.
    for (module, api), items in module_api_index.items():
        supports = [c for c in items if is_clean_support(c, api)]
        defeaters = [c for c in items if is_feature_defeater(c, api)]
        for support in supports:
            for defeater in defeaters:
                if support["chunk_id"] == defeater["chunk_id"]:
                    continue
                rep = replacement_api(defeater.get("text", ""))
                score = 70
                if support.get("metadata", {}).get("chunk_method") == "directive":
                    score += 8
                if defeater.get("metadata", {}).get("chunk_method") == "directive":
                    score += 8
                records.append(pair_record(
                    "directive_api_name", api, support, defeater, score, rep
                ))

    # Strategy C: old clean docs vs newer deprecation docs for same module/API.
    for (module, api), items in module_api_index.items():
        supports = [c for c in items if is_clean_support(c, api) and source_version_tuple(c.get("source_key", ""))]
        defeaters = [c for c in items if is_feature_defeater(c, api)]
        for support in supports:
            sv = source_version_tuple(support.get("source_key", ""))
            for defeater in defeaters:
                dv = source_version_tuple(defeater.get("source_key", ""))
                if sv and dv and dv <= sv:
                    continue
                rep = replacement_api(defeater.get("text", ""))
                score = 85
                if dv:
                    score += 5
                records.append(pair_record(
                    "version_diff", api, support, defeater, score, rep
                ))

    # What's New defeaters: match against clean old/support chunks by API name.
    for api, items in api_index.items():
        supports = [c for c in items if is_clean_support(c, api) and c.get("source_key", "").startswith("py")]
        whatsnew_defeaters = [
            c for c in chunks
            if c.get("source_key", "").startswith("whatsnew") and is_feature_defeater(c, api)
        ]
        for support in supports:
            for defeater in whatsnew_defeaters:
                rep = replacement_api(defeater.get("text", ""))
                records.append(pair_record(
                    "version_diff", api, support, defeater, 80, rep
                ))

    # De-duplicate by feature, keeping highest score and longer/prefer old support.
    best: dict[str, dict] = {}
    for r in records:
        feature = r["feature_candidate"]
        if feature not in best or r["_score"] > best[feature]["_score"]:
            best[feature] = r
    return sorted(best.values(), key=lambda r: r["_score"], reverse=True)


def main():
    chunks = load_chunks()
    pairs = build_pairs(chunks)
    PAIR_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(PAIR_PATH, "w", encoding="utf-8") as f:
        for r in pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"pairs: {len(pairs)}")
    print(f"output: {PAIR_PATH}")
    for r in pairs[:20]:
        print(f"  {r['_score']:3d} {r['match_type']:18s} {r['feature_candidate']} :: {r['supporting_chunk_id']} -> {r['defeater_chunk_id']}")


if __name__ == "__main__":
    main()
