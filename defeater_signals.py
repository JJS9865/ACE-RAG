"""Shared helpers for defeater-search kill-test pipeline."""

import re

DEFEATER_SIGNAL_KEYWORDS = [
    "deprecated since", "deprecated in", "deprecated:", ":deprecated:",
    "removed in", "was removed", "has been removed", "have been removed",
    "will be removed", "no longer available", "no longer exists",
    "scheduled for removal", "pending removal", "superseded by",
    "is obsolete", "not recommended", "deprecated alias",
]

REMOVAL_SIGNAL_KEYWORDS = [
    "removed in", "was removed", "has been removed", "have been removed",
    "no longer available", "no longer exists",
]

STOP_FEATURE_TERMS = {
    "python", "module", "function", "class", "method", "api", "use", "new",
    "code", "the", "and", "for", "with", "from", "import", "lib", "library",
    "deprecated", "removed", "available", "supported", "instead",
}

COMMON_GENERIC_FEATURES = {
    "hashable", "contextmanager", "iterator", "callable", "generator",
    "mapping", "sequence", "iterable", "awaitable", "coroutine",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_\.]+", (text or "").lower())


def has_deprecation_signal(text: str) -> bool:
    lower = (text or "").lower()
    return any(kw in lower for kw in DEFEATER_SIGNAL_KEYWORDS)


def classify_defeater(text: str) -> str:
    lower = (text or "").lower()
    if any(kw in lower for kw in REMOVAL_SIGNAL_KEYWORDS):
        return "removed"
    return "deprecated"


def feature_terms(feature: str) -> set[str]:
    parts = re.findall(r"[A-Za-z0-9_]+", feature or "")
    terms: set[str] = set()
    for part in parts:
        terms.add(part.lower())
        terms.update(t.lower() for t in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+", part))
    return {t for t in terms if len(t) > 2 and t not in STOP_FEATURE_TERMS}


def is_specific_feature_name(feature: str) -> bool:
    f = (feature or "").strip()
    lower = f.lower()
    if not f or lower in COMMON_GENERIC_FEATURES:
        return False
    if "." in f or "_" in f or "(" in f:
        return True
    if f.islower() and len(f) >= 4:
        return True
    return False


def normalize_feature_name(name: str) -> str:
    name = (name or "").strip().strip('`')
    name = re.sub(r"\(.*\)$", "", name)
    name = name.replace("!", "")
    return name.strip()


def has_exact_feature_mention(chunk: dict, feature: str) -> bool:
    text = f"{chunk.get('title', '')}\n{chunk.get('text', '')}".lower()
    full = normalize_feature_name(feature).lower()
    if not full:
        return False
    variants = {full, full.replace("()", "")}
    if "." in full:
        variants.add(full.split(".")[-1])
    for variant in variants:
        if not variant:
            continue
        if "." in variant or "_" in variant or len(variant.split()) > 1:
            if variant in text:
                return True
        elif re.search(rf"(?<![A-Za-z0-9_]){re.escape(variant)}(?![A-Za-z0-9_])", text):
            return True
    return False


def chunk_feature_score(chunk: dict, feature: str) -> int:
    text = f"{chunk.get('title', '')}\n{chunk.get('text', '')}".lower()
    full = normalize_feature_name(feature).lower()
    terms = feature_terms(feature)
    score = 0
    if full and full in text:
        score += 4
    score += sum(1 for t in terms if t in text)
    api_name = chunk.get("metadata", {}).get("api_name")
    if api_name and normalize_feature_name(api_name).lower() == full:
        score += 5
    if chunk.get("source_key", "").startswith("py"):
        score += 1
    if chunk.get("metadata", {}).get("has_deprecated"):
        score -= 3
    return score


def is_defeater_like_for_qa(chunk: dict, qa: dict) -> bool:
    text = f"{chunk.get('title', '')}\n{chunk.get('text', '')}"
    return (
        has_exact_feature_mention(chunk, qa.get("feature", ""))
        and chunk_feature_score(chunk, qa.get("feature", "")) > 0
        and has_deprecation_signal(text)
    )


def any_defeater_like(chunks_subset: list[dict], qa: dict) -> bool:
    return any(is_defeater_like_for_qa(c, qa) for c in chunks_subset)


def parse_version(version: str) -> tuple[int, ...] | None:
    nums = re.findall(r"\d+", version or "")
    return tuple(int(n) for n in nums[:2]) if nums else None


def first_version_in_text(text: str, marker: str = "removed") -> tuple[int, ...] | None:
    lower = (text or "").lower()
    idx = lower.find(marker)
    window = text[idx:idx + 160] if idx >= 0 else text
    m = re.search(r"Python\s+(\d+)\.(\d+)", window, flags=re.I)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.search(r"(\d+)\.(\d+)", window)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    return None
