"""
Step 1: Python docs corpus 구축
CPython GitHub repo의 RST 파일에서 텍스트를 가져와
chunk 단위로 저장하고 BM25 index 생성

사용법:
  python step1_build_corpus.py

출력:
  corpus/chunks.jsonl   - 모든 chunk
  corpus/bm25_index.pkl - BM25 index
"""

import json
import time
import pickle
import re
from pathlib import Path

import requests
from rank_bm25 import BM25Okapi

from defeater_signals import has_deprecation_signal, tokenize

BASE_MAIN = "https://raw.githubusercontent.com/python/cpython/main/Doc"
BASE_313 = "https://raw.githubusercontent.com/python/cpython/3.13/Doc"
BASE_312 = "https://raw.githubusercontent.com/python/cpython/3.12/Doc"
BASE_311 = "https://raw.githubusercontent.com/python/cpython/3.11/Doc"
BASE_310 = "https://raw.githubusercontent.com/python/cpython/3.10/Doc"
BASE_39 = "https://raw.githubusercontent.com/python/cpython/3.9/Doc"
BASE_35 = "https://raw.githubusercontent.com/python/cpython/3.5/Doc"
BASE_38 = "https://raw.githubusercontent.com/python/cpython/3.8/Doc"
CHUNK_SIZE = 1800
CHUNK_OVERLAP = 200

# ─── 수집할 URL 목록 ──────────────────────────────────────────────────────────
# GitHub raw RST 파일 사용 (python.org는 bot 차단)

SELECTED_URLS = [
    ("whatsnew_313", "python_docs", f"{BASE_313}/whatsnew/3.13.rst"),
    ("whatsnew_312", "python_docs", f"{BASE_312}/whatsnew/3.12.rst"),
    ("whatsnew_311", "python_docs", f"{BASE_311}/whatsnew/3.11.rst"),
    ("whatsnew_310", "python_docs", f"{BASE_310}/whatsnew/3.10.rst"),
    # Older pre-deprecation or earlier reference docs for cleaner supporting evidence
    ("py35_lib_asynchat", "python_docs", f"{BASE_35}/library/asynchat.rst"),
    ("py35_lib_asyncore", "python_docs", f"{BASE_35}/library/asyncore.rst"),
    ("py39_lib_distutils", "python_docs", f"{BASE_39}/library/distutils.rst"),
    ("py39_lib_cgi", "python_docs", f"{BASE_39}/library/cgi.rst"),
    ("py39_lib_imp", "python_docs", f"{BASE_39}/library/imp.rst"),
    ("py39_lib_telnetlib", "python_docs", f"{BASE_39}/library/telnetlib.rst"),
    ("py39_lib_nntplib", "python_docs", f"{BASE_39}/library/nntplib.rst"),
    ("py39_lib_smtpd", "python_docs", f"{BASE_39}/library/smtpd.rst"),
    ("py38_lib_parser", "python_docs", f"{BASE_38}/library/parser.rst"),

    # Later reference docs may contain deprecation notices and serve as defeater-like distractors
    ("py311_lib_asynchat", "python_docs", f"{BASE_311}/library/asynchat.rst"),
    ("py311_lib_asyncore", "python_docs", f"{BASE_311}/library/asyncore.rst"),
    ("py311_lib_cgi", "python_docs", f"{BASE_311}/library/cgi.rst"),
    ("py311_lib_imp", "python_docs", f"{BASE_311}/library/imp.rst"),
    ("py311_lib_distutils", "python_docs", f"{BASE_311}/library/distutils.rst"),
    ("py312_lib_pathlib", "python_docs", f"{BASE_312}/library/pathlib.rst"),
    ("py312_lib_dataclasses", "python_docs", f"{BASE_312}/library/dataclasses.rst"),
    ("py312_lib_enum", "python_docs", f"{BASE_312}/library/enum.rst"),
    ("py312_lib_typing", "python_docs", f"{BASE_312}/library/typing.rst"),
    ("py312_lib_functools", "python_docs", f"{BASE_312}/library/functools.rst"),
    ("py312_lib_contextlib", "python_docs", f"{BASE_312}/library/contextlib.rst"),
    ("py312_lib_ssl", "python_docs", f"{BASE_312}/library/ssl.rst"),
    ("py312_lib_importlib", "python_docs", f"{BASE_312}/library/importlib.rst"),
    ("py312_lib_argparse", "python_docs", f"{BASE_312}/library/argparse.rst"),
    ("py312_lib_inspect", "python_docs", f"{BASE_312}/library/inspect.rst"),
    ("py312_lib_datetime", "python_docs", f"{BASE_312}/library/datetime.rst"),
    ("py312_lib_unittest", "python_docs", f"{BASE_312}/library/unittest.rst"),
    ("py312_lib_zipfile", "python_docs", f"{BASE_312}/library/zipfile.rst"),
    ("py312_lib_re", "python_docs", f"{BASE_312}/library/re.rst"),
    ("py312_lib_os", "python_docs", f"{BASE_312}/library/os.rst"),
]

# ─── 유틸리티 ─────────────────────────────────────────────────────────────────

def chunk_id(source_key: str, idx: int) -> str:
    return f"{source_key}_chunk_{idx:04d}"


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


def fetch_page(url: str, delay: float = 0.3) -> str | None:
    try:
        resp = requests.get(url, timeout=15,
                            headers={"User-Agent": "research-bot/1.0"})
        resp.raise_for_status()
        time.sleep(delay)
        return resp.text
    except Exception as e:
        print(f"  [WARN] fetch failed: {url} — {e}")
        return None


DIRECTIVE_RE = re.compile(
    r"^\.\.\s+(data|class|method|function|attribute|exception|classmethod|staticmethod|property)::\s+([^\n]+)",
    re.MULTILINE,
)


def clean_api_name(raw: str) -> str:
    name = raw.strip().split()[0]
    name = name.strip('`')
    name = name.replace("!", "")
    return re.sub(r"\(.*\)$", "", name)


def extract_directive_chunks(text: str, source_key: str, source_url: str,
                             source_domain: str) -> list[dict]:
    version = extract_version_from_key(source_key)
    matches = list(DIRECTIVE_RE.finditer(text))
    if len(matches) < 3:
        return []

    chunks = []
    idx = 0
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        sub_text = text[start:end].strip()
        if len(sub_text) < 80:
            continue
        directive_type = m.group(1)
        api_name = clean_api_name(m.group(2))
        cid = chunk_id(source_key, idx)
        has_dep = has_deprecation_signal(sub_text) or ".. deprecated::" in sub_text.lower()
        chunks.append({
            "chunk_id": cid,
            "title": f"{directive_type} {api_name}"[:100],
            "text": sub_text[:CHUNK_SIZE],
            "source_key": source_key,
            "source_url": source_url,
            "source_domain": source_domain,
            "version": version,
            "metadata": {
                "char_len": min(len(sub_text), CHUNK_SIZE),
                "has_deprecated": has_dep,
                "has_version_note": bool(re.search(r"3\.\d+", sub_text)),
                "api_name": api_name,
                "directive_type": directive_type,
                "chunk_method": "directive",
            },
        })
        idx += 1
    return chunks


def extract_sections_rst(text: str, source_key: str, source_url: str,
                         source_domain: str) -> list[dict]:
    """
    RST 파일에서 section 단위로 chunk 추출
    RST section 구분자: ======, ------,  ~~~~~~ 등
    """
    version = extract_version_from_key(source_key)

    # RST heading 기준으로 분리
    # heading: 텍스트 다음 줄에 =/-/~/^ 가 같은 길이로 반복
    section_pattern = re.compile(
        r"(.+)\n([=\-~^#*+]{3,})\n",
        re.MULTILINE
    )

    # 섹션 시작 위치 찾기
    boundaries = [(m.start(), m.group(1).strip()) for m in section_pattern.finditer(text)]
    boundaries.append((len(text), "__END__"))

    chunks = []
    idx = 0
    for i, (start, title) in enumerate(boundaries[:-1]):
        end = boundaries[i + 1][0]
        section_text = text[start:end].strip()

        if len(section_text) < 100:
            continue

        # 긴 섹션은 overlap을 두고 분할
        pos = 0
        while pos < len(section_text):
            sub_text = section_text[pos:pos + CHUNK_SIZE]
            cid = chunk_id(source_key, idx)
            has_dep = has_deprecation_signal(sub_text) or ".. deprecated::" in sub_text.lower()
            chunk = {
                "chunk_id": cid,
                "title": title[:100],
                "text": sub_text,
                "source_key": source_key,
                "source_url": source_url,
                "source_domain": source_domain,
                "version": version,
                "metadata": {
                    "char_len": len(sub_text),
                    "has_deprecated": has_dep,
                    "has_version_note": bool(re.search(r"3\.\d+", sub_text)),
                    "api_name": None,
                    "directive_type": None,
                    "chunk_method": "section",
                }
            }
            chunks.append(chunk)
            idx += 1
            pos += CHUNK_SIZE - CHUNK_OVERLAP

    return chunks


# ─── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    corpus_dir = Path("corpus")
    corpus_dir.mkdir(exist_ok=True)
    chunks_path = corpus_dir / "chunks.jsonl"
    index_path  = corpus_dir / "bm25_index.pkl"
    meta_path   = corpus_dir / "corpus_meta.json"

    print("=" * 60)
    print("Step 1: Python docs corpus 구축 (GitHub raw RST)")
    print("=" * 60)

    all_chunks: list[dict] = []

    for source_key, source_domain, url in SELECTED_URLS:
        print(f"\n[{source_key}]")
        text = fetch_page(url)
        if text is None:
            continue
        chunks = extract_directive_chunks(text, source_key, url, source_domain)
        if not chunks:
            chunks = extract_sections_rst(text, source_key, url, source_domain)
        n_dep = sum(1 for c in chunks if c["metadata"]["has_deprecated"])
        print(f"  → {len(chunks)} chunks ({n_dep} with deprecation notes)")
        all_chunks.extend(chunks)

    print(f"\n총 {len(all_chunks)} chunks 수집 완료")

    # 저장
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"Chunks 저장: {chunks_path}")

    # BM25 index
    print("\nBM25 index 생성 중...")
    tokenized = [tokenize(c["text"]) for c in all_chunks]
    bm25 = BM25Okapi(tokenized)
    with open(index_path, "wb") as f:
        pickle.dump({"bm25": bm25, "chunks": all_chunks}, f)
    print(f"BM25 index 저장: {index_path}")

    # 메타데이터
    n_deprecated = sum(1 for c in all_chunks if c["metadata"]["has_deprecated"])
    meta = {
        "total_chunks": len(all_chunks),
        "chunks_with_deprecated": n_deprecated,
        "sources": len(SELECTED_URLS),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nMeta: {meta}")
    print("\n✅ Step 1 완료")


if __name__ == "__main__":
    main()
