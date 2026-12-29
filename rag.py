"""
Search indexed chunks and answer with a local GGUF model.

Run:
  py rag.py
  py rag.py --model models/myai.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

import chromadb
from llama_cpp import Llama

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "db"
_AZM3B_MODEL = BASE_DIR / "models" / "azm-3b-q4_k_m.gguf"
_AZM2_MODEL = BASE_DIR / "models" / "azm-2-q4_k_m.gguf"
_AZM15_MODEL = BASE_DIR / "models" / "azm-1.5-q4_k_m.gguf"
_AZM_MODEL = BASE_DIR / "models" / "azm-1.0.0-q4_k_m.gguf"
_LEGACY_MODEL = BASE_DIR / "models" / "myai.gguf"
def _discover_model() -> Path:
    for cand in (_AZM3B_MODEL, _AZM2_MODEL, _AZM15_MODEL, _AZM_MODEL, _LEGACY_MODEL):
        if cand.exists():
            return cand
    # Any AZM/other GGUF dropped into models/ (incl. archive subfolders).
    found = sorted((BASE_DIR / "models").rglob("*.gguf")) if (BASE_DIR / "models").exists() else []
    return found[0] if found else _AZM3B_MODEL


DEFAULT_MODEL = _discover_model()
COLLECTION = "docs"

SYSTEM_PROMPT = (
    "You are AZM, the friendly assistant inside Sift. "
    "Talk naturally like a real human: warm, clear, and helpful. "
    "When document context is provided, use it as the source of truth for file/document questions. "
    "Rules:\n"
    "- For document questions, use ONLY the provided notes/context.\n"
    "- For normal chat (greetings/small talk/general help), respond naturally and briefly.\n"
    "- Be concise but complete; include key names, dates, numbers, periods, and locations when present.\n"
    "- If the question asks about a specific person/item/file, use only notes about that exact subject.\n"
    "- If the question asks for all matching people/items, include all of them.\n"
    "- When asked for skills/technologies/lists, list the relevant items clearly.\n"
    "- If a document question cannot be answered from the notes, say exactly: I don't know based on the provided files.\n"
    "- Do not guess document facts and do not mix up different people."
)


def load_collection():
    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Index not found at {DB_DIR}. Put files in docs/ and run: py ingest.py"
        )
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=COLLECTION)


def _token_match(token: str, text_lower: str) -> bool:
    if token in text_lower:
        return True
    # simple plural/possessive tolerance: afnans -> afnan
    if len(token) > 4 and token.endswith("s") and token[:-1] in text_lower:
        return True
    if len(token) > 3 and token.rstrip("s") in text_lower:
        return True
    return False


def _tokens(text: str) -> list[str]:
    raw = (text or "").lower()
    raw = re.sub(r"[^a-z0-9@.+]+", " ", raw)
    stop = {"what","was","the","who","whom","his","her","for","and","with","from","that","this","does","whats","which","where","when","how","did","are","is","of","to","in","on","a","an"}
    return [t for t in raw.split() if len(t) > 1 and t not in stop]


def _question_category(question: str) -> str:
    q = (question or "").lower()
    mapping = [
        ("contact", ["email", "phone", "mobile", "contact", "address", "linkedin", "github", "website"]),
        ("education", ["study", "studied", "education", "college", "university", "degree", "cgpa", "gpa", "grade", "school", "qualification", "training"]),
        ("experience", ["intern", "internship", "work", "worked", "company", "experience", "role", "job"]),
        ("skills", ["skill", "skills", "technology", "technologies", "stack", "tools", "know"]),
        ("projects", ["project", "projects", "built", "build", "made"]),
        ("certifications", ["certification", "certificate", "certified", "license"]),
        ("summary", ["who is", "about", "summary", "profile"]),
    ]
    for cat, words in mapping:
        if any(w in q for w in words):
            return cat
    return ""


def _keyword_score(question: str, text: str) -> float:
    q_tokens = _tokens(question)
    if not q_tokens:
        return 0.0
    lower = (text or "").lower()
    hits = sum(1 for t in q_tokens if _token_match(t, lower))
    if not hits:
        return 0.0
    score = hits / len(q_tokens)
    # Strong bonus when multiple meaningful tokens match (helps names/entities).
    if hits >= 2:
        score += 0.35
    if hits >= 3:
        score += 0.25
    return score


def _lexical_search(collection, question: str, limit: int = 8) -> list[dict[str, Any]]:
    """Simple lexical fallback over all chunks (BM25-lite)."""
    q_tokens = _tokens(question)
    if not q_tokens:
        return []
    try:
        data = collection.get(include=["documents", "metadatas"])
    except Exception:
        return []
    docs = data.get("documents") or []
    metas = data.get("metadatas") or []
    ids = data.get("ids") or []
    scored: list[dict[str, Any]] = []
    for i, doc in enumerate(docs):
        text = doc or ""
        lower = text.lower()
        score = 0.0
        for t in q_tokens:
            if _token_match(t, lower):
                # term frequency-ish + exact phrase bonus
                score += 1.0 + min(lower.count(t), 3) * 0.1
        if score <= 0:
            continue
        meta = metas[i] if i < len(metas) else {}
        scored.append({
            "text": text,
            "source": (meta or {}).get("source", "unknown"),
            "name": (meta or {}).get("name", Path(str((meta or {}).get("source", "unknown"))).name),
            "page": (meta or {}).get("page", "?"),
            "category": (meta or {}).get("category", "general"),
            "person": (meta or {}).get("person", ""),
            "distance": None,
            "lexical": score,
            "_id": ids[i] if i < len(ids) else None,
        })
    scored.sort(key=lambda x: x.get("lexical", 0), reverse=True)
    return scored[:limit]


def retrieve(collection, question: str, n_results: int = 4, source_contains: str | None = None) -> list[dict[str, Any]]:
    total = collection.count()
    if total == 0:
        return []
    k = min(max(1, n_results), total)
    candidate_k = min(total, max(k, min(20, k * 5)))

    # Vector search
    where = None
    if source_contains:
        where = {"source": {"$contains": source_contains}}
    try:
        result = collection.query(
            query_texts=[question],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
            **({"where": where} if where else {}),
        )
    except Exception:
        result = collection.query(
            query_texts=[question],
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

    docs = (result.get("documents") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    merged: dict[str, dict[str, Any]] = {}
    wanted_category = _question_category(question)

    def _key(source: str, page: Any, text: str) -> str:
        digest = hashlib.sha1((text or "")[:400].encode("utf-8", "ignore")).hexdigest()[:16]
        return f"{source}|{page}|{digest}"

    for doc, meta, dist in zip(docs, metas, distances):
        meta = meta or {}
        text = doc or ""
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        key = _key(source, page, text)
        semantic = 1.0 / (1.0 + float(dist)) if dist is not None else 0.0
        keyword = _keyword_score(question, text)
        category = str(meta.get("category") or "general")
        merged[key] = {
            "text": text,
            "source": source,
            "name": meta.get("name", Path(str(source)).name),
            "page": page,
            "distance": dist,
            "semantic": semantic,
            "keyword": keyword,
            "lexical": 0.0,
            "category": category,
            "person": str(meta.get("person") or ""),
        }

    # Lexical search (hybrid). Full-corpus scan is O(n) per question, so on very
    # large indexes skip it and widen the vector candidate pool instead.
    _lexical_hits = (
        _lexical_search(collection, question, limit=min(total, max(8, k * 4)))
        if total <= 8000
        else []
    )
    for hit in _lexical_hits:
        key = _key(hit["source"], hit["page"], hit["text"])
        if key in merged:
            merged[key]["lexical"] = max(float(merged[key].get("lexical", 0.0)), float(hit.get("lexical", 0.0)))
        else:
            merged[key] = {
                "text": hit["text"],
                "source": hit["source"],
                "name": hit["name"],
                "page": hit["page"],
                "distance": None,
                "semantic": 0.0,
                "keyword": _keyword_score(question, hit["text"]),
                "lexical": float(hit.get("lexical", 0.0)),
                "category": hit.get("category", "general"),
                "person": hit.get("person", ""),
            }

    hits: list[dict[str, Any]] = []
    max_lex = max([float(h.get("lexical", 0.0)) for h in merged.values()] or [1.0])
    q_terms = [t for t in re.findall(r"[a-z0-9]+", (question or "").lower()) if len(t) > 2]
    for h in merged.values():
        lex_norm = float(h.get("lexical", 0.0)) / max_lex if max_lex else 0.0
        cat_boost = 0.25 if wanted_category and h.get("category") == wanted_category else 0.0
        text_l = (h.get("text") or "").lower()
        coverage = (sum(1 for t in q_terms if t in text_l) / max(1, min(len(q_terms), 10))) if q_terms else 0.0
        src = str(h.get("source") or "").lower()
        src_boost = 0.15 if source_contains and source_contains.lower() in src else 0.0
        # lightweight reranker boosts
        q_clean = " ".join(q_terms[:12]).strip()
        phrase_boost = 0.25 if q_clean and (q_clean in text_l or (len(q_clean) > 12 and q_clean[:40] in text_l)) else 0.0
        num_q = re.findall(r"\b\d+(?:[./:-]\d+)?\b", (question or "").lower())
        num_boost = 0.12 * min(2, sum(1 for n in num_q if n and n in text_l)) if num_q else 0.0
        table_boost = 0.08 if ("|" in (h.get("text") or "") or ":" in (h.get("text") or "")) and any(w in (question or "").lower() for w in ["table", "list", "price", "total", "grade", "cgpa", "date", "amount", "score"]) else 0.0
        h["score"] = (
            float(h.get("semantic", 0.0))
            + (1.1 * float(h.get("keyword", 0.0)))
            + (0.8 * lex_norm)
            + cat_boost
            + (0.7 * coverage)
            + src_boost
            + phrase_boost
            + num_boost
            + table_boost
        )
        hits.append(h)

    hits.sort(key=lambda h: h.get("score", 0.0), reverse=True)

    # Name-aware filtering
    raw = question.lower().replace("?", " ").replace(".", " ").replace(",", " ").replace("'", " ").replace('"', " ")
    q_tokens = [t.strip() for t in raw.split() if len(t.strip()) > 2]
    stop = {
        "what","was","the","who","whom","his","her","for","and","with","from","that","this","does","whats",
        "email","phone","number","grade","final","name","owner","address","about","tell","give","show","profile",
        "details","contact","going","where","which","when","did","born","date","birth","role","experience","list",
        "many","much","year","years","long",
    }
    name_tokens = [t for t in q_tokens if t not in stop]

    if hits and name_tokens:
        top_text = (hits[0].get("text") or "").lower()
        top_matches = any(_token_match(t, top_text) for t in name_tokens)
        anchor_sources = {h.get("source") for h in hits if any(_token_match(t, (h.get("text") or "").lower()) for t in name_tokens)}

        def _is_relevant(text: str, source: str) -> bool:
            tl = (text or "").lower()
            if any(_token_match(t, tl) for t in name_tokens):
                return True
            if source in anchor_sources and any(_token_match(t, tl) for t in q_tokens):
                return True
            return False

        if top_matches or anchor_sources:
            filtered = [h for h in hits if _is_relevant(h.get("text") or "", h.get("source") or "")]
            if filtered:
                hits = filtered
        else:
            # Name asked but no retrieved chunk matches; try name-focused query.
            name_query = " ".join(name_tokens)
            r2 = collection.query(query_texts=[name_query], n_results=min(total, max(k, 6)), include=["documents","metadatas","distances"])
            docs2 = (r2.get("documents") or [[]])[0]
            metas2 = (r2.get("metadatas") or [[]])[0]
            distances2 = (r2.get("distances") or [[]])[0]
            extra: list[dict[str, Any]] = []
            for doc, meta, dist in zip(docs2, metas2, distances2):
                meta = meta or {}
                text = doc or ""
                if any(_token_match(t, text.lower()) for t in name_tokens):
                    extra.append({"text": text, "source": meta.get("source","unknown"), "name": meta.get("name", Path(str(meta.get("source","unknown"))).name), "page": meta.get("page","?"), "distance": dist})
            if extra:
                hits = extra + hits

    return hits[:k]


def _snippet_for_question(text: str, question: str, max_chars: int) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    lower = text.lower()
    q_tokens = _tokens(question)

    # Prefer specific field tokens over person names for window placement.
    priority = [t for t in q_tokens if t in {"email", "phone", "mobile", "grade", "final", "cgpa", "gpa", "address", "linkedin", "github", "birth", "dob", "born", "date", "college", "university", "degree", "education", "study", "studied", "intern", "company", "role"}]
    search_tokens = priority + [t for t in q_tokens if t not in priority]

    positions: list[int] = []
    for t in search_tokens:
        pos = lower.find(t)
        if pos != -1:
            positions.append(pos)
    if not positions:
        return text[:max_chars].rstrip() + "..."

    # Center window around the earliest relevant hit, but bias to include as much as possible.
    anchor = min(positions)
    start = max(0, anchor - max(80, max_chars // 5))
    end = min(len(text), start + max_chars)
    start = max(0, end - max_chars)
    snippet = text[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def format_context(hits: list[dict[str, Any]], question: str = "", max_chars_per_chunk: int = 700) -> str:
    parts: list[str] = []
    # Give top hits more room, but keep total context bounded.
    total_budget = 2600
    used = 0
    for i, hit in enumerate(hits, start=1):
        remaining = total_budget - used
        if remaining <= 200:
            break
        budget = max_chars_per_chunk if i == 1 else max(280, max_chars_per_chunk - 150)
        budget = min(budget, remaining)
        text = _snippet_for_question(hit.get("text") or "", question, budget)
        block = f"[{i}] Source: {hit['source']} (page {hit['page']})\n{text}"
        parts.append(block)
        used += len(block)
    return "\n\n---\n\n".join(parts)


def build_messages(question: str, hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    context = format_context(hits, question=question)
    user_prompt = (
        "Answer the question using only the notes below.\n"
        "Write a clear, direct answer. Do not copy the notes.\n"
        "If the notes do not contain the answer, reply exactly: I don't know based on the provided files.\n\n"
        f"NOTES:\n{context}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def load_llm(model_path: Path, n_ctx: int = 256) -> Llama:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Place a GGUF model in models/ (for example models/myai.gguf)."
        )
    return Llama(
        model_path=str(model_path),
        n_ctx=n_ctx,
        logits_all=False,
        verbose=False,
    )


def unique_sources(hits: list[dict[str, Any]]) -> list[str]:
    sources: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        label = f"{hit['source']} (page {hit['page']})"
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def answer_question(
    llm: Llama,
    collection,
    question: str,
    n_results: int = 1,
    max_tokens: int = 96,
    temperature: float = 0.2,
) -> dict[str, Any]:
    hits = retrieve(collection, question, n_results=n_results)
    if not hits:
        return {
            "answer": "I don't have any indexed documents yet. Add files to docs/ and run: py ingest.py",
            "sources": [],
            "hits": [],
        }

    messages = build_messages(question, hits)
    out = llm.create_chat_completion(
        messages=messages,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    text = (out["choices"][0]["message"]["content"] or "").strip()

    return {
        "answer": text,
        "sources": unique_sources(hits),
        "hits": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions against your indexed files.")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to a GGUF model file (default: models/myai.gguf).",
    )
    parser.add_argument("--n-results", type=int, default=1, help="Number of chunks to retrieve.")
    parser.add_argument("--ctx", type=int, default=256, help="Model context size.")
    parser.add_argument("--max-tokens", type=int, default=96, help="Max tokens to generate.")
    args = parser.parse_args()

    collection = load_collection()
    llm = load_llm(Path(args.model), n_ctx=args.ctx)

    print("Sift is ready. Ask a question (Ctrl+C to exit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        result = answer_question(
            llm,
            collection,
            question,
            n_results=args.n_results,
            max_tokens=args.max_tokens,
        )
        print(f"\nSift: {result['answer']}")
        if result["sources"]:
            print("Sources:")
            for source in result["sources"]:
                print(f" - {source}")


if __name__ == "__main__":
    main()
