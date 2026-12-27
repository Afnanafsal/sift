from __future__ import annotations
import re, hashlib
from pathlib import Path
from datetime import datetime, timezone
import requests
from bs4 import BeautifulSoup

from ingest import read_file, chunk_text, classify_chunk
from schema_builder import build_schema, detect_category
import chromadb
from chromadb.utils import embedding_functions

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = DOCS_DIR / "web_knowledge"
DB_DIR = BASE_DIR / "db"
COLLECTION = "docs"

def _slug(text: str) -> str:
    text = re.sub(r"https?://", "", text.lower())
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:80] or "web-page"

def fetch_url_to_markdown(url: str, timeout: int = 20) -> tuple[Path, str]:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent":"Mozilla/5.0 (Sift WebLearn)"}
    r = requests.get(url, headers=headers, timeout=timeout)
    r.raise_for_status()
    html = r.text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script","style","noscript","nav","footer","header","form","aside"]):
        tag.decompose()
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
    # prefer main/article
    node = soup.find("article") or soup.find("main") or soup.body or soup
    text = node.get_text("\n", strip=True)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # de-dupe adjacent
    cleaned=[]
    for ln in lines:
        if not cleaned or cleaned[-1] != ln:
            cleaned.append(ln)
    body = "\n".join(cleaned)
    body = body[:120000]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    name = f"{_slug(title)}-{h}.md"
    path = WEB_DIR / name
    md = f"# {title}\n\nSource: {url}\nSaved: {now}\n\n## Content\n\n{body}\n"
    path.write_text(md, encoding="utf-8")
    return path, title

def index_paths(paths: list[Path]) -> dict:
    client = chromadb.PersistentClient(path=str(DB_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.get_or_create_collection(name=COLLECTION, embedding_function=ef)
    total_chunks = 0
    indexed_files = 0
    for path in paths:
        source = str(path.relative_to(BASE_DIR)) if path.is_absolute() else str(path)
        source = source.replace("\\", "/")
        try:
            existing = collection.get(where={"source": source})
            old_ids = existing.get("ids", []) if existing else []
            if old_ids: collection.delete(ids=old_ids)
        except Exception:
            pass
        pages = read_file(path)
        if not pages: 
            continue
        raw_parts = [(page_no, (page_text or '').strip()) for page_no, page_text in pages if (page_text or '').strip()]
        raw_text = "\n\n".join(t for _, t in raw_parts)
        if not raw_text: continue
        schema = build_schema(raw_text, path.name, max_questions=0)
        category = detect_category(raw_text, path.name)
        by_shelf = schema.get("by_shelf") or {}
        shelf_counts = {k: len(v) for k, v in by_shelf.items() if isinstance(v, list)}
        doc_type = schema.get("doc_type", "general")
        ids=[]; docs=[]; metas=[]; chunk_no=0
        for page_no, page_text in raw_parts:
            for piece in chunk_text(page_text):
                if not piece: continue
                try: this_cat = classify_chunk(piece)
                except Exception: this_cat = category
                ids.append(f"{source}::p{page_no}::c{chunk_no}")
                docs.append(piece)
                metas.append({"source":source,"name":path.name,"page":page_no,"chunk":chunk_no,"type":path.suffix.lower().lstrip('.'),"category":this_cat,"doc_type":doc_type,"shelves":",".join(sorted(by_shelf.keys())),"shelf_counts":str(shelf_counts)})
                chunk_no += 1
        if not ids: continue
        collection.add(ids=ids, documents=docs, metadatas=metas)
        total_chunks += len(ids)
        indexed_files += 1
    return {"files": indexed_files, "chunks": total_chunks}
