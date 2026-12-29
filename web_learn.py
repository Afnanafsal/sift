from __future__ import annotations
import ipaddress
import re, hashlib
import socket
from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup

from ingest import read_file, chunk_text, classify_chunk, detect_person_name
from schema_builder import generate_schema_with_model, classify_with_schema, GENERIC_SCHEMA
import chromadb

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = DOCS_DIR / "web_knowledge"
DB_DIR = BASE_DIR / "db"
COLLECTION = "docs"

def _slug(text: str) -> str:
    text = re.sub(r"https?://", "", text.lower())
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text[:80] or "web-page"

MAX_BYTES = 5_000_000


def _assert_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a full http(s) URL, e.g. https://example.com/article")
    host = parsed.hostname
    if host in {"localhost"} or host.endswith(".local"):
        raise ValueError("Local/private addresses are blocked for web-learn.")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host: {host}") from exc
    for info in infos:
        ip = info[4][0]
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved or addr.is_multicast:
            raise ValueError("Private/local addresses are blocked for web-learn.")


def fetch_url_to_markdown(url: str, timeout: int = 20) -> tuple[Path, str]:
    _assert_public_url(url)
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (Sift WebLearn)"}
    with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").lower()
        if ctype and "text/html" not in ctype and "text/plain" not in ctype:
            raise ValueError(f"Unsupported content type: {ctype.split(';')[0]} (expected an HTML page)")
        chunks: list[bytes] = []
        total = 0
        for chunk in r.iter_content(chunk_size=64 * 1024):
            if not chunk:
                continue
            total += len(chunk)
            if total > MAX_BYTES:
                raise ValueError("Page is too large (5 MB limit).")
            chunks.append(chunk)
    html = b"".join(chunks).decode(r.encoding or "utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "form", "aside"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    title = re.sub(r"\s+", " ", title).strip()[:200] or url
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
    """Index saved web pages into the same ChromaDB collection ingest.py uses.

    Mirrors ingest(): model-built schema per file, per-chunk category via
    classify_with_schema (fallback classify_chunk), batched upsert, and old
    chunks for the same source are deleted first (true re-learn).
    """
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION)
    total_chunks = 0
    indexed_files = 0
    for path in paths:
        source = path.relative_to(BASE_DIR).as_posix() if path.is_absolute() else str(path).replace("\\", "/")
        try:
            existing = collection.get(where={"source": source})
            old_ids = existing.get("ids", []) if existing else []
            if old_ids:
                collection.delete(ids=old_ids)
        except Exception:
            pass
        pages = read_file(path)
        if not pages:
            continue
        full_text = "\n".join(t for _, t in pages if t and t.strip())
        if not full_text.strip():
            continue
        try:
            schema = generate_schema_with_model(full_text[:3000]) or GENERIC_SCHEMA
        except Exception:
            schema = GENERIC_SCHEMA
        doc_type = str(schema.get("doc_type") or "document")
        person_name = detect_person_name(full_text) or str(schema.get("entity") or "")
        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict] = []
        chunk_no = 0
        for page_no, page_text in pages:
            for piece in chunk_text(page_text or ""):
                if not piece:
                    continue
                try:
                    category = classify_with_schema(piece, schema)
                except Exception:
                    category = classify_chunk(piece)
                ids.append(f"{source}::p{page_no}::c{chunk_no}")
                docs.append(piece)
                metas.append({
                    "source": source,
                    "page": page_no,
                    "chunk": chunk_no,
                    "name": path.name,
                    "category": category,
                    "person": person_name or "",
                    "doc_type": doc_type,
                })
                chunk_no += 1
        if not ids:
            continue
        for start in range(0, len(ids), 200):
            collection.upsert(ids=ids[start:start + 200], documents=docs[start:start + 200], metadatas=metas[start:start + 200])
        total_chunks += len(ids)
        indexed_files += 1
    return {"files": indexed_files, "chunks": total_chunks}
