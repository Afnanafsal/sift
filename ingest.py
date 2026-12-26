"""
Read files from docs/, split into chunks, and store embeddings in ChromaDB.

Run:
  py ingest.py           # index new files
  py ingest.py --reset   # rebuild the whole index
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import chromadb
from docx import Document
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "db"
COLLECTION = "docs"
CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".xml", ".yaml", ".yml",
    ".log", ".ini", ".cfg", ".conf", ".py", ".js", ".ts", ".tsx", ".jsx", ".java",
    ".c", ".cpp", ".h", ".cs", ".go", ".rs", ".php", ".rb", ".sql", ".html", ".htm", ".rtf",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".xlsx", ".xls"} | TEXT_EXTENSIONS | IMAGE_EXTENSIONS


def _is_table_like(line: str) -> bool:
    s = (line or "").strip()
    if not s:
        return False
    if "|" in s:
        return s.count("|") >= 2 or len(s) < 180
    if "\t" in s:
        return True
    # key/value or colon table rows
    if ":" in s and len(s) <= 140:
        return True
    # many numbers/short tokens (common in table rows)
    if len(re.findall(r"\b\d+(?:[./-]\d+)?\b", s)) >= 3 and len(s) <= 180:
        return True
    return False


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/line/table boundaries."""
    raw = (text or "").strip()
    if not raw:
        return []

    # Split into blocks first; keep table-like line groups together.
    blocks: list[str] = []
    for para in re.split(r"\n\s*\n+", raw):
        para = para.strip()
        if not para:
            continue
        lines = [" ".join(line.split()) for line in para.splitlines() if line.strip()]
        if not lines:
            continue

        # Group consecutive table-like lines into one block.
        grouped: list[str] = []
        buf_lines: list[str] = []
        buf_is_table = False
        for line in lines:
            is_tbl = _is_table_like(line)
            if not buf_lines:
                buf_lines = [line]
                buf_is_table = is_tbl
                continue
            if is_tbl == buf_is_table:
                buf_lines.append(line)
            else:
                grouped.append("\n".join(buf_lines))
                buf_lines = [line]
                buf_is_table = is_tbl
        if buf_lines:
            grouped.append("\n".join(buf_lines))

        for block in grouped:
            block = block.strip()
            if not block:
                continue
            if len(block) <= size:
                blocks.append(block)
            else:
                # For table blocks, split by lines; for prose, split by sentence-ish boundaries.
                block_lines = [ln for ln in block.splitlines() if ln.strip()]
                mostly_table = sum(1 for ln in block_lines if _is_table_like(ln)) >= max(1, len(block_lines) // 2)
                if mostly_table:
                    parts = block_lines
                else:
                    parts = re.split(r"(?<=[.!?])\s+|\n+", block)
                buf = ""
                for part in parts:
                    part = part.strip()
                    if not part:
                        continue
                    joiner = "\n" if mostly_table else " "
                    candidate = part if not buf else f"{buf}{joiner}{part}"
                    if len(candidate) <= size:
                        buf = candidate
                    else:
                        if buf:
                            blocks.append(buf)
                        # if a single row/part is too big, hard-split later
                        buf = part
                if buf:
                    blocks.append(buf)

    chunks: list[str] = []
    current = ""
    for block in blocks:
        if not current:
            current = block
            continue
        if len(current) + 2 + len(block) <= size:
            current = f"{current}\n{block}"
        else:
            chunks.append(current.strip())
            # overlap by tail chars/lines for context continuity
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n{block}".strip() if tail else block
    if current.strip():
        chunks.append(current.strip())

    # final safety split for any oversized chunk
    final: list[str] = []
    for c in chunks:
        if len(c) <= size:
            final.append(c)
        else:
            step = max(1, size - overlap)
            for start in range(0, len(c), step):
                piece = c[start:start + size].strip()
                if piece:
                    final.append(piece)
                if start + size >= len(c):
                    break
    return final


def _ocr_image_bytes(image_bytes: bytes) -> str:
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return ""
    try:
        ocr = RapidOCR()
        result, _ = ocr(image_bytes)
        if not result:
            return ""
        lines = []
        for item in result:
            if len(item) >= 2 and item[1]:
                lines.append(str(item[1]))
        return "\n".join(lines).strip()
    except Exception:
        return ""


def _extract_pdf_page_text(page) -> str:
    parts: list[str] = []

    # Try table extraction first (helps structured PDFs/CVs).
    try:
        tables = page.find_tables()
        if tables and tables.tables:
            for table in tables.tables:
                rows = table.extract() or []
                for row in rows:
                    cells = [(" ".join(str(c).split())).strip() for c in row if c and str(c).strip()]
                    if not cells:
                        continue
                    if len(cells) == 2:
                        parts.append(f"{cells[0]}: {cells[1]}")
                    parts.append(" | ".join(cells))
    except Exception:
        pass

    # Block-based text extraction preserves layout better than plain get_text.
    try:
        blocks = page.get_text("blocks") or []
        blocks = sorted(blocks, key=lambda b: (round(b[1], 1), round(b[0], 1)))
        for b in blocks:
            txt = (b[4] or "").strip()
            if not txt:
                continue
            # normalize whitespace but keep line breaks
            lines = [" ".join(line.split()) for line in txt.splitlines()]
            lines = [ln for ln in lines if ln]
            if lines:
                parts.append("\n".join(lines))
    except Exception:
        pass

    if not parts:
        parts.append((page.get_text("text") or "").strip())

    # Deduplicate while preserving order
    seen = set()
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        key = " ".join(p.split())
        if key in seen:
            continue
        seen.add(key)
        out.append(p)
    return "\n".join(out).strip()


def read_pdf(path: Path) -> list[tuple[int, str]]:
    # Prefer PyMuPDF for better extraction; fallback to pypdf.
    pages: list[tuple[int, str]] = []
    try:
        import pymupdf as fitz

        doc = fitz.open(str(path))
        for i, page in enumerate(doc, start=1):
            text = _extract_pdf_page_text(page)
            if not text:
                # OCR fallback for scanned pages
                try:
                    pix = page.get_pixmap(dpi=180)
                    text = _ocr_image_bytes(pix.tobytes("png")).strip()
                except Exception:
                    text = ""
            if text:
                pages.append((i, text))
        doc.close()
        if pages:
            return pages
    except Exception:
        pass

    # Fallback: pypdf
    try:
        reader = PdfReader(str(path))
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((i, text))
    except Exception:
        pass
    return pages


def read_docx(path: Path) -> list[tuple[int, str]]:
    doc = Document(str(path))
    text = "\n".join(p.text for p in doc.paragraphs).strip()
    return [(1, text)] if text else []


def read_text_file(path: Path) -> list[tuple[int, str]]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lower()
    if ext in {".html", ".htm"}:
        try:
            from bs4 import BeautifulSoup  # type: ignore
            soup = BeautifulSoup(raw, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            raw = soup.get_text("\n")
        except Exception:
            raw = re.sub(r"<[^>]+>", " ", raw)
    if ext == ".rtf":
        raw = re.sub(r"\\'[0-9a-fA-F]{2}|\\[a-z]+-?\d* ?|[{}]", " ", raw)
    raw = raw.replace("\r", "")
    raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
    return [(1, raw)] if raw else []


def read_image(path: Path) -> list[tuple[int, str]]:
    try:
        text = _ocr_image_bytes(path.read_bytes()).strip()
    except Exception:
        text = ""
    return [(1, text)] if text else []


def read_pptx(path: Path) -> list[tuple[int, str]]:
    try:
        from pptx import Presentation  # type: ignore
    except Exception as e:
        raise RuntimeError("PPTX support requires python-pptx: pip install python-pptx") from e
    prs = Presentation(str(path))
    pages: list[tuple[int, str]] = []
    for i, slide in enumerate(prs.slides, start=1):
        parts = []
        for shape in slide.shapes:
            try:
                if hasattr(shape, "text") and shape.text:
                    parts.append(shape.text.strip())
                if getattr(shape, "has_table", False):
                    tbl = shape.table
                    for row in tbl.rows:
                        cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                        if cells:
                            parts.append(" | ".join(cells))
            except Exception:
                continue
        txt = "\n".join([p for p in parts if p]).strip()
        if txt:
            pages.append((i, txt))
    return pages


def read_xlsx(path: Path) -> list[tuple[int, str]]:
    try:
        from openpyxl import load_workbook  # type: ignore
    except Exception as e:
        raise RuntimeError("XLSX support requires openpyxl: pip install openpyxl") from e
    wb = load_workbook(str(path), data_only=True)
    pages: list[tuple[int, str]] = []
    for i, name in enumerate(wb.sheetnames, start=1):
        ws = wb[name]
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            pages.append((i, f"Sheet: {name}\n" + "\n".join(rows)))
    return pages


def read_csv_file(path: Path) -> list[tuple[int, str]]:
    import csv
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            cells = [c.strip() for c in row if c and c.strip()]
            if cells:
                rows.append(" | ".join(cells))
    return [(1, "\n".join(rows))] if rows else []


def read_file(path: Path) -> list[tuple[int, str]]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pptx":
        return read_pptx(path)
    if ext in {".xlsx", ".xls"}:
        return read_xlsx(path)
    if ext == ".csv":
        return read_csv_file(path)
    if ext in TEXT_EXTENSIONS:
        return read_text_file(path)
    if ext in IMAGE_EXTENSIONS:
        return read_image(path)
    # best-effort: try as text
    try:
        return read_text_file(path)
    except Exception:
        return []


from schema_builder import generate_schema_with_model, classify_with_schema, GENERIC_SCHEMA

def classify_chunk(text: str) -> str:
    """Fallback general classifier (used when no schema)."""
    t = (text or "").lower()
    rules = [
        ("contact", ["email", "phone", "mobile", "address", "linkedin", "github", "contact", "@", "www.", "http"]),
        ("education", ["education", "university", "college", "degree", "bachelor", "master", "b.sc", "btech", "cgpa", "gpa", "grade", "school", "training", "coursework"]),
        ("experience", ["experience", "intern", "worked", "company", "role", "responsibilities", "developed", "managed", "employment"]),
        ("skills", ["skills", "technologies", "tools", "languages", "framework", "react", "python", "javascript", "sql", "node"]),
        ("projects", ["project", "built", "developed a", "application", "platform", "system"]),
        ("certifications", ["certification", "certificate", "certified", "in progress", "license"]),
        ("summary", ["summary", "objective", "about me", "profile"]),
    ]
    scores = {name: 0 for name, _ in rules}
    for name, keywords in rules:
        for kw in keywords:
            if kw in t:
                scores[name] += 1
    best = max(scores, key=lambda k: scores[k])
    if scores[best] <= 0:
        return "general"
    return best


def detect_person_name(text: str) -> str:
    """Best-effort name guess from top of a resume/CV text."""
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    for ln in lines[:8]:
        low = ln.lower()
        if any(x in low for x in ["curriculum vitae", "resume", "email", "@", "phone", "address", "profile", "summary", "skills"]):
            continue
        if re.search(r"\d", ln):
            continue
        words = [w for w in re.split(r"\s+", ln) if w]
        if 2 <= len(words) <= 5 and all(re.match(r"^[A-Za-z][A-Za-z'.-]*$", w) for w in words):
            if ln.isupper() and len(words) > 3:
                continue
            return ln.strip()
    return ""


def save_shelf_index(doc_shelves: dict) -> None:
    shelves_path = DB_DIR / "shelves.json"
    try:
        import json
        shelves_path.write_text(json.dumps(doc_shelves, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def file_already_indexed(collection, source: str) -> bool:
    existing = collection.get(where={"source": source}, limit=1)
    return bool(existing.get("ids"))


def ingest(reset: bool = False, progress_cb=None) -> dict[str, int]:
    if reset and DB_DIR.exists():
        if progress_cb: progress_cb("Clearing old index...", 0.05)
        shutil.rmtree(DB_DIR)
        print("Index cleared.")

    DOCS_DIR.mkdir(exist_ok=True)
    DB_DIR.mkdir(exist_ok=True)

    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(name=COLLECTION)

    files = [
        p
        for p in sorted(DOCS_DIR.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        print(f"No supported files found in {DOCS_DIR}")
        print("Supported: PDF, DOCX, PPTX, XLSX/XLS, TXT/MD/CSV/JSON/HTML/RTF/code files, and images (PNG/JPG/WEBP/TIFF/BMP) with OCR.")
        return {"added": 0, "skipped": 0, "total": collection.count()}

    added = 0
    skipped = 0
    failed = 0

    # load existing shelf index
    shelves_path = DB_DIR / "shelves.json"
    doc_shelves = {}
    if shelves_path.exists():
        try:
            import json
            doc_shelves = json.loads(shelves_path.read_text(encoding="utf-8"))
        except Exception:
            doc_shelves = {}

    total_files = len(files)
    for idx, path in enumerate(files, start=1):
        source = path.relative_to(BASE_DIR).as_posix()
        if file_already_indexed(collection, source):
            skipped += 1
            if progress_cb: progress_cb(f"Skipping (already indexed): {path.name}", idx / max(total_files,1))
            continue
        if progress_cb: progress_cb(f"Reading {path.name} ({idx}/{total_files})...", (idx - 0.7) / max(total_files,1))

        try:
            pages = read_file(path)
        except Exception as exc:
            failed += 1
            print(f"Skipped {source}: {exc}")
            continue

        ids: list[str] = []
        docs: list[str] = []
        metas: list[dict[str, str | int]] = []
        chunk_no = 0
        shelf_counts: dict[str, int] = {}
        full_text = "\n".join(t for _, t in pages)
        person_name = detect_person_name(full_text)

        # Model builds a schema/shelves for this specific file.
        if progress_cb: progress_cb(f"Building schema for {path.name}...", (idx - 0.45) / max(total_files,1))
        try:
            schema = generate_schema_with_model(full_text[:3000])
        except Exception:
            schema = GENERIC_SCHEMA
        if not schema:
            schema = GENERIC_SCHEMA
        doc_type = str(schema.get("doc_type") or "document")
        if not person_name:
            person_name = str(schema.get("entity") or "")

        for page_no, page_text in pages:
            for piece in chunk_text(page_text):
                try:
                    category = classify_with_schema(piece, schema)
                except Exception:
                    category = classify_chunk(piece)
                shelf_counts[category] = shelf_counts.get(category, 0) + 1
                ids.append(f"{source}::p{page_no}::c{chunk_no}")
                docs.append(piece)
                metas.append(
                    {
                        "source": source,
                        "page": page_no,
                        "chunk": chunk_no,
                        "name": path.name,
                        "category": category,
                        "person": person_name or "",
                        "doc_type": doc_type,
                    }
                )
                chunk_no += 1

        if not ids:
            print(f"No readable text in {source} (OCR may be needed or file is empty).")
            continue

        # Upsert in batches to avoid large requests.
        if progress_cb: progress_cb(f"Indexing {path.name} ({len(ids)} chunks)...", (idx - 0.15) / max(total_files,1))
        for start in range(0, len(ids), 200):
            end = start + 200
            collection.upsert(
                ids=ids[start:end],
                documents=docs[start:end],
                metadatas=metas[start:end],
            )

        doc_shelves[source] = {
            "name": path.name,
            "person": person_name or "",
            "doc_type": doc_type,
            "schema": schema,
            "chunks": len(ids),
            "shelves": shelf_counts,
        }
        save_shelf_index(doc_shelves)

        added += 1
        if progress_cb: progress_cb(f"Done: {path.name}", idx / max(total_files,1))
        print(f"Added {source} ({len(ids)} chunks) type={doc_type} shelves={shelf_counts}")

    total = collection.count()
    print(
        f"Done. Added: {added}, already indexed: {skipped}, "
        f"failed: {failed}, total chunks: {total}"
    )
    return {"added": added, "skipped": skipped, "failed": failed, "total": total}


def main() -> None:
    parser = argparse.ArgumentParser(description="Index files from docs/ into ChromaDB.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete the existing index and rebuild it.",
    )
    args = parser.parse_args()
    ingest(reset=args.reset)


if __name__ == "__main__":
    main()
