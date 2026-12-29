"""
Streamlit UI for Sift.

Run:
  py -m streamlit run app.py
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import streamlit as st

from ingest import DOCS_DIR, ingest
from rag import DEFAULT_MODEL, load_collection
from web_learn import fetch_url_to_markdown, index_paths

st.set_page_config(page_title="Sift - Ask your documents", page_icon="S", layout="wide", initial_sidebar_state="expanded")

# -----------------------------
# Styles
# -----------------------------
st.markdown(
    """
<style>
/* Hide default Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebarCollapseButton"] *, [data-testid="collapsedControl"] * {font-size: 0 !important; color: transparent !important;}
[data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"] {min-width: 2rem;}
[data-testid="stSidebarCollapseButton"] span, [data-testid="stSidebarCollapsedControl"] span {font-size: 0 !important;}
[data-testid="stSidebarCollapseButton"] span::before, [data-testid="stSidebarCollapsedControl"] span::before {content: ">"; font-size: 20px; color: #d4d4d4;}
.block-container {padding-top: 1rem; padding-bottom: 2rem; max-width: 1200px;}

.stApp {
  background: #050505;
}
section[data-testid="stSidebar"] {
  background: #0a0a0a;
  border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] .block-container {
  padding-top: 1.2rem;
}

/* Sidebar brand */
.side-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.1rem 0 1rem 0;
  margin-bottom: 0.25rem;
  border-bottom: 1px solid rgba(255,255,255,0.06);
}
.logo-mark {
  width: 38px;
  height: 38px;
  border-radius: 12px;
  background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 8px 24px rgba(59,130,246,0.22);
  color: white;
  font-size: 18px;
  font-weight: 700;
  flex: 0 0 auto;
}
.brand-name {
  font-size: 1.25rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: #fafafa;
  line-height: 1.1;
}
.brand-sub {
  font-size: 0.68rem;
  letter-spacing: 0.18em;
  text-transform: uppercase;
  color: #8a8a8a;
  margin-top: 2px;
}

/* Buttons */
button[kind="primary"] {
  background: #f5f5f5 !important;
  color: #111111 !important;
  border: 1px solid #f5f5f5 !important;
}
button[kind="primary"]:hover {
  background: #ffffff !important;
  color: #000000 !important;
  border: 1px solid #ffffff !important;
}
button[kind="tertiary"] {
  color: #d4d4d4 !important;
}

/* Chat */
.stChatMessage {
  border-radius: 14px;
}
div[data-testid="stChatInput"] {
  background: transparent !important;
  border: none !important;
}
div[data-testid="stChatInput"] > div {
  background: linear-gradient(180deg,#1a1a1a,#121212) !important;
  border: 1px solid rgba(255,255,255,0.16) !important;
  border-radius: 16px !important;
  box-shadow: 0 10px 36px rgba(0,0,0,0.45), 0 0 0 1px rgba(59,130,246,0.00);
  transition: box-shadow .18s ease, border-color .18s ease;
}
div[data-testid="stChatInput"]:focus-within > div {
  border-color: rgba(96,165,250,0.75) !important;
  box-shadow: 0 10px 36px rgba(0,0,0,0.45), 0 0 0 3px rgba(59,130,246,0.22);
}
div[data-testid="stChatInput"] textarea::placeholder { color: #9a9a9a !important; }
div[data-testid="stChatInput"] textarea {
  background: transparent !important;
  color: #f5f5f5 !important;
}
div[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background: transparent !important;
  border: none !important;
}
div[data-testid="stBottom"] {
  background: #050505 !important;
}
div[data-testid="stBottom"] > div {
  background: transparent !important;
}

/* Marquee */
.marquee-wrap {
  width: 100%;
  overflow: hidden;
  border: 1px solid rgba(255,255,255,0.07);
  background: rgba(255,255,255,0.02);
  border-radius: 999px;
  padding: 0.55rem 0;
  margin-top: 1rem;
}
.marquee {
  display: inline-block;
  white-space: nowrap;
  padding-left: 100%;
  animation: marquee 28s linear infinite;
  color: #a3a3a3;
  font-size: 0.85rem;
}
.marquee span {
  margin: 0 1.2rem;
  color: #e5e5e5;
}
@keyframes marquee {
  0% { transform: translate(0, 0); }
  100% { transform: translate(-100%, 0); }
}
.marquee-wrap:hover .marquee { animation-play-state: paused; }

/* Hero + cards (empty state) */
.hero-title {font-size:2.15rem; font-weight:750; letter-spacing:-0.02em; color:#fafafa; text-align:center; margin:0;}
.hero-sub {font-size:1rem; color:#a3a3a3; text-align:center; margin-top:.45rem;}
.hero-ai {color:#60a5fa;}
.feature-card {border:1px solid rgba(255,255,255,.09); background:linear-gradient(180deg,rgba(255,255,255,.045),rgba(255,255,255,.015)); border-radius:16px; padding:1rem 1.1rem; height:100%;}
.feature-card b {color:#fafafa;}
.feature-card p {color:#a3a3a3; font-size:.88rem; margin:.3rem 0 0;}
.status-pill {display:inline-block; padding:.18rem .6rem; border-radius:999px; font-size:.72rem; border:1px solid rgba(255,255,255,.14); color:#d4d4d4; background:rgba(255,255,255,.04);}
.status-pill.ok {border-color:rgba(74,222,128,.4); color:#86efac;}
.status-pill.warn {border-color:rgba(250,204,21,.4); color:#fde68a;}
.source-card {border:1px solid rgba(255,255,255,.09); border-left:3px solid #3b82f6; border-radius:10px; padding:.55rem .75rem; margin:.35rem 0; background:rgba(255,255,255,.025);}
.source-card .src-head {font-size:.82rem; font-weight:650; color:#e5e5e5;}
.source-card .src-snip {font-size:.8rem; color:#a3a3a3; margin-top:.2rem; line-height:1.45;}
::-webkit-scrollbar {width:10px; height:10px;}
::-webkit-scrollbar-thumb {background:#2a2a2a; border-radius:8px; border:2px solid #050505;}
::-webkit-scrollbar-track {background:transparent;}
@media (max-width:640px){ .hero-title{font-size:1.55rem;} .block-container{padding-left:.6rem;padding-right:.6rem;} }
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------
# State
# -----------------------------
CHAT_STORE = Path(__file__).resolve().parent / "db" / "chats.json"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _new_chat() -> dict:
    return {"id": uuid.uuid4().hex[:8], "title": "New chat", "messages": [], "updated": _now()}


def _touch(chat: dict) -> None:
    chat["updated"] = _now()


def _norm_chat(c: dict) -> dict:
    if not isinstance(c, dict):
        return _new_chat()
    c.setdefault("id", uuid.uuid4().hex[:8])
    if not isinstance(c.get("messages"), list):
        c["messages"] = []
    c.setdefault("title", "New chat")
    c.setdefault("updated", _now())
    return c


def _load_chats() -> list[dict]:
    if CHAT_STORE.exists():
        try:
            data = json.loads(CHAT_STORE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                chats = [_norm_chat(c) for c in data]
                if chats:
                    return chats
        except Exception:
            pass
    return [_new_chat()]


def _save_chats() -> None:
    try:
        CHAT_STORE.parent.mkdir(parents=True, exist_ok=True)
        CHAT_STORE.write_text(json.dumps(st.session_state.chats, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


if "chats" not in st.session_state:
    st.session_state.chats = _load_chats()
if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
if "settings" not in st.session_state:
    st.session_state.settings = {
        "model_path": str(DEFAULT_MODEL),
        "ctx": 2048,
        "n_results": 5,
        "max_tokens": 160,
    }
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = ""
if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""


def get_active_chat() -> dict:
    for chat in st.session_state.chats:
        if chat["id"] == st.session_state.active_chat_id:
            return chat
    st.session_state.chats.insert(0, _new_chat())
    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
    return st.session_state.chats[0]


def set_active_chat(chat_id: str) -> None:
    st.session_state.active_chat_id = chat_id


# -----------------------------
# Backend helpers
# -----------------------------
@st.cache_resource(show_spinner=False)
def get_collection():
    return load_collection()


def clear_collection_cache() -> None:
    get_collection.clear()


def _human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def discover_models() -> list[Path]:
    base = Path(__file__).resolve().parent
    found: list[Path] = []
    for root in (base / "models", base / "models" / "archive"):
        if root.exists():
            found += sorted(root.rglob("*.gguf"))
    # de-dupe while preserving order (hardlinks may duplicate names)
    seen: set[str] = set()
    out: list[Path] = []
    for p in found:
        key = str(p.resolve()).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def list_doc_files() -> list[Path]:
    DOCS_DIR.mkdir(exist_ok=True)
    return sorted(
        [p for p in DOCS_DIR.rglob("*") if p.is_file() and p.name != ".gitkeep"],
        key=lambda p: str(p.relative_to(DOCS_DIR)).lower(),
    )


def get_index_stats() -> dict:
    try:
        return {"ok": True, "chunks": load_collection().count()}
    except Exception as exc:  # noqa: BLE001 - show in UI
        return {"ok": False, "chunks": 0, "error": str(exc)}


def ask_via_subprocess_stream(question: str, model: str, ctx: int, n_results: int, max_tokens: int):
    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve().parent / "ask_once.py"),
        question,
        "--model",
        model,
        "--ctx",
        str(ctx),
        "--n-results",
        str(n_results),
        "--max-tokens",
        str(max_tokens),
        "--stream",
    ]
    err_file = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=err_file,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(Path(__file__).resolve().parent),
        bufsize=1,
    )
    assert proc.stdout is not None
    final = None
    try:
        for raw in proc.stdout:
            line = raw.strip()
            if not line or not line.startswith("{"):
                continue
            try:
                evt = json.loads(line)
            except Exception:
                continue
            if evt.get("type") == "token":
                yield evt
            elif evt.get("type") == "done":
                final = evt
        try:
            rc = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
    err_file.seek(0)
    err = err_file.read().strip()
    err_file.close()
    if final is None:
        if err:
            tail = "\n".join(err.splitlines()[-12:])
            raise RuntimeError(tail)
        raise RuntimeError("No answer received from model.")
    yield final


def get_doc_names() -> list[str]:
    return [str(p.relative_to(DOCS_DIR)) for p in list_doc_files()]


# -----------------------------
# Dialogs
# -----------------------------
@st.dialog("Settings")
def settings_dialog() -> None:
    s = st.session_state.settings
    st.caption("Tune speed vs. quality. Changes apply to your next question.")
    preset = st.segmented_control("Preset", ["Fast", "Balanced", "Quality"], default="Balanced", key="settings_preset")
    if preset == "Fast":
        s.update(ctx=1024, n_results=3, max_tokens=96)
    elif preset == "Quality":
        s.update(ctx=4096, n_results=8, max_tokens=256)
    elif preset == "Balanced":
        s.update(ctx=2048, n_results=5, max_tokens=160)

    models = discover_models()
    base = Path(__file__).resolve().parent
    labels = [str(p.relative_to(base)) if p.is_relative_to(base) else str(p) for p in models]
    current = s["model_path"]
    custom = current not in labels and current not in [str(p) for p in models]
    options = labels + (["Custom path..."] if custom or not labels else [])
    choice = st.selectbox(
        "Model (GGUF found locally)",
        options=options,
        index=options.index(current) if current in options else (len(options) - 1 if options else 0),
        help="Models are discovered under models/ and models/archive/.",
    ) if options else None
    if choice and choice != "Custom path...":
        picked = next(p for p, lab in zip(models, labels) if lab == choice)
        s["model_path"] = str(picked)
    if choice == "Custom path..." or not options:
        s["model_path"] = st.text_input("Model path (GGUF)", value=current)
    if s["model_path"] and Path(s["model_path"]).exists():
        st.success(f"Model found - {_human_size(Path(s['model_path']).stat().st_size)}")
    else:
        st.warning("Model file not found at that path. Download AZM from the GitHub release or fix the path.")
    s["ctx"] = int(st.number_input("Context size", min_value=256, max_value=32768, value=int(s["ctx"]), step=128, help="Larger = more context, slower and more RAM."))
    s["n_results"] = int(st.slider("Chunks to retrieve", min_value=1, max_value=10, value=int(s["n_results"]), help="More chunks can improve recall but may add noise."))
    s["max_tokens"] = int(st.slider("Max answer tokens", min_value=32, max_value=2048, value=int(s["max_tokens"]), step=32))


@st.dialog("Files")
def files_dialog() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    st.caption("Manage the documents Sift uses for answers.")

    files = list_doc_files()
    query = st.text_input("Filter files", placeholder="Search by name...", key="files_filter")
    if query.strip():
        files = [p for p in files if query.strip().lower() in p.name.lower()]
    if not files:
        st.info("No files yet - add files below or paste a web URL to learn from it.")
    else:
        st.caption(f"{len(files)} file(s) | {_human_size(sum(p.stat().st_size for p in files))} total (includes docs/web_knowledge/)")
        for p in files:
            rel = str(p.relative_to(DOCS_DIR))
            col1, col2 = st.columns([6, 1.2])
            with col1:
                st.markdown(f"**{html.escape(rel)}**")
                st.caption(f"{_human_size(p.stat().st_size)} | .{p.suffix.lower().lstrip('.') or 'file'}")
            with col2:
                if st.button("Remove", key=f"del_{rel}", use_container_width=True, help="Removes the file. Rebuild the index to purge its chunks."):
                    try:
                        p.unlink()
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
        st.caption("After removing files, use **Rebuild index** so deleted content is removed from answers.")

    st.divider()
    uploads = st.file_uploader(
        "Add files",
        type=["pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "markdown", "html", "htm", "json", "xml", "rtf", "png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.caption("Supports PDF, DOCX, PPTX, XLSX, CSV/TXT/MD/HTML/JSON, images (OCR), and more.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Add & learn", use_container_width=True, disabled=not uploads, type="primary"):
            status = st.status("Fetching and learning your files...", expanded=True)
            prog = st.progress(0)
            saved = 0
            for upload in uploads:
                name = Path(upload.name).name
                (DOCS_DIR / name).write_bytes(upload.getbuffer())
                saved += 1
            status.write(f"Saved {saved} file(s). Extracting and indexing...")

            def _cb(msg, pct=None):
                status.write(msg)
                if pct is not None:
                    prog.progress(min(max(float(pct), 0.0), 1.0))

            ingest(reset=False, progress_cb=_cb)
            prog.progress(1.0)
            clear_collection_cache()
            status.update(label="Files learned successfully", state="complete", expanded=False)
            st.success(f"Saved and indexed {saved} file(s).")
            st.rerun()
    with c2:
        if st.button("Rebuild index", use_container_width=True):
            status = st.status("Rebuilding index...", expanded=True)
            prog = st.progress(0)

            def _cb(msg, pct=None):
                status.write(msg)
                if pct is not None:
                    prog.progress(min(max(float(pct), 0.0), 1.0))

            ingest(reset=True, progress_cb=_cb)
            prog.progress(1.0)
            clear_collection_cache()
            status.update(label="Index rebuilt", state="complete", expanded=False)
            st.success("Index rebuilt.")

    st.divider()
    st.markdown("### Learn from web (save to knowledge base)")
    st.caption("Paste a URL. Sift will fetch it, save it locally, and index it so future questions can use it without searching again.")
    url = st.text_input("Web page URL", placeholder="https://example.com/article")
    _parsed = urlparse(url.strip()) if url.strip() else None
    _url_ok = bool(_parsed and _parsed.scheme in {"http", "https"} and _parsed.netloc)
    if url.strip() and not _url_ok:
        st.warning("Enter a full http(s) URL, e.g. https://en.wikipedia.org/wiki/Seven_Wonders_of_the_World")
    if st.button("Fetch & learn URL", use_container_width=True, disabled=not _url_ok, type="secondary"):
        try:
            status = st.status("Fetching web page...", expanded=True)
            path, title = fetch_url_to_markdown(url.strip())
            status.write(f"Saved: {path.name}")
            status.write("Indexing into knowledge base...")
            result = index_paths([path])
            clear_collection_cache()
            status.update(label="Web page learned", state="complete", expanded=False)
            st.success(f"Learned: {title} ({result.get('chunks',0)} chunks). Saved to docs/web_knowledge/")
        except Exception as e:
            st.error(f"Could not learn URL: {e}")


# -----------------------------
# Sidebar (logo + chat history)
# -----------------------------
with st.sidebar:
    st.markdown(
        """
<div class="side-brand">
  <div class="logo-mark">S</div>
  <div>
    <div class="brand-name">SIFT</div>
    <div class="brand-sub">AZM | Local RAG</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button("New chat", icon=":material/add:", use_container_width=True, type="primary"):
        chat = _new_chat()
        st.session_state.chats.insert(0, chat)
        st.session_state.active_chat_id = chat["id"]
        st.session_state.last_prompt = ""
        _save_chats()
        st.rerun()

    if st.button("Clear chat", icon=":material/delete_sweep:", use_container_width=True):
        chat = get_active_chat()
        chat["messages"] = []
        chat["title"] = "New chat"
        chat["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.last_prompt = ""
        _save_chats()
        st.rerun()

    _stats = get_index_stats()
    _model_ok = bool(st.session_state.settings.get("model_path")) and Path(st.session_state.settings["model_path"]).exists()
    _model_name = Path(st.session_state.settings.get("model_path", "No model")).name
    st.markdown(
        f"<span class='status-pill {'ok' if _model_ok else 'warn'}'>Model: {html.escape(_model_name)}</span> "
        f"<span class='status-pill {'ok' if _stats['ok'] and _stats['chunks'] else 'warn'}'>"
        f"{_stats['chunks']} chunks indexed</span>",
        unsafe_allow_html=True,
    )
    if not _model_ok:
        st.caption("Model not found - open Settings (gear icon top-right) to pick a .gguf.")
    elif not _stats["ok"]:
        st.caption(_stats.get("error", "No index yet - add files and tap Add & learn."))
    _active = get_active_chat()
    if _active.get("messages"):
        _transcript = "\n\n".join(
            f"## {_m.get('role','').title()}\n\n{_m.get('content','')}" for _m in _active["messages"]
        )
        st.download_button(
            "Export chat (.md)", data=_transcript, file_name="sift-chat.md", mime="text/markdown",
            use_container_width=True, icon=":material/download:",
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.caption("HISTORY")
    _chat_q = st.text_input("Search chats", placeholder="Filter by title...", key="chat_search", label_visibility="collapsed")
    _visible_chats = [
        c for c in st.session_state.chats
        if not _chat_q.strip() or _chat_q.strip().lower() in (c.get("title") or "").lower()
    ]
    if not _visible_chats:
        st.caption("No chats match your search.")
    for chat in list(_visible_chats):
        label = chat.get("title") or "New chat"
        if len(label) > 26:
            label = label[:26] + "..."
        _n = len(chat.get("messages") or [])
        if _n:
            label = f"{label} | {_n}"
        is_active = chat["id"] == st.session_state.active_chat_id
        c1, c2 = st.columns([5, 1])
        with c1:
            if st.button(
                label,
                key=f"chat_{chat['id']}",
                icon=":material/chat_bubble_outline:" if not is_active else ":material/chat_bubble:",
                use_container_width=True,
                type="secondary" if is_active else "tertiary",
            ):
                set_active_chat(chat["id"])
                st.rerun()
        with c2:
            if st.button(" ", key=f"delchat_{chat['id']}", icon=":material/delete_outline:", help="Delete chat", type="tertiary", use_container_width=True):
                st.session_state.chats = [c for c in st.session_state.chats if c["id"] != chat["id"]]
                if not st.session_state.chats:
                    st.session_state.chats = [_new_chat()]
                if st.session_state.active_chat_id == chat["id"]:
                    st.session_state.active_chat_id = st.session_state.chats[0]["id"]
                _save_chats()
                st.rerun()

# -----------------------------
# Main top row (icons)
# -----------------------------
active_chat = get_active_chat()

spacer, icons = st.columns([10, 1.2], vertical_alignment="center")
with spacer:
    st.markdown("<div style='height:1px'></div>", unsafe_allow_html=True)
with icons:
    i1, i2 = st.columns(2)
    with i1:
        if st.button("Files", icon=":material/folder_open:", help="Files - add, learn & web-learn", type="tertiary", use_container_width=True):
            files_dialog()
    with i2:
        if st.button("Settings", icon=":material/settings:", help="Settings - model & generation", type="tertiary", use_container_width=True):
            settings_dialog()

# -----------------------------
# Chat
# -----------------------------
SUGGESTED_PROMPTS = [
    "Summarize my documents",
    "What are the key points?",
    "List the important dates and names",
    "What does this document say?",
]

if not active_chat["messages"]:
    doc_names = get_doc_names()
    st.markdown(
        """
<div style="padding: 2.4rem 0 0.5rem 0;">
  <div class="hero-title">Ask your documents. <span class="hero-ai">Chat naturally.</span></div>
  <div class="hero-sub">Upload files - Sift indexes them locally and AZM answers from your content, with sources &amp; page numbers.</div>
  <div style="text-align:center; color:#737373; font-size:.84rem; margin-top:.35rem;">100% local | No cloud API needed | PDF, DOCX, images (OCR), web pages &amp; more</div>
</div>
""",
        unsafe_allow_html=True,
    )

    _c1, _c2, _c3 = st.columns(3)
    with _c1:
        st.markdown('<div class="feature-card"><b>Learn files</b><p>Drop PDFs, docs, spreadsheets or photos. Sift extracts text (OCR for scans) and indexes it.</p></div>', unsafe_allow_html=True)
    with _c2:
        st.markdown('<div class="feature-card"><b>Learn from web</b><p>Paste a URL in Files - Sift saves it and indexes it, so you can ask about it later offline.</p></div>', unsafe_allow_html=True)
    with _c3:
        st.markdown('<div class="feature-card"><b>Chat + RAG</b><p>Small talk works instantly. Document questions are answered only from your files, with citations.</p></div>', unsafe_allow_html=True)

    if doc_names:
        items = "".join([f"<span>{html.escape(name)}</span>" for name in doc_names])
        st.markdown(
            f"""
<div class="marquee-wrap">
  <div class="marquee"><span class="marquee-inner">{items}{items}</span></div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.info("No files yet. Tap the folder icon (top-right) to add files, or paste a web URL there to teach Sift something new.")

    st.markdown("<div style='height:.4rem'></div>", unsafe_allow_html=True)
    st.caption("Try asking:")
    _cols = st.columns(len(SUGGESTED_PROMPTS))
    for _col, _q in zip(_cols, SUGGESTED_PROMPTS):
        with _col:
            if st.button(_q, key=f"suggest_{_q}", use_container_width=True, type="secondary"):
                st.session_state.pending_prompt = _q
                st.rerun()

def _render_sources(result: dict) -> None:
    hits = result.get("hits") or []
    sources = result.get("sources") or []
    if not hits and not sources:
        return
    with st.expander(f"Sources / citations ({len(sources) or len(hits)})", expanded=False):
        if sources:
            st.markdown("**Sources used**")
            for src in sources:
                st.markdown(f"- {html.escape(str(src))}")
        if hits:
            st.markdown("**Retrieved chunks - click-proof preview of what AZM saw**")
            for i, h in enumerate(hits[:6], start=1):
                _src = html.escape(str(h.get("source", "?")))
                _page = html.escape(str(h.get("page", "?")))
                _score = h.get("score")
                _score_txt = f" | relevance {_score:.2f}" if isinstance(_score, (int, float)) else ""
                snippet = html.escape((h.get("snippet") or h.get("text") or "").strip())
                st.markdown(
                    f"<div class='source-card'><div class='src-head'>{i}. {_src} (page {_page}{html.escape(_score_txt)})</div>"
                    f"<div class='src-snip'>{snippet}</div></div>",
                    unsafe_allow_html=True,
                )


for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("ts"):
            st.caption(msg["ts"])
        if msg.get("role") == "assistant" and (msg.get("hits") or msg.get("sources")):
            _render_sources(msg)

prompt = st.chat_input("Ask something - chat normally, or ask about your files...", key="chat_input")
if not prompt and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = ""
if prompt and prompt != st.session_state.get("last_prompt", ""):
    st.session_state.last_prompt = prompt
    active_chat["messages"].append({"role": "user", "content": prompt, "ts": _now()})
    if active_chat["title"] == "New chat":
        active_chat["title"] = prompt.strip()[:42]
    _touch(active_chat)
    _save_chats()

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            get_collection()
            s = st.session_state.settings
            status = st.status("Searching documents & generating...", expanded=False)
            answer_placeholder = st.empty()
            streamed = ""
            result = None
            for evt in ask_via_subprocess_stream(
                prompt,
                s["model_path"],
                int(s["ctx"]),
                int(s["n_results"]),
                int(s["max_tokens"]),
            ):
                if evt.get("type") == "token":
                    if status:
                        status.update(label="Generating answer...", state="running")
                    streamed += evt.get("text", "")
                    answer_placeholder.markdown(streamed)
                elif evt.get("type") == "done":
                    result = evt
            if result is None:
                raise RuntimeError("No answer received from model.")
            answer_text = (result.get("answer") or streamed or "").strip()
            _sources = result.get("sources") or []
            primary_source = _sources[0] if _sources else None
            if primary_source and primary_source not in answer_text:
                answer_text = f"{answer_text} ({primary_source})"
            answer_placeholder.markdown(answer_text)
            status.update(label="Answer ready", state="complete", expanded=False)
            _render_sources(result)
            active_chat["messages"].append({
                "role": "assistant",
                "content": answer_text,
                "sources": result.get("sources", []),
                "hits": result.get("hits", []),
                "ts": _now(),
            })
            _touch(active_chat)
            _save_chats()
        except Exception as exc:
            try:
                status.update(label="Failed", state="error", expanded=False)
            except Exception:
                pass
            st.error(str(exc))
            st.info("Check that files are indexed and the model path is correct. If memory is tight, lower context/chunks/tokens in Settings.")
