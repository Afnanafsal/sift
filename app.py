"""
Streamlit UI for Sift.

Run:
  py -m streamlit run app.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import uuid
from pathlib import Path

import streamlit as st

from ingest import DOCS_DIR, ingest
from rag import DEFAULT_MODEL, load_collection
from web_learn import fetch_url_to_markdown, index_paths

st.set_page_config(page_title="Sift - AZM 3B", page_icon="S", layout="wide")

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
[data-testid="stSidebarCollapseButton"] span::before, [data-testid="stSidebarCollapsedControl"] span::before {content: "‹"; font-size: 20px; color: #d4d4d4;}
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
  background: #141414 !important;
  border: 1px solid rgba(255,255,255,0.08) !important;
  border-radius: 14px !important;
}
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
</style>
""",
    unsafe_allow_html=True,
)

# -----------------------------
# State
# -----------------------------
CHAT_STORE = Path(__file__).resolve().parent / "db" / "chats.json"


def _new_chat() -> dict:
    return {"id": uuid.uuid4().hex[:8], "title": "New chat", "messages": []}


def _load_chats() -> list[dict]:
    if CHAT_STORE.exists():
        try:
            data = json.loads(CHAT_STORE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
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


def ask_via_subprocess(question: str, model: str, ctx: int, n_results: int, max_tokens: int) -> dict:
    cmd = [
        sys.executable,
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
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(Path(__file__).resolve().parent),
        timeout=300,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "Unknown error").strip()
        lines = err.splitlines()
        tail = "\n".join(lines[-12:]) if len(lines) > 12 else err
        raise RuntimeError(tail)

    out = (proc.stdout or "").strip()
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"Could not parse model output:\n{out[-500:]}")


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
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(Path(__file__).resolve().parent),
        bufsize=1,
    )
    assert proc.stdout is not None
    final = None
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
    rc = proc.wait(timeout=300)
    err = (proc.stderr.read() if proc.stderr else "").strip()
    if rc != 0 and not final:
        tail = "\n".join(err.splitlines()[-12:]) if err else "Unknown error"
        raise RuntimeError(tail)
    if final is None:
        # fallback: try parse last JSON line from err? no; raise
        if err:
            tail = "\n".join(err.splitlines()[-12:])
            raise RuntimeError(tail)
        raise RuntimeError("No answer received from model.")
    yield final


def get_doc_names() -> list[str]:
    DOCS_DIR.mkdir(exist_ok=True)
    return sorted([p.name for p in DOCS_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"])


# -----------------------------
# Dialogs
# -----------------------------
@st.dialog("Settings")
def settings_dialog() -> None:
    s = st.session_state.settings
    s["model_path"] = st.text_input("Model path (GGUF)", value=s["model_path"])
    s["ctx"] = int(st.number_input("Context size", min_value=256, max_value=32768, value=int(s["ctx"]), step=128))
    s["n_results"] = int(st.slider("Chunks to retrieve", min_value=1, max_value=10, value=int(s["n_results"])))
    s["max_tokens"] = int(st.slider("Max answer tokens", min_value=32, max_value=2048, value=int(s["max_tokens"]), step=32))
    st.caption("Recommended: 2048 context / 5 chunks / 160 tokens. Lower these if your machine is slow.")


@st.dialog("Files")
def files_dialog() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    st.caption("Manage the documents Sift uses for answers.")

    files = sorted([p for p in DOCS_DIR.iterdir() if p.is_file() and p.name != ".gitkeep"])
    if not files:
        st.info("No files yet.")
    else:
        for p in files:
            col1, col2 = st.columns([6, 1.2])
            with col1:
                st.markdown(f"**{p.name}**")
                st.caption(f"{p.stat().st_size / 1024:.1f} KB")
            with col2:
                if st.button("Remove", key=f"del_{p.name}", use_container_width=True):
                    try:
                        p.unlink()
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))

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
    if st.button("Fetch & learn URL", use_container_width=True, disabled=not url.strip(), type="secondary"):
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
    <div class="brand-sub">AZM 3B ? Local RAG</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    if st.button("New chat", icon=":material/add:", use_container_width=True, type="primary"):
        chat = _new_chat()
        st.session_state.chats.insert(0, chat)
        st.session_state.active_chat_id = chat["id"]
        _save_chats()
        st.rerun()

    if st.button("Clear chat", icon=":material/delete_sweep:", use_container_width=True):
        chat = get_active_chat()
        chat["messages"] = []
        chat["title"] = "New chat"
        chat["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_chats()
        st.rerun()

    try:
        total = load_collection().count()
        st.caption(f"Indexed chunks: {total}")
    except Exception:
        pass

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.caption("HISTORY")
    for chat in list(st.session_state.chats):
        label = chat["title"] or "New chat"
        if len(label) > 26:
            label = label[:26] + "..."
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
        if st.button("??", help="Files", type="tertiary", use_container_width=True):
            files_dialog()
    with i2:
        if st.button("??", help="Settings", type="tertiary", use_container_width=True):
            settings_dialog()

# -----------------------------
# Chat
# -----------------------------
if not active_chat["messages"]:
    doc_names = get_doc_names()
    st.markdown(
        """
<div style="padding: 3.2rem 0 0.5rem 0; text-align:center;">
  <div style="font-size:1.6rem; color:#f5f5f5; font-weight:650; margin-bottom:0.5rem;">Ask your documents.</div>
  <div style="font-size:0.96rem; color:#a3a3a3; margin-bottom:0.35rem;">You can ask any question from the files in your folder.</div>
  <div style="font-size:0.84rem; color:#737373;">Answers are based on your uploaded files.</div>
</div>
""",
        unsafe_allow_html=True,
    )

    if doc_names:
        items = "".join([f"<span>{name}</span>" for name in doc_names])
        # duplicate for smooth loop
        st.markdown(
            f"""
<div class="marquee-wrap">
  <div class="marquee">{items}{items}</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            "<div style='text-align:center; color:#737373; margin-top:1rem;'>No files yet. Use the folder icon to add files.</div>",
            unsafe_allow_html=True,
        )

def _render_sources(result: dict) -> None:
    hits = result.get("hits") or []
    sources = result.get("sources") or []
    if not hits and not sources:
        return
    with st.expander("Sources / citations", expanded=False):
        if sources:
            st.markdown("**Sources used**")
            for src in sources:
                st.markdown(f"- {src}")
        if hits:
            st.markdown("**Retrieved chunks (preview)**")
            for i, h in enumerate(hits[:6], start=1):
                label = f"{i}. {h.get('source','?')} (page {h.get('page','?')})"
                st.markdown(f"**{label}**")
                snippet = (h.get("snippet") or h.get("text") or "").strip()
                if snippet:
                    st.caption(snippet)


for msg in active_chat["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("role") == "assistant" and (msg.get("hits") or msg.get("sources")):
            _render_sources(msg)

prompt = st.chat_input("Ask something about your files...")
if prompt:
    active_chat["messages"].append({"role": "user", "content": prompt})
    if active_chat["title"] == "New chat":
        active_chat["title"] = prompt.strip()[:42]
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
                    answer_placeholder.markdown(streamed + "▌")
                elif evt.get("type") == "done":
                    result = evt
            if result is None:
                raise RuntimeError("No answer received from model.")
            answer_text = (result.get("answer") or streamed or "").strip()
            primary_source = result["sources"][0] if result.get("sources") else None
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
            })
            _save_chats()
        except Exception as exc:
            try:
                status.update(label="Failed", state="error", expanded=False)
            except Exception:
                pass
            st.error(str(exc))
            st.info("Check that files are indexed and the model path is correct. If memory is tight, lower context/chunks/tokens in Settings.")
