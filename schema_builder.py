from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rag import DEFAULT_MODEL, load_llm

GENERIC_SCHEMA = {
    "doc_type": "document",
    "entity": "",
    "shelves": [
        {"name": "overview", "keywords": ["summary", "overview", "about", "introduction", "profile"]},
        {"name": "contact", "keywords": ["email", "phone", "address", "contact", "website", "linkedin"]},
        {"name": "details", "keywords": ["date", "name", "number", "id", "reference"]},
        {"name": "facts", "keywords": ["information", "data", "value", "amount", "total"]},
        {"name": "other", "keywords": []},
    ],
}


def _safe_json(text: str) -> dict[str, Any] | None:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    for candidate in [m.group(0), re.sub(r",\s*([}\]])", r"\1", m.group(0))]:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def normalize_schema(schema: dict[str, Any] | None, fallback_entity: str = "") -> dict[str, Any]:
    if not isinstance(schema, dict):
        schema = {}
    shelves = schema.get("shelves")
    clean = []
    if isinstance(shelves, list):
        for s in shelves:
            if isinstance(s, str):
                name = re.sub(r"[^a-z0-9 _-]", "", s.lower()).strip().replace(" ", "_")
                if name:
                    clean.append({"name": name[:40], "keywords": []})
            elif isinstance(s, dict):
                name = str(s.get("name") or "").strip().lower()
                name = re.sub(r"[^a-z0-9 _-]", "", name).strip().replace(" ", "_")
                keywords = s.get("keywords") or s.get("fields") or []
                if isinstance(keywords, str):
                    keywords = [keywords]
                kw = []
                for k in keywords if isinstance(keywords, list) else []:
                    k = str(k).strip().lower()
                    if k:
                        kw.append(k[:40])
                if name:
                    clean.append({"name": name[:40], "keywords": kw[:12]})
    seen = set()
    final = []
    for s in clean:
        if s["name"] in seen or not s["name"]:
            continue
        seen.add(s["name"])
        final.append(s)
    if not final:
        final = [dict(x) for x in GENERIC_SCHEMA["shelves"]]
    if not any(s["name"] == "other" for s in final):
        final.append({"name": "other", "keywords": []})
    return {
        "doc_type": str(schema.get("doc_type") or "document").strip().lower()[:40] or "document",
        "entity": str(schema.get("entity") or schema.get("person") or schema.get("subject") or fallback_entity or "").strip()[:80],
        "shelves": final[:10],
    }


def _heuristic_schema(sample_text: str) -> dict[str, Any]:
    text = (sample_text or "")
    lower = text.lower()
    entity = ""
    for ln in [l.strip() for l in text.splitlines() if l.strip()][:8]:
        if re.search(r"\d|@|http|www", ln.lower()):
            continue
        if any(x in ln.lower() for x in ["resume", "curriculum", "summary", "profile", "report", "invoice"]):
            continue
        words = ln.split()
        if 2 <= len(words) <= 5 and all(re.match(r"^[A-Za-z][A-Za-z'.-]*$", w) for w in words):
            if not (ln.isupper() and len(words) > 3):
                entity = ln.strip()
                break

    doc_type = "document"
    if any(w in lower for w in ["resume", "curriculum vitae", "education", "skills", "experience", "projects"]):
        doc_type = "resume"
    elif any(w in lower for w in ["invoice", "bill to", "subtotal", "tax", "total amount"]):
        doc_type = "invoice"
    elif any(w in lower for w in ["patient", "diagnosis", "prescription", "dosage", "lab result", "doctor"]):
        doc_type = "medical_report"
    elif any(w in lower for w in ["course", "module", "lesson", "syllabus", "trading", "academy"]):
        doc_type = "course_document"

    shelves = []
    def add(name, keywords):
        if not any(s["name"] == name for s in shelves):
            shelves.append({"name": name, "keywords": keywords})

    heading_map = [
        ("contact", ["contact", "email", "phone", "address", "linkedin", "github"]),
        ("summary", ["summary", "objective", "about", "profile"]),
        ("education", ["education", "academic", "university", "college", "degree", "school", "qualification", "training"]),
        ("experience", ["experience", "employment", "intern", "work history", "professional experience"]),
        ("skills", ["skills", "technical skills", "technologies", "tools", "languages"]),
        ("projects", ["projects", "project"]),
        ("certifications", ["certification", "certifications", "certificates", "license"]),
        ("languages", ["language skills", "languages", "mother tongue"]),
        ("modules", ["module", "modules", "lesson", "lessons", "curriculum"]),
        ("pricing", ["price", "fee", "cost", "payment", "plan"]),
        ("medicines", ["medicine", "medication", "drug", "dosage", "prescription"]),
        ("diagnosis", ["diagnosis", "symptom", "treatment", "lab", "result"]),
        ("items", ["item", "quantity", "rate", "amount", "subtotal", "total"]),
    ]
    for name, kws in heading_map:
        hits = sum(1 for kw in kws if kw in lower)
        if hits >= 1:
            add(name, kws)

    if not shelves:
        shelves = [dict(x) for x in GENERIC_SCHEMA["shelves"]]
    add("other", [])
    return {"doc_type": doc_type, "entity": entity, "shelves": shelves[:10]}


_LLM = None
_LLM_PATH = None

def _get_llm(model_path: Path):
    global _LLM, _LLM_PATH
    if _LLM is None or _LLM_PATH != str(model_path):
        _LLM = load_llm(model_path, n_ctx=1024)
        _LLM_PATH = str(model_path)
    return _LLM


def generate_schema_with_model(sample_text: str, model_path: Path | None = None) -> dict[str, Any]:
    model_path = Path(model_path) if model_path else DEFAULT_MODEL
    sample = (sample_text or "").strip()[:2200]
    if not sample:
        return GENERIC_SCHEMA

    prompt = (
        "Analyze the document and return ONLY JSON (no markdown).\n"
        "Create shelves/categories for THIS specific document type.\n"
        "Format: {\"doc_type\":\"...\",\"entity\":\"main person/company name if any\",\"shelves\":[{\"name\":\"short_name\",\"keywords\":[\"k1\",\"k2\"]}]}\n"
        "Rules: 4-8 shelves, specific to this document.\n\n"
        f"DOCUMENT:\n{sample}\n\nJSON:"
    )
    for attempt in range(2):
        try:
            llm = _get_llm(model_path)
            out = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": "Return only valid JSON."},
                    {"role": "user", "content": prompt if attempt == 0 else prompt + "\nRemember: JSON only."},
                ],
                max_tokens=260,
                temperature=0.1,
            )
            text = (out["choices"][0]["message"]["content"] or "").strip()
            parsed = _safe_json(text)
            if parsed and parsed.get("shelves"):
                heur = _heuristic_schema(sample)
                model_schema = normalize_schema(parsed, fallback_entity=heur.get("entity", ""))
                names = {s["name"] for s in model_schema["shelves"]}
                for hs in heur.get("shelves", []):
                    if hs["name"] not in names and len(model_schema["shelves"]) < 10:
                        model_schema["shelves"].append(hs)
                        names.add(hs["name"])
                if not model_schema.get("entity"):
                    model_schema["entity"] = heur.get("entity", "")
                if model_schema.get("doc_type") in ("", "document") and heur.get("doc_type") not in ("", "document"):
                    model_schema["doc_type"] = heur["doc_type"]
                return normalize_schema(model_schema, fallback_entity=heur.get("entity", ""))
        except Exception:
            continue

    return normalize_schema(_heuristic_schema(sample))


def classify_with_schema(text: str, schema: dict[str, Any]) -> str:
    t = (text or "").lower()
    best_name = "other"
    best_score = 0
    for shelf in (schema or {}).get("shelves", []):
        name = str(shelf.get("name") or "other")
        keywords = shelf.get("keywords") or []
        score = 0
        for part in name.replace("_", " ").split():
            if part and part in t:
                score += 1
        for kw in keywords:
            kw = str(kw).lower().strip()
            if not kw:
                continue
            if kw in t:
                score += 2 if len(kw) > 3 else 1
        if score > best_score:
            best_score = score
            best_name = name
    if best_score > 0:
        return best_name
    return "other" if any(s.get("name") == "other" for s in (schema or {}).get("shelves", [])) else "general"
