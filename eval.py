"""
Simple evaluation runner for Sift.

Usage:
  py eval.py --csv tests.csv
CSV columns: question,expected_answer
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from rag import DEFAULT_MODEL, load_collection, load_llm, retrieve, unique_sources, build_messages


def normalize(s: str) -> str:
    return " ".join((s or "").lower().strip().split())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="tests.csv")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--ctx", type=int, default=512)
    parser.add_argument("--n-results", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    collection = load_collection()
    llm = load_llm(Path(args.model), n_ctx=args.ctx)

    rows = list(csv.DictReader(Path(args.csv).open(encoding="utf-8-sig", newline="")))
    total = 0
    passed = 0
    for row in rows:
        q = (row.get("question") or "").strip()
        expected = (row.get("expected_answer") or "").strip()
        if not q:
            continue
        total += 1
        hits = retrieve(collection, q, n_results=args.n_results)
        messages = build_messages(q, hits)
        out = llm.create_chat_completion(messages=messages, max_tokens=args.max_tokens, temperature=0.1)
        ans = (out["choices"][0]["message"]["content"] or "").strip()
        ok = normalize(expected) in normalize(ans) if expected else False
        if ok:
            passed += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {q}")
        print(f"  expected: {expected}")
        print(f"  got:      {ans}")
        print(f"  sources:  {unique_sources(hits)}")
    print(f"\nScore: {passed}/{total}")


if __name__ == "__main__":
    main()
