"""
Retrieve relevant chunks for a question and print JSON.
Used as a separate process to free embedding memory before LLM load.
"""
from __future__ import annotations

import argparse
import json
import sys

from rag import load_collection, retrieve


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--n-results", type=int, default=4)
    args = parser.parse_args()

    collection = load_collection()
    hits = retrieve(collection, args.question, n_results=args.n_results)
    print(json.dumps({"hits": hits}, ensure_ascii=False))


if __name__ == "__main__":
    main()
