"""
evals/find_chunks.py — QanoonDaan
Look up chunks in vector_store/chunks_manifest.jsonl (written by ingest.py).
Use it while building golden datasets (Step 3) to find the exact statutory
text / pages that answer a question — no model loading, instant.

Usage (from the repo root):
    python -m evals.find_chunks --section 379 --source penal
    python -m evals.find_chunks --text "dishonestly" --source penal --limit 5
    python -m evals.find_chunks --id pakistan_penal_code-00412 --full
    python -m evals.find_chunks --stats
"""
import argparse
import json
import os
from collections import Counter

from config import CHUNKS_STORE

MANIFEST = os.path.join(os.path.dirname(CHUNKS_STORE), "chunks_manifest.jsonl")


def load_manifest() -> list[dict]:
    if not os.path.exists(MANIFEST):
        raise SystemExit(f"❌ {MANIFEST} not found — run `python ingest.py` first.")
    with open(MANIFEST, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _pages(c: dict) -> str:
    if not c.get("page_start"):
        return "p.?"
    if c.get("page_end") and c["page_end"] != c["page_start"]:
        return f"p.{c['page_start']}-{c['page_end']}"
    return f"p.{c['page_start']}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the chunk manifest.")
    ap.add_argument("--section", help="section number the chunk mentions, e.g. 379")
    ap.add_argument("--text", help="case-insensitive substring in the chunk text")
    ap.add_argument("--source", help="substring of the PDF filename, e.g. penal")
    ap.add_argument("--id", dest="chunk_id", help="exact chunk_id")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--full", action="store_true", help="print full chunk text")
    ap.add_argument("--stats", action="store_true", help="chunk counts per PDF")
    args = ap.parse_args()

    chunks = load_manifest()

    if args.stats:
        counts = Counter(c["source"] for c in chunks)
        print(f"Total chunks: {len(chunks)}")
        for src, n in sorted(counts.items()):
            print(f"  {src:<40} {n}")
        return

    hits = chunks
    if args.chunk_id:
        hits = [c for c in hits if c["chunk_id"] == args.chunk_id]
    if args.source:
        hits = [c for c in hits if args.source.lower() in c["source"].lower()]
    if args.section:
        hits = [c for c in hits if args.section.lstrip("0") in c.get("section_mentions", [])]
    if args.text:
        hits = [c for c in hits if args.text.lower() in c["text"].lower()]

    print(f"{len(hits)} match(es); showing {min(len(hits), args.limit)}\n")
    for c in hits[: args.limit]:
        print(f"{c['chunk_id']}  {c['source']} {_pages(c)}  sections={c.get('section_mentions')}")
        body = c["text"] if args.full else c["text"][:200].replace("\n", " ") + "..."
        print(f"   {body}\n")


if __name__ == "__main__":
    main()
