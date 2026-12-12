"""
evals/debug_answer.py — QanoonDaan
Run ONE question through the pipeline in debug mode and see everything an
eval needs: classification, retrieved + final contexts (chunk IDs, pages,
scores), outcome, per-stage latency and token usage.

Usage (from the repo root, GROQ_API_KEY set):
    python -m evals.debug_answer "What is Section 379 of the PPC?"
    python -m evals.debug_answer "chor ki saza kia hai" --json        # full raw JSON
    python -m evals.debug_answer "and what about fines?" --history history.json
        (history.json = [{"role": "user", "content": "..."}, {"role": "assistant", ...}])
"""
import argparse
import json

from chatbot import get_legal_answer


def _pages(c: dict) -> str:
    if not c.get("page_start"):
        return "p.?"
    if c.get("page_end") and c["page_end"] != c["page_start"]:
        return f"p.{c['page_start']}-{c['page_end']}"
    return f"p.{c['page_start']}"


def _print_chunks(title: str, chunks: list[dict]) -> None:
    print(f"\n{title} ({len(chunks)})")
    for i, c in enumerate(chunks, 1):
        bd = c.get("score_breakdown", {})
        print(f"  {i}. {c.get('chunk_id')}  {c['source']} {_pages(c)}  "
              f"score={c.get('score')}  vec={bd.get('vector')} bm25={bd.get('bm25')} boost={bd.get('section_boost')}")
        print(f"     {c['text'][:110].replace(chr(10), ' ')}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one question in debug mode.")
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full raw result as JSON")
    parser.add_argument("--history", help="path to a JSON file with prior chat turns")
    args = parser.parse_args()

    history = []
    if args.history:
        with open(args.history, encoding="utf-8") as f:
            history = json.load(f)

    result = get_legal_answer(args.question, history=history, debug=True)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    d = result["debug"]
    print("\n" + "=" * 70)
    print(f"Question : {d['question']}")
    print(f"Language : {d['language']}   Outcome: {d['outcome']}")
    print(f"Classify : {d['classification']}")
    print(f"Retrieval: query={d['retrieval_query']!r}  top_k={d['top_k']}")
    _print_chunks("Retrieved (first pass)", d["retrieved"])
    if d["retry"]:
        print(f"\nRetry query: {d['retry']['query']!r} (missing sections: {d['retry']['missing_sections']})")
        _print_chunks("Retry chunks", d["retry"]["chunks"])
    _print_chunks("Contexts given to generator", d["contexts"])
    print("\nTimings (ms):", d["timings_ms"])
    print("Usage       :", d["usage"])
    for call in d["llm_calls"]:
        print(f"  - {call['stage']:<15} {call['latency_ms']:>8} ms  "
              f"in={call['prompt_tokens']} out={call['completion_tokens']} err={call['error']}")
    print("\nAnswer:\n" + result["answer"])
    print("=" * 70)


if __name__ == "__main__":
    main()
