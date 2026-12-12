# QanoonDaan — Eval Prep: Step 1 + Step 2

Part of the RAG evaluation plan. These two steps make the pipeline *evaluable*
before any golden dataset or metric is built.

| Step | Goal | Result |
|------|------|--------|
| 1 | Expose pipeline internals for evals | `get_legal_answer(..., debug=True)` returns everything a judge/metric needs |
| 2 | Give chunks stable identity + metadata | Every chunk has `chunk_id`, pages, section mentions, hash; plus a readable manifest |

**The production app is unchanged.** `main.py`/`app.py` are untouched, `get_legal_answer(q, history)`
returns the same 3 keys as before, and chunk text/boundaries are identical to the old index.

---

## 1. How to apply

1. Extract the zip into your project root (the folder containing `chatbot.py`). It overwrites **3 files** and adds **3 new files**.
   (`git diff` afterwards shows exactly what changed.)
2. Rebuild the index (needs your PDFs in `knowledge_base/`):
   ```bash
   python ingest.py
   ```
3. Check it worked:
   ```bash
   python -m evals.find_chunks --stats
   python -m evals.debug_answer "What is Section 379 of the Pakistan Penal Code?"
   ```

### Files

| File | Status | What changed |
|------|--------|--------------|
| `ingest.py` | modified | Page-aware extraction, chunk IDs/metadata, writes manifest + metadata files |
| `retriever.py` | modified | Returns chunk IDs, pages, score breakdown; works with old *and* new `chunks.pkl` |
| `chatbot.py` | modified | `debug=True` mode: stage timings, token usage, retrieved/final contexts, outcome |
| `evals/debug_answer.py` | **new** | Run one question in debug mode and print everything |
| `evals/find_chunks.py` | **new** | Search the chunk manifest (for building golden datasets) |
| `EVAL_PREP_CHANGES.md` | **new** | This file (not your `README.md`; `.dockerignore` already skips `*.md`) |

### Deploying (Hugging Face Space)

- `vector_store/` is git-ignored on GitHub, so after re-ingesting, upload the new `vector_store/` to your Space the same way you did before.
- You may deploy the code **before** re-uploading the index: the retriever accepts the old `chunks.pkl` and assigns temporary `legacy-NNNNN` IDs (it prints a warning). Evals need the rebuilt index.

---

## 2. Step 1 — Debug / eval mode (`chatbot.py`)

```python
result = get_legal_answer(question, history=[], debug=True)
result["answer"], result["sources"], result["disclaimer"]   # same as before
result["debug"]                                             # NEW
```

With `debug=False` (default) nothing is collected and behaviour is identical to before.

### `result["debug"]` fields

| Field | Meaning |
|-------|---------|
| `schema_version` | Debug schema version (`1`) |
| `question`, `history_turns_given`, `language` | Input + detected language (`english` / `roman_urdu` / `urdu_script`) |
| `classification` | `query_type`, `sections`, `act`, `translated_question`, `legal_concepts` from the router |
| `outcome` | `answered`, `short_circuit_<type>`, `no_context_fallback`, `section_not_found`, `rate_limited` |
| `retrieval_query`, `top_k` | The exact query sent to the retriever and the k actually used (5, or 8 for section lookups) |
| `retrieved` | First retrieval pass — list of chunks (see Step 2 fields + `score`, `score_breakdown`) |
| `retry` | Section-lookup fallback: `{query, missing_sections, chunks}` or `null` |
| `contexts` | Chunks **actually shown to the generator** (after retry + act filtering). Use this for faithfulness |
| `generation_prompt` | The full user prompt sent to the generator |
| `answer_first_pass`, `script_retry`, `script_stripped` | Script-purity safety-net details |
| `timings_ms` | Per stage: `classify`, `retrieve`, `retrieve_retry`, `generate`, `script_retry`, `short_circuit`, `fallback_reply`, `total` |
| `llm_calls` | One entry per Groq call: `stage`, `model`, `latency_ms`, `prompt/completion/total_tokens`, `error` |
| `usage` | Totals: `llm_calls`, `prompt_tokens`, `completion_tokens`, `total_tokens` |
| `error` | `"groq_rate_limit"` if the rate-limit fallback fired |

Which metric reads what: retriever eval → `retrieved` (and `retry`); generator/pipeline faithfulness → `contexts` + `answer`;
router eval → `classification`; cost/latency → `timings_ms`, `llm_calls`, `usage`; short-circuit/guardrail evals → `outcome`.

---

## 3. Step 2 — Stable chunk identity (`ingest.py`, `retriever.py`)

Every chunk in `vector_store/chunks.pkl` now has:

| Field | Example | Notes |
|-------|---------|-------|
| `text`, `source` | — | Unchanged |
| `chunk_id` | `pakistan_penal_code-00412` | `<pdf_stem>-<ordinal>` |
| `ordinal` | `412` | Position inside its own PDF |
| `faiss_id` | `5120` | Row in the FAISS index / position in `chunks.pkl` |
| `char_start`, `char_end` | `205800`, `206300` | Offsets in the PDF's extracted text |
| `page_start`, `page_end` | `87`, `88` | Real 1-based PDF pages (empty pages are skipped but still counted) |
| `section_mentions` | `["379","380"]` | Section numbers found by the **same regex the retriever uses** for its boost |
| `content_hash` | `a3f1…` | Changes if the chunk text changes |

New files written to `vector_store/` by `ingest.py`:

- `chunks_manifest.jsonl` — one JSON line per chunk (all fields above, with text). Human-readable; used by `evals/find_chunks.py`.
- `ingest_meta.json` — chunk size/overlap, embedding model, and per-PDF SHA-256 + page/chunk counts. Compare it to detect when golden-dataset labels must be re-validated.

The retriever now also returns, per result: `chunk_id`, `faiss_id`, `page_start`, `page_end`, and
`score_breakdown = {vector, bm25, section_boost}` (the normalised component scores — useful for the retriever ablations in Step 8).
`chatbot.py` ignores the extra keys, and LangSmith retrieval traces now show `chunk_id` and pages in each document's metadata.

### Helper commands

```bash
python -m evals.find_chunks --stats
python -m evals.find_chunks --section 379 --source penal
python -m evals.find_chunks --text "dishonestly" --source penal --limit 5 --full
python -m evals.find_chunks --id pakistan_penal_code-00412 --full

python -m evals.debug_answer "Boss not paying salary"
python -m evals.debug_answer "section 365 ppc kya hai" --json
python retriever.py            # now also prints chunk IDs and pages
```

---

## 4. Things to know

- **Chunk IDs are stable only while the PDFs and `CHUNK_SIZE`/`CHUNK_OVERLAP` stay the same.** If you change either, IDs shift. So when you build the golden retrieval set (Step 3), label by **act + section + exact text span**, not by `chunk_id`; use the IDs only for debugging.
- **`section_mentions` is regex-based and can be noisy** (it also matches bare list numbers like `1.`). It mirrors the retriever's boost on purpose. Don't treat it as ground truth for labels.
- **Page numbers come from PyPDF2 text extraction.** Spot-check a handful against the real PDFs.
- **Token counts depend on Groq returning `usage`.** If a call has no usage, those fields are `null` and totals ignore it.
- **Don't expose `debug=True` through a public endpoint.** It includes prompts and raw chunks. It's meant for local eval scripts only.
- Re-ingesting changes nothing about *which* text is embedded, so retrieval behaviour should be identical to before apart from the new fields.

## 5. What was tested (and what wasn't)

Tested here with synthetic multi-page PDFs (including an empty page), a stubbed embedding model and a mocked Groq client:

- New chunk text/source/boundaries are **identical** to the old `ingest.py` output; offsets reproduce each chunk's text exactly; page ranges match a brute-force check.
- Full `python ingest.py` run writes index, `chunks.pkl`, manifest and metadata; `find_chunks` works on it.
- Retriever works with the new and with an old-format `chunks.pkl`.
- Chatbot: production path returns the same 3 keys; debug path covers answered, section-lookup, section-not-found, short-circuit, script-retry and rate-limit cases; result is JSON-serialisable; the collector is cleaned up after each call.

**Not tested here:** your real PDFs, the real `all-MiniLM-L6-v2` model, and the real Groq API. Please run the three commands in section 1 once and check that:
1. `--stats` shows the same chunk counts per PDF as `python debug_db.py` did before,
2. a debug answer shows sensible `chunk_id`s and page numbers,
3. token numbers appear in `usage`.

## 6. Next

Step 3: build the retrieval golden set (questions → act + section + gold text span), using `evals.find_chunks` to locate evidence.
