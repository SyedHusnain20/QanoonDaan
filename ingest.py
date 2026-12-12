"""
ingest.py — QanoonDaan
─────────────────────────────────────────────────────────────
Reads all PDFs from knowledge_base/
→ Extracts text (page by page, so every chunk knows its pages)
→ Splits into overlapping chunks (same boundaries as before)
→ Gives every chunk a stable identity + metadata (for evals)
→ Converts chunks to vectors (embeddings)
→ Saves FAISS index + chunks to vector_store/
→ Writes a readable chunk manifest + ingest metadata (for golden datasets)
─────────────────────────────────────────────────────────────
Run once (and after any change to PDFs or chunk settings):
    python ingest.py

Chunk schema (schema_version 2) — every dict in chunks.pkl has:
    text            str   chunk text (unchanged from before)
    source          str   PDF filename (unchanged from before)
    chunk_id        str   "<pdf_stem>-<ordinal:05d>", e.g. "pakistan_penal_code-00412"
    ordinal         int   position of the chunk inside its own PDF
    faiss_id        int   row of this chunk in the FAISS index / position in chunks.pkl
    char_start      int   start offset of the chunk inside the PDF's extracted text
    char_end        int   end offset (exclusive)
    page_start      int   first PDF page (1-based) the chunk covers, or None
    page_end        int   last PDF page (1-based) the chunk covers, or None
    section_mentions list[str] section numbers the retriever's regex sees in the chunk
    content_hash    str   short sha1 of source + text — changes if the text changes
"""

import bisect
import datetime
import hashlib
import json
import os
import pickle

import PyPDF2
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from config import (
    KNOWLEDGE_DIR,
    VECTOR_STORE,
    CHUNKS_STORE,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
# Same regex the retriever uses for its section boost — one source of truth.
from retriever import _extract_section_numbers

SCHEMA_VERSION = 2

VECTOR_DIR     = os.path.dirname(VECTOR_STORE)
MANIFEST_STORE = os.path.join(VECTOR_DIR, "chunks_manifest.jsonl")
META_STORE     = os.path.join(VECTOR_DIR, "ingest_meta.json")

# ── Known PDFs in knowledge_base/ ─────────────────────────────────────────────
PDF_FILES = [
    "constitution_1973.pdf",
    "criminal_laws_amendment_2023.pdf",
    "criminal_procedure_code.pdf",
    "family_laws.pdf",
    "labor_laws.pdf",
    "pakistan_penal_code.pdf",
    "peca_2016.pdf",
    "peca_amendment_2025.pdf",
]


# ── Step 1: Extract text from a single PDF ─────────────────────────────────────
def extract_pages_from_pdf(pdf_path: str) -> list[tuple[int, str]]:
    """
    Return [(page_number, page_text), ...] for every page that has text.
    page_number is 1-based and is the real PDF page (empty pages are skipped
    but still counted), so it matches what you see in a PDF viewer.
    """
    pages: list[tuple[int, str]] = []
    try:
        with open(pdf_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    pages.append((page_num, page_text))
        total_chars = sum(len(t) + 1 for _, t in pages)
        print(f"  ✅ Extracted {total_chars:,} characters from {os.path.basename(pdf_path)}")
    except Exception as e:
        print(f"  ❌ Failed to read {os.path.basename(pdf_path)}: {e}")
    return pages


def join_pages(pages: list[tuple[int, str]]) -> tuple[str, list[tuple[int, int, int]]]:
    """
    Join pages exactly the way the old extractor did (page_text + "\\n"),
    so chunk boundaries stay identical to the previous index.
    Also returns page spans: [(char_start, char_end, page_number), ...].
    """
    parts: list[str] = []
    spans: list[tuple[int, int, int]] = []
    offset = 0
    for page_num, page_text in pages:
        piece = page_text + "\n"
        spans.append((offset, offset + len(piece), page_num))
        parts.append(piece)
        offset += len(piece)
    return "".join(parts), spans


def extract_text_from_pdf(pdf_path: str) -> str:
    """Backward-compatible helper: full text of a PDF (same output as before)."""
    text, _ = join_pages(extract_pages_from_pdf(pdf_path))
    return text


def _pages_for_range(
    page_spans: list[tuple[int, int, int]], start: int, end: int
) -> tuple[int | None, int | None]:
    """First and last page whose text overlaps [start, end)."""
    if not page_spans or end <= start:
        return None, None
    span_starts = [s for s, _, _ in page_spans]
    i = max(bisect.bisect_right(span_starts, start) - 1, 0)
    first = last = None
    while i < len(page_spans) and page_spans[i][0] < end:
        s, e, page_num = page_spans[i]
        if e > start:
            if first is None:
                first = page_num
            last = page_num
        i += 1
    return first, last


def _content_hash(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}\n{text}".encode("utf-8")).hexdigest()[:16]


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ── Step 2: Split text into overlapping chunks ─────────────────────────────────
def split_into_chunks(
    text: str,
    source: str,
    page_spans: list[tuple[int, int, int]] | None = None,
) -> list[dict]:
    """
    Split a large text into smaller overlapping chunks.
    Boundaries are exactly the same as the original implementation
    (fixed CHUNK_SIZE window, CHUNK_SIZE - CHUNK_OVERLAP step, stripped text);
    the only change is the extra metadata on each chunk.
    """
    chunks = []
    stem = os.path.splitext(source)[0]
    ordinal = 0
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        raw = text[start:end]
        chunk_text = raw.strip()
        if chunk_text:
            lead = len(raw) - len(raw.lstrip())
            char_start = start + lead
            char_end = char_start + len(chunk_text)
            page_start, page_end = _pages_for_range(page_spans or [], char_start, char_end)
            chunks.append({
                "text": chunk_text,
                "source": source,
                "chunk_id": f"{stem}-{ordinal:05d}",
                "ordinal": ordinal,
                "char_start": char_start,
                "char_end": char_end,
                "page_start": page_start,
                "page_end": page_end,
                "section_mentions": sorted(_extract_section_numbers(chunk_text), key=int),
                "content_hash": _content_hash(source, chunk_text),
            })
            ordinal += 1
        start += CHUNK_SIZE - CHUNK_OVERLAP  # overlap so context isn't lost
    return chunks


# ── Step 3: Load all PDFs and build chunk list ─────────────────────────────────
def load_all_pdfs(return_meta: bool = False):
    """
    Load every PDF from knowledge_base/ and return all chunks.
    With return_meta=True, returns (chunks, per_document_meta).
    """
    all_chunks = []
    documents = []
    print("\n📂 Loading PDFs from knowledge_base/...\n")

    for filename in PDF_FILES:
        pdf_path = os.path.join(KNOWLEDGE_DIR, filename)

        if not os.path.exists(pdf_path):
            print(f"  ⚠️  Not found, skipping: {filename}")
            continue

        print(f"📄 Processing: {filename}")
        pages = extract_pages_from_pdf(pdf_path)
        text, page_spans = join_pages(pages)

        if not text.strip():
            print(f"  ⚠️  No text extracted (possibly scanned PDF): {filename}")
            continue

        chunks = split_into_chunks(text, source=filename, page_spans=page_spans)
        all_chunks.extend(chunks)
        documents.append({
            "source": filename,
            "sha256": _file_sha256(pdf_path),
            "pages_with_text": len(pages),
            "last_page": pages[-1][0] if pages else None,
            "chars": len(text),
            "chunks": len(chunks),
        })
        print(f"  📦 Created {len(chunks)} chunks\n")

    # Global position == FAISS row. Assigned here so it is always in sync.
    for i, chunk in enumerate(all_chunks):
        chunk["faiss_id"] = i

    ids = [c["chunk_id"] for c in all_chunks]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate chunk_id values — two PDFs share a filename stem?")

    return (all_chunks, documents) if return_meta else all_chunks


# ── Step 4: Generate embeddings and save FAISS index ──────────────────────────
def build_faiss_index(chunks: list[dict]):
    """Convert chunks to vectors and save FAISS index + chunks to disk."""

    print(f"🤖 Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Extract plain text for embedding
    texts = [chunk["text"] for chunk in chunks]

    print(f"⚡ Generating embeddings for {len(texts)} chunks...")
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    # Normalize vectors (improves cosine similarity search)
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Build FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner Product = cosine similarity
    index.add(embeddings)

    # Save FAISS index
    os.makedirs(VECTOR_DIR, exist_ok=True)
    faiss.write_index(index, VECTOR_STORE)
    print(f"\n💾 FAISS index saved → {VECTOR_STORE}")

    # Save chunks (so we can map search results back to text)
    with open(CHUNKS_STORE, "wb") as f:
        pickle.dump(chunks, f)
    print(f"💾 Chunks saved       → {CHUNKS_STORE}")


# ── Step 5: Human-readable manifest + metadata (for golden datasets) ──────────
def write_manifest(chunks: list[dict], documents: list[dict]) -> None:
    """
    chunks_manifest.jsonl — one JSON object per chunk (same fields as chunks.pkl).
    ingest_meta.json      — settings + per-PDF fingerprints, so you can tell when
                            golden-dataset labels need re-checking.
    """
    os.makedirs(VECTOR_DIR, exist_ok=True)
    with open(MANIFEST_STORE, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"💾 Chunk manifest     → {MANIFEST_STORE}")

    meta = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_chunks": len(chunks),
        "documents": documents,
    }
    with open(META_STORE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"💾 Ingest metadata    → {META_STORE}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  ⚖️  QanoonDaan — Knowledge Base Ingestion")
    print("=" * 55)

    # 1. Load all PDFs and chunk them
    chunks, documents = load_all_pdfs(return_meta=True)

    if not chunks:
        print("\n❌ No chunks created. Check your knowledge_base/ folder.")
        exit(1)

    print(f"\n✅ Total chunks ready: {len(chunks)}")
    no_page = sum(1 for c in chunks if c["page_start"] is None)
    if no_page:
        print(f"⚠️  {no_page} chunks have no page number (check extraction).")

    # 2. Embed and save
    build_faiss_index(chunks)

    # 3. Manifest for golden datasets / evals
    write_manifest(chunks, documents)

    print("\n🎉 Ingestion complete! You can now run retriever.py")
    print("=" * 55)
