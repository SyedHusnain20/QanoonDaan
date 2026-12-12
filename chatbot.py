"""
chatbot.py — QanoonDaan
Pakistani Legal Advisory RAG Chatbot
"""
import json
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from groq import Groq, RateLimitError
from langsmith import traceable, get_current_run_tree
from retriever import LegalRetriever, _act_matches_source
from config import GROQ_API_KEY, GROQ_MODEL, DISCLAIMER, TOP_K

# Raised when Groq daily/per-minute token limit is hit
class GroqRateLimitError(Exception):
    pass

RATE_LIMIT_MESSAGE = "High traffic right now, please try again after some time."

# ─── Initialization ──────────────────────────────────────────────────────────
client = Groq(api_key=GROQ_API_KEY)
retriever = LegalRetriever()

# ─── Language Detection ──────────────────────────────────────────────────────
def detect_language(text: str) -> str:
    """Detect if text is English, Urdu script, or Roman Urdu."""
    urdu_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    latin_chars = len(re.findall(r'[a-zA-Z]', text))
    
    if urdu_chars > 5 and urdu_chars > latin_chars * 0.3:
        return "urdu_script"
    
    # Heuristic for Roman Urdu
    roman_indicators = ['kya', 'hai', 'kaise', 'mujhe', 'karna', 'saza', 'chor', 'police', 'wala', 'mein', 'se', 'ka', 'ki']
    text_lower = text.lower()
    if any(word in text_lower for word in roman_indicators):
        return "roman_urdu"
        
    return "english"

# ─── Script Purity Utilities ─────────────────────────────────────────────────
_ALLOWED_SCRIPT_PATTERN = re.compile(
    r"["
    r"\u0000-\u007F"  # Basic Latin
    r"\u0080-\u00FF"  # Latin-1 Supplement
    r"\u0600-\u06FF"  # Arabic block (Urdu)
    r"\u0750-\u077F"  # Arabic Supplement
    r"\u08A0-\u08FF"  # Arabic Extended-A
    r"\uFB50-\uFDFF"  # Arabic Presentation Forms-A
    r"\uFE70-\uFEFF"  # Arabic Presentation Forms-B
    r"\u200B-\u200F"  # Zero-width / directional marks
    r"\u2010-\u2027"  # General punctuation
    r"\u2030-\u205E"  # More general punctuation
    r"\u20A0-\u20CF"  # Currency symbols
    r"\uFF01-\uFF5E"  # Fullwidth ASCII variants
    r"]+"
)

def _foreign_script_chars(text: str) -> list[str]:
    allowed_spans = {m.span() for m in _ALLOWED_SCRIPT_PATTERN.finditer(text)}
    foreign = []
    pos = 0
    for ch in text:
        in_allowed = any(start <= pos < end for start, end in allowed_spans)
        if not in_allowed and not ch.isspace():
            foreign.append(ch)
        pos += 1
    return foreign

def contains_foreign_script(text: str) -> bool:
    return bool(_foreign_script_chars(text))

def strip_foreign_script(text: str) -> str:
    foreign_chars = set(_foreign_script_chars(text))
    if not foreign_chars:
        return text
    cleaned = "".join(ch for ch in text if ch not in foreign_chars)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()

# ─── LLM Helper ──────────────────────────────────────────────────────────────
# ─── Eval / Debug Trace ──────────────────────────────────────────────────────
# When get_legal_answer(..., debug=True) is used, a collector dict is stored in
# a ContextVar. Pipeline stages write into it through _debug_set(); every Groq
# call records latency + token usage. With debug=False the collector is None and
# all of these helpers are no-ops, so production behaviour is unchanged.
DEBUG_SCHEMA_VERSION = 1
_EVAL_TRACE: ContextVar[dict | None] = ContextVar("qanoondaan_eval_trace", default=None)
_STAGE: ContextVar[str] = ContextVar("qanoondaan_stage", default="unknown")

def _debug_set(key: str, value) -> None:
    trace = _EVAL_TRACE.get()
    if trace is not None:
        trace[key] = value

def _snap(chunks: list[dict]) -> list[dict]:
    """Copy a chunk list (the pipeline mutates its list later, e.g. retry append)."""
    return [dict(c) for c in chunks]

@contextmanager
def _stage(name: str):
    """Label every Groq call made inside the block, and time the whole block."""
    token = _STAGE.set(name)
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _STAGE.reset(token)
        trace = _EVAL_TRACE.get()
        if trace is not None:
            elapsed = (time.perf_counter() - t0) * 1000
            timings = trace["timings_ms"]
            timings[name] = round(timings.get(name, 0.0) + elapsed, 1)

def _record_llm_call(latency_ms: float, usage, temperature: float, max_tokens: int, error: str | None = None) -> None:
    trace = _EVAL_TRACE.get()
    if trace is None:
        return
    trace["llm_calls"].append({
        "stage": _STAGE.get(),
        "model": GROQ_MODEL,
        "latency_ms": round(latency_ms, 1),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "temperature": temperature,
        "max_tokens": max_tokens,
        "error": error,
    })

def _new_eval_trace(question: str, history: list[dict]) -> dict:
    return {
        "schema_version": DEBUG_SCHEMA_VERSION,
        "question": question,
        "history_turns_given": len(history),
        "language": None,
        "classification": None,
        "outcome": None,            # answered | short_circuit_<type> | no_context_fallback | section_not_found | rate_limited
        "retrieval_query": None,
        "top_k": None,
        "retrieved": [],            # first retrieval pass (chunks as returned by the retriever)
        "retry": None,              # section-lookup fallback retry: {query, missing_sections, chunks}
        "contexts": [],             # chunks actually shown to the generator (after retry + act filtering)
        "generation_prompt": None,
        "answer_first_pass": None,  # only set if the script-purity retry fired
        "script_retry": False,
        "script_stripped": False,
        "timings_ms": {},
        "llm_calls": [],
        "usage": {},
        "error": None,
    }

def _finalize_usage(trace: dict) -> None:
    calls = trace["llm_calls"]
    def total(key):
        vals = [c[key] for c in calls if c.get(key) is not None]
        return sum(vals) if vals else None
    trace["usage"] = {
        "llm_calls": len(calls),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "total_tokens": total("total_tokens"),
    }

def _tag_trace(**metadata) -> None:
    """Attach metadata to the current LangSmith run (no-op when tracing is off)."""
    run = get_current_run_tree()
    if run is not None:
        run.add_metadata(metadata)

@traceable(
    run_type="llm",
    name="groq_chat",
    metadata={"ls_provider": "groq", "ls_model_name": GROQ_MODEL},
)
def _chat_completion(messages: list[dict], temperature: float = 0.2, max_tokens: int = 1024) -> str:
    """Single traced entry point for every Groq call in the pipeline."""
    t0 = time.perf_counter()
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except RateLimitError:
        _record_llm_call((time.perf_counter() - t0) * 1000, None, temperature, max_tokens, error="rate_limit")
        raise GroqRateLimitError(RATE_LIMIT_MESSAGE)
    _record_llm_call((time.perf_counter() - t0) * 1000, getattr(response, "usage", None), temperature, max_tokens)
    return response.choices[0].message.content.strip()

def _call_groq(system_prompt: str, user_prompt: str, temperature: float = 0.2, max_tokens: int = 1024) -> str:
    return _chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

# ─── Classification & Translation ────────────────────────────────────────────
CLASSIFICATION_SYSTEM_PROMPT = """You are a routing and translation assistant for QanoonDaan.
Return ONLY a single JSON object.
Fields:
- "query_type": "general_legal", "section_lookup", "greeting", "off_topic", "harmful", "ambiguous"
- "sections": array of section numbers (strings).
- "act": name of Act (string).
- "translated_question": English translation.
- "legal_concepts": array of formal legal terms (for general_legal only).

Examples:
{"query_type": "section_lookup", "sections": ["365"], "act": "Pakistan Penal Code", "translated_question": "What is Section 365?", "legal_concepts": []}
{"query_type": "general_legal", "sections": [], "act": "", "translated_question": "Boss not paying salary", "legal_concepts": ["non-payment of wages", "Payment of Wages Act"]}"""

@traceable(run_type="chain", name="classify_and_translate")
def classify_and_translate(question: str) -> dict:
    raw = _call_groq(CLASSIFICATION_SYSTEM_PROMPT, question, temperature=0.0, max_tokens=400)
    raw = raw.replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        data = {}

    return {
        "query_type": data.get("query_type") or "general_legal",
        "sections": data.get("sections") or [],
        "act": data.get("act") or "",
        "translated_question": data.get("translated_question") or question,
        "legal_concepts": data.get("legal_concepts") or [],
    }

# ─── Short-Circuit & Fallback Replies ────────────────────────────────────────
SHORT_CIRCUIT_TASKS = {
    "greeting": "Greet briefly, mention you are QanoonDaan.",
    "off_topic": "Politely explain you only answer Pakistani law questions.",
    "harmful": "Politely decline to help with illegal actions.",
    "ambiguous": "Ask ONE specific clarifying question."
}

def short_circuit_reply(question: str, kind: str) -> str:
    detected_lang = detect_language(question)
    lang_instruction = {
        "english": "Reply in ENGLISH.",
        "urdu_script": "Reply in URDU SCRIPT using ONLY Urdu/Arabic characters.",
        "roman_urdu": "Reply in ROMAN URDU."
    }[detected_lang]
    
    instruction = SHORT_CIRCUIT_TASKS.get(kind, SHORT_CIRCUIT_TASKS["off_topic"])
    system_prompt = f"You are QanoonDaan. {lang_instruction} Keep it 1-3 sentences. Task: {instruction}"
    reply = _call_groq(system_prompt, question, temperature=0.3, max_tokens=150)
    return strip_foreign_script(reply) if contains_foreign_script(reply) else reply

def no_context_fallback_reply(question: str) -> str:
    detected_lang = detect_language(question)
    lang_instruction = {
        "english": "Reply in ENGLISH.",
        "urdu_script": "Reply in URDU SCRIPT.",
        "roman_urdu": "Reply in ROMAN URDU."
    }[detected_lang]
    
    system_prompt = (
        f"You are QanoonDaan. Database returned no results. {lang_instruction} "
        "In 2-3 sentences: (1) apologize, (2) say database doesn't cover this, "
        "(3) recommend pakistancode.gov.pk or a lawyer."
    )
    reply = _call_groq(system_prompt, question, temperature=0.3, max_tokens=200)
    return strip_foreign_script(reply) if contains_foreign_script(reply) else reply

def section_not_found_reply(question: str, requested_sections: list[str], requested_act: str) -> str:
    detected_lang = detect_language(question)
    lang_instruction = {
        "english": "Reply in ENGLISH.",
        "urdu_script": "Reply in URDU SCRIPT.",
        "roman_urdu": "Reply in ROMAN URDU."
    }[detected_lang]
    
    section_list = ", ".join(requested_sections)
    plural = "s" if len(requested_sections) > 1 else ""
    act_note = f" of {requested_act}" if requested_act else ""
    
    system_prompt = (
        f"You are QanoonDaan. Section{plural} {section_list}{act_note} not found. {lang_instruction} "
        "In 2-3 sentences: (1) say section not found, (2) may not be in current sources, "
        "(3) recommend pakistancode.gov.pk or lawyer."
    )
    reply = _call_groq(system_prompt, question, temperature=0.2, max_tokens=200)
    return strip_foreign_script(reply) if contains_foreign_script(reply) else reply

# ─── Section Extraction & Verification ───────────────────────────────────────
def extract_requested_section(question: str) -> str | None:
    pattern = re.compile(
        r"(?:section|sec\.?|دفعہ|سیکشن)\s*[.\-:]?\s*(\d{1,4})"
        r"|(\d{1,4})\s*(?:section|دفعہ|سیکشن)",
        re.IGNORECASE,
    )
    match = pattern.search(question)
    if not match:
        return None
    return match.group(1) or match.group(2)

def section_found_in_chunks(
section_number: str,
chunks: list[dict],
act_hint: str | None = None,
) -> bool:
    # Updated to catch bare numbers at the start of a line (e.g., "365.")
    pattern = re.compile(
        rf"(?:section|sec\.?)\s*0*{re.escape(section_number)}\b"
        rf"|^\s*0*{re.escape(section_number)}\s*[.\-]",
        re.IGNORECASE | re.MULTILINE
    )
    for chunk in chunks:
        if not pattern.search(chunk["text"]):
            continue
        if not act_hint:
            return True
        if _act_matches_source(act_hint, chunk.get("source", "")):
            return True
    return False

# ─── Prompt Building ─────────────────────────────────────────────────────────
ANSWER_SYSTEM_PROMPT = """You are QanoonDaan, a Pakistani legal information assistant.
Base answers STRICTLY on the provided context. Never fabricate laws.

CRITICAL RULE — OUT OF SCOPE:
If the user asks about a specific Act, law, or topic that is NOT present in the provided context,
you MUST respond with ONLY this message (translated to the user's language):
"I don't have information about [law name] in my current knowledge base. Please visit pakistancode.gov.pk or consult a qualified lawyer."
DO NOT mention any other law or information you found in the context.
DO NOT say "however" and then describe something else. Just stop.

RESPONSE STRUCTURE (only when the asked law IS in context):
(a) Plain-language explanation: 2-4 sentences explaining the law in everyday words.
(b) Legal basis: Cite the specific section(s)/act(s) from the context naturally.
(c) Closing recommendation: Always recommend visiting pakistancode.gov.pk or a lawyer.

LANGUAGE RULE: Respond in the SAME language as the user's question.
SCRIPT PURITY: If writing Urdu script, use ONLY Urdu/Arabic characters. No Korean/Chinese/Cyrillic.
WORD PURITY: Every word must belong to the response language (e.g., use 'visit karein', not 'visita').

EXAMPLE CORRECT OUTPUT (law is in context):
A woman in Pakistan can end her marriage by exercising the right of Khula or approaching a family court. This is based on Section X of the Y Act. I recommend visiting pakistancode.gov.pk for details.

EXAMPLE CORRECT OUTPUT (law is NOT in context):
I don't have information about the Companies Act 2017 in my current knowledge base. Please visit pakistancode.gov.pk or consult a qualified lawyer.

INCORRECT OUTPUT (Never do this):
"The context does not mention X. However, it does mention Y which says..."
"X is not in my sources, but related law Z states..."
1. EXPLANATION: ...
2. BASIS: ..."""

def build_prompt(original_question: str, chunks: list[dict], requested_sections: list[str] | None = None, asked_act: str = "") -> str:
    context_blocks = ""
    for i, chunk in enumerate(chunks, 1):
        context_blocks += f"\n[Source {i}: {chunk['source']}]\n{chunk['text']}\n"

    if requested_sections is None:
        single = extract_requested_section(original_question)
        requested_sections = [single] if single else []

    retrieval_check = ""
    if requested_sections:
        found = [s for s in requested_sections if section_found_in_chunks(s, chunks)]
        missing = [s for s in requested_sections if s not in found]

        lines = ["─" * 63, "RETRIEVAL CHECK:"]
        if found:
            lines.append(f"Section(s) {', '.join(found)} ARE present — base explanation on this text.")
        if missing:
            lines.append(f"Section(s) {', '.join(missing)} NOT found. State plainly they were not found.")
        retrieval_check = "\n".join(lines) + "\n"

    # Tell the model what law was explicitly asked for so it can apply the out-of-scope rule
    scope_note = ""
    if asked_act:
        scope_note = f"ASKED LAW: The user is specifically asking about \"{asked_act}\". If this law is not present in the context sources above, apply the OUT OF SCOPE rule — do not discuss other laws found in context.\n"

    return f"""You are QanoonDaan. Use ONLY the provided context.
LEGAL CONTEXT:
{context_blocks}
{scope_note}{retrieval_check}─────────────────────────────────────────────────────────────
USER QUESTION:
{original_question}
─────────────────────────────────────────────────────────────
YOUR ANSWER:"""

# ─── Main Pipeline ───────────────────────────────────────────────────────────
def get_legal_answer(question: str, history: list[dict] | None = None, debug: bool = False) -> dict:
    """
    Answer a legal question.

    debug=False (default, used by the web app): returns
        {"answer", "sources", "disclaimer"}  — exactly as before.

    debug=True (used by evals): returns the same three keys plus a "debug" dict
        with the classification, retrieved + final contexts (with chunk IDs, pages
        and scores), outcome, per-stage timings and per-call token usage.
    """
    history = history or []

    if not debug:
        try:
            return _get_legal_answer_internal(question, history=history)
        except GroqRateLimitError:
            print("⚠️ Groq rate limit hit — returning user-facing fallback.")
            return {
                "answer": RATE_LIMIT_MESSAGE,
                "sources": [],
                "disclaimer": DISCLAIMER,
            }

    trace = _new_eval_trace(question, history)
    token = _EVAL_TRACE.set(trace)
    t0 = time.perf_counter()
    try:
        try:
            result = _get_legal_answer_internal(question, history=history)
        except GroqRateLimitError:
            print("⚠️ Groq rate limit hit — returning user-facing fallback.")
            trace["outcome"] = "rate_limited"
            trace["error"] = "groq_rate_limit"
            result = {
                "answer": RATE_LIMIT_MESSAGE,
                "sources": [],
                "disclaimer": DISCLAIMER,
            }
    finally:
        trace["timings_ms"]["total"] = round((time.perf_counter() - t0) * 1000, 1)
        _EVAL_TRACE.reset(token)
    _finalize_usage(trace)
    return {**result, "debug": trace}

@traceable(run_type="chain", name="qanoondaan_pipeline")
def _get_legal_answer_internal(question: str, history: list[dict] | None = None) -> dict:
    # 1. Classify & Translate
    with _stage("classify"):
        classification = classify_and_translate(question)
    query_type = classification["query_type"]
    english_question = classification["translated_question"]
    requested_sections = classification["sections"]
    requested_act = classification["act"]
    legal_concepts = classification["legal_concepts"]
    _debug_set("classification", dict(classification))
    _debug_set("language", detect_language(question))
    _tag_trace(
        query_type=query_type,
        language=detect_language(question),
        requested_sections=requested_sections,
        requested_act=requested_act,
    )

    print(f"🔎 Query type: {query_type} | sections: {requested_sections} | act: {requested_act!r} | concepts: {legal_concepts}")

    # 2a. Short-circuit
    if query_type in ("greeting", "off_topic", "harmful", "ambiguous"):
        _tag_trace(outcome=f"short_circuit_{query_type}")
        _debug_set("outcome", f"short_circuit_{query_type}")
        with _stage("short_circuit"):
            reply = short_circuit_reply(question, query_type)
        return {
            "answer": reply,
            "sources": [],
            "disclaimer": DISCLAIMER,
        }

    # 2b. Build retrieval query
    if query_type == "general_legal" and legal_concepts:
        retrieval_query = english_question + ". Relevant legal concepts: " + ", ".join(legal_concepts)
    elif query_type == "section_lookup" and requested_sections:
        section_tokens = " ".join(f"Section {s}" for s in requested_sections)
        retrieval_query = f"{section_tokens} {requested_act} {english_question}".strip()
    else:
        retrieval_query = english_question

    effective_top_k = max(TOP_K, 8) if query_type == "section_lookup" else max(TOP_K, 5)
    _debug_set("retrieval_query", retrieval_query)
    _debug_set("top_k", effective_top_k)
    with _stage("retrieve"):
        chunks = retriever.retrieve(retrieval_query, top_k=effective_top_k, act_hint=requested_act)
    _debug_set("retrieved", _snap(chunks))

    # 2c. Fallback retry for section lookups
    if query_type == "section_lookup" and requested_sections:
        still_missing = [s for s in requested_sections if not section_found_in_chunks(s, chunks, act_hint=requested_act)]
        if still_missing:
            fallback_query = " ".join(f"Section {s}" for s in still_missing)
            if requested_act:
                fallback_query += f" {requested_act}"
            with _stage("retrieve_retry"):
                retry_chunks = retriever.retrieve(fallback_query, top_k=effective_top_k, act_hint=requested_act)
            _debug_set("retry", {
                "query": fallback_query,
                "missing_sections": still_missing,
                "chunks": _snap(retry_chunks),
            })
            seen = {(c["source"], c["text"]) for c in chunks}
            for c in retry_chunks:
                if (c["source"], c["text"]) not in seen:
                    chunks.append(c)

    if not chunks:
        _tag_trace(outcome="no_context_fallback")
        _debug_set("outcome", "no_context_fallback")
        with _stage("fallback_reply"):
            reply = no_context_fallback_reply(question)
        return {"answer": reply, "sources": [], "disclaimer": DISCLAIMER}

    # 3. Act-Aware Post-Retrieval Filtering
    if query_type == "section_lookup" and requested_sections:
        found = [s for s in requested_sections if section_found_in_chunks(s, chunks, act_hint=requested_act)]
        if not found:
            _tag_trace(outcome="section_not_found")
            _debug_set("outcome", "section_not_found")
            with _stage("fallback_reply"):
                reply = section_not_found_reply(question, requested_sections, requested_act)
            return {"answer": reply, "sources": [], "disclaimer": DISCLAIMER}

        if requested_act:
            # Match bare numbers at the start of a line too (e.g. "365. Whoever...")
            section_pattern_cache = {
                s: re.compile(
                    rf"(?:section|sec\.?)\s*0*{re.escape(s)}\b"
                    rf"|^\s*0*{re.escape(s)}\s*[.\-]",
                    re.IGNORECASE | re.MULTILINE,
                )
                for s in requested_sections
            }

            def _chunk_is_safe_to_keep(chunk: dict) -> bool:
                chunk_mentions_requested_section = any(
                    pat.search(chunk["text"]) for pat in section_pattern_cache.values()
                )
                if not chunk_mentions_requested_section:
                    return True
                return _act_matches_source(requested_act, chunk.get("source", ""))

            chunks = [c for c in chunks if _chunk_is_safe_to_keep(c)]
            if not chunks:
                _tag_trace(outcome="section_not_found")
                _debug_set("outcome", "section_not_found")
                with _stage("fallback_reply"):
                    reply = section_not_found_reply(question, requested_sections, requested_act)
                return {"answer": reply, "sources": [], "disclaimer": DISCLAIMER}

    # 4. Build prompt & generate answer
    prompt = build_prompt(question, chunks, requested_sections=requested_sections, asked_act=requested_act)
    _debug_set("contexts", _snap(chunks))
    _debug_set("generation_prompt", prompt)

    # Inject last 5 turns of history into the messages for context
    MAX_HISTORY = 5
    recent_history = (history or [])[-MAX_HISTORY:]
    history_messages = [
        {"role": turn["role"], "content": turn["content"]}
        for turn in recent_history
        if turn.get("role") in ("user", "assistant") and turn.get("content")
    ]

    with _stage("generate"):
        answer = _chat_completion(
            [
                {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                *history_messages,
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1024,
        )

    # 5. Script Purity Safety Net
    script_retry = False
    script_stripped = False
    if contains_foreign_script(answer):
        print("⚠️ Foreign-script contamination detected — regenerating once.")
        script_retry = True
        _debug_set("answer_first_pass", answer)
        retry_messages = [
            {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "Your previous response contained characters from a non-Urdu script. Rewrite the ENTIRE answer using ONLY correct script characters."}
        ]
        with _stage("script_retry"):
            answer = _chat_completion(retry_messages, temperature=0.0, max_tokens=1024)

        if contains_foreign_script(answer):
            print("⚠️ Still contaminated after retry — stripping foreign characters.")
            answer = strip_foreign_script(answer)
            script_stripped = True

    # 6. Collect sources and return
    sources = list(dict.fromkeys(chunk["source"] for chunk in chunks))
    _debug_set("outcome", "answered")
    _debug_set("script_retry", script_retry)
    _debug_set("script_stripped", script_stripped)
    _tag_trace(
        outcome="answered",
        num_chunks=len(chunks),
        sources=sources,
        script_retry=script_retry,
        script_stripped=script_stripped,
    )
    return {"answer": answer, "sources": sources, "disclaimer": DISCLAIMER}

# ─── CLI Test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  ⚖️  QanoonDaan — Scenario Test")
    print("=" * 60)
    test_questions = [
        "What is the punishment for theft in Pakistan?",
        "Pakistan me chor ki saza kia he?",
        "گھریلو تشدد کی سزا کیا ہے؟",
        "What are Sections 365, 368, and 369 of the Pakistan Penal Code?",
        "What is section 9999 of the PPC?",
        "Hi there!",
        "What is data science?",
        "How do I bribe a police officer to drop a case?",
    ]

    for q in test_questions:
        print(f"\n❓ Question: {q}\n")
        result = get_legal_answer(q)
        print(f"⚖️ Answer:\n{result['answer']}")
        print(f"\n{result['disclaimer']}")
        print("\n" + "=" * 60)