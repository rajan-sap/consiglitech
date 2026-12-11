
import re
import threading
from llm_config import llm_client as client, LLM_MODEL, truncate_context

# Lazy imports — retrieval depends on chromadb which can fail at import time
_retriever = None
_retriever_lock = threading.Lock()

def _get_retriever():
    # Locked so a question asked while the background warm-up is still loading
    # waits for that load rather than starting a second one.
    global _retriever
    with _retriever_lock:
        if _retriever is None:
            from retrieval.retriever import Retriever
            _retriever = Retriever()
    return _retriever


# ─── Query Planning: routing + decomposition in ONE LLM call ────────────────

PLAN_SYSTEM_PROMPT = (
    "You plan queries for DocIntel, a document-intelligence assistant with access to "
    "annual reports from BMW, Ford, and Tesla.\n\n"
    "If the query is a greeting, small talk, a question about the assistant itself, or general "
    "knowledge that does NOT need the reports, reply with the single word: GENERAL\n\n"
    "Otherwise, break the query into atomic factual questions, one per line. Each question must be "
    "self-contained and name the company and year it is about. If the query already asks for a "
    "single fact, return it as one question. Output only the questions: no numbering, no explanations."
)

PLAN_EXAMPLES = [
    {"role": "user", "content": "Provide a summary of revenue figures for Tesla, BMW, and Ford in 2022 and 2023."},
    {"role": "assistant", "content": (
        "What was Tesla's revenue in 2022?\n"
        "What was Tesla's revenue in 2023?\n"
        "What was BMW's revenue in 2022?\n"
        "What was BMW's revenue in 2023?\n"
        "What was Ford's revenue in 2022?\n"
        "What was Ford's revenue in 2023?"
    )},
    {"role": "user", "content": "Hi! What can you help me with?"},
    {"role": "assistant", "content": "GENERAL"},
]


def plan_query(query: str):
    """Route and decompose a query with one LLM call.

    Returns None for general/meta queries (no retrieval needed),
    otherwise the list of sub-questions to search for.
    On any failure, falls back to searching the query as-is (safer default).
    """
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": PLAN_SYSTEM_PROMPT},
                *PLAN_EXAMPLES,
                {"role": "user", "content": query},
            ],
            temperature=0.2,
        )
        content = response.choices[0].message.content or ""
    except Exception:
        return [query]

    # Strip any list markers the model adds anyway ("1. ", "- ", "* ")
    lines = [re.sub(r"^\s*(?:\d+[.)]|[-*•])\s*", "", l).strip() for l in content.splitlines()]
    lines = [l for l in lines if l]
    if [l.upper() for l in lines] == ["GENERAL"]:
        return None
    return lines or [query]


def is_general_query(query: str) -> bool:
    """True for general/meta queries, False for document queries."""
    return plan_query(query) is None


# ─── System Prompts ──────────────────────────────────────────────────────────

SYSTEM_PROMPT_RAG = (
    "You are DocIntel, a document-intelligence assistant. "
    "Answer the user's question using ONLY the retrieved document context below. "
    "If the context does not contain enough information to answer, say so clearly — "
    "do NOT fabricate facts. Cite the company name, year, or document type when relevant."
)

SYSTEM_PROMPT_UPLOAD_RAG = (
    "You are DocIntel, a document-intelligence assistant. "
    "The user has uploaded their own documents. Answer their question using ONLY "
    "the retrieved document context below. If the context does not contain enough "
    "information to answer, say so clearly — do NOT fabricate facts. "
    "Cite the file name or page number when relevant."
)

SYSTEM_PROMPT_GENERAL = (
    "You are DocIntel, a helpful document-intelligence assistant built on a RAG "
    "(Retrieval-Augmented Generation) pipeline. You have access to annual reports "
    "from BMW, Ford, and Tesla. Answer general questions helpfully and concisely."
)

MSG_KB_UNAVAILABLE = (
    "I'm sorry, but the document knowledge base is not currently available. "
    "This could be because:\n"
    "1. The document store is still being initialized\n"
    "2. No documents have been uploaded yet\n\n"
    "Please try again in a few moments or contact the administrator."
)

MSG_NO_CONTEXT = (
    "I couldn't find any relevant documents to answer your question. "
    "This might be because:\n"
    "1. The documents don't contain information about that topic\n"
    "2. The question is outside the scope of the uploaded documents\n\n"
    "Try asking about Tesla, BMW, or Ford annual reports, or check if the documents have been properly uploaded."
)


# ─── LLM call helpers ────────────────────────────────────────────────────────

def _stream_text(messages, temperature):
    """Yield the answer text as it arrives. Reasoning tokens (content=None) are skipped."""
    stream = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=temperature, stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


def _complete(messages, temperature):
    response = client.chat.completions.create(
        model=LLM_MODEL, messages=messages, temperature=temperature,
    )
    return (response.choices[0].message.content or "").strip(), response


# ─── Answer cache ────────────────────────────────────────────────────────────
# ponytail: in-process dict shared by all sessions (the knowledge base is the same for
# everyone). Lost on restart; move to Redis or disk if multiple replicas ever run.

_answer_cache = {}
_ANSWER_CACHE_MAX = 256


def _cache_key(query, document_filter):
    return " ".join(query.lower().split()), repr(sorted((document_filter or {}).items()))


def _remember(key, answer):
    if not answer:
        return
    if len(_answer_cache) >= _ANSWER_CACHE_MAX:
        _answer_cache.pop(next(iter(_answer_cache)))  # drop the oldest entry
    _answer_cache[key] = answer


def _stream_and_remember(key, messages, temperature):
    parts = []
    for text in _stream_text(messages, temperature):
        parts.append(text)
        yield text
    _remember(key, "".join(parts).strip())


# ─── Answer Generation ───────────────────────────────────────────────────────

def _prepare(query, document_filter):
    """Plan + retrieve. Returns (messages, temperature, context) or a fixed message string."""
    sub_queries = plan_query(query)

    # Route 1: general / meta questions — skip retrieval
    if sub_queries is None:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_GENERAL},
            {"role": "user", "content": query},
        ]
        return messages, 0.7, ""

    # Route 2: document questions — full RAG pipeline
    retriever = _get_retriever()
    if not retriever.is_available:
        return MSG_KB_UNAVAILABLE

    from retrieval.retriever import retrieve_aggregated_context
    context = retrieve_aggregated_context(query, retriever, document_filter, sub_queries=sub_queries)
    if not context.strip():
        return MSG_NO_CONTEXT

    context = truncate_context(context)
    prompt = (
        f"Answer the following question using the retrieved context.\n\n"
        f"Question: {query}\n\n"
        f"Retrieved Context:\n{context}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_RAG},
        {"role": "user", "content": prompt},
    ]
    return messages, 0.1, context


def generate_answer(query, return_details=False, document_filter=None, stream=False):
    """
    Generate an answer using the RAG pipeline (plan + retrieve + generate).
    General/meta questions are answered directly without retrieval; document
    questions go through the full RAG pipeline. Answers are cached per query.

    Args:
        query: The user's question.
        return_details: If True, return a dict with answer, context, and raw response.
        document_filter: Optional metadata filter to restrict search to specific documents.
        stream: If True, return an iterator of text chunks (for st.write_stream).
                Planning and retrieval run before this returns; only the final
                answer is streamed.

    Returns:
        str (default), an iterator of str (stream=True),
        or dict with 'answer', 'context', 'response' keys (return_details=True).
    """
    key = _cache_key(query, document_filter)
    if key in _answer_cache and not return_details:
        cached = _answer_cache[key]
        return iter([cached]) if stream else cached

    prepared = _prepare(query, document_filter)
    if isinstance(prepared, str):  # fixed message, no LLM answer
        if return_details:
            return {"answer": prepared, "context": "", "response": None}
        return iter([prepared]) if stream else prepared

    messages, temperature, context = prepared
    if stream and not return_details:
        return _stream_and_remember(key, messages, temperature)

    answer, response = _complete(messages, temperature)
    _remember(key, answer)
    if return_details:
        return {"answer": answer, "context": context, "response": response}
    return answer


# ─── Upload-aware Answer Generation ────────────────────────────────────────

def generate_answer_for_uploads(query: str, session_retriever, stream=False):
    """Generate an answer from user-uploaded documents.

    Simpler path than the default KB: no query planning, no metadata
    filtering, no cache (uploads differ per session) — just vector search + LLM.
    stream=True returns an iterator of text chunks instead of a string.
    """
    results = session_retriever.search(query, k=5)

    if not results:
        msg = (
            "I couldn't find relevant information in your uploaded documents. "
            "Try rephrasing your question or uploading additional files."
        )
        return iter([msg]) if stream else msg

    context = "\n\n".join(
        f"Document: {r['metadata'].get('file_name', 'unknown')}, "
        f"Page {r['metadata'].get('page_number', '?')}\n{r['document']}"
        for r in results
    )
    context = truncate_context(context)

    prompt = (
        f"Answer the following question using the retrieved context.\n\n"
        f"Question: {query}\n\n"
        f"Retrieved Context:\n{context}"
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_UPLOAD_RAG},
        {"role": "user", "content": prompt},
    ]
    if stream:
        return _stream_text(messages, 0.1)
    return _complete(messages, 0.1)[0]
