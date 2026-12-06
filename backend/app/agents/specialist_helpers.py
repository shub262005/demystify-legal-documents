"""
Shared evidence-retrieval and formatting helpers for specialist LangGraph nodes.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple


def retrieve_dual_evidence(
    query: str,
    document_id: Optional[str],
    rag_service: Any,
    kb_search_fn: Callable[..., List[Dict[str, Any]]],
    agent_tag: str,
    doc_top_k: int = 5,
    kb_top_k: int = 3,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Retrieve top-k chunks from the user's document and supporting legal KB references.
    Logs retrieval latency and handles non-fatal retrieval errors gracefully.
    """
    t0 = time.perf_counter()

    try:
        search_result = rag_service.search_documents(
            query=query,
            document_id=document_id,
            top_k=doc_top_k,
        )
        chunks = search_result.get("results", [])
    except Exception as exc:
        print(f"[{agent_tag}] RAG retrieval error: {exc}")
        chunks = []

    try:
        kb_chunks = kb_search_fn(query=query, top_k=kb_top_k)
    except Exception as exc:
        print(f"[{agent_tag}] KB retrieval error: {exc}")
        kb_chunks = []

    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    print(
        f"[{agent_tag}] retrieval={retrieval_ms}ms, "
        f"doc_chunks={len(chunks)}, kb_chunks={len(kb_chunks)}"
    )
    return chunks, kb_chunks


def format_evidence_lines(chunks: List[Dict[str, Any]], max_chunks: int = 5) -> str:
    """Format retrieved document chunks into [Page X] evidence lines."""
    lines: List[str] = []
    for chunk in chunks[:max_chunks]:
        page = chunk.get("metadata", {}).get("page", "?")
        text = chunk.get("text", "").strip()
        if text:
            lines.append(f"[Page {page}] {text}")
    return "\n".join(lines) if lines else "No document chunks."


def build_specialist_result(
    agent_label: str,
    focus: str,
    chunks: List[Dict[str, Any]],
    kb_chunks: List[Dict[str, Any]],
    status_line: Optional[str] = None,
    extra_lines: Optional[List[str]] = None,
) -> str:
    """Build the standardized `specialist_result` string passed to ExplanationAgent."""
    if not chunks:
        return (
            f"[{agent_label}]\n"
            f"Focus: {focus}\n"
            f"Status: no_content — no relevant chunks found in indexed document."
        )

    lines = [f"[{agent_label}]", f"Focus: {focus}"]
    if extra_lines:
        lines.extend(extra_lines)
    lines.append(
        status_line
        or f"Status: {len(chunks)} document chunks retrieved, {len(kb_chunks)} KB references"
    )
    lines.append(f"Document Evidence:\n{format_evidence_lines(chunks)}")
    return "\n".join(lines)
