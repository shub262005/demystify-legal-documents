"""
Document Analysis Agent — Phase 4 / Phase 11 Optimization

Handles general document-level questions:
  - "What is this document about?"
  - "Who are the parties?"
  - "What is the contract duration?"
  - "Give me a summary of the important sections."

Agent Responsibility (Phase 11):
  - Retrieve top-k chunks from ChromaDB via RAGService.
  - Retrieve supporting references from the legal knowledge base.
  - Write retrieved_chunks, knowledge_chunks, and specialist_result to state.
  - Do NOT call Qwen3 — evidence preparation only.

The single Qwen3 generation call is consolidated in the Explanation Agent,
which receives the raw chunks and builds the final answer from them directly.
This eliminates one redundant LLM call per query (~30-90s saved).
"""

from __future__ import annotations

import time

from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()


def document_agent_node(state: AgentState) -> AgentState:
    """
    Document Analysis Agent node — evidence preparation only (Phase 11).

    Retrieves document chunks and KB references; sets specialist_result as a
    compact metadata string. The Explanation Agent synthesises the final answer.
    """
    t0 = time.perf_counter()
    query = state.get("user_query", "").strip()
    document_id = state.get("document_id")

    # Step 1 — Retrieve relevant chunks from uploaded document
    try:
        search_result = _rag.search_documents(
            query=query,
            document_id=document_id,
            top_k=5,
        )
        chunks = search_result.get("results", [])
    except Exception as exc:
        print(f"[DocumentAgent] RAG retrieval error: {exc}")
        chunks = []

    # Step 2 — Retrieve supporting references from legal knowledge base
    try:
        kb_chunks = search_legal_knowledge(query=query, top_k=3)
    except Exception as exc:
        print(f"[DocumentAgent] KB retrieval error: {exc}")
        kb_chunks = []

    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[DocumentAgent] retrieval={retrieval_ms}ms, doc_chunks={len(chunks)}, kb_chunks={len(kb_chunks)}")

    evidence_lines = []
    for c in chunks[:5]:
        p = c.get("metadata", {}).get("page", "?")
        t = c.get("text", "").strip()
        if t:
            evidence_lines.append(f"[Page {p}] {t}")
    doc_evidence_str = "\n".join(evidence_lines) if evidence_lines else "No document chunks."

    if not chunks:
        specialist_result = (
            "[Document Analysis Agent]\n"
            "Focus: General document understanding\n"
            "Status: no_content — no relevant chunks found in indexed document."
        )
    else:
        specialist_result = (
            f"[Document Analysis Agent]\n"
            f"Focus: General document understanding\n"
            f"Status: {len(chunks)} document chunks retrieved, {len(kb_chunks)} KB references\n"
            f"Document Evidence:\n{doc_evidence_str}"
        )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
