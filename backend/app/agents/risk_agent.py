"""
Risk & Obligation Agent — Phase 4 / Phase 11 Optimization

Identifies obligations, responsibilities, and attention points in the uploaded document:
  - payment obligations and deadlines
  - notice periods
  - penalties and conditions
  - termination responsibilities
  - tenant / employee / party duties
  - unusual or important clauses worth reviewing

Agent Responsibility (Phase 11):
  1. Retrieve relevant chunks from ChromaDB via RAGService.
  2. Retrieve supporting references from the legal knowledge base.
  3. Write retrieved_chunks, knowledge_chunks, and specialist_result to state.
  4. Do NOT call Qwen3 — evidence preparation only.

The single Qwen3 generation call is consolidated in the Explanation Agent.
The risk/obligation framing is embedded in the Explanation Agent's system prompt
when route == "RISK", ensuring the same obligation-focused output.

IMPORTANT DISCLAIMER:
This agent identifies what the document says about obligations and important clauses.
It does NOT determine whether terms are legally valid, enforceable, or compliant.
"""

from __future__ import annotations

import time

from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()


def risk_agent_node(state: AgentState) -> AgentState:
    """
    Risk & Obligation Agent node — evidence preparation only (Phase 11,
    zero LLM calls).

    Retrieves obligation-relevant chunks and KB references; sets
    specialist_result as compact metadata. The Explanation Agent generates
    the obligation-focused answer from raw chunks.
    """
    t0 = time.perf_counter()
    query = state.get("user_query", "").strip()
    document_id = state.get("document_id")

    # Step 1 — Retrieve relevant chunks from uploaded document in ChromaDB
    try:
        search_result = _rag.search_documents(
            query=query,
            document_id=document_id,
            top_k=5,
        )
        chunks = search_result.get("results", [])
    except Exception as exc:
        print(f"[RiskAgent] RAG retrieval error: {exc}")
        chunks = []

    # Step 2 — Retrieve supporting references from legal knowledge base
    try:
        kb_chunks = search_legal_knowledge(query=query, top_k=3)
    except Exception as exc:
        print(f"[RiskAgent] KB retrieval error: {exc}")
        kb_chunks = []

    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[RiskAgent] retrieval={retrieval_ms}ms, doc_chunks={len(chunks)}, kb_chunks={len(kb_chunks)}")

    evidence_lines = []
    for c in chunks[:5]:
        p = c.get("metadata", {}).get("page", "?")
        t = c.get("text", "").strip()
        if t:
            evidence_lines.append(f"[Page {p}] {t}")
    doc_evidence_str = "\n".join(evidence_lines) if evidence_lines else "No document chunks."

    if not chunks:
        specialist_result = (
            "[Risk & Obligation Agent]\n"
            "Focus: Obligations, responsibilities, deadlines, risks\n"
            "Status: no_content — no relevant chunks found in indexed document."
        )
    else:
        specialist_result = (
            f"[Risk & Obligation Agent]\n"
            f"Focus: Obligations, responsibilities, deadlines, risks\n"
            f"Status: {len(chunks)} document chunks retrieved, {len(kb_chunks)} KB references\n"
            f"Document Evidence:\n{doc_evidence_str}"
        )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
