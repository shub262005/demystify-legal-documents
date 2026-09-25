"""
Clause Analysis Agent — Phase 4 / Phase 11 Optimization

Handles specific legal clause questions:
  - termination / cancellation
  - notice period
  - payment schedule
  - renewal options
  - confidentiality
  - liability / indemnity
  - deposit / security
  - penalties

Agent Responsibility (Phase 11):
  1. Retrieve relevant chunks from ChromaDB via RAGService.
  2. Retrieve supporting references from the legal knowledge base.
  3. Perform deterministic absent-clause detection (no LLM required).
  4. Write retrieved_chunks, knowledge_chunks, and specialist_result to state.
  5. Do NOT call Qwen3 — evidence preparation only.

The single Qwen3 generation call is consolidated in the Explanation Agent.
Absent-clause detection is fully deterministic (regex + keyword matching) and
preserves the same anti-hallucination behaviour as before.
"""

from __future__ import annotations

import re
import time

from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()


def clause_agent_node(state: AgentState) -> AgentState:
    """
    Clause Analysis Agent node — evidence preparation + absent-clause detection
    (Phase 11, zero LLM calls).

    Sets specialist_result to a compact metadata string that the Explanation Agent
    uses to understand the context. Absent-clause information is encoded in the
    metadata so the Explanation Agent can relay it faithfully to the user.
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
        print(f"[ClauseAgent] RAG retrieval error: {exc}")
        chunks = []

    # Step 2 — Retrieve supporting references from legal knowledge base
    try:
        kb_chunks = search_legal_knowledge(query=query, top_k=3)
    except Exception as exc:
        print(f"[ClauseAgent] KB retrieval error: {exc}")
        kb_chunks = []

    retrieval_ms = int((time.perf_counter() - t0) * 1000)
    print(f"[ClauseAgent] retrieval={retrieval_ms}ms, doc_chunks={len(chunks)}, kb_chunks={len(kb_chunks)}")

    if not chunks:
        specialist_result = (
            "[Clause Analysis Agent]\n"
            "Focus: Specific clause / section analysis\n"
            "Status: no_content — no relevant chunks found in indexed document."
        )
        return {
            **state,
            "retrieved_chunks": [],
            "knowledge_chunks": kb_chunks,
            "specialist_result": specialist_result,
        }

    # Step 3 — Deterministic absent-clause detection (no LLM required)
    absent_clause: str | None = None
    clause_kw_match = re.search(
        r"\b(arbitration|insurance|penalty|penalties|renewal|non-compete|non compete"
        r"|confidentiality|rent|rental|deposit|security deposit|escrow|sub-lease|sublease)\b",
        query.lower(),
    )
    if clause_kw_match:
        target_clause = clause_kw_match.group(1)
        if target_clause in ("rent", "rental"):
            stem = "rent"
        elif "deposit" in target_clause:
            stem = "deposit"
        else:
            stem = target_clause[:6].lower()
        pattern = r"\b" + re.escape(stem)
        has_match_in_doc = any(
            bool(re.search(pattern, c.get("text", "").lower())) for c in chunks
        )
        if not has_match_in_doc:
            absent_clause = target_clause

    evidence_lines = []
    for c in chunks[:5]:
        p = c.get("metadata", {}).get("page", "?")
        t = c.get("text", "").strip()
        if t:
            evidence_lines.append(f"[Page {p}] {t}")
    doc_evidence_str = "\n".join(evidence_lines) if evidence_lines else "No document chunks."

    # Step 4 — Build specialist_result metadata & evidence
    if absent_clause:
        article = "an" if absent_clause[0].lower() in "aeiou" else "a"
        specialist_result = (
            f"[Clause Analysis Agent]\n"
            f"Focus: Specific clause / section analysis\n"
            f"Absent: {article} '{absent_clause}' clause was NOT found in the uploaded document.\n"
            f"Status: {len(chunks)} document chunks retrieved (none contain '{absent_clause}'), "
            f"{len(kb_chunks)} KB references\n"
            f"Document Evidence:\n{doc_evidence_str}"
        )
    else:
        specialist_result = (
            f"[Clause Analysis Agent]\n"
            f"Focus: Specific clause / section analysis\n"
            f"Status: {len(chunks)} document chunks retrieved, {len(kb_chunks)} KB references\n"
            f"Document Evidence:\n{doc_evidence_str}"
        )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
