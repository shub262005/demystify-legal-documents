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
from typing import Any, Dict, List, Optional

from app.agents.specialist_helpers import build_specialist_result, retrieve_dual_evidence
from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()

_CLAUSE_QUERY_RE = re.compile(
    r"\b(arbitration|insurance|penalty|penalties|renewal|non-compete|non compete"
    r"|confidentiality|rent|rental|deposit|security deposit|escrow|sub-lease|sublease|sublet)\b"
)

_CLAUSE_DOC_PATTERNS: dict[str, re.Pattern[str]] = {
    "arbitration": re.compile(r"\barbitrat", re.IGNORECASE),
    "insurance": re.compile(r"\binsur", re.IGNORECASE),
    "penalty": re.compile(r"\b(penalt|liquidated damages|late fee|forfeit)", re.IGNORECASE),
    "penalties": re.compile(r"\b(penalt|liquidated damages|late fee|forfeit)", re.IGNORECASE),
    "renewal": re.compile(r"\brenew", re.IGNORECASE),
    "non-compete": re.compile(r"\bnon[- ]?compet", re.IGNORECASE),
    "non compete": re.compile(r"\bnon[- ]?compet", re.IGNORECASE),
    "confidentiality": re.compile(r"\b(confidential|non[- ]?disclosure)", re.IGNORECASE),
    "rent": re.compile(r"\brent(al|s|ed)?\b", re.IGNORECASE),
    "rental": re.compile(r"\brent(al|s|ed)?\b", re.IGNORECASE),
    "deposit": re.compile(r"\bdeposit", re.IGNORECASE),
    "security deposit": re.compile(r"\bdeposit", re.IGNORECASE),
    "escrow": re.compile(r"\bescrow", re.IGNORECASE),
    "sub-lease": re.compile(r"\b(sub[- ]?leas|sublet)", re.IGNORECASE),
    "sublease": re.compile(r"\b(sub[- ]?leas|sublet)", re.IGNORECASE),
    "sublet": re.compile(r"\b(sub[- ]?leas|sublet)", re.IGNORECASE),
}


def _detect_absent_clause(
    query: str,
    document_id: Optional[str],
    chunks: List[Dict[str, Any]],
) -> Optional[str]:
    """
    Check if a specific clause type requested in `query` is absent from the document.
    Scans `chunks` first, then falls back to the full indexed document if needed.
    """
    match = _CLAUSE_QUERY_RE.search(query.lower())
    if not match:
        return None

    target_clause = match.group(1)
    doc_pattern = _CLAUSE_DOC_PATTERNS.get(
        target_clause,
        re.compile(r"\b" + re.escape(target_clause[:6]), re.IGNORECASE),
    )
    if any(doc_pattern.search(c.get("text", "")) for c in chunks):
        return None

    if document_id:
        all_doc_chunks = _rag.vector_store.get_document_chunks(document_id, limit=500)
        if isinstance(all_doc_chunks, list):
            matched_extra = [
                c for c in all_doc_chunks
                if isinstance(c, dict) and doc_pattern.search(c.get("text", ""))
            ]
            if matched_extra:
                seen_keys = {
                    (c.get("metadata", {}).get("page"), c.get("text", "")[:80])
                    for c in chunks
                }
                for extra in matched_extra[:2]:
                    key = (extra.get("metadata", {}).get("page"), extra.get("text", "")[:80])
                    if key not in seen_keys:
                        chunks.append(extra)
                        seen_keys.add(key)
                return None

    return target_clause


def clause_agent_node(state: AgentState) -> AgentState:
    """
    Clause Analysis Agent node — evidence preparation + absent-clause detection.

    Sets specialist_result to a compact metadata string that the Explanation Agent
    uses to understand the context. Absent-clause information is encoded in the
    metadata so the Explanation Agent can relay it faithfully to the user.
    """
    query = state.get("user_query", "").strip()
    document_id = state.get("document_id")

    chunks, kb_chunks = retrieve_dual_evidence(
        query=query,
        document_id=document_id,
        rag_service=_rag,
        kb_search_fn=search_legal_knowledge,
        agent_tag="ClauseAgent",
    )

    extra_lines: Optional[List[str]] = None
    status_line: Optional[str] = None

    if chunks:
        absent_clause = _detect_absent_clause(query, document_id, chunks)
        if absent_clause:
            article = "an" if absent_clause[0].lower() in "aeiou" else "a"
            extra_lines = [
                f"Absent: {article} '{absent_clause}' clause was NOT found in the uploaded document."
            ]
            status_line = (
                f"Status: {len(chunks)} document chunks retrieved "
                f"(none contain '{absent_clause}'), {len(kb_chunks)} KB references"
            )

    specialist_result = build_specialist_result(
        agent_label="Clause Analysis Agent",
        focus="Specific clause / section analysis",
        chunks=chunks,
        kb_chunks=kb_chunks,
        status_line=status_line,
        extra_lines=extra_lines,
    )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
