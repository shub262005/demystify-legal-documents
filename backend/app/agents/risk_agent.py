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

from app.agents.specialist_helpers import build_specialist_result, retrieve_dual_evidence
from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()


def risk_agent_node(state: AgentState) -> AgentState:
    """
    Risk & Obligation Agent node — evidence preparation only.

    Retrieves obligation-relevant chunks and KB references; sets
    specialist_result as compact metadata. The Explanation Agent generates
    the obligation-focused answer from raw chunks.
    """
    query = state.get("user_query", "").strip()
    document_id = state.get("document_id")

    chunks, kb_chunks = retrieve_dual_evidence(
        query=query,
        document_id=document_id,
        rag_service=_rag,
        kb_search_fn=search_legal_knowledge,
        agent_tag="RiskAgent",
    )

    specialist_result = build_specialist_result(
        agent_label="Risk & Obligation Agent",
        focus="Obligations, responsibilities, deadlines, risks",
        chunks=chunks,
        kb_chunks=kb_chunks,
    )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
