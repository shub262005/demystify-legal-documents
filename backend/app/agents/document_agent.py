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

from app.agents.specialist_helpers import build_specialist_result, retrieve_dual_evidence
from app.agents.state import AgentState
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge

_rag = RAGService()


def document_agent_node(state: AgentState) -> AgentState:
    """
    Document Analysis Agent node — evidence preparation only.

    Retrieves document chunks and KB references; sets specialist_result as a
    compact metadata string. The Explanation Agent synthesises the final answer.
    """
    query = state.get("user_query", "").strip()
    document_id = state.get("document_id")

    chunks, kb_chunks = retrieve_dual_evidence(
        query=query,
        document_id=document_id,
        rag_service=_rag,
        kb_search_fn=search_legal_knowledge,
        agent_tag="DocumentAgent",
    )

    specialist_result = build_specialist_result(
        agent_label="Document Analysis Agent",
        focus="General document understanding",
        chunks=chunks,
        kb_chunks=kb_chunks,
    )

    return {
        **state,
        "retrieved_chunks": chunks,
        "knowledge_chunks": kb_chunks,
        "specialist_result": specialist_result,
    }
