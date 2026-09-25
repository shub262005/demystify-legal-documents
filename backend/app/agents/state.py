"""
Shared agent state for the LangGraph multi-agent workflow.

This TypedDict is passed through every node in the graph and accumulates
information at each step:

  Supervisor  → sets `route`
  Specialist  → sets `retrieved_chunks`, `specialist_result`
  Explanation → sets `final_answer`, `citations`
"""

from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    # Inputs (set at graph entry)
    user_query: str
    document_id: Optional[str]

    # Supervisor output
    route: str  # "DOCUMENT" | "CLAUSE" | "RISK"

    # Specialist output
    retrieved_chunks: List[Dict[str, Any]]
    knowledge_chunks: List[Dict[str, Any]]  # Supporting chunks from legal_knowledge_base
    specialist_result: str

    # Explanation output
    final_answer: str
    citations: List[Dict[str, Any]]  # Document citations: [{"page": int, "filename": str}]
    knowledge_citations: List[Dict[str, Any]]  # KB citations: [{"source": str, "page": int, "source_type": str}]

    # Error propagation (optional)
    error: Optional[str]
