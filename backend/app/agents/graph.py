"""
LangGraph Workflow — Phase 4

Implements a supervisor-based hierarchical multi-agent graph:

    START
      |
      v
  SUPERVISOR          (classifies query → DOCUMENT | CLAUSE | RISK)
      |
  +---+---+
  |   |   |
  v   v   v
 DOC CLZ RSK         (specialist agents use RAG to retrieve + analyse)
  |   |   |
  +---+---+
      |
      v
  EXPLANATION         (synthesises answer + citations)
      |
      v
    END

Usage:
    from app.agents.graph import run_agent

    result = run_agent(user_query="What is the termination clause?", document_id="abc-123")
    # result.final_answer, result.citations, result.route, ...
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from langgraph.graph import StateGraph, START, END

from app.agents.state import AgentState
from app.agents.supervisor import supervisor_node
from app.agents.document_agent import document_agent_node
from app.agents.clause_agent import clause_agent_node
from app.agents.risk_agent import risk_agent_node
from app.agents.explanation_agent import explanation_agent_node

# ---------------------------------------------------------------------------
# Conditional edge: route after supervisor
# ---------------------------------------------------------------------------

def _route_after_supervisor(state: AgentState) -> Literal["document_agent", "clause_agent", "risk_agent"]:
    """
    Reads the `route` field set by the Supervisor node and returns the
    name of the next node to execute.
    Defaults to document_agent for any unrecognised route.
    """
    route = (state.get("route") or "DOCUMENT").upper()
    if route == "CLAUSE":
        return "clause_agent"
    if route == "RISK":
        return "risk_agent"
    return "document_agent"


# ---------------------------------------------------------------------------
# Build the compiled graph (module-level singleton)
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    builder = StateGraph(AgentState)

    # Register nodes
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("document_agent", document_agent_node)
    builder.add_node("clause_agent", clause_agent_node)
    builder.add_node("risk_agent", risk_agent_node)
    builder.add_node("explanation_agent", explanation_agent_node)

    # Entry edge: START → supervisor
    builder.add_edge(START, "supervisor")

    # Conditional routing after supervisor
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            "document_agent": "document_agent",
            "clause_agent": "clause_agent",
            "risk_agent": "risk_agent",
        },
    )

    # Specialist → explanation
    builder.add_edge("document_agent", "explanation_agent")
    builder.add_edge("clause_agent", "explanation_agent")
    builder.add_edge("risk_agent", "explanation_agent")

    # Explanation → END
    builder.add_edge("explanation_agent", END)

    return builder.compile()


# Singleton — compiled once at import time
_graph = _build_graph()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_agent(user_query: str, document_id: Optional[str] = None) -> AgentState:
    """
    Execute the full multi-agent pipeline for the given query.

    Args:
        user_query:  The user's natural language question.
        document_id: Optional document UUID to scope RAG retrieval.

    Returns:
        The final AgentState after all nodes have executed.
        Key fields: final_answer, citations, route, retrieved_chunks.

    Raises:
        ValueError: if user_query is empty.
        RuntimeError: on unrecoverable graph execution failure.
    """
    if not user_query or not user_query.strip():
        raise ValueError("user_query cannot be empty.")

    initial_state: AgentState = {
        "user_query": user_query.strip(),
        "document_id": document_id,
    }

    try:
        final_state: AgentState = _graph.invoke(initial_state)
    except Exception as exc:
        raise RuntimeError(f"Agent graph execution failed: {str(exc)}") from exc

    return final_state
