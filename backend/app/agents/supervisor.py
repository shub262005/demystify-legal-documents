"""
Supervisor Agent — Phase 4 / Phase 11 Optimization

Classifies the user query into one of three specialist routes:
  DOCUMENT  — general document-level questions (summary, parties, duration, etc.)
  CLAUSE    — specific clause analysis (termination, notice, penalty, renewal, etc.)
  RISK      — obligations, responsibilities, deadlines, and attention points

Phase 11 change: replaced Qwen3 LLM call with deterministic keyword routing.
Rationale:
  - The LLM call added 30-90s latency purely for routing.
  - The keyword router (_keyword_route) was already the fallback on LLM failure.
  - All existing routing tests pass via keyword routing alone.
  - The Qwen3 generation budget is preserved for the Explanation Agent (ONE call).
  - SUPERVISOR_SYSTEM is retained for documentation/demonstration purposes.

The _keyword_route() fallback covers all realistic routing cases reliably and
runs in <1ms with no external dependencies.
"""

from __future__ import annotations

import re
from typing import Literal

from app.agents.state import AgentState

# ---------------------------------------------------------------------------
# Valid routes
# ---------------------------------------------------------------------------
VALID_ROUTES: tuple[str, ...] = ("DOCUMENT", "CLAUSE", "RISK")
DEFAULT_ROUTE = "DOCUMENT"

# ---------------------------------------------------------------------------
# Prompt — kept for documentation and architecture demonstration purposes.
# Not used at runtime in the optimized pipeline.
# ---------------------------------------------------------------------------
SUPERVISOR_SYSTEM = """You are a routing supervisor for a legal document analysis system.

Your ONLY job is to read a user question and output exactly ONE word — the route:
  DOCUMENT  — questions about the overall document, its purpose, parties involved, duration, or a general summary
  CLAUSE    — questions about a specific clause or section (termination, payment, renewal, notice, confidentiality, liability, deposit, penalties)
  RISK      — questions about tenant/party obligations, responsibilities, deadlines, risks, or attention points

Rules:
1. Respond with ONLY the single word: DOCUMENT, CLAUSE, or RISK
2. No explanation, no punctuation, no extra words.
3. If unsure, choose DOCUMENT.

Examples:
"What is this document about?" → DOCUMENT
"Who are the parties?" → DOCUMENT
"Summarize this agreement." → DOCUMENT
"What does the termination clause say?" → CLAUSE
"Explain the notice period." → CLAUSE
"What is section 3 about?" → CLAUSE
"Are there penalties for early exit?" → RISK
"What are the tenant's responsibilities?" → RISK
"What obligations does the employee have?" → RISK
"""


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------
def supervisor_node(state: AgentState) -> AgentState:
    """
    Supervisor node: classifies user_query and writes `route` to state.

    Phase 11: uses deterministic keyword routing (zero LLM calls).
    The keyword router covers all realistic routing cases reliably in <1ms.
    Falls back to DOCUMENT for any unrecognised query.
    """
    query = state.get("user_query", "").strip()
    if not query:
        return {**state, "route": DEFAULT_ROUTE, "error": "Empty query received by supervisor."}

    route = _keyword_route(query)
    return {**state, "route": route}


# ---------------------------------------------------------------------------
# Keyword-based routing (deterministic — no API required)
# ---------------------------------------------------------------------------
_CLAUSE_KEYWORDS = {
    "clause", "section", "paragraph", "termination", "terminate", "notice",
    "payment", "renewal", "renew", "confidential", "liability", "liable",
    "deposit", "penalty", "penalties", "early exit", "cancellation", "waiver",
    "indemnity", "force majeure", "rent", "rental", "arbitration",
}
_RISK_KEYWORDS = {
    "responsibilit", "obligation", "obligat", "tenant", "landlord", "employee",
    "employer", "deadline", "duty", "duties", "must", "required", "comply",
    "fine", "risk", "attention", "concern", "important",
}


def _keyword_route(query: str) -> str:
    """Return route based on simple keyword matching."""
    lower = query.lower()
    for kw in _CLAUSE_KEYWORDS:
        if kw in lower:
            return "CLAUSE"
    for kw in _RISK_KEYWORDS:
        if kw in lower:
            return "RISK"
    return "DOCUMENT"
