"""
Supervisor Agent

Classifies the user query into one of three specialist routes using the local
Qwen3 LLM via LocalLLMService, with deterministic keyword routing as a
fallback when the LLM is unavailable or returns an unrecognised route:
  DOCUMENT  — general document-level questions (summary, parties, duration, etc.)
  CLAUSE    — specific clause analysis (termination, notice, penalty, renewal, etc.)
  RISK      — obligations, responsibilities, deadlines, and attention points
"""

from __future__ import annotations

import re
import time
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.agents.state import AgentState
from app.services.local_llm import LocalLLMService

# ---------------------------------------------------------------------------
# Valid routes
# ---------------------------------------------------------------------------
VALID_ROUTES: tuple[str, ...] = ("DOCUMENT", "CLAUSE", "RISK")
DEFAULT_ROUTE = "DOCUMENT"

# ---------------------------------------------------------------------------
# System prompt for LLM-based query routing
# ---------------------------------------------------------------------------
SUPERVISOR_SYSTEM = """You are a routing supervisor for a legal document analysis system.

Your ONLY job is to read a user question and output exactly ONE word — the route:
  DOCUMENT  — questions about the overall document, its purpose, parties involved, duration, or a general summary
  CLAUSE    — questions asking what a specific named clause or section states (termination, payment, renewal, notice, confidentiality, deposit)
  RISK      — questions about party obligations, responsibilities, liabilities, penalties, deadlines, risks, or attention points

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


def _parse_route(raw_text: str) -> Optional[str]:
    """Extract a valid route token (DOCUMENT, CLAUSE, RISK) from LLM output."""
    stripped = raw_text.strip()
    upper = stripped.upper()
    if upper in VALID_ROUTES:
        return upper

    upper_match = re.search(r"\b(DOCUMENT|CLAUSE|RISK)\b", stripped)
    if upper_match:
        return upper_match.group(1)

    if len(stripped.split()) <= 3:
        any_case_match = re.search(r"\b(DOCUMENT|CLAUSE|RISK)\b", upper)
        if any_case_match:
            return any_case_match.group(1)

    return None


def _parse_route(raw_text: str) -> Optional[str]:
    """Extract a valid route token (DOCUMENT, CLAUSE, RISK) from LLM output."""
    cleaned = raw_text.strip().upper()
    if cleaned in VALID_ROUTES:
        return cleaned

    match = re.search(r"\b(DOCUMENT|CLAUSE|RISK)\b", cleaned)
    if match:
        return match.group(1)
    return None


# ---------------------------------------------------------------------------
# Node function
# ---------------------------------------------------------------------------
def supervisor_node(state: AgentState) -> AgentState:
    """
    Supervisor node: classifies user_query using the local LLM and writes `route` to state.

    Falls back to deterministic keyword routing (_keyword_route) if the LLM is
    disabled, unreachable, raises an error, or returns an unrecognised route.
    """
    query = state.get("user_query", "").strip()
    if not query:
        return {
            **state,
            "route": DEFAULT_ROUTE,
            "error": "Empty query received by supervisor.",
        }

    t0 = time.perf_counter()
    try:
        llm = LocalLLMService().get_llm()
        messages = [
            SystemMessage(content=SUPERVISOR_SYSTEM),
            HumanMessage(content=query),
        ]
        response = llm.invoke(messages)
        raw_content = getattr(response, "content", response)
        cleaned = LocalLLMService.clean_llm_response(raw_content)
        parsed_route = _parse_route(cleaned)
        if parsed_route is not None:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            print(f"[Supervisor] llm_route={parsed_route} ({elapsed_ms}ms)")
            return {**state, "route": parsed_route}

        print(
            f"[Supervisor] Unrecognised LLM route {cleaned!r}; falling back to keyword routing."
        )
    except Exception as exc:
        print(
            f"[Supervisor] LLM routing error ({exc}); falling back to keyword routing."
        )

    route = _keyword_route(query)
    return {**state, "route": route}


# ---------------------------------------------------------------------------
# Keyword-based routing (deterministic — no API required)
# ---------------------------------------------------------------------------
_CLAUSE_KEYWORDS = {
    "clause",
    "section",
    "paragraph",
    "termination",
    "terminate",
    "notice",
    "payment",
    "renewal",
    "renew",
    "confidential",
    "deposit",
    "early exit",
    "cancellation",
    "waiver",
    "indemnity",
    "force majeure",
    "rent",
    "rental",
    "arbitration",
}
_RISK_KEYWORDS = {
    "responsibilit",
    "obligation",
    "obligat",
    "tenant",
    "landlord",
    "employee",
    "employer",
    "deadline",
    "duty",
    "duties",
    "must",
    "required",
    "comply",
    "fine",
    "risk",
    "attention",
    "concern",
    "important",
    "penalty",
    "penalties",
    "liability",
    "liabilities",
    "liable",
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
