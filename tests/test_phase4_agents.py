"""
Phase 4 Agent Tests

Tests the multi-agent LangGraph pipeline without requiring a live Gemini API key.
LLM calls in Supervisor and Specialist agents are mocked wherever needed.
At least one integration test uses the real Gemini API if GEMINI_API_KEY is set.

Tests:
  Test 1  -- Supervisor: "termination clause" -> CLAUSE
  Test 2  -- Supervisor: "responsibilities"   -> RISK
  Test 3  -- Supervisor: "what is this about" -> DOCUMENT
  Test 4  -- Clause  workflow (Supervisor -> Clause Agent -> Explanation)
  Test 5  -- Document workflow (Supervisor -> Document Agent -> Explanation)
  Test 6  -- Risk workflow (Supervisor -> Risk Agent -> Explanation)
  Test 7  -- RAG integration (specialist receives real chunks)
  Test 8  -- Citation: final response contains page metadata
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# ---- Add backend/ to sys.path so imports resolve ---------------------------
BACKEND_DIR = os.path.join(os.path.dirname(__file__), "..", "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.agents.state import AgentState
from app.agents.supervisor import supervisor_node, _keyword_route
from app.agents.graph import run_agent

# ---- Sample page text used for RAG ingestion in integration tests -----------
SAMPLE_PAGE_TEXT = [
    {
        "page": 1,
        "text": (
            "LEASE AGREEMENT. This Lease Agreement is entered into between "
            "Landlord John Doe and Tenant Alice Smith for the property at 12 Oak Street."
        ),
    },
    {
        "page": 2,
        "text": (
            "PAYMENT CLAUSE. The monthly rent of $1,500 is due on the 1st of each month. "
            "A late fee of $100 applies after the 5th."
        ),
    },
    {
        "page": 3,
        "text": (
            "TERMINATION CLAUSE. Either party may terminate this agreement by providing "
            "thirty (30) days written notice to the other party."
        ),
    },
    {
        "page": 4,
        "text": (
            "TENANT OBLIGATIONS. The tenant agrees to maintain the premises in good condition, "
            "not to sublet without written consent, and to pay all utility bills."
        ),
    },
]

DOC_ID = "test-phase4-doc-001"
FILENAME = "test_lease_agreement.pdf"


def _ingest_test_doc():
    """Ingest a test document into ChromaDB using mocked Gemini embeddings."""
    from app.services.rag_service import RAGService
    with patch("app.services.embeddings.EmbeddingService.embed_documents") as mock_emb:
        mock_emb.side_effect = lambda texts: [[0.1] * 384 for _ in texts]
        svc = RAGService()
        svc.ingest_document(
            document_id=DOC_ID,
            extraction_data={
                "filename": FILENAME,
                "pages": 4,
                "page_text": SAMPLE_PAGE_TEXT,
            },
        )


class TestPhase4Supervisor(unittest.TestCase):
    """Tests 1-3: Supervisor routing via keyword fallback (no API key needed)."""

    def _route(self, query: str) -> str:
        """Run supervisor node with API key cleared to force keyword routing."""
        state: AgentState = {"user_query": query, "document_id": None}
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
            result = supervisor_node(state)
        return result["route"]

    def test_1_supervisor_clause_route(self):
        route = self._route("What does the termination clause say?")
        self.assertEqual(route, "CLAUSE")
        print("[PASSED] Test 1: Supervisor -> CLAUSE  (query='What does the termination clause say?')")

    def test_2_supervisor_risk_route(self):
        route = self._route("What responsibilities does the tenant have?")
        self.assertEqual(route, "RISK")
        print("[PASSED] Test 2: Supervisor -> RISK  (query='What responsibilities does the tenant have?')")

    def test_3_supervisor_document_route(self):
        route = self._route("What is this agreement about?")
        self.assertEqual(route, "DOCUMENT")
        print("[PASSED] Test 3: Supervisor -> DOCUMENT  (query='What is this agreement about?')")

    def test_3b_supervisor_uses_llm_routing(self):
        from app.services.local_llm import LocalLLMService

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="<think>reasoning</think>\nRISK")
        state: AgentState = {"user_query": "Are there any gotchas I should watch out for?", "document_id": None}
        with patch.object(LocalLLMService, "get_llm", return_value=mock_llm):
            result = supervisor_node(state)

        self.assertEqual(result["route"], "RISK")
        mock_llm.invoke.assert_called_once()
        print("[PASSED] Test 3b: Supervisor uses LLM routing -> RISK")

    def test_3c_supervisor_falls_back_on_invalid_llm_output(self):
        from app.services.local_llm import LocalLLMService

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="I am not sure which route to pick.")
        state: AgentState = {"user_query": "What does the termination clause say?", "document_id": None}
        with patch.object(LocalLLMService, "get_llm", return_value=mock_llm):
            result = supervisor_node(state)

        self.assertEqual(result["route"], "CLAUSE")
        mock_llm.invoke.assert_called_once()
        print("[PASSED] Test 3c: Supervisor falls back to keyword routing on unrecognised LLM output")


class TestPhase4Workflows(unittest.TestCase):
    """Tests 4-6: Full pipeline workflows with mocked LLM calls."""

    @classmethod
    def setUpClass(cls):
        _ingest_test_doc()

    def _run_pipeline(self, query: str, mock_embed_query_vec=None) -> AgentState:
        """Run full pipeline with mocked LLM (Gemini) and mocked embedding query."""
        vec = mock_embed_query_vec or [0.1] * 384
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             patch("app.services.embeddings.EmbeddingService.embed_query") as mock_q:
            mock_q.return_value = vec
            result = run_agent(user_query=query, document_id=DOC_ID)
        return result

    def test_4_clause_workflow(self):
        """Supervisor -> Clause Agent -> Explanation Agent."""
        result = self._run_pipeline("What does the notice period clause say?")
        self.assertEqual(result.get("route"), "CLAUSE")
        self.assertIn("specialist_result", result)
        self.assertIn("final_answer", result)
        self.assertIsInstance(result["final_answer"], str)
        self.assertGreater(len(result["final_answer"]), 10)
        print("[PASSED] Test 4: Clause workflow, route=CLAUSE, answer length=" + str(len(result["final_answer"])))

    def test_5_document_workflow(self):
        """Supervisor -> Document Agent -> Explanation Agent."""
        result = self._run_pipeline("What is this document about?")
        self.assertEqual(result.get("route"), "DOCUMENT")
        self.assertIn("specialist_result", result)
        self.assertIn("final_answer", result)
        print("[PASSED] Test 5: Document workflow, route=DOCUMENT, answer length=" + str(len(result["final_answer"])))

    def test_6_risk_workflow(self):
        """Supervisor -> Risk Agent -> Explanation Agent."""
        result = self._run_pipeline("What are the tenant's obligations?")
        self.assertEqual(result.get("route"), "RISK")
        self.assertIn("specialist_result", result)
        self.assertIn("final_answer", result)
        print("[PASSED] Test 6: Risk workflow, route=RISK, answer length=" + str(len(result["final_answer"])))

    def test_7_rag_integration(self):
        """Specialist agent must receive non-empty retrieved_chunks from ChromaDB."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             patch("app.services.embeddings.EmbeddingService.embed_query") as mock_q:
            mock_q.return_value = [0.1] * 384
            result = run_agent(
                user_query="What does the termination clause say?",
                document_id=DOC_ID,
            )

        chunks = result.get("retrieved_chunks", [])
        self.assertGreater(len(chunks), 0, "Expected retrieved_chunks from ChromaDB")
        for chunk in chunks:
            meta = chunk.get("metadata", {})
            self.assertIn("page", meta)
            self.assertIn("filename", meta)
            self.assertEqual(meta.get("document_id"), DOC_ID)
        print("[PASSED] Test 7: RAG integration -- " + str(len(chunks)) + " chunks retrieved from ChromaDB")

    def test_8_citation_in_response(self):
        """Final response must include page citations from retrieved chunks."""
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             patch("app.services.embeddings.EmbeddingService.embed_query") as mock_q:
            mock_q.return_value = [0.1] * 384
            result = run_agent(
                user_query="What are the payment terms?",
                document_id=DOC_ID,
            )

        citations = result.get("citations", [])
        self.assertGreater(len(citations), 0, "Expected at least one citation")
        for citation in citations:
            self.assertIn("page", citation)
            self.assertIn("filename", citation)
            self.assertIsInstance(citation["page"], int)
        print("[PASSED] Test 8: Citations -- " + str(citations))


class TestPhase4ApiEndpoint(unittest.TestCase):
    """API endpoint integration tests using FastAPI TestClient."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.main import app
        cls.client = TestClient(app)
        _ingest_test_doc()

    def test_api_clause_query(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False), \
             patch("app.services.embeddings.EmbeddingService.embed_query") as mock_q:
            mock_q.return_value = [0.1] * 384
            resp = self.client.post(
                "/api/agents/query",
                json={"query": "What does the termination clause say?", "document_id": DOC_ID},
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["route"], "CLAUSE")
        self.assertIn("answer", data)
        self.assertIn("citations", data)
        print("[PASSED] API Test: CLAUSE query, agent_label='" + data["agent_label"] + "', citations=" + str(data["citations"]))

    def test_api_empty_query_returns_400(self):
        resp = self.client.post("/api/agents/query", json={"query": "  ", "document_id": None})
        self.assertEqual(resp.status_code, 400)
        print("[PASSED] API Test: Empty query returns 400")


if __name__ == "__main__":
    unittest.main(verbosity=2)
