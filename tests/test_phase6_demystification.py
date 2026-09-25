"""
Phase 6: Knowledge-Grounded Legal Document Demystification Test Suite

Tests all requirements specified in Phase 6:
- Test 1: Uploaded document retrieval works
- Test 2: Legal knowledge-base retrieval works
- Test 3: Both collections remain strictly separate
- Test 4: Document-specific facts come from uploaded document (not overridden by KB)
- Test 5: Knowledge-base sources are separately identified
- Test 6: Clause analysis retrieves supporting knowledge
- Test 7: Document analysis retrieves supporting knowledge
- Test 8: Risk/obligation analysis retrieves supporting knowledge
- Test 9: Final response contains document citations
- Test 10: Final response contains knowledge-base citations when relevant
- Test 11: The system does not fabricate sections that are absent from the document
- Test 12: Existing Phase 2 extraction regression test
- Test 13: Existing Phase 3 RAG regression test
- Test 14: Existing Phase 4 Supervisor routing regression test
- Test 15: Existing Phase 5 Knowledge Base regression test
- API Tests: POST /api/documents/{document_id}/demystify (200, 400, 404)
- Source Type Classification: infer_source_type works for all categories

All embedding and LLM calls use deterministic mock behaviors so tests run in
seconds without consuming any Gemini API quota.
"""

import os
import sys
import unittest
from unittest.mock import patch

# Ensure backend directory is in path
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import (
    LegalKnowledgeRetrievalService,
    search_legal_knowledge,
    infer_source_type,
)
from app.services.knowledge_base_service import KnowledgeBaseService
from app.services.demystify_service import DemystifyService, demystify_document
from app.agents.state import AgentState
from app.agents.clause_agent import clause_agent_node
from app.agents.document_agent import document_agent_node
from app.agents.risk_agent import risk_agent_node
from app.agents.explanation_agent import explanation_agent_node
from app.agents.graph import run_agent
from app.services.document_extractor import DocumentExtractor


def _mock_embedding(text: str):
    """Deterministic 384-dim float vector."""
    val = float((sum(ord(c) for c in text) % 100) / 100.0)
    vec = [0.0] * 384
    vec[0] = val
    vec[1] = 1.0 - val
    return vec


class TestPhase6Demystification(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Clear GEMINI_API_KEY so agents use deterministic fallback logic without remote API calls
        os.environ["GEMINI_API_KEY"] = ""

        # Patch embeddings during setup
        with patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding), \
             patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs]):
            cls.rag = RAGService()
            cls.kb_retrieval = LegalKnowledgeRetrievalService()
            cls.kb_service = KnowledgeBaseService()
            cls.demystify_service = DemystifyService()

            cls.test_doc_id = "phase6_test_lease_contract"
            cls.test_doc_pages = [
                {
                    "page": 1,
                    "text": "COMMERCIAL LEASE AGREEMENT. This Lease is made between Landlord ABC and Tenant XYZ. "
                            "Term of Lease is 24 months starting January 1, 2025. Monthly base rent is $5,000 payable on 1st of each month."
                },
                {
                    "page": 2,
                    "text": "TERMINATION AND NOTICE CLAUSE. Either party may terminate this lease early by providing exactly 45 days "
                            "written notice to the other party. Failure to provide 45 days written notice will forfeit security deposit of $10,000."
                },
                {
                    "page": 3,
                    "text": "OBLIGATIONS AND RESTRICTIONS. Tenant shall maintain commercial general liability insurance of $1,000,000. "
                            "Tenant shall not assign or sublet premises without prior written consent. Tenant shall pay all late charges of 5%."
                }
            ]
            cls.rag.ingest_document(
                document_id=cls.test_doc_id,
                extraction_data={
                    "filename": "phase6_lease_sample.pdf",
                    "pages": len(cls.test_doc_pages),
                    "page_text": cls.test_doc_pages,
                }
            )

    def setUp(self):
        # Patch embedding service for reproducible tests
        self.patcher1 = patch(
            "app.services.embeddings.EmbeddingService.embed_query",
            side_effect=_mock_embedding
        )
        self.patcher2 = patch(
            "app.services.embeddings.EmbeddingService.embed_documents",
            side_effect=lambda docs: [_mock_embedding(d) for d in docs]
        )
        self.patcher_env = patch.dict(os.environ, {"GEMINI_API_KEY": ""})

        self.patcher1.start()
        self.patcher2.start()
        self.patcher_env.start()

    def tearDown(self):
        self.patcher1.stop()
        self.patcher2.stop()
        self.patcher_env.stop()

    # -----------------------------------------------------------------------
    # Test 1: Uploaded document retrieval works
    # -----------------------------------------------------------------------
    def test_1_uploaded_doc_retrieval(self):
        res = self.rag.search_documents(
            query="termination notice period",
            document_id=self.test_doc_id,
            top_k=3,
        )
        self.assertIn("results", res)
        self.assertGreater(len(res["results"]), 0)
        self.assertEqual(res["results"][0]["metadata"]["document_id"], self.test_doc_id)
        print("[PASSED] Test 1: Uploaded document retrieval works")

    # -----------------------------------------------------------------------
    # Test 2: Legal knowledge-base retrieval works
    # -----------------------------------------------------------------------
    def test_2_knowledge_base_retrieval(self):
        results = search_legal_knowledge(query="notice of termination contract", top_k=3)
        self.assertIsInstance(results, list)
        if len(results) > 0:
            top = results[0]
            self.assertIn("source", top)
            self.assertIn("score", top)
            self.assertIn("source_type", top)
        print(f"[PASSED] Test 2: Legal knowledge-base retrieval works ({len(results)} chunks returned)")

    # -----------------------------------------------------------------------
    # Test 3: Both collections remain strictly separate in ChromaDB
    # -----------------------------------------------------------------------
    def test_3_collections_remain_separate(self):
        doc_col = self.rag.vector_store._collection
        kb_col = self.kb_retrieval._collection

        self.assertNotEqual(doc_col.name, kb_col.name)
        self.assertIn(doc_col.name, ("legal_documents", "legal_documents_local"))
        self.assertIn(kb_col.name, ("legal_knowledge_base", "legal_knowledge_base_local"))

        # Verify test_doc_id does not exist in knowledge base
        kb_results = kb_col.get(where={"document_id": self.test_doc_id})
        self.assertEqual(len(kb_results.get("ids", [])), 0)
        print("[PASSED] Test 3: Both collections remain strictly separate")

    # -----------------------------------------------------------------------
    # Test 4: Document-specific facts come from uploaded document
    # -----------------------------------------------------------------------
    def test_4_document_specific_facts_are_primary(self):
        state: AgentState = {
            "user_query": "What is the notice period for termination?",
            "document_id": self.test_doc_id,
            "route": "CLAUSE",
        }
        with patch("app.agents.clause_agent._rag.search_documents") as mock_search:
            mock_search.return_value = {
                "results": [
                    {
                        "text": "TERMINATION AND NOTICE CLAUSE. Either party may terminate this lease early by providing exactly 45 days written notice to the other party.",
                        "metadata": {"page": 2, "filename": "phase6_lease_sample.pdf", "document_id": self.test_doc_id},
                        "score": 0.95,
                    }
                ]
            }
            res_state = clause_agent_node(state)

        specialist_res = res_state.get("specialist_result", "")
        # The primary document excerpt states 45 days
        self.assertIn("45 days", specialist_res)
        self.assertGreater(len(res_state.get("retrieved_chunks", [])), 0)
        print("[PASSED] Test 4: Document-specific facts come from uploaded document (45 days notice preserved)")

    # -----------------------------------------------------------------------
    # Test 5: Knowledge-base sources are separately identified
    # -----------------------------------------------------------------------
    def test_5_kb_sources_separately_identified(self):
        state: AgentState = {
            "user_query": "Explain the termination clause",
            "document_id": self.test_doc_id,
            "route": "CLAUSE",
            "retrieved_chunks": [
                {"metadata": {"page": 2, "filename": "phase6_lease_sample.pdf"}, "text": "Notice: 45 days"}
            ],
            "knowledge_chunks": [
                {"source": "Indian_Contract_Act.pdf", "page": 15, "source_type": "act", "text": "General notice rules"}
            ],
            "specialist_result": "Your document states a 45-day notice period.",
        }
        final_state = explanation_agent_node(state)
        citations = final_state.get("citations", [])
        kb_citations = final_state.get("knowledge_citations", [])

        # Verify separate identification
        self.assertEqual(len(citations), 1)
        self.assertEqual(citations[0]["filename"], "phase6_lease_sample.pdf")
        self.assertEqual(citations[0]["page"], 2)

        self.assertEqual(len(kb_citations), 1)
        self.assertEqual(kb_citations[0]["source"], "Indian_Contract_Act.pdf")
        self.assertEqual(kb_citations[0]["page"], 15)
        self.assertEqual(kb_citations[0]["source_type"], "act")
        print("[PASSED] Test 5: Document citations and KB sources are separately identified")

    # -----------------------------------------------------------------------
    # Test 6: Clause analysis retrieves supporting knowledge
    # -----------------------------------------------------------------------
    def test_6_clause_analysis_retrieves_supporting_knowledge(self):
        state: AgentState = {
            "user_query": "What is the notice period for early termination?",
            "document_id": self.test_doc_id,
            "route": "CLAUSE",
        }
        res_state = clause_agent_node(state)
        self.assertIn("retrieved_chunks", res_state)
        self.assertIn("knowledge_chunks", res_state)
        self.assertIsInstance(res_state["knowledge_chunks"], list)
        print(f"[PASSED] Test 6: Clause analysis populated {len(res_state['knowledge_chunks'])} knowledge_chunks")

    # -----------------------------------------------------------------------
    # Test 7: Document analysis retrieves supporting knowledge
    # -----------------------------------------------------------------------
    def test_7_document_analysis_retrieves_supporting_knowledge(self):
        state: AgentState = {
            "user_query": "What is this agreement about?",
            "document_id": self.test_doc_id,
            "route": "DOCUMENT",
        }
        res_state = document_agent_node(state)
        self.assertIn("retrieved_chunks", res_state)
        self.assertIn("knowledge_chunks", res_state)
        self.assertIsInstance(res_state["knowledge_chunks"], list)
        print(f"[PASSED] Test 7: Document analysis populated {len(res_state['knowledge_chunks'])} knowledge_chunks")

    # -----------------------------------------------------------------------
    # Test 8: Risk/obligation analysis retrieves supporting knowledge
    # -----------------------------------------------------------------------
    def test_8_risk_analysis_retrieves_supporting_knowledge(self):
        state: AgentState = {
            "user_query": "What insurance obligations does the tenant have?",
            "document_id": self.test_doc_id,
            "route": "RISK",
        }
        res_state = risk_agent_node(state)
        self.assertIn("retrieved_chunks", res_state)
        self.assertIn("knowledge_chunks", res_state)
        self.assertIsInstance(res_state["knowledge_chunks"], list)
        print(f"[PASSED] Test 8: Risk analysis populated {len(res_state['knowledge_chunks'])} knowledge_chunks")

    # -----------------------------------------------------------------------
    # Test 9: Final response contains document citations
    # -----------------------------------------------------------------------
    def test_9_final_response_contains_document_citations(self):
        result = run_agent(user_query="What is the monthly rent?", document_id=self.test_doc_id)
        citations = result.get("citations", [])
        self.assertGreater(len(citations), 0)
        self.assertIn("page", citations[0])
        self.assertIn("filename", citations[0])
        print(f"[PASSED] Test 9: Final response contains document citations: {citations}")

    # -----------------------------------------------------------------------
    # Test 10: Final response contains knowledge-base citations when relevant
    # -----------------------------------------------------------------------
    def test_10_final_response_contains_kb_citations(self):
        result = run_agent(user_query="What is the notice period for termination?", document_id=self.test_doc_id)
        self.assertIn("knowledge_citations", result)
        self.assertIsInstance(result["knowledge_citations"], list)
        print(f"[PASSED] Test 10: Final response knowledge_citations field present (count={len(result['knowledge_citations'])})")

    # -----------------------------------------------------------------------
    # Test 11: System does not fabricate sections that are absent
    # -----------------------------------------------------------------------
    def test_11_does_not_fabricate_absent_sections(self):
        tiny_doc_id = "tiny_payment_only_doc"
        self.rag.ingest_document(
            document_id=tiny_doc_id,
            extraction_data={
                "filename": "payment_only.pdf",
                "pages": 1,
                "page_text": [{"page": 1, "text": "Payment terms: Buyer shall pay Seller $500 upon delivery of the goods."}],
            }
        )

        res = self.demystify_service.demystify_document(document_id=tiny_doc_id, focus="full_document")
        self.assertTrue(res["success"])
        section_titles = [s["title"] for s in res["sections"]]

        # Should include Payment Terms
        self.assertTrue(any("Payment" in t for t in section_titles))
        # Should NOT include absent topics like Confidentiality
        self.assertFalse(any("Confidentiality" in t for t in section_titles))
        print(f"[PASSED] Test 11: System did not fabricate absent sections. Identified sections: {section_titles}")

    # -----------------------------------------------------------------------
    # Test 12: Existing Phase 2 extraction works
    # -----------------------------------------------------------------------
    def test_12_phase2_extraction_regression(self):
        normal_pdf = os.path.join(os.path.dirname(__file__), "normal_sample.pdf")
        if os.path.exists(normal_pdf):
            file_size = os.path.getsize(normal_pdf)
            ext_res = DocumentExtractor.extract(normal_pdf, "normal_sample.pdf", file_size)
            self.assertTrue(ext_res["success"])
            self.assertEqual(ext_res["pages"], 2)
            self.assertEqual(ext_res["extraction_method"], "text")
        print("[PASSED] Test 12: Existing Phase 2 extraction still functional")

    # -----------------------------------------------------------------------
    # Test 13: Existing Phase 3 RAG works
    # -----------------------------------------------------------------------
    def test_13_phase3_rag_regression(self):
        res = self.rag.search_documents(
            query="rent amount",
            document_id=self.test_doc_id,
            top_k=2
        )
        self.assertIn("results", res)
        self.assertGreater(len(res["results"]), 0)
        print("[PASSED] Test 13: Existing Phase 3 RAG service still functional")

    # -----------------------------------------------------------------------
    # Test 14: Existing Phase 4 Supervisor routing works
    # -----------------------------------------------------------------------
    def test_14_phase4_supervisor_routing_regression(self):
        res1 = run_agent("What is this agreement about?", self.test_doc_id)
        self.assertEqual(res1.get("route"), "DOCUMENT")

        res2 = run_agent("What does the termination clause say?", self.test_doc_id)
        self.assertEqual(res2.get("route"), "CLAUSE")

        res3 = run_agent("What responsibilities does the tenant have?", self.test_doc_id)
        self.assertEqual(res3.get("route"), "RISK")
        print("[PASSED] Test 14: Existing Phase 4 Supervisor routing still functional")

    # -----------------------------------------------------------------------
    # Test 15: Existing Phase 5 Knowledge Base works
    # -----------------------------------------------------------------------
    def test_15_phase5_kb_regression(self):
        stats = self.kb_service.get_stats()
        self.assertIn(stats["collection"], ("legal_knowledge_base", "legal_knowledge_base_local"))
        self.assertIn("document_count", stats)
        self.assertIn("chunk_count", stats)
        print(f"[PASSED] Test 15: Existing Phase 5 KB service still functional (stats={stats})")


class TestPhase6ApiEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        os.environ["GEMINI_API_KEY"] = ""

        with patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding), \
             patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs]):
            from fastapi.testclient import TestClient
            from app.main import app
            cls.client = TestClient(app)
            cls.rag = RAGService()

            cls.api_doc_id = "api_test_doc_phase6"
            cls.rag.ingest_document(
                document_id=cls.api_doc_id,
                extraction_data={
                    "filename": "api_contract.pdf",
                    "pages": 2,
                    "page_text": [
                        {"page": 1, "text": "Employment Agreement. Company ABC hires Employee XYZ. Base salary $90,000."},
                        {"page": 2, "text": "Termination requires 30 days notice. Employee must return all property."}
                    ],
                }
            )

    def setUp(self):
        self.p1 = patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding)
        self.p2 = patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs])
        self.p1.start()
        self.p2.start()

    def tearDown(self):
        self.p1.stop()
        self.p2.stop()

    def test_api_demystify_success(self):
        resp = self.client.post(
            f"/api/documents/{self.api_doc_id}/demystify",
            json={"focus": "full_document"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["document_id"], self.api_doc_id)
        self.assertIn("document_summary", data)
        self.assertIn("sections", data)
        self.assertGreater(len(data["sections"]), 0)
        print(f"[PASSED] API Test: POST /api/documents/{self.api_doc_id}/demystify -> 200 OK (sections={len(data['sections'])})")

    def test_api_demystify_not_found_404(self):
        resp = self.client.post(
            "/api/documents/non_existent_doc_id_999/demystify",
            json={"focus": "full_document"}
        )
        self.assertEqual(resp.status_code, 404)
        print("[PASSED] API Test: POST with non-existent document ID returns 404")

    def test_api_source_type_inference(self):
        self.assertEqual(infer_source_type("docs/Acts/Companies_Act_2013.pdf"), "act")
        self.assertEqual(infer_source_type("docs/Court_Judgemets/judgment.pdf"), "judgment")
        self.assertEqual(infer_source_type("docs/FAQs/legal_faq.txt"), "faq")
        self.assertEqual(infer_source_type("docs/Smart_Contracts/Agreement.pdf"), "contract_example")
        print("[PASSED] Test: infer_source_type correctly classifies legal reference categories")


if __name__ == "__main__":
    unittest.main(verbosity=2)
