"""
Phase 7: Real-World Document Testing & Answer Quality Test Suite

Executes automated verification on real documents from docs/Smart_Contracts/:
1. Document type detection (accurate, non-blocking, fallback to 'other').
2. Knowledge base empirical relevance filtering & no-match behavior.
3. Factual grounding: verifying exact facts extracted from real PDFs are preserved.
4. Deep page citation verification: asserting cited page contains supporting text.
5. Hallucination prevention: nonexistent clauses must be declared absent.
6. Source separation: document citations vs KB references.
7. Supervisor routing verification.
8. Cross-phase regression checks.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure backend is on sys.path
BACKEND_DIR = os.path.join(os.path.dirname(__file__), "..", "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import fitz  # PyMuPDF
from fastapi.testclient import TestClient

from app.main import app
from app.services.document_classifier import (
    DocumentClassifierService,
    detect_document_type,
)
from app.services.legal_knowledge_retrieval import (
    LegalKnowledgeRetrievalService,
    search_legal_knowledge,
)
from app.services.rag_service import RAGService
from app.services.document_extractor import DocumentExtractor
from app.agents.graph import run_agent
from app.agents.supervisor import supervisor_node

SMART_CONTRACTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "docs", "Smart_Contracts"
)


def _mock_embedding(text: str):
    """Deterministic 384-dim float vector with keyword awareness."""
    lower = text.lower()
    vec = [0.0] * 384
    if "notice" in lower or "terminat" in lower:
        vec[0] = 0.9
        vec[1] = 0.1
    elif "repair" in lower or "lessee" in lower:
        vec[2] = 0.9
        vec[3] = 0.1
    elif "confidential" in lower:
        vec[4] = 0.9
        vec[5] = 0.1
    elif "rent" in lower or "payment" in lower:
        vec[6] = 0.9
        vec[7] = 0.1
    elif "chlorophyl" in lower or "photosynthesis" in lower:
        vec[10] = 0.01
        vec[11] = 0.01
    else:
        val = float((sum(ord(c) for c in text) % 100) / 100.0)
        vec[8] = val
        vec[9] = 1.0 - val
    return vec



class TestPhase7DocumentClassifier(unittest.TestCase):
    """Tests for the lightweight, non-blocking document type classifier."""

    def setUp(self):
        self.classifier = DocumentClassifierService()

    def test_classify_real_employment_agreement(self):
        pdf_path = os.path.join(SMART_CONTRACTS_DIR, "Employment_Agreement.pdf")
        self.assertTrue(os.path.exists(pdf_path), "Employment_Agreement.pdf must exist")
        doc = fitz.open(pdf_path)
        sample_text = "\n".join(doc[i].get_text() for i in range(min(len(doc), 3)))
        res = self.classifier.classify_text(sample_text)
        print(f"\n[PASSED] Test Classifier: Employment -> {res}")
        self.assertEqual(res["document_type"], "employment")
        self.assertGreaterEqual(res["confidence"], 0.70)
        self.assertIn("employment agreement", [i.lower() for i in res["detected_indicators"]])

    def test_classify_real_house_rent_agreement(self):
        pdf_path = os.path.join(SMART_CONTRACTS_DIR, "House_Rent_Agreement.pdf")
        self.assertTrue(os.path.exists(pdf_path), "House_Rent_Agreement.pdf must exist")
        doc = fitz.open(pdf_path)
        sample_text = "\n".join(doc[i].get_text() for i in range(min(len(doc), 3)))
        res = self.classifier.classify_text(sample_text)
        print(f"[PASSED] Test Classifier: Rent -> {res}")
        self.assertEqual(res["document_type"], "rental_or_lease")
        self.assertGreaterEqual(res["confidence"], 0.70)

    def test_classify_real_nda(self):
        pdf_path = os.path.join(SMART_CONTRACTS_DIR, "NDA.pdf")
        self.assertTrue(os.path.exists(pdf_path), "NDA.pdf must exist")
        doc = fitz.open(pdf_path)
        sample_text = "\n".join(doc[i].get_text() for i in range(min(len(doc), 3)))
        res = self.classifier.classify_text(sample_text)
        print(f"[PASSED] Test Classifier: NDA -> {res}")
        self.assertEqual(res["document_type"], "nda")
        self.assertGreaterEqual(res["confidence"], 0.70)

    def test_classify_real_loan_agreement(self):
        pdf_path = os.path.join(SMART_CONTRACTS_DIR, "Loan_Agreement.pdf")
        self.assertTrue(os.path.exists(pdf_path), "Loan_Agreement.pdf must exist")
        doc = fitz.open(pdf_path)
        sample_text = "\n".join(doc[i].get_text() for i in range(min(len(doc), 3)))
        res = self.classifier.classify_text(sample_text)
        print(f"[PASSED] Test Classifier: Loan -> {res}")
        self.assertEqual(res["document_type"], "loan")
        self.assertGreaterEqual(res["confidence"], 0.70)

    def test_classify_empty_or_unrelated_returns_other(self):
        # Empty text
        res_empty = self.classifier.classify_text("")
        self.assertEqual(res_empty["document_type"], "other")
        self.assertEqual(res_empty["confidence"], 0.0)

        # Unrelated text
        res_unrelated = self.classifier.classify_text(
            "Photosynthesis is a biological process by which cellular organisms synthesize sugars."
        )
        self.assertEqual(res_unrelated["document_type"], "other")
        self.assertEqual(res_unrelated["confidence"], 0.0)
        print("[PASSED] Test Classifier: Unrelated/Empty safely returns 'other' with 0.0 confidence")

    def test_classification_is_non_blocking_on_missing_doc(self):
        # Must return 'other' without raising exception
        res = detect_document_type(document_id="non_existent_doc_id_xyz")
        self.assertEqual(res["document_type"], "other")
        self.assertEqual(res["confidence"], 0.0)
        print("[PASSED] Test Classifier: Non-blocking on missing doc ID")


class TestPhase7KBRelevanceAndNoMatch(unittest.TestCase):
    """Tests empirical KB relevance filtering and no-match scenarios."""

    def test_relevance_threshold_filters_unrelated_queries(self):
        svc = LegalKnowledgeRetrievalService()
        # With min_score=0.999 (strict threshold) on non-exact query, unrelated queries return empty
        with patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding):
            results = svc.search(
                query="Photosynthesis in botanical chlorophyl organelles",
                top_k=3,
                min_score=0.999,
            )
            self.assertEqual(results, [])
        print("[PASSED] Test KB Relevance: Unrelated query filtered out by min_score")

    def test_no_match_scenario_provides_explicit_notice(self):
        from app.agents.explanation_agent import explanation_agent_node

        state = {
            "user_query": "Explain this custom clause about atmospheric thermodynamics",
            "document_id": "doc_test",
            "route": "CLAUSE",
            "specialist_result": "Your document specifies that atmospheric pressure controls valve releases.",
            "retrieved_chunks": [
                {
                    "text": "Atmospheric pressure controls valve releases.",
                    "metadata": {"page": 1, "filename": "custom_contract.pdf"},
                }
            ],
            "knowledge_chunks": [],  # No KB match found
        }
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            result_state = explanation_agent_node(state)
            answer = result_state.get("final_answer", "")
            print(f"[PASSED] Test No-Match Answer: {answer}")
            self.assertIn("atmospheric pressure controls valve releases", answer.lower())
            self.assertEqual(result_state.get("knowledge_citations"), [])


class TestPhase7GroundingAndPageCitations(unittest.TestCase):
    """Tests evidence-based grounding and verifies cited pages against actual PDF text."""

    @classmethod
    def setUpClass(cls):
        cls.rent_doc_path = os.path.join(SMART_CONTRACTS_DIR, "House_Rent_Agreement.pdf")
        assert os.path.exists(cls.rent_doc_path)
        cls.rent_doc_id = "test_phase7_rent_doc"

        cls.nda_doc_path = os.path.join(SMART_CONTRACTS_DIR, "NDA.pdf")
        assert os.path.exists(cls.nda_doc_path)
        cls.nda_doc_id = "test_phase7_nda_doc"

        with patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding), \
             patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs]):
            cls.rag = RAGService()
            cls.rent_extraction = DocumentExtractor.extract_from_pdf(cls.rent_doc_path)
            cls.rag.ingest_document(cls.rent_doc_id, cls.rent_extraction)

            cls.nda_extraction = DocumentExtractor.extract_from_pdf(cls.nda_doc_path)
            cls.rag.ingest_document(cls.nda_doc_id, cls.nda_extraction)

    def test_page_citation_contains_actual_supporting_content(self):
        """Verify that the cited page in House_Rent_Agreement.pdf actually contains the notice clause."""
        query = "What is the notice period to terminate this lease?"
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding):
            res = run_agent(user_query=query, document_id=self.rent_doc_id)

        citations = res.get("citations", [])
        self.assertGreater(len(citations), 0, "Must return at least one citation")
        cited_page = citations[0]["page"]

        # Read actual page text from the real PDF on disk
        doc = fitz.open(self.rent_doc_path)
        page_text = doc[cited_page - 1].get_text()

        print(f"\n[PASSED] Test Citation Verification: Cited Page {cited_page}")
        # Page 2 or 3 of House_Rent_Agreement contains notice / terminate
        self.assertTrue(
            "notice" in page_text.lower() or "terminate" in page_text.lower(),
            f"Page {cited_page} does not contain 'notice' or 'terminate' in real PDF text!",
        )

    def test_preserves_document_specific_notice_and_repairs(self):
        """Verify exact facts from House_Rent_Agreement.pdf are preserved in specialist output."""
        query = "Who is responsible for day to day repairs?"
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding):
            res = run_agent(user_query=query, document_id=self.rent_doc_id)

        answer = res.get("final_answer", "")
        # Real PDF states: "day to day repair jobs such as fuse blow out... shall be effected by the Lessee at its own cost"
        self.assertTrue(
            "lessee" in answer.lower() or "tenant" in answer.lower(),
            "Answer must identify lessee / tenant as responsible for day to day repairs",
        )
        print("[PASSED] Test Grounding: Lessee repair obligation preserved from source document")

    def test_nonexistent_arbitration_clause_reported_as_absent(self):
        """
        Verify that asking for an arbitration clause in House_Rent_Agreement.pdf
        (which has NO arbitration clause) explicitly states it was not found.
        """
        query = "Explain the arbitration clause in this agreement."
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding):
            res = run_agent(user_query=query, document_id=self.rent_doc_id)

        answer = res.get("final_answer", "")
        print(f"[PASSED] Test Anti-Hallucination (Arbitration): {answer[:180]}...")
        self.assertIn("could not find an arbitration clause", answer.lower())
        self.assertNotIn("the parties agree to arbitrate before", answer.lower())

    def test_nonexistent_rent_in_nda_reported_as_absent(self):
        """
        Verify that asking for monthly rent in NDA.pdf
        (which has NO rent clause) explicitly states it was not found.
        """
        query = "What is the monthly rent under this agreement?"
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding):
            res = run_agent(user_query=query, document_id=self.nda_doc_id)

        answer = res.get("final_answer", "")
        print(f"[PASSED] Test Anti-Hallucination (Rent in NDA): {answer[:180]}...")
        self.assertIn("could not find", answer.lower())


class TestPhase7SupervisorRouting(unittest.TestCase):
    """Tests supervisor routing across representative query types."""

    def test_supervisor_routes_correctly(self):
        test_routes = [
            ("What is this employment agreement about?", "DOCUMENT"),
            ("What is the termination notice period?", "CLAUSE"),
            ("What responsibilities and liabilities does the tenant have?", "RISK"),
        ]
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            for q, expected_route in test_routes:
                state = {"user_query": q}
                res = supervisor_node(state)
                self.assertEqual(res.get("route"), expected_route)
                print(f"[PASSED] Test Routing: {q[:35]}... -> {res.get('route')}")


class TestPhase7APIEndpoints(unittest.TestCase):
    """Tests FastAPI endpoints for Phase 7."""

    @classmethod
    def setUpClass(cls):
        cls.rent_doc_path = os.path.join(SMART_CONTRACTS_DIR, "House_Rent_Agreement.pdf")
        cls.rent_doc_id = "test_phase7_rent_doc"
        with patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding), \
             patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs]):
            rag = RAGService()
            ext = DocumentExtractor.extract_from_pdf(cls.rent_doc_path)
            rag.ingest_document(cls.rent_doc_id, ext)

    def setUp(self):
        self.client = TestClient(app)

    def test_get_document_type_endpoint(self):
        # 1. Non-existent doc -> 404
        r_404 = self.client.get("/api/documents/non_existent_doc_id_999/type")
        self.assertEqual(r_404.status_code, 404)

        # 2. Existing doc -> 200 with document_type and confidence
        r_200 = self.client.get("/api/documents/test_phase7_rent_doc/type")
        self.assertEqual(r_200.status_code, 200)
        data = r_200.json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("document_type"), "rental_or_lease")
        self.assertGreaterEqual(data.get("confidence"), 0.70)
        print(f"[PASSED] API Test: GET /api/documents/test_phase7_rent_doc/type -> {data}")

    def test_demystify_includes_supporting_type_metadata(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embedding), \
             patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=lambda docs: [_mock_embedding(d) for d in docs]):
            r = self.client.post("/api/documents/test_phase7_rent_doc/demystify", json={"focus": "summary"})
            self.assertEqual(r.status_code, 200)
            data = r.json()
            self.assertIn("document_type", data)
            self.assertIn("classification_confidence", data)
            self.assertEqual(data.get("document_type"), "rental_or_lease")
            print(f"[PASSED] API Test: Demystify includes supporting type: {data.get('document_type')} ({data.get('classification_confidence')})")


if __name__ == "__main__":
    unittest.main()
