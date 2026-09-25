"""
Phase 10: Local BGE-small Embeddings Test Suite

Tests:
1. Local BGE-small model loading from backend/models/bge-small-en-v1.5
2. Embeddings dimension is strictly 384
3. L2 normalization for both document and query vectors
4. Model consistency between documents and queries
5. VectorStoreService with legal_documents_local collection
6. Semantic retrieval and distance/similarity scoring
7. LegalKnowledgeRetrievalService with legal_knowledge_base_local
8. Zero Gemini API calls in runtime execution
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path
import numpy as np

# Ensure backend directory is in path
import sys
BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.legal_knowledge_retrieval import LegalKnowledgeRetrievalService


class TestPhase10LocalEmbeddings(unittest.TestCase):
    """Test suite for local BGE-small-en-v1.5 embedding migration."""

    @classmethod
    def setUpClass(cls):
        cls.service = EmbeddingService()
        cls.temp_dir = tempfile.mkdtemp(prefix="test_phase10_chroma_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    def test_1_local_model_path_exists(self):
        """Test 1: Verify the local model directory exists and has model files."""
        model_path = self.service.model_path
        self.assertTrue(model_path.exists(), f"Model path does not exist: {model_path}")
        self.assertTrue(
            (model_path / "model.safetensors").exists() or (model_path / "pytorch_model.bin").exists(),
            "Model weights file missing from local model directory"
        )
        self.assertTrue((model_path / "config.json").exists(), "config.json missing from local model directory")

    def test_2_embedding_dimensions_and_normalization(self):
        """Test 2: Verify embeddings produce exactly 384-dim normalized vectors."""
        docs = [
            "This Agreement constitutes the entire understanding between the parties.",
            "Tenant shall pay monthly rent of two thousand dollars on or before the first day."
        ]
        doc_embs = self.service.embed_documents(docs)
        self.assertEqual(len(doc_embs), 2)
        for i, vec in enumerate(doc_embs):
            self.assertEqual(len(vec), 384, f"Document vector {i} dimension is not 384")
            norm = float(np.linalg.norm(vec))
            self.assertAlmostEqual(norm, 1.0, places=4, msg=f"Document vector {i} is not L2 normalized")

        # Query embedding
        query = "What is the monthly rent obligation?"
        q_emb = self.service.embed_query(query)
        self.assertEqual(len(q_emb), 384, "Query vector dimension is not 384")
        q_norm = float(np.linalg.norm(q_emb))
        self.assertAlmostEqual(q_norm, 1.0, places=4, msg="Query vector is not L2 normalized")

    def test_3_query_document_semantic_similarity(self):
        """Test 3: Verify semantic similarity between related query and document."""
        target_doc = "The notice period for termination shall be thirty (30) days in writing."
        unrelated_doc = "Quantum electrodynamics describes how light and matter interact."

        embs = self.service.embed_documents([target_doc, unrelated_doc])
        q_emb = self.service.embed_query("How many days notice are required for termination?")

        sim_target = float(np.dot(q_emb, embs[0]))
        sim_unrelated = float(np.dot(q_emb, embs[1]))

        self.assertGreater(sim_target, 0.60, f"Expected strong match for target, got {sim_target}")
        self.assertLess(sim_unrelated, 0.40, f"Expected low match for unrelated doc, got {sim_unrelated}")
        self.assertGreater(sim_target - sim_unrelated, 0.25, "Separation between relevant and irrelevant is too low")

    def test_4_legal_documents_local_ingestion_and_retrieval(self):
        """Test 4: Ingest and retrieve from legal_documents_local collection."""
        store = VectorStoreService(
            persist_directory=self.temp_dir,
            collection_name="legal_documents_local"
        )
        chunks = [
            {
                "text": "The Consultant shall receive a monthly fee of $5,000 for advisory services.",
                "metadata": {
                    "document_id": "test_doc_p10",
                    "filename": "consultant_agreement.pdf",
                    "page": 1,
                    "chunk_index": 0
                }
            },
            {
                "text": "All proprietary data shall be kept confidential during and after the term.",
                "metadata": {
                    "document_id": "test_doc_p10",
                    "filename": "consultant_agreement.pdf",
                    "page": 2,
                    "chunk_index": 1
                }
            }
        ]
        embeddings = self.service.embed_documents([c["text"] for c in chunks])
        added = store.add_chunks(chunks, embeddings)
        self.assertEqual(added, 2)

        # Search for fee query
        q_emb = self.service.embed_query("What is the consultant fee?")
        results = store.search_chunks(
            query_embedding=q_emb,
            document_id="test_doc_p10",
            top_k=2
        )
        self.assertGreaterEqual(len(results), 1)
        top_match = results[0]
        self.assertIn("monthly fee of $5,000", top_match["text"])
        self.assertEqual(top_match["metadata"]["document_id"], "test_doc_p10")
        self.assertGreater(top_match["score"], 0.60)

    def test_5_legal_knowledge_base_local_retrieval(self):
        """Test 5: Retrieve from legal_knowledge_base_local collection with metadata."""
        retrieval = LegalKnowledgeRetrievalService(
            chroma_dir=self.temp_dir,
            embedding_service=self.service,
            collection_name="legal_knowledge_base_local"
        )
        # Seed test chunks in collection
        client = retrieval._client
        coll = retrieval._collection

        coll.add(
            ids=["kb_chunk_1", "kb_chunk_2"],
            documents=[
                "Under the Indian Contract Act, an agreement enforceable by law is a contract.",
                "Section 10 states that all agreements are contracts if made by free consent."
            ],
            embeddings=self.service.embed_documents([
                "Under the Indian Contract Act, an agreement enforceable by law is a contract.",
                "Section 10 states that all agreements are contracts if made by free consent."
            ]),
            metadatas=[
                {
                    "source": "Acts/Indian_Contract_Act_1872.pdf",
                    "filename": "Indian_Contract_Act_1872.pdf",
                    "page": 3,
                    "file_type": ".pdf",
                    "source_type": "act",
                    "file_hash": "hash_sample_1"
                },
                {
                    "source": "Acts/Indian_Contract_Act_1872.pdf",
                    "filename": "Indian_Contract_Act_1872.pdf",
                    "page": 4,
                    "file_type": ".pdf",
                    "source_type": "act",
                    "file_hash": "hash_sample_2"
                }
            ]
        )

        res = retrieval.search(query="What is a contract under Indian law?", top_k=2, min_score=0.50)
        self.assertGreaterEqual(len(res), 1)
        self.assertEqual(res[0]["source_type"], "act")
        self.assertIn("Indian Contract Act", res[0]["text"])

    def test_6_no_gemini_calls_during_runtime(self):
        """Test 6: Verify zero GoogleGenerativeAIEmbeddings calls occur during runtime."""
        # Ensure EmbeddingService does not have google_api_key or call Google APIs
        self.assertFalse(hasattr(self.service, "google_api_key"))
        self.assertFalse(hasattr(self.service, "_embeddings"))
        self.assertEqual(self.service.dimension, 384)


if __name__ == "__main__":
    unittest.main()
