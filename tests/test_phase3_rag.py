import os
import sys
import shutil
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from app.services.chunking import DocumentChunker
from app.services.vector_store import VectorStoreService, COLLECTION_NAME
from app.services.rag_service import RAGService


class TestPhase3RAG(unittest.TestCase):

    def setUp(self):
        self.chunker = DocumentChunker(chunk_size=200, chunk_overlap=30)
        self.test_doc_id_a = "doc-aaa-111"
        self.test_doc_id_b = "doc-bbb-222"
        self.test_filename_a = "lease_agreement_a.pdf"
        self.test_filename_b = "employment_contract_b.pdf"

        self.sample_page_text_a = [
            {
                "page": 1,
                "text": "LEASE AGREEMENT. This Lease Agreement is made between Landlord John Doe and Tenant Alice Smith."
            },
            {
                "page": 2,
                "text": "TERMINATION CLAUSE. The tenant must provide thirty days written notice prior to lease cancellation."
            }
        ]

        self.sample_page_text_b = [
            {
                "page": 1,
                "text": "EMPLOYMENT CONTRACT. Employee Bob Jones is hired as a Senior Software Engineer."
            },
            {
                "page": 2,
                "text": "CONFIDENTIALITY AGREEMENT. Employee agrees not to disclose trade secrets for two years."
            }
        ]

    def test_1_chunking_metadata_preservation(self):
        """Test 1: Verify chunking splits pages and preserves page number and document_id metadata."""
        chunks = self.chunker.chunk_page_texts(
            page_texts=self.sample_page_text_a,
            document_id=self.test_doc_id_a,
            filename=self.test_filename_a
        )

        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIn("text", chunk)
            self.assertIn("metadata", chunk)
            meta = chunk["metadata"]
            self.assertEqual(meta["document_id"], self.test_doc_id_a)
            self.assertEqual(meta["filename"], self.test_filename_a)
            self.assertIn(meta["page"], [1, 2])
            self.assertIsInstance(meta["chunk_index"], int)
        print("[PASSED] Test 1: Page-aware Chunking & Metadata Preservation")

    @patch("app.services.embeddings.EmbeddingService.embed_documents")
    def test_2_ingestion(self, mock_embed_docs):
        """Test 2: Ingest document and verify chunks are created."""
        mock_embed_docs.side_effect = lambda texts: [[0.1] * 384 for _ in texts]

        rag_service = RAGService()
        extraction_data_a = {
            "filename": self.test_filename_a,
            "pages": 2,
            "page_text": self.sample_page_text_a
        }

        res = rag_service.ingest_document(
            document_id=self.test_doc_id_a,
            extraction_data=extraction_data_a
        )

        self.assertTrue(res["success"])
        self.assertEqual(res["document_id"], self.test_doc_id_a)
        self.assertGreater(res["chunks_created"], 0)
        print(f"[PASSED] Test 2: Document Ingestion (chunks_created = {res['chunks_created']})")

    @patch("app.services.embeddings.EmbeddingService.embed_documents")
    def test_3_chromadb_persistence(self, mock_embed_docs):
        """Test 3: Verify chunks are persisted in ChromaDB directory."""
        mock_embed_docs.side_effect = lambda texts: [[0.1] * 384 for _ in texts]

        rag_service = RAGService()
        res = rag_service.ingest_document(
            document_id=self.test_doc_id_a,
            extraction_data={
                "filename": self.test_filename_a,
                "pages": 2,
                "page_text": self.sample_page_text_a
            }
        )

        self.assertGreater(res["chunks_created"], 0)
        # Check persist directory and ChromaDB collection count
        self.assertTrue(os.path.exists(rag_service.vector_store.persist_directory))
        count = rag_service.vector_store._collection.count()
        self.assertGreater(count, 0)
        print(f"[PASSED] Test 3: ChromaDB Persistence (stored records in collection = {count})")

    @patch("app.services.embeddings.EmbeddingService.embed_documents")
    @patch("app.services.embeddings.EmbeddingService.embed_query")
    def test_4_semantic_search(self, mock_embed_query, mock_embed_docs):
        """Test 4: Verify semantic search returns relevant chunks with page metadata."""
        mock_embed_docs.side_effect = lambda texts: [[0.1 if "notice" in t.lower() else 0.01] * 384 for t in texts]
        mock_embed_query.return_value = [0.1] * 384

        rag_service = RAGService()
        rag_service.ingest_document(
            document_id=self.test_doc_id_a,
            extraction_data={
                "filename": self.test_filename_a,
                "pages": 2,
                "page_text": self.sample_page_text_a
            }
        )

        search_res = rag_service.search_documents(
            query="What is the notice period?",
            document_id=self.test_doc_id_a,
            top_k=5
        )

        self.assertEqual(search_res["query"], "What is the notice period?")
        self.assertGreater(len(search_res["results"]), 0)
        top_result = search_res["results"][0]
        self.assertIn("metadata", top_result)
        self.assertEqual(top_result["metadata"]["filename"], self.test_filename_a)
        print("[PASSED] Test 4: Semantic Search & Page Citation Metadata")

    @patch("app.services.embeddings.EmbeddingService.embed_documents")
    @patch("app.services.embeddings.EmbeddingService.embed_query")
    def test_5_document_filtering(self, mock_embed_query, mock_embed_docs):
        """Test 5: Ingest Document A and Document B. Search with document_id=A and verify only Document A chunks returned."""
        mock_embed_docs.side_effect = lambda texts: [[0.05] * 384 for _ in texts]
        mock_embed_query.return_value = [0.05] * 384

        rag_service = RAGService()

        # Ingest Document A
        rag_service.ingest_document(
            document_id=self.test_doc_id_a,
            extraction_data={
                "filename": self.test_filename_a,
                "pages": 2,
                "page_text": self.sample_page_text_a
            }
        )

        # Ingest Document B
        rag_service.ingest_document(
            document_id=self.test_doc_id_b,
            extraction_data={
                "filename": self.test_filename_b,
                "pages": 2,
                "page_text": self.sample_page_text_b
            }
        )

        # Search specifically for Document A
        res_a = rag_service.search_documents(
            query="agreement contract",
            document_id=self.test_doc_id_a,
            top_k=5
        )

        self.assertGreater(len(res_a["results"]), 0)
        for item in res_a["results"]:
            self.assertEqual(item["metadata"]["document_id"], self.test_doc_id_a)
            self.assertEqual(item["metadata"]["filename"], self.test_filename_a)

        print("[PASSED] Test 5: Document Filtering Isolation (Document A vs Document B)")

    def test_6_validation_and_error_handling(self):
        """Test 6: Verify empty query returns clean validation error."""
        rag_service = RAGService()
        with self.assertRaises(ValueError):
            rag_service.search_documents(query="   ")
        print("[PASSED] Test 6: Empty Search Query Validation")


if __name__ == "__main__":
    unittest.main()
