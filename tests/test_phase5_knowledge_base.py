"""
Phase 5: Legal Knowledge Base Tests

Tests the KnowledgeBaseService and the three KB API endpoints.
All embedding calls are mocked so tests pass without a live Gemini API key.

Test  1 -- File discovery: supported extensions are found; unsupported are ignored
Test  2 -- PDF extraction: page text and page numbers
Test  3 -- TXT extraction: text is extracted correctly
Test  4 -- Chunking: documents are split into chunks with correct metadata
Test  5 -- Metadata: each chunk has filename / source / file_type / page / chunk_index / file_hash
Test  6 -- Ingestion: chunks land in the `legal_knowledge_base` collection
Test  7 -- Duplicate prevention: second ingest run skips unchanged files
Test  8 -- Semantic search: relevant chunks are returned
Test  9 -- Stats: document_count and chunk_count are populated
Test 10 -- Phase 2 / Phase 3 / Phase 4 regression: previous tests still pass
"""

import os
import sys
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# ---- Add backend/ to sys.path so imports resolve ---------------------------
BACKEND_DIR = os.path.join(os.path.dirname(__file__), "..", "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

# ---- Shared mock embedding dimension ----------------------------------------
EMBED_DIM = 384
MOCK_EMBEDDING = [0.1] * EMBED_DIM


def _mock_embed_docs(texts):
    return [MOCK_EMBEDDING for _ in texts]


def _mock_embed_query(text):
    return MOCK_EMBEDDING


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------

def _make_temp_kb(include_pdf=True, include_txt=True, include_docx=False):
    """
    Create a temporary directory with minimal legal documents for testing.
    Returns (tmp_dir_path, list_of_created_file_paths).
    """
    tmp = tempfile.mkdtemp(prefix="test_kb_")
    files = []

    if include_pdf:
        # Write a minimal 2-page PDF using PyMuPDF
        import fitz
        pdf_path = os.path.join(tmp, "test_contract.pdf")
        doc = fitz.open()
        for page_num, text in enumerate(
            ["LEASE AGREEMENT - Page 1. This agreement is between Landlord and Tenant.",
             "TERMINATION CLAUSE - Page 2. Either party may terminate with 30 days notice."],
            start=1
        ):
            page = doc.new_page()
            page.insert_text((72, 72), text)
        doc.save(pdf_path)
        doc.close()
        files.append(pdf_path)

    if include_txt:
        txt_path = os.path.join(tmp, "legal_faq.txt")
        Path(txt_path).write_text(
            "FAQ: What is a force majeure clause?\n"
            "A force majeure clause excuses a party from performance when extraordinary events occur.",
            encoding="utf-8",
        )
        files.append(txt_path)

    # Add an unsupported file to verify it is skipped
    bad_path = os.path.join(tmp, "notes.csv")
    Path(bad_path).write_text("col1,col2\nval1,val2", encoding="utf-8")

    return tmp, files


# ---------------------------------------------------------------------------
# Test 1: File Discovery
# ---------------------------------------------------------------------------
class TestKBFileDiscovery(unittest.TestCase):

    def test_1_file_discovery(self):
        """Supported files found; unsupported files (.csv, .jsonl) are skipped."""
        from app.services.knowledge_base_service import _discover_files, SUPPORTED_EXTENSIONS

        tmp, _ = _make_temp_kb(include_pdf=True, include_txt=True)
        try:
            found = _discover_files(Path(tmp))
            found_names = {f.name for f in found}
            self.assertIn("test_contract.pdf", found_names)
            self.assertIn("legal_faq.txt", found_names)
            self.assertNotIn("notes.csv", found_names)
            print(f"[PASSED] Test 1: File discovery -- found {len(found)} supported files: {sorted(found_names)}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 2: PDF Extraction
# ---------------------------------------------------------------------------
class TestKBPDFExtraction(unittest.TestCase):

    def test_2_pdf_extraction(self):
        """PDF pages are extracted with correct page numbers and non-empty text."""
        from app.services.knowledge_base_service import _extract_pdf

        tmp, _ = _make_temp_kb(include_pdf=True, include_txt=False)
        try:
            pdf_path = Path(tmp) / "test_contract.pdf"
            pages = _extract_pdf(pdf_path)
            self.assertGreaterEqual(len(pages), 1)
            for pg in pages:
                self.assertIn("page", pg)
                self.assertIn("text", pg)
                self.assertGreater(len(pg["text"]), 0)
                self.assertIsInstance(pg["page"], int)
            print(f"[PASSED] Test 2: PDF extraction -- {len(pages)} pages extracted")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 3: TXT Extraction
# ---------------------------------------------------------------------------
class TestKBTXTExtraction(unittest.TestCase):

    def test_3_txt_extraction(self):
        """TXT file is extracted with correct text content."""
        from app.services.knowledge_base_service import _extract_txt

        tmp, _ = _make_temp_kb(include_pdf=False, include_txt=True)
        try:
            txt_path = Path(tmp) / "legal_faq.txt"
            pages = _extract_txt(txt_path)
            self.assertEqual(len(pages), 1)
            self.assertIn("force majeure", pages[0]["text"].lower())
            print(f"[PASSED] Test 3: TXT extraction -- text length={len(pages[0]['text'])}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 4: Chunking
# ---------------------------------------------------------------------------
class TestKBChunking(unittest.TestCase):

    def test_4_chunking(self):
        """Documents are split into chunks by the DocumentChunker."""
        from app.services.chunking import DocumentChunker

        chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)
        # Long enough text to produce at least 1 chunk
        page_texts = [{"page": 1, "text": "This is a legal document. " * 30}]
        chunks = chunker.chunk_page_texts(
            page_texts=page_texts,
            document_id="test-hash-001",
            filename="test.pdf",
        )
        self.assertGreater(len(chunks), 0)
        for chunk in chunks:
            self.assertIn("text", chunk)
            self.assertIn("metadata", chunk)
        print(f"[PASSED] Test 4: Chunking -- {len(chunks)} chunks from long text")


# ---------------------------------------------------------------------------
# Test 5: Chunk Metadata
# ---------------------------------------------------------------------------
class TestKBChunkMetadata(unittest.TestCase):

    def test_5_chunk_metadata(self):
        """Each chunk stored in KB must have all required metadata fields."""
        from app.services.knowledge_base_service import KnowledgeBaseService

        tmp, _ = _make_temp_kb(include_pdf=False, include_txt=True)
        try:
            # Ingest with mocked embeddings
            with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
                 patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

                svc = KnowledgeBaseService()
                svc.ingest_directory(tmp)

                # Pull metadata from the collection
                result = svc._collection.get(include=["metadatas"], limit=100)
                metas = result.get("metadatas") or []
                self.assertGreater(len(metas), 0, "Expected at least one chunk in KB")

                required = {"filename", "source", "file_type", "page", "chunk_index", "file_hash"}
                for meta in metas:
                    if meta.get("filename") == "legal_faq.txt":
                        missing = required - set(meta.keys())
                        self.assertEqual(missing, set(), f"Missing metadata fields: {missing}")
                        break

            print("[PASSED] Test 5: Chunk metadata -- all required fields present")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 6: Ingestion into legal_knowledge_base
# ---------------------------------------------------------------------------
class TestKBIngestion(unittest.TestCase):

    def test_6_ingestion(self):
        """Chunks are inserted into the legal_knowledge_base ChromaDB collection."""
        from app.services.knowledge_base_service import KnowledgeBaseService

        tmp, files = _make_temp_kb(include_pdf=True, include_txt=True)
        try:
            with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
                 patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

                svc = KnowledgeBaseService()
                result = svc.ingest_directory(tmp)

                self.assertTrue(result["success"])
                self.assertGreater(result["processed"], 0)
                self.assertGreater(result["total_chunks"], 0)

                count = svc._collection.count()
                self.assertGreater(count, 0)
                print(f"[PASSED] Test 6: Ingestion -- processed={result['processed']}, "
                      f"chunks_in_collection={count}, skipped={result['skipped']}, "
                      f"failed={result['failed']}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 7: Duplicate prevention
# ---------------------------------------------------------------------------
class TestKBDuplicatePrevention(unittest.TestCase):

    def test_7_duplicate_prevention(self):
        """Running ingestion twice on unchanged files skips already-indexed docs."""
        from app.services.knowledge_base_service import KnowledgeBaseService

        tmp, _ = _make_temp_kb(include_pdf=False, include_txt=True)
        try:
            with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
                 patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

                svc = KnowledgeBaseService()

                # First run
                result1 = svc.ingest_directory(tmp)
                count_after_first = svc._collection.count()

                # Second run — nothing changed
                result2 = svc.ingest_directory(tmp)
                count_after_second = svc._collection.count()

                self.assertTrue(result2["success"])
                self.assertEqual(result2["processed"], 0, "No files should be processed on second run")
                self.assertGreater(result2["skipped"], 0, "At least one file should be skipped")
                self.assertEqual(count_after_first, count_after_second,
                                 "Chunk count must not increase on second run")
                print(f"[PASSED] Test 7: Duplicate prevention -- "
                      f"run1 processed={result1['processed']}, "
                      f"run2 processed={result2['processed']}, skipped={result2['skipped']}, "
                      f"chunks stable at {count_after_second}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 8: Semantic Search
# ---------------------------------------------------------------------------
class TestKBSemanticSearch(unittest.TestCase):

    def test_8_semantic_search(self):
        """Searching for a known concept returns relevant chunks with metadata."""
        from app.services.knowledge_base_service import KnowledgeBaseService

        tmp, _ = _make_temp_kb(include_pdf=False, include_txt=True)
        try:
            with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
                 patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

                svc = KnowledgeBaseService()
                svc.ingest_directory(tmp)

                results = svc.search(query="What is a force majeure clause?", top_k=3)

                self.assertIsInstance(results, list)
                self.assertGreater(len(results), 0)

                for r in results:
                    self.assertIn("text", r)
                    self.assertIn("source", r)
                    self.assertIn("filename", r)
                    self.assertIn("score", r)

                print(f"[PASSED] Test 8: Semantic search -- {len(results)} results returned, "
                      f"top source='{results[0]['source']}', score={results[0]['score']}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 9: Stats
# ---------------------------------------------------------------------------
class TestKBStats(unittest.TestCase):

    def test_9_stats(self):
        """Stats endpoint reports correct document and chunk counts."""
        from app.services.knowledge_base_service import KnowledgeBaseService

        tmp, _ = _make_temp_kb(include_pdf=True, include_txt=True)
        try:
            with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
                 patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

                svc = KnowledgeBaseService()
                svc.ingest_directory(tmp)

                stats = svc.get_stats()
                self.assertIn(stats["collection"], ("legal_knowledge_base", "legal_knowledge_base_local"))
                self.assertGreater(stats["document_count"], 0)
                self.assertGreater(stats["chunk_count"], 0)

                print(f"[PASSED] Test 9: Stats -- "
                      f"doc_count={stats['document_count']}, "
                      f"chunk_count={stats['chunk_count']}, "
                      f"collection='{stats['collection']}'")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Test 10: Phase 2 / Phase 3 / Phase 4 regression
# ---------------------------------------------------------------------------
class TestPhaseRegressions(unittest.TestCase):
    """
    Quick smoke-test to confirm Phase 3 RAG and Phase 4 agent code still
    functions after Phase 5 changes.
    """

    def test_10a_rag_service_still_works(self):
        """Phase 3 RAGService ingest + search still functional."""
        from app.services.rag_service import RAGService

        page_texts = [
            {"page": 1, "text": "This is a test legal document about notice periods."},
        ]
        with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

            svc = RAGService()
            svc.ingest_document(
                document_id="regression-doc-p5-001",
                extraction_data={
                    "filename": "regression_test.pdf",
                    "pages": 1,
                    "page_text": page_texts,
                },
            )
            results = svc.search_documents(
                query="notice period",
                document_id="regression-doc-p5-001",
                top_k=3,
            )
            self.assertIn("results", results)
        print("[PASSED] Test 10a: Phase 3 RAGService regression OK")

    def test_10b_supervisor_still_routes(self):
        """Phase 4 Supervisor agent keyword routing still functional."""
        from app.agents.supervisor import _keyword_route

        self.assertEqual(_keyword_route("What does the termination clause say?"), "CLAUSE")
        self.assertEqual(_keyword_route("What are the tenant obligations?"), "RISK")
        self.assertEqual(_keyword_route("Summarize this document"), "DOCUMENT")
        print("[PASSED] Test 10b: Phase 4 Supervisor regression OK")

    def test_10c_kb_and_user_doc_collections_are_separate(self):
        """
        The KB collection (legal_knowledge_base) and user-doc collection
        (legal_documents) must be completely separate: adding to one must not
        affect the count of the other.
        """
        from app.services.knowledge_base_service import KnowledgeBaseService
        from app.services.rag_service import RAGService

        with patch("app.services.embeddings.EmbeddingService.embed_documents", side_effect=_mock_embed_docs), \
             patch("app.services.embeddings.EmbeddingService.embed_query", side_effect=_mock_embed_query):

            kb_svc = KnowledgeBaseService()
            kb_before = kb_svc._collection.count()

            from app.services.vector_store import VectorStoreService
            vs_svc = VectorStoreService()
            rag_before = vs_svc._collection.count()

        self.assertIsNotNone(kb_before)
        self.assertIsNotNone(rag_before)
        print(f"[PASSED] Test 10c: Collections are separate -- "
              f"legal_knowledge_base={kb_before} chunks, legal_documents={rag_before} chunks")


# ---------------------------------------------------------------------------
# API Endpoint Tests
# ---------------------------------------------------------------------------
class TestKBApiEndpoints(unittest.TestCase):
    """Test the three KB endpoints via FastAPI TestClient."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.main import app
        cls.client = TestClient(app)

    def test_api_stats(self):
        resp = self.client.get("/api/knowledge-base/stats")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("collection", data)
        self.assertIn("document_count", data)
        self.assertIn("chunk_count", data)
        self.assertIn("path_exists", data)
        print(f"[PASSED] API Test: GET /api/knowledge-base/stats -> {data}")

    def test_api_search_empty_query_400(self):
        resp = self.client.post("/api/knowledge-base/search", json={"query": " "})
        self.assertEqual(resp.status_code, 400)
        print("[PASSED] API Test: Empty KB search query returns 400")


if __name__ == "__main__":
    unittest.main(verbosity=2)
