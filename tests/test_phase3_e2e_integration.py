import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)
TESTS_DIR = os.path.dirname(__file__)

def test_full_rag_flow():
    print("\n--- Phase 3 End-to-End Integration Test ---")

    # Step 1: Upload & Extract document
    pdf_path = os.path.join(TESTS_DIR, "normal_sample.pdf")
    with open(pdf_path, "rb") as f:
        upload_res = client.post("/api/documents/upload", files={"file": ("normal_sample.pdf", f, "application/pdf")})

    print(f"1. Upload Status: {upload_res.status_code}")
    data = upload_res.json()
    document_id = data.get("document_id")
    print(f"   Generated Document ID: {document_id}")
    assert upload_res.status_code == 200
    assert document_id is not None

    # Step 2: Mock Gemini Embedding API call during local integration test
    with patch("app.services.embeddings.EmbeddingService.embed_documents") as mock_embed_docs, \
         patch("app.services.embeddings.EmbeddingService.embed_query") as mock_embed_query:

        mock_embed_docs.side_effect = lambda texts: [[0.02] * 384 for _ in texts]
        mock_embed_query.return_value = [0.02] * 384

        # Step 3: Ingest Document into ChromaDB
        ingest_res = client.post(f"/api/rag/ingest/{document_id}")
        print(f"2. Ingest Status: {ingest_res.status_code}")
        ingest_data = ingest_res.json()
        print(f"   Ingestion Response: {ingest_data}")
        assert ingest_res.status_code == 200
        assert ingest_data["success"] is True
        assert ingest_data["chunks_created"] > 0

        # Step 4: Semantic Search
        search_payload = {
            "query": "notice period agreement",
            "document_id": document_id,
            "top_k": 5
        }
        search_res = client.post("/api/rag/search", json=search_payload)
        print(f"3. Search Status: {search_res.status_code}")
        search_data = search_res.json()
        print(f"   Search Results Count: {len(search_data.get('results', []))}")
        print(f"   Top Result Page: {search_data['results'][0]['metadata']['page']}")
        print(f"   Top Result Text Snippet: {search_data['results'][0]['text'][:80]}...")
        assert search_res.status_code == 200
        assert len(search_data["results"]) > 0

    print("\n[PASSED] Full RAG Pipeline End-to-End Verification!")

if __name__ == "__main__":
    test_full_rag_flow()
