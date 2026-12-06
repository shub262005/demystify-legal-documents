import os
import uuid
from typing import Dict, Any, List, Optional
from app.services.chunking import DocumentChunker
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStoreService


class RAGService:
    """Orchestrator for Document Chunking, Embeddings Generation, ChromaDB Storage, and Retrieval."""

    _extracted_docs_cache: Dict[str, Dict[str, Any]] = {}

    def __init__(self):
        self.chunker = DocumentChunker(chunk_size=1000, chunk_overlap=150)
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStoreService()

    @classmethod
    def cache_extraction(cls, document_id: str, extraction_data: Dict[str, Any]):
        """Cache Phase 2 extraction data by document_id in memory."""
        cls._extracted_docs_cache[document_id] = extraction_data

    @classmethod
    def get_cached_extraction(cls, document_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached extraction data by document_id, falling back to uploads directory if needed."""
        cached = cls._extracted_docs_cache.get(document_id)
        if cached:
            return cached

        upload_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "uploads"
        )
        if os.path.exists(upload_dir):
            prefix = f"{document_id}_"
            for fname in os.listdir(upload_dir):
                if fname.startswith(prefix):
                    file_path = os.path.join(upload_dir, fname)
                    original_filename = fname[len(prefix):]
                    file_size = os.path.getsize(file_path)
                    from app.services.document_extractor import DocumentExtractor
                    try:
                        data = DocumentExtractor.extract(file_path, original_filename, file_size)
                        data["document_id"] = document_id
                        cls.cache_extraction(document_id, data)
                        return data
                    except Exception as err:
                        print(f"Failed to re-extract uploaded file {fname}: {err}")
                        return None
        return None

    def ingest_document(
        self,
        document_id: str,
        extraction_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Process extracted document: chunk text, generate embeddings, and persist to ChromaDB.
        """
        if not extraction_data:
            extraction_data = self.get_cached_extraction(document_id)

        if not extraction_data:
            raise ValueError(
                f"Document with ID '{document_id}' not found. Please upload the document first."
            )

        filename = extraction_data.get("filename", "unknown_document.pdf")
        page_text = extraction_data.get("page_text", [])
        total_pages = extraction_data.get("pages", 1)

        if not page_text:
            raise ValueError("Document contains no extracted page text to chunk and index.")

        # Step 1: Chunk page-level text
        chunks = self.chunker.chunk_page_texts(
            page_texts=page_text,
            document_id=document_id,
            filename=filename
        )

        if not chunks:
            raise ValueError("Failed to create text chunks from document.")

        # Step 2: Generate Embeddings
        chunk_texts = [c["text"] for c in chunks]
        embeddings = self.embedding_service.embed_documents(chunk_texts)

        # Step 3: Remove any previous chunks for this document and persist new chunks to ChromaDB
        self.vector_store.delete_document(document_id)
        chunks_added = self.vector_store.add_chunks(chunks, embeddings)

        return {
            "success": True,
            "document_id": document_id,
            "filename": filename,
            "pages": total_pages,
            "chunks_created": chunks_added
        }

    def search_documents(
        self,
        query: str,
        document_id: Optional[str] = None,
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Perform semantic similarity retrieval against ChromaDB for a user query.
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_str = query.strip()

        # Step 1: Embed query
        query_embedding = self.embedding_service.embed_query(query_str)

        # Step 2: Retrieve semantically relevant chunks from ChromaDB
        results = self.vector_store.search_chunks(
            query_embedding=query_embedding,
            document_id=document_id,
            top_k=top_k
        )

        return {
            "query": query_str,
            "document_id": document_id,
            "results": results
        }
