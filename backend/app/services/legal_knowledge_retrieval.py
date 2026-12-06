"""
Phase 6: Legal Knowledge Retrieval Service

Provides a clean interface for querying the persistent `legal_knowledge_base`
ChromaDB collection created in Phase 5.

Reuses the existing EmbeddingService to avoid duplicate embedding logic,
supports optional source_type filtering (act, judgment, faq, contract_example),
and keeps legal reference data strictly separate from user-uploaded document data.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings

from app.services.embeddings import EmbeddingService

CHROMA_DB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "chroma_db",
)
KB_COLLECTION_NAME = os.getenv("KB_COLLECTION_NAME", "legal_knowledge_base_local")


def infer_source_type(source_path: str) -> str:
    """
    Infer the source_type classification from the relative file path or filename.
    Categories: 'act', 'judgment', 'faq', 'contract_example', 'general_reference'
    """
    normalized = source_path.lower().replace("\\", "/")
    if "/acts/" in normalized or normalized.startswith("acts/") or "_act" in normalized:
        return "act"
    if "/court_judgemets/" in normalized or "/court" in normalized or "judgment" in normalized or "judgement" in normalized:
        return "judgment"
    if "/faqs/" in normalized or normalized.startswith("faqs/") or "faq" in normalized:
        return "faq"
    if "/smart_contracts/" in normalized or "contract" in normalized or "agreement" in normalized:
        return "contract_example"
    return "general_reference"


class LegalKnowledgeRetrievalService:
    """
    Dedicated retrieval service for querying the local legal knowledge base.
    """

    def __init__(
        self,
        chroma_dir: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.chroma_dir = chroma_dir or CHROMA_DB_DIR
        os.makedirs(self.chroma_dir, exist_ok=True)
        self.collection_name = collection_name or KB_COLLECTION_NAME

        self._client = chromadb.PersistentClient(
            path=self.chroma_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.embedding_service = embedding_service or EmbeddingService()

    def search(
        self,
        query: str,
        top_k: int = 5,
        source_type: Optional[str] = None,
        min_score: Optional[float] = None,
        query_embedding: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Embed query and retrieve semantically relevant legal knowledge chunks.

        Args:
            query: Natural language query or clause topic.
            top_k: Max chunks to return (default 5).
            source_type: Optional filter: 'act' | 'judgment' | 'faq' | 'contract_example'
            min_score: Optional minimum relevance score threshold.
            query_embedding: Optional precomputed embedding vector for `query`.

        Returns:
            List of ranked chunk dicts with source, filename, page, source_type, score, and text.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        count = self._collection.count()
        if count == 0:
            return []

        if query_embedding is None:
            query_embedding = self.embedding_service.embed_query(query.strip())

        # Retrieve a slightly larger pool if we need to filter by source_type in Python
        # (in case older entries did not have metadata source_type indexed)
        retrieve_n = min(top_k * 4 if source_type else top_k, count)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=retrieve_n,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RuntimeError(f"Error querying legal knowledge base: {exc}") from exc

        formatted: List[Dict[str, Any]] = []
        if not results or not results.get("documents") or not results["documents"][0]:
            return formatted

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results.get("distances", [[]])[0]

        target_source_type = source_type.lower() if source_type else None

        for doc_text, meta, dist in zip(docs, metas, distances):
            meta = meta or {}
            source = str(meta.get("source", ""))
            filename = str(meta.get("filename", ""))

            # Determine source_type from metadata or infer from path
            st = meta.get("source_type") or infer_source_type(source or filename)

            if target_source_type and st != target_source_type:
                continue

            score = round(1.0 - float(dist), 4) if dist is not None else 1.0
            
            # Apply empirical relevance threshold if specified or configured
            # Based on empirical Chroma calibration: unrelated queries have sim <= 0.54,
            # while relevant legal queries have sim >= 0.58.
            effective_min_score = min_score if min_score is not None else float(os.getenv("KB_RELEVANCE_THRESHOLD", "0.0"))
            if effective_min_score > 0.0 and score < effective_min_score:
                continue

            formatted.append({
                "text": doc_text,
                "source": source,
                "filename": filename,
                "page": meta.get("page", 0),
                "file_type": meta.get("file_type", ""),
                "source_type": st,
                "score": max(0.0, score),
            })

            if len(formatted) >= top_k:
                break

        # Assign final rank
        for idx, item in enumerate(formatted, start=1):
            item["rank"] = idx

        return formatted


# Module-level singleton
_retrieval_service = LegalKnowledgeRetrievalService()


def search_legal_knowledge(
    query: str,
    top_k: int = 5,
    source_type: Optional[str] = None,
    min_score: Optional[float] = None,
    query_embedding: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Convenience functional interface for legal knowledge retrieval.
    """
    return _retrieval_service.search(
        query=query,
        top_k=top_k,
        source_type=source_type,
        min_score=min_score,
        query_embedding=query_embedding,
    )
