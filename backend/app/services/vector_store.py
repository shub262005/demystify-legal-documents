import os
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings

CHROMA_DB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "chroma_db"
)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

COLLECTION_NAME = os.getenv("DOCS_COLLECTION_NAME", "legal_documents_local")


class VectorStoreService:
    """Service to interact with local persistent ChromaDB vector storage."""

    _clients: Dict[str, Any] = {}

    def __init__(
        self,
        persist_directory: str = CHROMA_DB_DIR,
        collection_name: Optional[str] = None,
    ):
        self.persist_directory = os.path.abspath(persist_directory)
        self.collection_name = collection_name or COLLECTION_NAME
        if self.persist_directory not in VectorStoreService._clients:
            VectorStoreService._clients[self.persist_directory] = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
        self._client = VectorStoreService._clients[self.persist_directory]
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: List[List[float]]
    ) -> int:
        """
        Store text chunks, embeddings, and metadata in ChromaDB.
        Returns the number of chunks added.
        """
        if not chunks or not embeddings:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError("Mismatch between number of chunks and embeddings.")

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for i, chunk in enumerate(chunks):
            chunk_id = f"{chunk['metadata']['document_id']}_chunk_{chunk['metadata']['chunk_index']}_{uuid.uuid4().hex[:6]}"
            ids.append(chunk_id)
            documents.append(chunk["text"])
            
            # Ensure metadata values are primitive types for ChromaDB
            meta = {
                "document_id": str(chunk["metadata"]["document_id"]),
                "filename": str(chunk["metadata"]["filename"]),
                "page": int(chunk["metadata"]["page"]),
                "chunk_index": int(chunk["metadata"]["chunk_index"])
            }
            metadatas.append(meta)

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

        return len(ids)

    def search_chunks(
        self,
        query_embedding: List[float],
        document_id: Optional[str] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Perform semantic similarity search against ChromaDB using query embedding vector.
        Supports filtering by document_id metadata.
        """
        total_count = self._collection.count()
        if total_count == 0:
            return []

        where_filter = None
        if document_id and document_id.strip():
            where_filter = {"document_id": document_id.strip()}

        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, total_count),
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )

        formatted_results: List[Dict[str, Any]] = []
        if not results or not results["documents"] or not results["documents"][0]:
            return formatted_results

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results.get("distances", [[]])[0]

        for rank, (doc_text, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
            # Calculate cosine similarity score (1 - distance)
            score = round(1.0 - float(dist), 4) if dist is not None else 1.0
            formatted_results.append({
                "rank": rank,
                "text": doc_text,
                "metadata": meta,
                "score": max(0.0, score)
            })

        return formatted_results

    def get_document_chunks(self, document_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve stored chunks for a given document_id, sorted in reading order."""
        if not document_id:
            return []
        try:
            res = self._collection.get(
                where={"document_id": document_id.strip()},
                include=["documents", "metadatas"]
            )
            chunks = []
            if res and res.get("documents"):
                for doc, meta in zip(res["documents"], res["metadatas"]):
                    chunks.append({"text": doc, "metadata": meta or {}})
            chunks.sort(
                key=lambda c: (
                    int(c["metadata"].get("page", 0) or 0),
                    int(c["metadata"].get("chunk_index", 0) or 0),
                )
            )
            return chunks[:limit] if limit and limit > 0 else chunks
        except Exception:
            return []

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks for a given document_id from ChromaDB."""
        if not document_id:
            return 0
        try:
            res = self._collection.get(where={"document_id": document_id.strip()})
            count = len(res.get("ids", []))
            if count > 0:
                self._collection.delete(where={"document_id": document_id.strip()})
            return count
        except Exception:
            return 0

