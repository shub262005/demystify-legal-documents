"""
Phase 5: Legal Knowledge Base Ingestion Service

Scans the configured KNOWLEDGE_BASE_PATH (docs/ folder), extracts text from
PDF / TXT / DOCX files, chunks the text, embeds it with Gemini, and persists
everything in a dedicated ChromaDB collection: `legal_knowledge_base`.

Key design decisions
--------------------
* Separate ChromaDB collection from the user-document collection.
* Deterministic SHA-256 hash per file content → skip if already indexed and unchanged.
* Hash stored as ChromaDB metadata field `file_hash` on every chunk.
* Reuses DocumentChunker and EmbeddingService from Phase 3.
* No automatic ingestion at startup — must be triggered via API.
"""

from __future__ import annotations

import hashlib
import io
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings

from app.services.chunking import DocumentChunker
from app.services.embeddings import EmbeddingService

# ---------------------------------------------------------------------------
# ChromaDB collection for the knowledge base (separate from user docs)
# ---------------------------------------------------------------------------
CHROMA_DB_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "chroma_db",
)
os.makedirs(CHROMA_DB_DIR, exist_ok=True)

KB_COLLECTION_NAME = os.getenv("KB_COLLECTION_NAME", "legal_knowledge_base_local")

# ---------------------------------------------------------------------------
# Supported extensions
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's binary content."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _extract_pdf(path: Path) -> List[Dict[str, Any]]:
    """Extract text page-by-page from a PDF using PyMuPDF. Skips blank pages."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        import pymupdf as fitz  # newer alias

    page_texts: List[Dict[str, Any]] = []
    try:
        doc = fitz.open(str(path))
        for page_num in range(len(doc)):
            text = doc.load_page(page_num).get_text("text").strip()
            if text:
                page_texts.append({"page": page_num + 1, "text": text})
        doc.close()
    except Exception as exc:
        raise RuntimeError(f"PDF extraction failed for '{path.name}': {exc}") from exc
    return page_texts


def _extract_txt(path: Path) -> List[Dict[str, Any]]:
    """Extract text from a plain-text file. Page is treated as null (0)."""
    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            text = path.read_text(encoding=enc).strip()
            if text:
                return [{"page": 0, "text": text}]
            return []
        except (UnicodeDecodeError, ValueError):
            continue
    raise RuntimeError(f"Could not decode '{path.name}' with any supported encoding.")


def _extract_docx(path: Path) -> List[Dict[str, Any]]:
    """Extract paragraph text from a DOCX file. Page is treated as null (0)."""
    try:
        from docx import Document  # python-docx
        doc = Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if not paragraphs:
            return []
        return [{"page": 0, "text": "\n\n".join(paragraphs)}]
    except Exception as exc:
        raise RuntimeError(f"DOCX extraction failed for '{path.name}': {exc}") from exc


def _discover_files(root: Path) -> List[Path]:
    """Recursively discover all supported files under root."""
    files: List[Path] = []
    for f in sorted(root.rglob("*")):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(f)
    return files


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------

class KnowledgeBaseService:
    """
    Manages ingestion and retrieval for the Legal Knowledge Base.

    The knowledge base lives in the ChromaDB collection `legal_knowledge_base`,
    completely separate from the user-document collection `legal_documents`.
    """

    def __init__(self, collection_name: Optional[str] = None):
        self.collection_name = collection_name or KB_COLLECTION_NAME
        self.chunker = DocumentChunker(chunk_size=1000, chunk_overlap=150)
        self.embedding_service = EmbeddingService()
        self._client = chromadb.PersistentClient(
            path=CHROMA_DB_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Duplicate detection                                                   #
    # ------------------------------------------------------------------ #

    def _get_indexed_hashes(self) -> set[str]:
        """
        Return the set of file_hash values already stored in the collection.
        Uses a metadata filter to only fetch hash fields without loading
        the full embedding vectors.
        """
        try:
            result = self._collection.get(
                include=["metadatas"],
                limit=100_000,
            )
            hashes: set[str] = set()
            for meta in (result.get("metadatas") or []):
                h = (meta or {}).get("file_hash")
                if h:
                    hashes.add(h)
            return hashes
        except Exception:
            return set()

    def _delete_by_hash(self, file_hash: str) -> None:
        """Remove all chunks belonging to a file (identified by its hash)."""
        try:
            result = self._collection.get(
                where={"file_hash": file_hash},
                include=["metadatas"],
                limit=10_000,
            )
            ids = result.get("ids") or []
            if ids:
                self._collection.delete(ids=ids)
        except Exception as exc:
            print(f"[KBService] Warning: could not delete old chunks for hash={file_hash}: {exc}")

    # ------------------------------------------------------------------ #
    # Internal ingestion of a single file                                  #
    # ------------------------------------------------------------------ #

    def _ingest_file(self, path: Path, kb_root: Path) -> int:
        """
        Extract, chunk, embed, and store a single file.
        Returns the number of chunks inserted.
        """
        ext = path.suffix.lower()
        relative_source = str(path.relative_to(kb_root)).replace("\\", "/")
        filename = path.name

        # 1. Extract text
        if ext == ".pdf":
            page_texts = _extract_pdf(path)
        elif ext == ".txt":
            page_texts = _extract_txt(path)
        elif ext == ".docx":
            page_texts = _extract_docx(path)
        else:
            return 0

        if not page_texts:
            return 0

        # 2. Chunk using existing DocumentChunker (page-aware)
        file_hash = _sha256(path)
        raw_chunks = self.chunker.chunk_page_texts(
            page_texts=page_texts,
            document_id=file_hash,     # use hash as stable document_id
            filename=filename,
        )
        if not raw_chunks:
            return 0

        # 3. Generate embeddings
        texts = [c["text"] for c in raw_chunks]
        embeddings = self.embedding_service.embed_documents(texts)

        # 4. Persist in ChromaDB with KB-specific metadata
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for i, (chunk, emb) in enumerate(zip(raw_chunks, embeddings)):
            chunk_meta = chunk["metadata"]
            page_val = chunk_meta.get("page", 0)

            # Build deterministic ID from hash + chunk index
            chunk_id = f"kb_{file_hash[:16]}_{chunk_meta['chunk_index']}"

            # Infer source_type based on relative path
            norm_rel = str(relative_source).lower().replace("\\", "/")
            if "/acts/" in norm_rel or norm_rel.startswith("acts/") or "_act" in norm_rel:
                source_type_val = "act"
            elif "/court_judgemets/" in norm_rel or "/court" in norm_rel or "judgment" in norm_rel:
                source_type_val = "judgment"
            elif "/faqs/" in norm_rel or norm_rel.startswith("faqs/") or "faq" in norm_rel:
                source_type_val = "faq"
            elif "/smart_contracts/" in norm_rel or "contract" in norm_rel or "agreement" in norm_rel:
                source_type_val = "contract_example"
            else:
                source_type_val = "general_reference"

            ids.append(chunk_id)
            documents.append(chunk["text"])
            metadatas.append({
                "filename": str(filename),
                "source": str(relative_source),
                "file_type": ext.lstrip("."),
                "page": int(page_val) if page_val else 0,
                "chunk_index": int(chunk_meta["chunk_index"]),
                "file_hash": file_hash,
                "category": source_type_val,
                "source_type": source_type_val,
            })

        self._collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

        return len(ids)

    # ------------------------------------------------------------------ #
    # Public API                                                            #
    # ------------------------------------------------------------------ #

    def ingest_directory(self, kb_path: str) -> Dict[str, Any]:
        """
        Scan kb_path recursively, ingest new/changed files, skip unchanged ones.

        Returns:
            {
                "success": bool,
                "processed": int,
                "skipped": int,
                "failed": int,
                "total_chunks": int,
                "failures": [{"filename": ..., "error": ...}]
            }
        """
        root = Path(kb_path).resolve()
        if not root.exists():
            return {
                "success": False,
                "error": f"Knowledge base directory not found: {kb_path}",
                "processed": 0,
                "skipped": 0,
                "failed": 0,
                "total_chunks": 0,
                "failures": [],
            }

        files = _discover_files(root)
        if not files:
            return {
                "success": True,
                "processed": 0,
                "skipped": 0,
                "failed": 0,
                "total_chunks": 0,
                "failures": [],
                "message": f"No supported files found in {kb_path}",
            }

        # Current hashes already in the collection
        indexed_hashes = self._get_indexed_hashes()

        processed = 0
        skipped = 0
        failed = 0
        total_chunks = 0
        failures: List[Dict[str, str]] = []

        for fpath in files:
            try:
                file_hash = _sha256(fpath)
                if file_hash in indexed_hashes:
                    skipped += 1
                    continue

                n = self._ingest_file(fpath, root)
                total_chunks += n
                processed += 1
                print(f"[KBService] Ingested '{fpath.name}' -> {n} chunks")
            except Exception as exc:
                failed += 1
                error_msg = str(exc)
                failures.append({"filename": fpath.name, "error": error_msg})
                print(f"[KBService] FAILED '{fpath.name}': {error_msg}")

        return {
            "success": True,
            "processed": processed,
            "skipped": skipped,
            "failed": failed,
            "total_chunks": total_chunks,
            "failures": failures,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Return statistics about the knowledge base collection."""
        try:
            total = self._collection.count()
        except Exception:
            total = 0

        # Count unique filenames from metadata
        try:
            result = self._collection.get(
                include=["metadatas"],
                limit=100_000,
            )
            filenames: set[str] = set()
            for meta in (result.get("metadatas") or []):
                fn = (meta or {}).get("filename")
                if fn:
                    filenames.add(fn)
            doc_count = len(filenames)
        except Exception:
            doc_count = 0

        return {
            "collection": KB_COLLECTION_NAME,
            "document_count": doc_count,
            "chunk_count": total,
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Embed query and retrieve top_k semantically relevant chunks from the KB.
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_embedding = self.embedding_service.embed_query(query.strip())

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, max(1, self._collection.count())),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            raise RuntimeError(f"Knowledge base search failed: {exc}") from exc

        formatted: List[Dict[str, Any]] = []
        if not results or not results.get("documents") or not results["documents"][0]:
            return formatted

        docs = results["documents"][0]
        metas = results["metadatas"][0]
        distances = results.get("distances", [[]])[0]

        for rank, (doc_text, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
            score = round(1.0 - float(dist), 4) if dist is not None else 1.0
            formatted.append({
                "rank": rank,
                "text": doc_text,
                "source": (meta or {}).get("source", ""),
                "filename": (meta or {}).get("filename", ""),
                "page": (meta or {}).get("page", 0),
                "file_type": (meta or {}).get("file_type", ""),
                "score": max(0.0, score),
            })

        return formatted
