import os
import time
import uuid
from typing import Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, File, UploadFile, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from app.services.document_extractor import DocumentExtractor
from app.services.rag_service import RAGService
from app.agents.graph import run_agent
from app.services.knowledge_base_service import KnowledgeBaseService
from app.services.demystify_service import demystify_document
from app.services.document_classifier import detect_document_type

_env_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
if os.path.exists(_env_file):
    load_dotenv(_env_file)
load_dotenv()

app = FastAPI(
    title="Demystifying Legal Documents API",
    description="Backend service for demystifying legal documents with RAG capability",
    version="0.6.0",
)

# Configure CORS
origins_str = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"
)
origins = [origin.strip() for origin in origins_str.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Instantiate RAG Service singleton
rag_service = RAGService()

# Phase 5 — Knowledge Base path from env (relative to backend dir)
_backend_dir = os.path.dirname(os.path.dirname(__file__))
_kb_path_raw = os.getenv("KNOWLEDGE_BASE_PATH", "../docs")
KNOWLEDGE_BASE_PATH = os.path.normpath(os.path.join(_backend_dir, _kb_path_raw))

# Instantiate Knowledge Base Service singleton
kb_service = KnowledgeBaseService()


class SearchRequest(BaseModel):
    query: str = Field(..., description="Semantic search query")
    document_id: Optional[str] = Field(None, description="Optional document ID filter")
    top_k: int = Field(5, ge=1, le=20, description="Number of relevant chunks to retrieve")


class AgentQueryRequest(BaseModel):
    query: str = Field(..., description="Natural language question about the legal document")
    document_id: Optional[str] = Field(None, description="Document ID to scope the question to a specific document")


class KBSearchRequest(BaseModel):
    query: str = Field(..., description="Semantic search query against the legal knowledge base")
    top_k: int = Field(5, ge=1, le=20, description="Number of relevant knowledge-base chunks to retrieve")


class DemystifyRequest(BaseModel):
    focus: Optional[str] = Field("full_document", description="Focus of demystification: full_document | clauses | obligations | risks | summary")


@app.get("/health")
def health_check():
    """Health check endpoint to verify backend status."""
    return {
        "status": "ok",
        "service": "demystifying-legal-documents"
    }


@app.get("/api/llm/status")
def get_llm_status():
    """Check local Ollama LLM and local BGE embedding availability and model status."""
    from app.services.local_llm import LocalLLMService
    from app.services.embeddings import EmbeddingService
    svc = LocalLLMService()
    status_data = svc.check_availability()
    emb_svc = EmbeddingService()
    status_data.update({
        "embedding_provider": "local",
        "embedding_model": "bge-small-en-v1.5",
        "embedding_dimension": emb_svc.dimension,
        "embedding_device": emb_svc.device,
    })
    return status_data


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload legal document, extract page-level text, and return extraction metadata along with generated document_id.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided in upload."
        )

    try:
        content = await file.read()
    except Exception as read_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read uploaded file: {str(read_err)}"
        )

    file_size = len(content)

    try:
        DocumentExtractor.validate_file(file.filename, file_size)
    except ValueError as val_err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(val_err)
        )

    document_id = str(uuid.uuid4())
    safe_filename = f"{document_id}_{file.filename}"
    temp_file_path = os.path.join(UPLOAD_DIR, safe_filename)

    try:
        with open(temp_file_path, "wb") as f:
            f.write(content)

        result = DocumentExtractor.extract(
            file_path=temp_file_path,
            filename=file.filename,
            file_size=file_size
        )
        
        # Attach document_id to extraction result
        result["document_id"] = document_id

        # Cache extraction result for subsequent ingestion
        rag_service.cache_extraction(document_id, result)

        return result

    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except Exception as e:
        print(f"Extraction error for file '{file.filename}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing and extracting document text."
        )


@app.post("/api/rag/ingest/{document_id}")
def ingest_document_endpoint(document_id: str):
    """
    Ingest extracted document text into ChromaDB using page-aware chunking and Gemini embeddings.
    """
    try:
        res = rag_service.ingest_document(document_id)
        return res
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(re)
        )
    except Exception as e:
        print(f"Ingestion error for doc '{document_id}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to ingest document into vector database."
        )


@app.post("/api/rag/search")
def search_documents_endpoint(req: SearchRequest):
    """
    Perform semantic vector search against indexed documents in ChromaDB.
    """
    try:
        res = rag_service.search_documents(
            query=req.query,
            document_id=req.document_id,
            top_k=req.top_k
        )
        return res
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(re)
        )
    except Exception as e:
        print(f"Search error for query '{req.query}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while executing vector search."
        )


@app.post("/api/agents/query")
def agent_query_endpoint(req: AgentQueryRequest):
    """
    Route a natural language question through the multi-agent LangGraph pipeline.
    Returns a plain-language answer, the specialist agent used, and page citations.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty."
        )

    _t0 = time.perf_counter()
    try:
        result = run_agent(
            user_query=req.query.strip(),
            document_id=req.document_id,
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(re)
        )
    except Exception as e:
        print(f"Agent pipeline error for query '{req.query}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred in the agent pipeline."
        )
    _total_ms = int((time.perf_counter() - _t0) * 1000)
    print(f"[Pipeline] total={_total_ms}ms | query='{req.query[:60]}...' | route={result.get('route', '?')}")

    route = result.get("route", "DOCUMENT")
    route_labels = {
        "DOCUMENT": "Document Analysis Agent",
        "CLAUSE": "Clause Analysis Agent",
        "RISK": "Risk & Obligation Agent",
    }

    return {
        "success": True,
        "route": route,
        "agent_label": route_labels.get(route, route),
        "answer": result.get("final_answer", ""),
        "citations": result.get("citations", []),
        "knowledge_citations": result.get("knowledge_citations", []),
    }


# ---------------------------------------------------------------------------
# Phase 6: Document Demystification Endpoint
# ---------------------------------------------------------------------------

@app.post("/api/documents/{document_id}/demystify")
def demystify_document_endpoint(
    document_id: str,
    req: Optional[DemystifyRequest] = None,
):
    """
    Produce a knowledge-grounded, plain-language demystification of the uploaded
    document. Scans for major contractual sections, retrieves supporting references
    from the local legal knowledge base, and returns a structured summary with
    document and knowledge-base citations.
    """
    if not document_id or not document_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document ID cannot be empty."
        )

    focus = req.focus if req and req.focus else "full_document"

    try:
        result = demystify_document(document_id=document_id.strip(), focus=focus)
    except Exception as exc:
        print(f"Demystify error for document {document_id}: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while demystifying document: {str(exc)}"
        )

    if not result.get("success"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.get("error", f"Document '{document_id}' not found or not indexed.")
        )

    # Phase 7: Non-blocking document type detection (supporting metadata only)
    try:
        type_info = detect_document_type(document_id=document_id.strip())
        result["document_type"] = type_info.get("document_type", "other")
        result["classification_confidence"] = type_info.get("confidence", 0.0)
        result["detected_indicators"] = type_info.get("detected_indicators", [])
    except Exception as exc:
        print(f"[Demystify] Non-blocking classification notice: {exc}")
        result["document_type"] = "other"
        result["classification_confidence"] = 0.0
        result["detected_indicators"] = []

    return result


@app.get("/api/documents/{document_id}/type")
def get_document_type_endpoint(document_id: str):
    """
    Phase 7: Lightweight document-type detection endpoint.
    Returns detected document type, confidence, and matched indicators.
    Non-blocking: returns 'other' with confidence 0.0 if ambiguous or unindexed.
    """
    if not document_id or not document_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document ID cannot be empty."
        )

    # Check if document exists in collection
    chunks = rag_service.vector_store.get_document_chunks(document_id.strip())
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{document_id}' not found in index."
        )

    type_info = detect_document_type(document_id=document_id.strip())
    return {
        "success": True,
        "document_id": document_id.strip(),
        "document_type": type_info.get("document_type", "other"),
        "confidence": type_info.get("confidence", 0.0),
        "detected_indicators": type_info.get("detected_indicators", []),
    }


# ---------------------------------------------------------------------------
# Phase 5: Knowledge Base Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/knowledge-base/ingest")
def ingest_knowledge_base_endpoint():
    """
    Scan the configured KNOWLEDGE_BASE_PATH directory recursively and ingest
    all discovered PDF / TXT / DOCX files into the `legal_knowledge_base`
    ChromaDB collection.  Files whose SHA-256 hash is already in the
    collection are skipped (duplicate / incremental ingestion).
    """
    try:
        result = kb_service.ingest_directory(KNOWLEDGE_BASE_PATH)
    except Exception as e:
        print(f"Knowledge base ingestion error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Knowledge base ingestion failed: {str(e)}"
        )

    if not result.get("success"):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.get("error", "Knowledge base directory not found.")
        )

    return result


@app.get("/api/knowledge-base/stats")
def knowledge_base_stats_endpoint():
    """
    Return statistics about the legal_knowledge_base ChromaDB collection:
    document count, chunk count, and collection name.
    """
    try:
        stats = kb_service.get_stats()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Could not retrieve knowledge base statistics: {str(e)}"
        )

    stats["knowledge_base_path"] = KNOWLEDGE_BASE_PATH
    stats["path_exists"] = os.path.isdir(KNOWLEDGE_BASE_PATH)
    return stats


@app.post("/api/knowledge-base/search")
def search_knowledge_base_endpoint(req: KBSearchRequest):
    """
    Embed query and perform semantic similarity search against the
    `legal_knowledge_base` ChromaDB collection.  Returns ranked chunks
    with source filename, page number, and relevance score.
    """
    if not req.query or not req.query.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty."
        )

    try:
        results = kb_service.search(query=req.query.strip(), top_k=req.top_k)
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve)
        )
    except RuntimeError as re:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(re)
        )
    except Exception as e:
        print(f"KB search error for query '{req.query}': {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred while searching the knowledge base."
        )

    return {
        "success": True,
        "query": req.query.strip(),
        "results": results,
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host=host, port=port, reload=True)
