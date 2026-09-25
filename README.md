# Demystifying Legal Documents

A fully local, privacy-first Agentic AI application designed to help individuals, legal teams, and researchers understand complex, dense legal documents (such as employment contracts, commercial leases, and service agreements) in plain, accessible language.

The application combines a high-precision multimodal document extraction pipeline, local Retrieval-Augmented Generation (RAG), a persistent legal knowledge repository with over 10,000 statutory reference chunks, and a hierarchical 5-agent LangGraph supervisor system.

**100% Local & Privacy-Preserving:**
- **Generation:** Qwen3 4B via Ollama (GPU-accelerated with reasoning mode disabled for instant inference)
- **Embeddings:** `bge-small-en-v1.5` (local 384-dimensional SentenceTransformer embeddings)
- **Vector DB:** ChromaDB (persistent local collections with cosine similarity)
- **Agent Orchestration:** LangGraph (5-Agent supervisor-specialist pipeline)
- **Zero Cloud  Runtime Dependencies:** All text extraction, embeddings, vector indexing, retrieval, routing, and synthesis execute completely on local hardware.

---

## Features

- **Document Extraction & OCR**: Supports PDF, PNG, JPG, and JPEG with PyMuPDF and Tesseract OCR fallback, maintaining page-level fidelity.
- **Local BGE-small Vector Indexing**: Chunks documents with page boundary preservation and generates 384-dimensional normalized embeddings locally.
- **Hierarchical 5-Agent Supervisor Pipeline**:
  - **Supervisor Agent**: Classifies questions into `DOCUMENT`, `CLAUSE`, or `RISK` routes.
  - **Document Analysis Agent**: Analyzes overall document structure, parties, and purpose.
  - **Clause Analysis Agent**: Pinpoints specific legal clauses (e.g., notice period, termination, governing law).
  - **Risk & Obligation Agent**: Uncovers contractual liabilities, duties, and deadlines without rendering unauthorized legal advice.
  - **Explanation Agent**: Synthesizes verified, grounded, plain-language summaries with strict anti-hallucination checks.
- **Comprehensive Document Demystification**: One-click complete document breakdown organizing terms into executive summaries and structured section cards.
- **Statutory Knowledge Base Grounding**: Cross-references uploaded documents against a local legal knowledge base containing 10,000+ chunks from Indian Acts, Supreme Court & High Court judgments, consumer law precedents, and standard contract templates.
- **Dual-Source Citation Separation**:
  - **From Your Document**: Page-specific citations linking directly to the uploaded file.
  - **Supporting Legal Knowledge**: Statutory and judicial reference citations clearly demarcated.
- **Interactive Suggested Questions**: Rapid one-click queries for notice periods, obligations, termination conditions, and liability terms.
- **Modern, Responsive UI**: Built with React 19, Vite, and Tailwind CSS, featuring live local AI status indicators and accessible loading states.

---

## Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        React + Vite + Tailwind UI                      │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ HTTP / REST
┌───────────────────────────────────▼────────────────────────────────────┐
│                            FastAPI Backend                             │
├────────────────────────────────────────────────────────────────────────┤
│  Document Processing          Vector Store             Local AI        │
│  ┌──────────────────┐    ┌────────────────────┐    ┌─────────────────┐ │
│  │ PyMuPDF / OCR    │───►│ ChromaDB (Local)   │◄───│ BGE-small-v1.5  │ │
│  │ Page Extraction  │    │ - legal_docs_local │    │ (SentenceTrans) │ │
│  └──────────────────┘    │ - legal_kb_local   │    └─────────────────┘ │
│                          └─────────┬──────────┘                        │
│                                    │ Retrieved Chunks                  │
│                                    ▼                                   │
│  ┌───────────────────────────────────────────────────────────────────┐ │
│  │                    LangGraph Multi-Agent Engine                   │ │
│  │  ┌─────────────────────────────────────────────────────────────┐  │ │
│  │  │                      Supervisor Agent                       │  │ │
│  │  └──────────────┬───────────────┬───────────────┬──────────────┘  │ │
│  │                 │               │               │                 │ │
│  │                 ▼               ▼               ▼                 │ │
│  │         ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │ │
│  │         │   Document   │ │    Clause    │ │    Risk &    │        │ │
│  │         │    Agent     │ │    Agent     │ │  Obligation  │        │ │
│  │         └───────┬──────┘ └──────┬───────┘ └──────┬───────┘        │ │
│  │                 │               │                │                │ │
│  │                 └───────────────┼────────────────┘                │ │
│  │                                 ▼                                 │ │
│  │                     ┌───────────────────────┐                     │ │
│  │                     │   Explanation Agent   │                     │ │
│  │                     └───────────┬───────────┘                     │ │
│  └─────────────────────────────────┼─────────────────────────────────┘ │
│                                    ▼                                   │
│                     Qwen3 4B via Ollama (Local GPU)                    │
└────────────────────────────────────────────────────────────────────────┘
```

---

## Agent Architecture

The multi-agent system uses LangGraph to coordinate five purpose-built agents sharing a common `AgentState`:

```text
START ──► supervisor ──► [ document_agent | clause_agent | risk_agent ] ──► explanation_agent ──► END
```

| Agent | File | Primary Responsibility |
| :--- | :--- | :--- |
| **Supervisor Agent** | `backend/app/agents/supervisor.py` | Routes incoming user queries into `DOCUMENT`, `CLAUSE`, or `RISK` categories using Qwen3 4B with deterministic keyword fallbacks. |
| **Document Analysis Agent** | `backend/app/agents/document_agent.py` | Handles broad questions concerning parties, document type, tenure, and purpose. |
| **Clause Analysis Agent** | `backend/app/agents/clause_agent.py` | Examines specific provisions including termination, notice periods, payments, and warranties. |
| **Risk & Obligation Agent** | `backend/app/agents/risk_agent.py` | Flags compliance obligations, penalties, and liabilities using grounded framing ("The document specifies..."). |
| **Explanation Agent** | `backend/app/agents/explanation_agent.py` | Synthesizes specialist output into accessible plain language accompanied by page and statutory citations. |

---

## RAG Pipeline

1. **Extraction**: Uploaded documents are parsed with PyMuPDF, preserving raw text and page indexes. Scanned images are routed through Tesseract OCR.
2. **Page-Preserving Chunking**: Text is split using `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=150`), embedding metadata with `document_id`, `filename`, `page`, and `chunk_index`.
3. **Local Embedding**: Chunks are embedded with the local `bge-small-en-v1.5` model into 384-dimensional unit-normalized vectors.
4. **Vector Storage**: Stored in ChromaDB collection `legal_documents_local` with cosine distance space.
5. **Knowledge Base Retrieval**: Simultaneously retrieves relevant context from `legal_knowledge_base_local` using a calibrated relevance threshold ($\text{similarity} \ge 0.58$).

---

## Local AI Architecture

All intelligence runs locally without cloud dependencies:

- **Inference Server**: [Ollama](https://ollama.com/) running `qwen3:4b`.
- **Reasoning Mode Disabled**: Configured with `temperature=0.1` and `reasoning=False` to provide fast, deterministic responses without verbose thinking logs.
- **Local Embedding Weights**: Stored at `backend/models/bge-small-en-v1.5` loaded directly via `sentence-transformers`.
- **Hardware Acceleration**: Automatic GPU acceleration when CUDA is available (e.g., NVIDIA GeForce RTX 4060).

---

## Technology Stack

- **Frontend**: React 19, Vite, Tailwind CSS 4
- **Backend Framework**: Python 3.10+, FastAPI, Uvicorn
- **Document OCR & Parsing**: PyMuPDF (`pymupdf`), Tesseract OCR (`pytesseract`), Pillow
- **Local Embeddings**: `sentence-transformers` (`BAAI/bge-small-en-v1.5`)
- **Vector Database**: ChromaDB (`chromadb`)
- **Agent Framework**: LangChain, LangGraph (`langgraph`), `langchain-ollama`
- **Inference Engine**: Ollama (`qwen3:4b`)

---

## Project Structure

```text
demystifying-legal-documents/
├── backend/
│   ├── app/
│   │   ├── agents/               # 5 LangGraph Agents & Workflow
│   │   │   ├── supervisor.py
│   │   │   ├── document_agent.py
│   │   │   ├── clause_agent.py
│   │   │   ├── risk_agent.py
│   │   │   ├── explanation_agent.py
│   │   │   ├── graph.py
│   │   │   └── state.py
│   │   ├── services/             # Core Backend Services
│   │   │   ├── document_extractor.py
│   │   │   ├── embeddings.py     # Local BGE-small SentenceTransformer
│   │   │   ├── vector_store.py   # ChromaDB Manager
│   │   │   ├── rag_service.py    # Document RAG Ingestion & Search
│   │   │   ├── knowledge_base_service.py # Statutory KB Ingestion & Search
│   │   │   ├── demystify_service.py # Full Document Demystification
│   │   │   └── document_classifier.py # Non-blocking Document Classifier
│   │   ├── main.py               # FastAPI App & Endpoints
│   │   └── llm.py                # ChatOllama Singleton (qwen3:4b)
│   ├── models/                   # Local Model Weights (BGE-small-en-v1.5)
│   ├── chroma_db/                # ChromaDB Persistent Storage
│   ├── requirements.txt
│   └── .env
├── frontend/
│   ├── src/
│   │   ├── App.jsx               # Polished Legal Analysis Dashboard
│   │   ├── index.css             # Tailwind CSS Directives
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
├── docs/                         # Legal Reference Documents (Knowledge Base)
│   ├── Acts/                     # Indian Contract Act, Labor Codes, IT Act, etc.
│   ├── Judgments/                # Consumer Protection & Corporate Judgments
│   ├── FAQs/                     # EPFO & Legal FAQs
│   └── Smart_Contracts/          # Employment, Lease, NDA, Service Agreements
└── tests/                        # Comprehensive Unit & Regression Test Suite
```

---

## Installation & Setup

### 1. Prerequisites
- Python 3.10+
- Node.js 18+ and npm
- [Ollama](https://ollama.com/) installed and running
- Tesseract OCR installed (for scanned document processing)

### 2. Ollama Model Setup
Pull the local generation model:
```bash
ollama run qwen3:4b
```

### 3. Local Embedding Model Setup
Ensure the local BGE model is downloaded to:
```text
backend/models/bge-small-en-v1.5/
```
The model can be downloaded using `huggingface-cli` or `sentence-transformers`:
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
model.save("backend/models/bge-small-en-v1.5")
```

### 4. Backend Setup
```bash
cd backend
python -m venv venv
venv\Scripts\activate          # On Windows
pip install -r requirements.txt
```

### 5. Frontend Setup
```bash
cd frontend
npm install
```

---

## Running the Application

### 1. Start Ollama
Ensure Ollama is running locally:
```bash
ollama serve
```

### 2. Start Backend Server
```bash
cd backend
venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```
API Documentation will be accessible at: `http://localhost:8000/docs`.

### 3. Start Frontend Client
```bash
cd frontend
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## API Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Backend health and service status |
| `GET` | `/api/llm/status` | Local Ollama (`qwen3:4b`) connectivity and model status |
| `POST` | `/api/documents/upload` | Upload PDF/Image and extract text with PyMuPDF/OCR |
| `POST` | `/api/rag/ingest/{document_id}` | Index document chunks into local vector collection |
| `GET` | `/api/documents/{document_id}/type` | Detect document type and classification confidence |
| `POST` | `/api/agents/query` | Ask natural language question to 5-agent LangGraph pipeline |
| `POST` | `/api/documents/{document_id}/demystify` | Generate full knowledge-grounded demystification |
| `POST` | `/api/rag/search` | Direct semantic search over document chunks |
| `GET` | `/api/knowledge-base/stats` | Statistics on statutory legal reference chunks |
| `POST` | `/api/knowledge-base/search` | Search statutory references and precedents |
| `POST` | `/api/knowledge-base/ingest` | Incremental ingestion of documents in `docs/` |

---

## Demo Workflow

Follow these steps for a live demonstration:

1. **Verify Local AI Status**: Notice the header badge: `Local AI: Online | Qwen3 4B • BGE-small`.
2. **Upload Document**: Drag and drop `docs/Smart_Contracts/Employment_Agreement.pdf`.
3. **Verify Metadata**: Notice the Document Information card displaying **Employment Agreement (92% confidence)**, 7 pages.
4. **Index Document**: Click **⚡ Index Document (RAG)** to create 13 page-aware chunks.
5. **Ask Suggested Question**:
   - Click *"What is the notice period?"*
   - Verify the routing badge: `Agent: Clause Analysis`.
   - Verify the grounded answer: Specifies 30 days written notice.
   - Verify source citation: `Page 4 (Employment_Agreement.pdf)`.
6. **Ask Obligation Question**:
   - Click *"What are my obligations under this agreement?"*
   - Verify the routing badge: `Agent: Risk & Obligation`.
7. **Demystify Document**:
   - Click **✨ Demystify This Document**.
   - Review Executive Summary and structured section cards (Parties & Purpose, Term & Termination, Compensation, Obligations, Confidentiality).
   - Expand **📚 Supporting Legal Knowledge** to view related statutory references from the Indian Contract Act and Code on Wages.

---

## Testing & Quality Assurance

Run the comprehensive test suite:
```powershell
backend\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"
```

Build the production frontend:
```powershell
npm --prefix frontend run build
```

---

## Limitations

- **Scanned Document Quality**: Heavily degraded or blurry scans depend on Tesseract OCR accuracy.
- **Context Window**: Documents exceeding 50+ pages are segmented into relevant chunks; deep cross-chapter holistic synthesis depends on chunk retrieval coverage.
- **Offline Bound**: Requires local hardware meeting minimum requirements (8 GB+ system RAM, GPU recommended for real-time inference).

---

## Legal Disclaimer

> [!WARNING]
> This tool provides informational explanations of legal documents and is **not a substitute for professional legal advice**. It does not establish an attorney-client relationship. Always consult a licensed legal professional for advice concerning legal obligations, contractual agreements, and formal disputes.
