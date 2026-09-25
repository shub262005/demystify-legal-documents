"""
Phase 9: Real-World Document Testing & GPU Performance Verification
Runs the 5 demo queries on live Qwen3 4B (Ollama) with Gemini embeddings.
"""

import os
import sys
import time
from dotenv import load_dotenv

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

load_dotenv(os.path.join(BACKEND_DIR, ".env"))

os.environ["MOCK_LOCAL_LLM"] = "false"
os.environ["ENABLE_LOCAL_LLM"] = "true"

from app.services.rag_service import RAGService
from app.services.document_extractor import DocumentExtractor
from app.agents.graph import run_agent

SMART_CONTRACTS_DIR = os.path.join(PROJECT_ROOT, "docs", "Smart_Contracts")

demos = [
    {
        "id": "demo1_employment",
        "name": "Employment Agreement Overview",
        "doc_file": "Employment_Agreement.pdf",
        "doc_id": "phase9_live_emp_doc",
        "query": "Explain this document to me.",
        "expected_facts": ["employment", "commission"],
    },
    {
        "id": "demo2_rent_notice",
        "name": "House Rent Agreement Notice Period",
        "doc_file": "House_Rent_Agreement.pdf",
        "doc_id": "phase9_live_rent_doc",
        "query": "What is the termination notice?",
        "expected_facts": ["notice", "month"],
    },
    {
        "id": "demo3_nda_confidentiality",
        "name": "NDA Confidentiality Clause",
        "doc_file": "NDA.pdf",
        "doc_id": "phase9_live_nda_doc",
        "query": "What does the confidentiality clause mean?",
        "expected_facts": ["confidential"],
    },
    {
        "id": "demo4_absent_arbitration",
        "name": "Absent Arbitration Clause in Rent Agreement",
        "doc_file": "House_Rent_Agreement.pdf",
        "doc_id": "phase9_live_rent_doc",
        "query": "Explain the arbitration clause in this agreement.",
        "expected_facts": ["could not find an arbitration clause"],
    },
    {
        "id": "demo5_no_match_kb",
        "name": "No-Match Knowledge Base Reference",
        "doc_file": "House_Rent_Agreement.pdf",
        "doc_id": "phase9_live_rent_doc",
        "query": "Explain galactic astrophysics protocols in this contract.",
        "expected_facts": ["no closely matching reference"],
    },
]

rag = RAGService()

print("\n--- Indexing Documents for Live Evaluation ---", flush=True)
for doc_file, doc_id in [
    ("Employment_Agreement.pdf", "phase9_live_emp_doc"),
    ("House_Rent_Agreement.pdf", "phase9_live_rent_doc"),
    ("NDA.pdf", "phase9_live_nda_doc"),
]:
    pdf_path = os.path.join(SMART_CONTRACTS_DIR, doc_file)
    if os.path.exists(pdf_path):
        ext = DocumentExtractor.extract_from_pdf(pdf_path)
        res = rag.ingest_document(doc_id, ext)
        print(f"Indexed {doc_file} ({res.get('chunks_created')} chunks) -> ID: {doc_id}", flush=True)

print("\n" + "=" * 70, flush=True)
print("EXECUTING 5 DEMO SCENARIOS ON LIVE QWEN3 4B + GPU", flush=True)
print("=" * 70 + "\n", flush=True)

results = []

for d in demos:
    print(f"\n>>> Running [{d['id']}] {d['name']}", flush=True)
    print(f"    Document: {d['doc_file']}", flush=True)
    print(f"    Query: \"{d['query']}\"", flush=True)
    
    t0 = time.time()
    res = run_agent(user_query=d["query"], document_id=d["doc_id"])
    latency = round(time.time() - t0, 2)
    
    ans = res.get("final_answer", "")
    citations = res.get("citations", [])
    kb_citations = res.get("knowledge_citations", [])
    route = res.get("route", "")
    
    # Grounding check
    grounded = any(f.lower() in ans.lower() for f in d["expected_facts"])
    no_thinking = "</think>" not in ans and "<think>" not in ans
    
    status = "PASS" if (grounded and no_thinking) else "PARTIAL"
    print(f"    Status: {status} | Latency: {latency}s | Route: {route}", flush=True)
    print(f"    Doc Citations: {citations}", flush=True)
    print(f"    KB Citations: {kb_citations}", flush=True)
    print(f"    Response Preview: {repr(ans[:180])}...", flush=True)
    
    results.append({
        "id": d["id"],
        "name": d["name"],
        "status": status,
        "latency": latency,
        "route": route,
        "citations": citations,
        "kb_citations": kb_citations,
        "grounded": grounded,
        "no_thinking": no_thinking,
        "preview": ans[:200],
    })

print("\n" + "=" * 70, flush=True)
print("PHASE 9 LIVE DEMO EVALUATION SUMMARY", flush=True)
print("=" * 70, flush=True)
for r in results:
    print(f"[{r['status']}] {r['name']} — {r['latency']}s (Route: {r['route']}, Citations: {len(r['citations'])})", flush=True)
