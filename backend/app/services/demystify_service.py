"""
Phase 6: Legal Document Demystification Service

Coordinates comprehensive, knowledge-grounded demystification of an uploaded
legal document by:
1. Detecting major sections actually present in the uploaded document.
2. Retrieving supporting reference material from the local legal knowledge base.
3. Keeping uploaded document facts strictly primary and separate from references.
4. Producing plain-language, non-jargon explanations with citations.
5. Adhering to legal safety guidelines (informational phrasing, no legal advice).
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from app.services.citations import extract_document_citations, extract_knowledge_citations
from app.services.rag_service import RAGService
from app.services.legal_knowledge_retrieval import search_legal_knowledge
from app.services.local_llm import LocalLLMService

_rag = RAGService()

DEMYSTIFY_SECTION_PROMPT = """You are a Legal Document Demystifier assisting everyday people in understanding legal contracts.

You receive:
- Section Topic: {topic}
- Uploaded Document Excerpts (PRIMARY SOURCE OF TRUTH):
{doc_context}
- Supporting Legal Knowledge Base References (GENERAL CONTEXT ONLY):
{kb_context}

Your task:
Explain this section in clear, simple language following this structure:
1. What your document says: State the exact terms, numbers, notice periods, or requirements agreed upon in the uploaded document.
2. Simple meaning: Explain what this means in practical everyday language.
3. Why it may matter: Mention key implications or points the user should be mindful of.

Important Rules:
- The uploaded document is the ultimate truth for this contract. Never replace or contradict its specific numbers, dates, or parties with terms from reference documents.
- Use informational phrasing ("The document states...", "This provision specifies...", "Consider consulting a qualified legal professional").
- Do NOT provide definitive legal advice (do NOT say "This is illegal" or "This is invalid").
- Keep the explanation under 180 words.
"""

DEMYSTIFY_SUMMARY_PROMPT = """You are a Legal Document Demystifier.
Based on the following excerpts from the beginning and key sections of a legal document, provide a 2 to 3 sentence plain-language summary of what this document is, who the parties appear to be, and its primary purpose.

Document excerpts:
{overview_context}

Keep it under 100 words, direct, and conversational.
"""

# Candidate topics by focus mode
CANDIDATE_SECTIONS_BY_FOCUS = {
    "full_document": [
        {"title": "Parties & Purpose", "query": "parties to agreement purpose background recitals"},
        {"title": "Financial & Payment Terms", "query": "payment fee rent compensation schedule deposit monetary obligations"},
        {"title": "Responsibilities & Obligations", "query": "duties obligations responsibilities covenants performance terms"},
        {"title": "Termination & Notice Period", "query": "termination notice period cancellation end of agreement default"},
        {"title": "Confidentiality & Data Protection", "query": "confidential information non-disclosure proprietary secrecy data"},
        {"title": "Dispute Resolution & Governing Law", "query": "governing law jurisdiction dispute resolution arbitration court"},
        {"title": "Important Points to Review", "query": "indemnity liability limitation penalty waiver breach restrictions"},
    ],
    "clauses": [
        {"title": "Termination Clause", "query": "termination clause notice period cancellation"},
        {"title": "Payment & Financial Clause", "query": "payment terms fees penalty consideration charges"},
        {"title": "Confidentiality Clause", "query": "confidentiality non-disclosure proprietary information"},
        {"title": "Liability & Indemnity Clause", "query": "indemnification limitation of liability damages"},
        {"title": "Governing Law & Jurisdiction", "query": "governing law jurisdiction arbitration"},
        {"title": "Renewal & Extension", "query": "renewal extension term expiration options"},
    ],
    "obligations": [
        {"title": "Primary Duties & Responsibilities", "query": "party obligations duties responsibilities covenants"},
        {"title": "Deadlines & Reporting Requirements", "query": "deadlines timeframes schedule delivery reporting"},
        {"title": "Notice & Communication Requirements", "query": "written notice communications procedure requirements"},
        {"title": "Operational Restrictions & Standards", "query": "prohibitions compliance standards restrictions"},
    ],
    "risks": [
        {"title": "Liabilities & Indemnification", "query": "liability indemnification losses claims hold harmless"},
        {"title": "Penalties, Defaults & Remedies", "query": "breach default penalty damages remedies cure period"},
        {"title": "Restrictive Covenants", "query": "non-compete non-solicitation restrictions prohibitions"},
        {"title": "Termination Consequences", "query": "consequences of termination survival obligations upon exit"},
    ],
    "summary": [
        {"title": "Document Overview & Parties", "query": "agreement parties recitals purpose date"},
        {"title": "Core Commercial Terms", "query": "main terms fees duration responsibilities"},
        {"title": "Key Conditions & Exit Terms", "query": "conditions termination notice dispute"},
    ],
}


class DemystifyService:
    """
    Coordinates end-to-end legal document demystification.
    """

    def demystify_document(
        self,
        document_id: str,
        focus: str = "full_document",
    ) -> Dict[str, Any]:
        """
        Produce a structured, knowledge-grounded demystification of an uploaded document.
        """
        normalized_focus = (focus or "full_document").strip().lower()
        focus_key = normalized_focus if normalized_focus in CANDIDATE_SECTIONS_BY_FOCUS else "full_document"
        candidates = CANDIDATE_SECTIONS_BY_FOCUS[focus_key]

        # 1. Verify document exists and load its opening chunks in reading order for summary
        opening_chunks = _rag.vector_store.get_document_chunks(document_id, limit=5)
        if not opening_chunks:
            return {
                "success": False,
                "error": f"No indexed content found for document ID '{document_id}'. Please index the document first.",
                "document_id": document_id,
                "focus": focus_key,
                "sections": [],
            }

        sections: List[Dict[str, Any]] = []
        total_kb_refs = 0

        # Batch-embed all candidate queries in one pass to avoid repeated encode calls
        candidate_queries = [c["query"] for c in candidates]
        try:
            query_embeddings = _rag.embedding_service.embed_documents(candidate_queries)
        except Exception:
            query_embeddings = [None] * len(candidate_queries)

        # 2. Iterate candidate topics and only include sections with verified document evidence
        for candidate, q_emb in zip(candidates, query_embeddings):
            title = candidate["title"]
            query = candidate["query"]

            # Search user document for this specific topic
            if q_emb is not None:
                doc_chunks = _rag.vector_store.search_chunks(
                    query_embedding=q_emb,
                    document_id=document_id,
                    top_k=3,
                )
            else:
                res = _rag.search_documents(
                    query=query,
                    document_id=document_id,
                    top_k=3,
                )
                doc_chunks = res.get("results", [])

            # Verify chunk relevance: must have non-empty text
            # To ensure absent sections are not fabricated, verify at least one topic keyword is present in text
            if not doc_chunks or not any(len(c.get("text", "").strip()) > 20 for c in doc_chunks):
                continue

            combined_text = " ".join(c.get("text", "").lower() for c in doc_chunks)
            keywords = [
                kw for kw in query.lower().split()
                if len(kw) > 3 and kw not in {"terms", "clause", "about", "what", "from", "with"}
            ]
            if keywords and not any(kw in combined_text for kw in keywords):
                # No topic keywords present in retrieved document text -> skip absent section
                continue

            best_score = max((c.get("score", 0.0) for c in doc_chunks), default=0.0)
            if best_score < 0.20 and len(opening_chunks) > 4:
                continue

            # Extract document citations
            doc_citations = self._extract_doc_citations(doc_chunks)

            # Retrieve supporting legal knowledge from knowledge base (non-fatal)
            try:
                kb_chunks = search_legal_knowledge(
                    query=query,
                    top_k=2,
                    query_embedding=q_emb,
                )
            except Exception as kb_exc:
                print(f"[DemystifyService] KB search non-fatal error for '{title}': {kb_exc}")
                kb_chunks = []

            kb_sources = self._extract_kb_citations(kb_chunks)
            total_kb_refs += len(kb_sources)

            # Build section explanation
            explanation = self._generate_section_explanation(
                title=title,
                doc_chunks=doc_chunks,
                kb_chunks=kb_chunks,
            )

            sections.append({
                "title": title,
                "explanation": explanation,
                "document_citations": doc_citations,
                "knowledge_sources": kb_sources,
            })

        # 3. Build overall document summary from opening chunks
        document_summary = self._generate_overall_summary(
            all_doc_chunks=opening_chunks,
            sections=sections,
        )

        return {
            "success": True,
            "document_id": document_id,
            "focus": focus_key,
            "document_summary": document_summary,
            "sections": sections,
            "total_sections": len(sections),
            "knowledge_base_references_count": total_kb_refs,
        }

    def _generate_section_explanation(
        self,
        title: str,
        doc_chunks: List[Dict[str, Any]],
        kb_chunks: List[Dict[str, Any]],
    ) -> str:
        """Generate a plain-language explanation for a specific section."""
        doc_context = "\n".join(
            f"[Page {c.get('metadata', {}).get('page', '?')}] {c.get('text', '').strip()}"
            for c in doc_chunks[:3]
        )
        kb_context = "\n".join(
            f"[{k.get('source', 'Reference')}, Page {k.get('page', 'N/A')}] {k.get('text', '').strip()}"
            for k in kb_chunks[:2]
        ) if kb_chunks else "No specific statutory references retrieved."

        try:
            llm = LocalLLMService().get_llm()
            prompt = DEMYSTIFY_SECTION_PROMPT.format(
                topic=title,
                doc_context=doc_context,
                kb_context=kb_context,
            )
            resp = llm.invoke([HumanMessage(content=prompt)])
            return LocalLLMService.clean_llm_response(resp.content)
        except Exception as exc:
            print(f"[DemystifyService] Local LLM section error for {title}: {exc}")
            snippet = doc_chunks[0].get("text", "").strip()[:180].replace("\n", " ")
            return (
                f"What your document says:\n"
                f"The document states: \"{snippet}...\"\n\n"
                f"Simple meaning:\n"
                f"This section establishes the terms and expectations regarding {title.lower()} for the contracting parties.\n\n"
                f"Why it may matter:\n"
                f"Review this provision carefully to ensure all obligations and timelines align with your expectations. "
                f"Consider consulting a qualified legal professional for situation-specific advice."
            )

    def _generate_overall_summary(
        self,
        all_doc_chunks: List[Dict[str, Any]],
        sections: List[Dict[str, Any]],
    ) -> str:
        """Generate a concise executive summary of the document."""
        first_few_chunks = "\n\n".join(
            c.get("text", "").strip() for c in all_doc_chunks[:3]
        )
        sec_titles = ", ".join(s["title"] for s in sections)

        try:
            llm = LocalLLMService().get_llm()
            prompt = DEMYSTIFY_SUMMARY_PROMPT.format(
                overview_context=first_few_chunks[:1500]
            )
            resp = llm.invoke([HumanMessage(content=prompt)])
            return LocalLLMService.clean_llm_response(resp.content)
        except Exception as exc:
            print(f"[DemystifyService] Local LLM summary error: {exc}")
            return (
                f"This legal document sets forth binding terms between the participating parties. "
                f"Key areas covered include {sec_titles or 'general covenants'}. "
                f"The uploaded document is the governing source of truth for all specific terms."
            )

    def _extract_doc_citations(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return extract_document_citations(chunks)

    def _extract_kb_citations(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return extract_knowledge_citations(chunks)


# Module singleton
_demystify_service = DemystifyService()


def demystify_document(document_id: str, focus: str = "full_document") -> Dict[str, Any]:
    return _demystify_service.demystify_document(document_id=document_id, focus=focus)
