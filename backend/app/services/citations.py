"""
Shared citation extraction helpers for uploaded documents and knowledge-base chunks.
"""

from __future__ import annotations

from typing import Any, Dict, List


def extract_document_citations(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract deduplicated document page citations sorted by page number ascending.
    """
    seen: set[tuple[int, str]] = set()
    citations: List[Dict[str, Any]] = []

    for chunk in chunks:
        meta = chunk.get("metadata", {})
        page = meta.get("page")
        filename = str(meta.get("filename", "document"))
        if page is None:
            continue

        page_int = int(page)
        key = (page_int, filename)
        if key not in seen:
            seen.add(key)
            citations.append({"page": page_int, "filename": filename})

    citations.sort(key=lambda c: c["page"])
    return citations


def extract_knowledge_citations(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Extract deduplicated reference citations from legal knowledge-base chunks.
    """
    seen: set[str] = set()
    citations: List[Dict[str, Any]] = []

    for chunk in chunks:
        source = str(chunk.get("source") or chunk.get("filename") or "legal_reference")
        raw_page = chunk.get("page", 0)
        page = int(raw_page) if raw_page else 0
        source_type = str(chunk.get("source_type", "general_reference"))

        key = f"{source}_{page}"
        if key not in seen:
            seen.add(key)
            citations.append({
                "source": source,
                "page": page,
                "source_type": source_type,
            })

    return citations
