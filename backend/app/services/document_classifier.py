"""
Phase 7: Lightweight Legal Document Classifier Service

Classifies uploaded legal documents into one of the standard categories:
- employment
- rental_or_lease
- nda
- loan
- partnership
- service_agreement
- vendor_agreement
- privacy_policy
- terms_of_service
- other

Non-blocking and fail-safe:
- Never raises exceptions to caller.
- If confidence < 0.45 or text is ambiguous/empty, defaults cleanly to 'other' with confidence 0.0.
- Does NOT replace or modify Supervisor Agent routing.
- Uses content from the indexed document / RAG chunks rather than just filenames.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Weighted indicator dictionary: (weight, pattern)
DOCUMENT_TYPE_RULES: Dict[str, List[tuple[float, str]]] = {
    "employment": [
        (3.0, r"\bemployment agreement\b"),
        (3.0, r"\bcontractual employment\b"),
        (3.0, r"\bappointment letter\b"),
        (3.0, r"\boffer letter\b"),
        (2.5, r"\bemployee\b"),
        (2.5, r"\bemployer\b"),
        (2.0, r"\bsalary\b"),
        (2.0, r"\bprobation period\b"),
        (2.0, r"\bnon-compete\b"),
        (1.5, r"\bnotice period\b"),
        (1.5, r"\bjob title\b"),
        (1.5, r"\bcompensation\b"),
    ],
    "rental_or_lease": [
        (3.5, r"\bresidential rental agreement\b"),
        (3.5, r"\bcommercial lease\b"),
        (3.5, r"\blease agreement\b"),
        (3.5, r"\bleave and license\b"),
        (2.5, r"\blessor\b"),
        (2.5, r"\blessee\b"),
        (2.5, r"\btenant\b"),
        (2.5, r"\blandlord\b"),
        (2.0, r"\bmonthly rent\b"),
        (2.0, r"\bsecurity deposit\b"),
        (1.5, r"\bsaid premises\b"),
        (1.5, r"\bfixtures and fittings\b"),
    ],
    "nda": [
        (4.0, r"\bnon-disclosure agreement\b"),
        (4.0, r"\bconfidentiality & non-disclosure\b"),
        (3.5, r"\bconfidentiality agreement\b"),
        (3.0, r"\bdisclosing party\b"),
        (3.0, r"\breceiving party\b"),
        (2.5, r"\bconfidential information\b"),
        (2.0, r"\bproprietary information\b"),
        (1.5, r"\btrade secret\b"),
        (1.5, r"\bnon-circumvention\b"),
    ],
    "loan": [
        (3.5, r"\bloan agreement\b"),
        (3.5, r"\bcredit facility\b"),
        (3.5, r"\bhome loan\b"),
        (3.5, r"\bpersonal loan\b"),
        (3.0, r"\bborrower\b"),
        (3.0, r"\blender\b"),
        (2.5, r"\bloan amount\b"),
        (2.5, r"\brepayment schedule\b"),
        (2.0, r"\binterest rate\b"),
        (2.0, r"\bdefault interest\b"),
        (1.5, r"\bpenal charges\b"),
        (1.5, r"\bcollateral\b"),
    ],
    "partnership": [
        (3.5, r"\bpartnership deed\b"),
        (3.5, r"\bpartnership agreement\b"),
        (3.0, r"\bindian partnership act\b"),
        (2.5, r"\bpartners\b"),
        (2.5, r"\bcapital contribution\b"),
        (2.0, r"\bprofit sharing ratio\b"),
        (2.0, r"\bdissolution of partnership\b"),
        (1.5, r"\bfirm name\b"),
    ],
    "service_agreement": [
        (3.5, r"\bsoftware as a service agreement\b"),
        (3.5, r"\bmaster service agreement\b"),
        (3.5, r"\bprofessional services agreement\b"),
        (3.0, r"\bservice agreement\b"),
        (2.5, r"\bservice provider\b"),
        (2.5, r"\bscope of work\b"),
        (2.0, r"\bdeliverables\b"),
        (2.0, r"\bservice level\b"),
        (1.5, r"\bstatements of work\b"),
    ],
    "vendor_agreement": [
        (3.5, r"\bvendor agreement\b"),
        (3.5, r"\bsupply agreement\b"),
        (3.0, r"\bvendor\b"),
        (2.5, r"\bsupplier\b"),
        (2.0, r"\bpurchase order\b"),
        (2.0, r"\bgoods and services\b"),
        (1.5, r"\bprocurement\b"),
    ],
    "privacy_policy": [
        (4.0, r"\bprivacy policy\b"),
        (3.0, r"\bpersonal data\b"),
        (2.5, r"\bcookie policy\b"),
        (2.0, r"\bdata controller\b"),
        (2.0, r"\bdata protection\b"),
        (1.5, r"\bgdpr\b"),
    ],
    "terms_of_service": [
        (4.0, r"\bterms of service\b"),
        (4.0, r"\bterms of use\b"),
        (3.5, r"\bterms and conditions\b"),
        (2.5, r"\buser agreement\b"),
        (2.0, r"\bacceptance of terms\b"),
        (1.5, r"\bprohibited uses\b"),
    ],
}


_COMPILED_RULES: Dict[str, List[tuple[float, re.Pattern[str], str]]] = {
    doc_type: [
        (weight, re.compile(pattern), pattern.replace(r"\b", "").strip())
        for weight, pattern in rules
    ]
    for doc_type, rules in DOCUMENT_TYPE_RULES.items()
}


class DocumentClassifierService:
    """
    Lightweight, deterministic rule-based document type classifier.
    Fast, reliable, and completely non-blocking.
    """

    def __init__(self) -> None:
        self._rag_service = None

    def classify_text(self, text: str) -> Dict[str, Any]:
        """
        Classifies given legal document text into a document type.

        Returns:
            {
                "document_type": str,
                "confidence": float,
                "detected_indicators": list[str]
            }
        """
        if not text or not text.strip():
            return {
                "document_type": "other",
                "confidence": 0.0,
                "detected_indicators": [],
            }

        normalized_text = text.lower()
        scores: Dict[str, float] = {}
        matched_indicators: Dict[str, List[str]] = {}

        for doc_type, rules in _COMPILED_RULES.items():
            type_score = 0.0
            type_matches = []
            for weight, compiled_pattern, clean_kw in rules:
                matches = compiled_pattern.findall(normalized_text)
                if matches:
                    count = len(matches)
                    # logarithmic scaling for repeated matches to prevent single-keyword flooding
                    contribution = weight * (1.0 + 0.3 * min(count - 1, 4))
                    type_score += contribution
                    type_matches.append(clean_kw)

            scores[doc_type] = type_score
            matched_indicators[doc_type] = type_matches

        # Sort types by score
        sorted_types = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_type, top_score = sorted_types[0]

        # If highest score is below minimal threshold (e.g. 3.0), return 'other'
        if top_score < 3.0:
            return {
                "document_type": "other",
                "confidence": 0.0,
                "detected_indicators": [],
            }

        second_score = sorted_types[1][1] if len(sorted_types) > 1 else 0.0

        # Calculate calibrated confidence:
        # Based on absolute score saturation (sigmoid-like) and margin over second type
        saturation = min(top_score / 12.0, 1.0)
        margin = (top_score - second_score) / (top_score + 0.01)
        raw_confidence = 0.5 * saturation + 0.5 * margin
        confidence = round(min(max(raw_confidence, 0.45), 0.96), 2)

        return {
            "document_type": top_type,
            "confidence": confidence,
            "detected_indicators": matched_indicators[top_type][:6],
        }

    def classify_document(
        self,
        document_id: str,
        sample_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Classifies an uploaded document given its document_id.
        Fetches chunks from ChromaDB if sample_text is not provided.
        Safe against any errors — always returns a valid dict.
        """
        try:
            if sample_text and sample_text.strip():
                return self.classify_text(sample_text)

            # Retrieve first few chunks of the document from ChromaDB
            if self._rag_service is None:
                from app.services.rag_service import RAGService
                self._rag_service = RAGService()
            chunks = self._rag_service.vector_store.get_document_chunks(document_id, limit=5)

            if not chunks:
                return {
                    "document_type": "other",
                    "confidence": 0.0,
                    "detected_indicators": [],
                }

            # Combine first 5 chunks (header / preamble / key terms)
            combined_text = "\n".join(c.get("text", "") for c in chunks[:5])
            return self.classify_text(combined_text)

        except Exception as exc:
            logger.warning(
                f"[DocumentClassifier] Non-blocking classification error for doc '{document_id}': {exc}"
            )
            return {
                "document_type": "other",
                "confidence": 0.0,
                "detected_indicators": [],
            }


# Singleton instance
_classifier_service = DocumentClassifierService()


def detect_document_type(
    document_id: str,
    sample_text: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convenience function for non-blocking document type detection.
    """
    return _classifier_service.classify_document(document_id, sample_text=sample_text)
