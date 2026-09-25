import re
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter


class DocumentChunker:
    """Service to clean page-level text and perform page-aware recursive text chunking."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    @staticmethod
    def clean_text(text: str) -> str:
        """Clean excessive whitespace and normalize line breaks."""
        if not text:
            return ""
        # Replace multiple spaces with a single space
        text = re.sub(r"[ \t]+", " ", text)
        # Replace 3 or more newlines with double newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def chunk_page_texts(
        self,
        page_texts: List[Dict[str, Any]],
        document_id: str,
        filename: str
    ) -> List[Dict[str, Any]]:
        """
        Split page-level text into chunks while preserving page number and document_id metadata.
        """
        chunks: List[Dict[str, Any]] = []
        global_chunk_index = 0

        for pt in page_texts:
            page_num = pt.get("page", 1)
            raw_text = pt.get("text", "")
            cleaned = self.clean_text(raw_text)

            if not cleaned:
                continue

            # Split cleaned page text using RecursiveCharacterTextSplitter
            page_chunks = self.splitter.split_text(cleaned)

            for page_chunk_text in page_chunks:
                chunks.append({
                    "text": page_chunk_text,
                    "metadata": {
                        "document_id": str(document_id),
                        "filename": str(filename),
                        "page": int(page_num),
                        "chunk_index": int(global_chunk_index)
                    }
                })
                global_chunk_index += 1

        return chunks
