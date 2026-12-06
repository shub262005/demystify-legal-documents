import os
import shutil
from typing import Dict, Any, List
import fitz  # PyMuPDF
import pytesseract
from PIL import Image

# Configure Tesseract binary path on Windows if standard binary exists
TESSERACT_WINDOWS_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.path.exists(TESSERACT_WINDOWS_PATH):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_WINDOWS_PATH
elif shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB limit


class DocumentExtractor:
    """Service to handle document upload validation, text extraction via PyMuPDF, and OCR fallback via pytesseract."""

    @staticmethod
    def validate_file(filename: str, file_size: int) -> str:
        """Validate filename extension and file size limit. Returns sanitized file type extension."""
        if not filename or "." not in filename:
            raise ValueError("Invalid file name. Document must have a valid file extension.")

        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format '.{ext}'. Supported formats are: {', '.join(sorted(ALLOWED_EXTENSIONS)).upper()}"
            )

        if file_size > MAX_FILE_SIZE_BYTES:
            max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise ValueError(f"File size exceeds the {max_mb} MB limit.")

        if file_size == 0:
            raise ValueError("Uploaded file is empty.")

        return ext

    @classmethod
    def extract_from_pdf(cls, file_path: str) -> Dict[str, Any]:
        """Extract text from PDF using PyMuPDF, falling back to OCR if little/no text is extracted (scanned PDF)."""
        try:
            doc = fitz.open(file_path)
        except Exception as e:
            raise ValueError(f"Corrupted or invalid PDF file: {str(e)}")

        total_pages = len(doc)
        if total_pages == 0:
            doc.close()
            raise ValueError("PDF document contains no pages.")

        page_texts: List[Dict[str, Any]] = []
        raw_page_texts: List[str] = []

        try:
            # First pass: Extract text directly using PyMuPDF
            for page_num in range(total_pages):
                page = doc.load_page(page_num)
                text = page.get_text("text").strip()
                raw_page_texts.append(text)

            # Check heuristic for scanned PDF: total character count < 30 chars per page average
            total_extracted_chars = sum(len(t) for t in raw_page_texts)
            is_scanned = (total_extracted_chars / total_pages) < 30

            extraction_method = "ocr" if is_scanned else "text"

            if is_scanned:
                # Perform OCR page-by-page
                for page_num in range(total_pages):
                    page = doc.load_page(page_num)
                    pix = page.get_pixmap(dpi=150)
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                    try:
                        ocr_text = pytesseract.image_to_string(img).strip()
                    except Exception as ocr_err:
                        ocr_text = f"[OCR Failed for Page {page_num + 1}: {str(ocr_err)}]"

                    page_texts.append({
                        "page": page_num + 1,
                        "text": ocr_text
                    })
            else:
                for page_num in range(total_pages):
                    page_texts.append({
                        "page": page_num + 1,
                        "text": raw_page_texts[page_num]
                    })
        finally:
            doc.close()

        full_text = "\n\n".join(
            f"--- Page {pt['page']} ---\n{pt['text']}" for pt in page_texts
        )

        return {
            "pages": total_pages,
            "extraction_method": extraction_method,
            "text": full_text,
            "page_text": page_texts
        }

    @classmethod
    def extract_from_image(cls, file_path: str) -> Dict[str, Any]:
        """Extract text from image files (PNG, JPG, JPEG) using Pillow and Tesseract OCR."""
        try:
            with Image.open(file_path) as img:
                try:
                    extracted_text = pytesseract.image_to_string(img).strip()
                except Exception as ocr_err:
                    raise RuntimeError(f"OCR processing failed: {str(ocr_err)}")
        except RuntimeError:
            raise
        except Exception as e:
            raise ValueError(f"Corrupted or invalid image file: {str(e)}")

        page_texts = [{
            "page": 1,
            "text": extracted_text
        }]

        full_text = f"--- Page 1 ---\n{extracted_text}"

        return {
            "pages": 1,
            "extraction_method": "ocr",
            "text": full_text,
            "page_text": page_texts
        }

    @classmethod
    def extract(cls, file_path: str, filename: str, file_size: int) -> Dict[str, Any]:
        """Main entry point to validate document and run text extraction pipeline."""
        file_type = cls.validate_file(filename, file_size)

        if file_type == "pdf":
            result = cls.extract_from_pdf(file_path)
        else:
            result = cls.extract_from_image(file_path)

        return {
            "success": True,
            "filename": filename,
            "file_type": file_type,
            "pages": result["pages"],
            "extraction_method": result["extraction_method"],
            "text": result["text"],
            "page_text": result["page_text"]
        }
