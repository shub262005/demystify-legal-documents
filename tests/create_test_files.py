import os
import fitz
from PIL import Image, ImageDraw, ImageFont

TESTS_DIR = os.path.dirname(__file__)

def create_normal_pdf():
    pdf_path = os.path.join(TESTS_DIR, "normal_sample.pdf")
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((50, 50), "DEMO LEGAL AGREEMENT - PAGE 1\nThis is a text-based legal document for Phase 2 verification.")
    page2 = doc.new_page()
    page2.insert_text((50, 50), "DEMO LEGAL AGREEMENT - PAGE 2\nClause 1: The tenant agrees to pay rent on the 1st of every month.")
    doc.save(pdf_path)
    doc.close()
    print("Created normal_sample.pdf")

def create_image_sample():
    img_path = os.path.join(TESTS_DIR, "image_sample.png")
    img = Image.new("RGB", (600, 200), color=(255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((20, 50), "LEGAL NOTICE: CONFIDENTIAL DOCUMENT", fill=(0, 0, 0))
    d.text((20, 100), "All rights reserved by the signing parties.", fill=(0, 0, 0))
    img.save(img_path)
    print("Created image_sample.png")

def create_scanned_pdf():
    # Render image onto a PDF page without searchable text layer (simulates scanned document)
    pdf_path = os.path.join(TESTS_DIR, "scanned_sample.pdf")
    img_path = os.path.join(TESTS_DIR, "image_sample.png")
    img_doc = fitz.open()
    rect = fitz.Rect(0, 0, 600, 200)
    page = img_doc.new_page(width=600, height=200)
    page.insert_image(rect, filename=img_path)
    img_doc.save(pdf_path)
    img_doc.close()
    print("Created scanned_sample.pdf")

def create_invalid_file():
    path = os.path.join(TESTS_DIR, "invalid_sample.txt")
    with open(path, "w") as f:
        f.write("This is a plain text file not allowed by upload API.")
    print("Created invalid_sample.txt")

def create_large_file():
    path = os.path.join(TESTS_DIR, "large_sample.pdf")
    # Write >10 MB dummy file
    with open(path, "wb") as f:
        f.write(b"%PDF-1.4 " + b"0" * (11 * 1024 * 1024))
    print("Created large_sample.pdf")

if __name__ == "__main__":
    create_normal_pdf()
    create_image_sample()
    create_scanned_pdf()
    create_invalid_file()
    create_large_file()
