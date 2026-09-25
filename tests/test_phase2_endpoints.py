import os
import requests

BASE_URL = "http://localhost:8000"
UPLOAD_URL = f"{BASE_URL}/api/documents/upload"
TESTS_DIR = os.path.dirname(__file__)

def test_health():
    print("\n--- Testing GET /health ---")
    res = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {res.status_code}")
    print(f"Response: {res.json()}")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    print("[PASSED] Health Check")

def test_1_normal_pdf():
    print("\n--- Test 1: Normal Text PDF Upload ---")
    file_path = os.path.join(TESTS_DIR, "normal_sample.pdf")
    with open(file_path, "rb") as f:
        res = requests.post(UPLOAD_URL, files={"file": ("normal_sample.pdf", f, "application/pdf")})
    print(f"Status Code: {res.status_code}")
    data = res.json()
    print(f"Extraction Method: {data.get('extraction_method')}")
    print(f"Pages: {data.get('pages')}")
    print(f"Page 1 Text Snippet: {data.get('page_text', [{}])[0].get('text')}")
    assert res.status_code == 200
    assert data["success"] is True
    assert data["extraction_method"] == "text"
    assert data["pages"] == 2
    print("[PASSED] Test 1: Normal Text PDF Upload")

def test_2_scanned_pdf():
    print("\n--- Test 2: Scanned PDF Upload (OCR Fallback) ---")
    file_path = os.path.join(TESTS_DIR, "scanned_sample.pdf")
    with open(file_path, "rb") as f:
        res = requests.post(UPLOAD_URL, files={"file": ("scanned_sample.pdf", f, "application/pdf")})
    print(f"Status Code: {res.status_code}")
    data = res.json()
    print(f"Extraction Method: {data.get('extraction_method')}")
    print(f"Extracted Text Snippet: {data.get('text')}")
    assert res.status_code == 200
    assert data["success"] is True
    assert data["extraction_method"] == "ocr"
    print("[PASSED] Test 2: Scanned PDF Upload (OCR Fallback)")

def test_3_image_file():
    print("\n--- Test 3: PNG Image Document Upload (OCR) ---")
    file_path = os.path.join(TESTS_DIR, "image_sample.png")
    with open(file_path, "rb") as f:
        res = requests.post(UPLOAD_URL, files={"file": ("image_sample.png", f, "image/png")})
    print(f"Status Code: {res.status_code}")
    data = res.json()
    print(f"File Type: {data.get('file_type')}")
    print(f"Extraction Method: {data.get('extraction_method')}")
    print(f"Extracted Text Snippet: {data.get('text')}")
    assert res.status_code == 200
    assert data["success"] is True
    assert data["file_type"] == "png"
    assert data["extraction_method"] == "ocr"
    print("[PASSED] Test 3: PNG Image Upload (OCR)")

def test_4_invalid_file():
    print("\n--- Test 4: Invalid File Type Upload (.txt) ---")
    file_path = os.path.join(TESTS_DIR, "invalid_sample.txt")
    with open(file_path, "rb") as f:
        res = requests.post(UPLOAD_URL, files={"file": ("invalid_sample.txt", f, "text/plain")})
    print(f"Status Code: {res.status_code}")
    print(f"Error Detail: {res.json()}")
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]
    print("[PASSED] Test 4: Invalid File Validation")

def test_5_large_file():
    print("\n--- Test 5: Large File Upload (>10 MB) ---")
    file_path = os.path.join(TESTS_DIR, "large_sample.pdf")
    if not os.path.exists(file_path):
        with open(file_path, "wb") as f:
            f.write(b"%PDF-1.4 " + b"0" * (11 * 1024 * 1024))
    with open(file_path, "rb") as f:
        res = requests.post(UPLOAD_URL, files={"file": ("large_sample.pdf", f, "application/pdf")})
    print(f"Status Code: {res.status_code}")
    print(f"Error Detail: {res.json()}")
    assert res.status_code == 400
    assert "10 MB limit" in res.json()["detail"]
    print("[PASSED] Test 5: Large File Size Validation")

if __name__ == "__main__":
    test_health()
    test_1_normal_pdf()
    test_2_scanned_pdf()
    test_3_image_file()
    test_4_invalid_file()
    test_5_large_file()
    print("\n==========================================")
    print("ALL PHASE 2 ENDPOINT TESTS PASSED SUCCESSFULLY!")
    print("==========================================")
