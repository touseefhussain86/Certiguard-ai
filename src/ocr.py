"""OCR wrapper. Uses pytesseract if Tesseract is installed, else EasyOCR if available.
Falls back gracefully with a clear message so the app never crashes in a viva/demo."""
import shutil


def ocr_available():
    return shutil.which("tesseract") is not None


def extract_text(image):
    """image: numpy array (gray or BGR). Returns (text, engine_name)."""
    try:
        import pytesseract
        if ocr_available():
            text = pytesseract.image_to_string(image)
            return text.strip(), "Tesseract OCR"
    except Exception:
        pass
    try:
        import easyocr  # optional heavy dependency
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        result = reader.readtext(image, detail=0, paragraph=True)
        return "\n".join(result).strip(), "EasyOCR"
    except Exception:
        pass
    return ("[OCR engine not installed. Install Tesseract (https://github.com/tesseract-ocr/tesseract) "
            "then: pip install pytesseract. The restored image above is OCR-ready.]", "None")


def character_accuracy(reference_text, extracted_text):
    """Simple character-level accuracy for before/after OCR comparison."""
    if not reference_text:
        return 0.0
    ref = reference_text.replace(" ", "").lower()
    ext = extracted_text.replace(" ", "").lower()
    if not ext:
        return 0.0
    # Levenshtein distance
    n, m = len(ref), len(ext)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ref[i - 1] != ext[j - 1]))
            prev = cur
    return round(max(0.0, 1 - dp[m] / max(n, 1)) * 100, 2)
