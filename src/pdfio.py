"""
CertiGuard AI - Document loading (images + PDFs)
Group 03 | Institute of Computing

Loads a certificate from an image file or a PDF. PDFs are rendered with
PyMuPDF (pure wheel, no poppler needed - reliable on Streamlit Cloud).
PDF metadata (producer/creator) is returned in `info` so the forensic
pipeline can flag editor-produced PDFs (e.g. Canva exports).
"""
import cv2
import numpy as np


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def pdf_page_count(data: bytes) -> int:
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    return len(doc)


def load_pdf(data: bytes, page: int = 0, dpi: int = 200):
    """Render one PDF page to a BGR image. Returns (image_bgr, info)."""
    import pymupdf
    doc = pymupdf.open(stream=data, filetype="pdf")
    if len(doc) == 0:
        raise ValueError("PDF has no pages")
    page = max(0, min(page, len(doc) - 1))
    pg = doc[page]
    pix = pg.get_pixmap(dpi=dpi)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif pix.n == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    meta = doc.metadata or {}
    info = {
        "kind": "pdf",
        "pages": len(doc),
        "page": page,
        "embedded_images": len(pg.get_images(full=True)),
        "producer": meta.get("producer", ""),
        "creator": meta.get("creator", ""),
        "title": meta.get("title", ""),
    }
    return img, info


def load_any(data: bytes, filename: str = "", page: int = 0, dpi: int = 200):
    """Load an image or PDF from raw bytes. Returns (image_bgr, info).
    For images, info is {"kind": "image"}."""
    if is_pdf(data) or filename.lower().endswith(".pdf"):
        return load_pdf(data, page=page, dpi=dpi)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image (unsupported or corrupt file)")
    return img, {"kind": "image"}


def load_path(path: str, page: int = 0, dpi: int = 200):
    with open(path, "rb") as fh:
        data = fh.read()
    img, info = load_any(data, filename=path, page=page, dpi=dpi)
    return img, data, info
