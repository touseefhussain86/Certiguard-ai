"""
CertiGuard AI - REST API (v5: institutions / integrations layer)
Group 03 | Institute of Computing

The Streamlit app (app.py) stays the human UI. This module exposes the
same forensic engine over HTTP so institutions / other systems can
integrate certificate checking programmatically.

Run locally:
    pip install -r requirements-api.txt
    uvicorn api:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000/docs for interactive Swagger docs,
or call the endpoints directly:

    # Health
    curl http://localhost:8000/health

    # Analyze one certificate (image or PDF)
    curl -X POST http://localhost:8000/analyze \\
         -F "file=@samples/genuine/genuine_01.jpg"

    # Analyze a PDF page, skipping the verification-link cross-check
    curl -X POST "http://localhost:8000/analyze?verify=false&page=0" \\
         -F "file=@certificate.pdf"

    # Compare two certificates
    curl -X POST http://localhost:8000/compare \\
         -F "file_a=@samples/genuine/genuine_01.jpg" \\
         -F "file_b=@samples/tampered/tampered_02_edited_name.jpg"

Deployment note: free-tier deployable anywhere Python runs (Render,
Railway, Fly.io, a small VPS, ...). Streamlit Cloud serves the UI;
this API is a separate service - deploy it separately and point
integrations at its URL. No state is kept between requests.

Verification cross-check: if src/verify.py is present (cross_check /
apply_verify), /analyze runs it (unless ?verify=false) and the score
is adjusted accordingly. If the module is missing or fails, the API
still works and returns "verify": null / an UNAVAILABLE status.
"""
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.forensic import analyze_document, compare_certificates
from src.pdfio import load_any

# --- Optional verification-link cross-check module (built in parallel) ---
try:
    from src.verify import apply_verify, cross_check

    VERIFY_AVAILABLE = True
except Exception:  # ImportError or any import-time failure inside verify.py
    apply_verify = None
    cross_check = None
    VERIFY_AVAILABLE = False

logger = logging.getLogger("certiguard.api")
logging.basicConfig(level=logging.INFO)

MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_IMAGE_DIM = 4000  # downscale anything larger before analysis

app = FastAPI(
    title="CertiGuard AI API",
    version="5.0",
    description=(
        "Certificate tamper-detection API. Five forensic signals "
        "(ELA, copy-move, noise, sharpness, AI/editor) combined into "
        "an authenticity score, with an optional verification-link "
        "cross-check. Scores are assistive, not proof."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

class ApiError(Exception):
    """Error that maps cleanly to a JSON HTTP response (no traceback)."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _json_safe(obj):
    """Recursively convert numpy / bytes / exotic values to JSON-safe ones."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def _error_response(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


async def _read_upload(file: UploadFile, label: str = "file") -> bytes:
    """Read an uploaded file fully, enforcing the 25 MB cap."""
    try:
        data = await file.read()
    except Exception:
        logger.exception("Failed to read upload %s", label)
        raise ApiError(400, f"Could not read uploaded {label}.")
    if not data:
        raise ApiError(400, f"Uploaded {label} is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ApiError(
            413,
            f"Uploaded {label} exceeds the 25 MB size limit "
            f"({len(data) / (1024 * 1024):.1f} MB).",
        )
    return data


def _load_image(data: bytes, filename: str, page: int):
    """Decode image/PDF bytes to (image_bgr, info); downscale huge images."""
    try:
        img, info = load_any(data, filename=filename or "", page=page)
    except ValueError as exc:
        raise ApiError(400, f"Unsupported or corrupt file: {exc}")
    except Exception:
        logger.exception("Unexpected decode failure for %r", filename)
        raise ApiError(400, "Unsupported or corrupt file: could not decode it.")
    if img is None or getattr(img, "size", 0) == 0:
        raise ApiError(400, "Unsupported or corrupt file: decoded image is empty.")
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest > MAX_IMAGE_DIM:
        scale = MAX_IMAGE_DIM / longest
        img = cv2.resize(
            img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
        logger.info(
            "Downscaled %r from %dx%d to %dx%d for analysis",
            filename, w, h, img.shape[1], img.shape[0],
        )
    return img, info


def _signals_from_result(result: dict) -> dict:
    return {
        "ela": result.get("ela_score"),
        "copy_move": result.get("copy_move_score"),
        "copy_move_matches": result.get("copy_move_matches"),
        "noise": result.get("noise_score"),
        "noise_sub_scores": _json_safe(result.get("noise_sub_scores") or {}),
        "sharpness": result.get("edge_score"),
        "ai_editor": result.get("ai_score"),
        "ai_features": _json_safe(result.get("ai_features") or {}),
    }


def _run_analysis(img, data: bytes, info: dict, do_verify: bool):
    """Synchronous worker (run in threadpool): forensic analysis + verify.

    Returns (result, verify_dict_or_None, score_before_verify_or_None).
    """
    result = analyze_document(img, image_bytes=data, source_info=info)

    verify = None
    score_before_verify = None
    if do_verify and VERIFY_AVAILABLE:
        try:
            verify = cross_check(img, data, info)
        except Exception:
            logger.exception("verify.cross_check failed; continuing without it")
            verify = {"status": "UNAVAILABLE", "detail": "verification check failed"}
        if isinstance(verify, dict):
            verify = _json_safe(verify)
            try:
                score_before_verify = result.get("authenticity_score")
                adjusted = apply_verify(result, verify)
                if isinstance(adjusted, dict):
                    result = adjusted
                # If apply_verify mutated in place / returned None, `result`
                # already reflects the adjustment.
            except Exception:
                logger.exception("verify.apply_verify failed; keeping raw score")
                score_before_verify = None
        elif verify is not None:
            # Unexpected return type - keep API stable, don't crash.
            logger.warning("cross_check returned non-dict: %r", type(verify))
            verify = {"status": "UNAVAILABLE", "detail": "unexpected verify result"}
    return result, verify, score_before_verify


def _run_compare(img_a, data_a, info_a, img_b, data_b, info_b):
    return compare_certificates(
        img_a, img_b,
        bytes_a=data_a, bytes_b=data_b,
        info_a=info_a, info_b=info_b,
        label_a="Certificate A", label_b="Certificate B",
    )


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

@app.get("/")
def root():
    return {
        "service": "CertiGuard AI API",
        "version": "5.0",
        "description": "Certificate tamper-detection REST API (Streamlit app remains the UI).",
        "endpoints": {
            "GET /health": "Service status + whether the verify module is loaded.",
            "POST /analyze": (
                "Multipart upload (field: file) of a certificate image or PDF. "
                "Query params: verify=true|false (default true), page=N for PDFs (default 0). "
                "Max 25 MB."
            ),
            "POST /compare": "Multipart upload of two certificates (fields: file_a, file_b). Max 25 MB each.",
            "GET /docs": "Interactive Swagger documentation.",
        },
        "example_curl": (
            'curl -X POST http://localhost:8000/analyze '
            '-F "file=@samples/genuine/genuine_01.jpg"'
        ),
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "CertiGuard AI",
        "version": "5.0",
        "verify_module": VERIFY_AVAILABLE,
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...),
    verify: bool = Query(True, description="Run verification-link cross-check if available"),
    page: int = Query(0, ge=0, description="PDF page to analyze (0-based)"),
):
    started = time.perf_counter()
    try:
        data = await _read_upload(file, "file")
        img, info = await run_in_threadpool(_load_image, data, file.filename or "", page)
        result, verify_result, score_before = await run_in_threadpool(
            _run_analysis, img, data, info, verify
        )
    except ApiError as exc:
        return _error_response(exc.status_code, exc.message)
    except Exception:
        logger.exception("Analysis failed for %r", file.filename)
        return _error_response(500, "Internal error during analysis. Please try again.")

    response = {
        "filename": file.filename,
        "authenticity_score": result.get("authenticity_score"),
        "verdict": result.get("verdict"),
        "input_class": result.get("input_class"),
        "document_cropped": result.get("document_cropped"),
        "signals": _signals_from_result(result),
        "tamper_suspicion": result.get("tamper_suspicion"),
        "verify": verify_result,
        "processing_time_ms": round((time.perf_counter() - started) * 1000, 1),
    }
    if score_before is not None:
        response["score_before_verify"] = score_before
    # Useful extras (additive; spec fields above are the contract).
    if result.get("strongest_signal") is not None:
        response["strongest_signal"] = result.get("strongest_signal")
    if result.get("strong_signal_floor") is not None:
        response["strong_signal_floor"] = result.get("strong_signal_floor")
    return response


@app.post("/compare")
async def compare(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    page: int = Query(0, ge=0, description="PDF page to analyze (0-based)"),
):
    started = time.perf_counter()
    try:
        data_a = await _read_upload(file_a, "file_a")
        data_b = await _read_upload(file_b, "file_b")
        img_a, info_a = await run_in_threadpool(_load_image, data_a, file_a.filename or "", page)
        img_b, info_b = await run_in_threadpool(_load_image, data_b, file_b.filename or "", page)
        comparison = await run_in_threadpool(
            _run_compare, img_a, data_a, info_a, img_b, data_b, info_b
        )
    except ApiError as exc:
        return _error_response(exc.status_code, exc.message)
    except Exception:
        logger.exception("Compare failed for %r vs %r", file_a.filename, file_b.filename)
        return _error_response(500, "Internal error during comparison. Please try again.")

    ra = comparison.get("result_a") or {}
    rb = comparison.get("result_b") or {}

    def _cert_summary(r: dict) -> dict:
        return {
            "score": r.get("authenticity_score"),
            "authenticity_score": r.get("authenticity_score"),
            "verdict": r.get("verdict"),
            "input_class": r.get("input_class"),
        }

    return {
        "summary": comparison.get("summary"),
        "more_authentic": comparison.get("more_authentic"),
        "changed_pixel_fraction": comparison.get("changed_pixel_fraction"),
        "mean_pixel_diff": comparison.get("mean_pixel_diff"),
        "hottest_regions": comparison.get("hottest_regions") or [],
        "signal_table": _json_safe(comparison.get("signal_table") or []),
        "certificate_a": _cert_summary(ra),
        "certificate_b": _cert_summary(rb),
        "processing_time_ms": round((time.perf_counter() - started) * 1000, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
