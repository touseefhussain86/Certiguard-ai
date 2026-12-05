"""
CertiGuard AI - Full analysis pipeline (v5)
Group 03 | Institute of Computing

Orchestrates the complete screening flow used by the Streamlit app, the
CLI and the REST API:

    load (image/PDF) -> forensic pixel analysis (5 signals)
    -> issuer verification-link cross-check (ground truth when available)
    -> decisive score adjustment

The pixel-forensic core (src/forensic.py) is unchanged; verification is
layered on top so a document whose verification code contradicts the
issuer's own record is flagged regardless of how clean its pixels look.
Everything degrades gracefully: no network / no OCR / no reference on the
document simply means the pixel score stands on its own.
"""
import logging

from src.forensic import analyze_document
from src.pdfio import load_any

log = logging.getLogger("certiguard.pipeline")

try:
    from src.verify import cross_check, apply_verify
    HAVE_VERIFY = True
except Exception as _e:  # verify module optional at runtime
    HAVE_VERIFY = False
    log.warning("verify module unavailable: %s", _e)


def full_analysis(image_bgr, image_bytes=None, source_info=None, do_verify=True):
    """Run forensic analysis + optional issuer verification cross-check.

    Returns the forensic result dict, enriched (when verification runs)
    with: verify (dict), score_before_verify, verify_adjustment, and the
    adjusted authenticity_score / verdict. Never raises for verify-side
    failures - they degrade to status UNREACHABLE / NO_REFERENCE.
    """
    result = analyze_document(image_bgr, image_bytes=image_bytes,
                              source_info=source_info)
    if do_verify and HAVE_VERIFY:
        try:
            verify = cross_check(image_bgr, image_bytes, source_info)
            result = apply_verify(result, verify)
        except Exception as e:  # belt & braces: verify must never break analysis
            log.warning("verification cross-check failed: %s", e)
            result = dict(result)
            result["verify"] = {"status": "UNREACHABLE", "issuer": None,
                                "code": None, "url": None,
                                "detail": f"Verification check could not run ({e})."}
            result["score_before_verify"] = result["authenticity_score"]
            result["verify_adjustment"] = "No adjustment (verification unavailable)."
    return result


def analyze_bytes(data: bytes, filename: str = "", page: int = 0, do_verify=True):
    """Load raw file bytes (image or PDF) and run the full pipeline.
    Returns (result, image_bgr, source_info). Raises ValueError on
    undecodable input (caller turns it into a friendly error)."""
    image_bgr, info = load_any(data, filename=filename, page=page)
    result = full_analysis(image_bgr, image_bytes=data, source_info=info,
                           do_verify=do_verify)
    return result, image_bgr, info


def summarize_row(filename, result):
    """One flat summary row (batch tables / CSV / API lists)."""
    verify = result.get("verify") or {}
    return {
        "filename": filename,
        "authenticity_score": result.get("authenticity_score"),
        "verdict": result.get("verdict"),
        "input_class": result.get("input_class"),
        "ela": result.get("ela_score"),
        "copy_move": result.get("copy_move_score"),
        "noise": result.get("noise_score"),
        "sharpness": result.get("edge_score"),
        "ai_editor": result.get("ai_score"),
        "verify_status": verify.get("status", "NOT_RUN"),
        "verify_issuer": verify.get("issuer"),
        "verify_code": verify.get("code"),
    }
