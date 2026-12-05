"""
CertiGuard AI - Forensic PDF Report Generator (v5)
Group 03 | Institute of Computing

Professional, downloadable per-analysis forensic screening reports and
batch verification summaries, built with ReportLab Platypus (A4).

Public API:
    build_report_pdf(result, verify=None, filename="", ocr_text="",
                     source_info=None) -> bytes
    build_batch_summary_pdf(rows, title=...) -> bytes

Design notes:
- Navy (#0f2a44) + teal (#0e9a8b) palette, clean tables.
- Defensive throughout: missing keys / images are skipped gracefully,
  never a crash. Huge images are downscaled before embedding.
- Honest, non-alarmist copy: this is a screening tool, not proof.
"""
from __future__ import annotations

import io
from datetime import datetime, timezone, timedelta

import cv2
import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ---------------------------------------------------------------------------
# Palette / constants
# ---------------------------------------------------------------------------
NAVY = colors.HexColor("#0f2a44")
TEAL = colors.HexColor("#0e9a8b")
TEAL_DARK = colors.HexColor("#0b7a6e")
NAVY_LIGHT = colors.HexColor("#e8eef4")
GREY_TEXT = colors.HexColor("#444444")
GREY_LIGHT = colors.HexColor("#f2f2f2")
GREY_BORDER = colors.HexColor("#cccccc")

GREEN = colors.HexColor("#1b8c57")
GREEN_BG = colors.HexColor("#e6f4ec")
AMBER = colors.HexColor("#b45309")
AMBER_BG = colors.HexColor("#fdf3e3")
RED = colors.HexColor("#c0392b")
RED_BG = colors.HexColor("#fdecea")

DISCLAIMER = (
    "CertiGuard AI is a screening tool. This report is not legal proof of "
    "forgery or authenticity. Suspicious results require verification by "
    "the issuing institution."
)

PAGE_W, PAGE_H = A4
# Usable width with 15mm margins each side
CONTENT_W = PAGE_W - 30 * mm

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _fmt_score(value, suffix=""):
    v = _safe_float(value)
    if v is None:
        return "—"
    return f"{v:.1f}{suffix}"


def _fmt_int(value):
    try:
        if value is None:
            return "—"
        return str(int(value))
    except (TypeError, ValueError):
        return str(value)


def _esc(text) -> str:
    """Escape text for ReportLab Paragraph markup."""
    if text is None:
        return ""
    s = str(text)
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _evidence_level(score):
    """Map a 0-100 tamper-evidence score to Low / Moderate / High."""
    v = _safe_float(score)
    if v is None:
        return "—"
    if v < 25:
        return "Low"
    if v <= 60:
        return "Moderate"
    return "High"


def _evidence_color(level):
    return {"Low": GREEN, "Moderate": AMBER, "High": RED}.get(level, GREY_TEXT)


def _verdict_band(score):
    """Return (band_name, main_color, bg_color) for an authenticity score."""
    v = _safe_float(score)
    if v is None:
        return ("unknown", NAVY, NAVY_LIGHT)
    if v >= 70:
        return ("genuine", GREEN, GREEN_BG)
    if v >= 45:
        return ("suspicious", AMBER, AMBER_BG)
    return ("tampered", RED, RED_BG)


def _timestamps():
    now_utc = datetime.now(timezone.utc)
    pkt = timezone(timedelta(hours=5))
    now_pkt = now_utc.astimezone(pkt)
    return (
        now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        now_pkt.strftime("%Y-%m-%d %H:%M PKT (UTC+5)"),
    )


def _interpretation(score, verdict):
    """Plain-English, honest, non-alarmist interpretation per band."""
    v = _safe_float(score)
    if v is None:
        return (
            "<b>What this means:</b> No authenticity score was available for "
            "this analysis, so no screening conclusion can be drawn from this "
            "report alone. Please re-run the analysis or verify the document "
            "directly with the issuing institution."
        )
    if v >= 70:
        return (
            "<b>What this means:</b> The forensic signals in this document "
            "look broadly consistent with an unedited original — no strong "
            "tamper evidence was found by this screening. That is reassuring, "
            "but it is <b>not proof</b> of authenticity: a careful edit can "
            "leave few traces, and this tool cannot confirm who issued the "
            "document. <b>What to do next:</b> For routine use, no further "
            "action is usually needed. For high-stakes decisions (admission, "
            "employment, official records), still confirm the details with "
            "the issuing institution or a verification link/QR code on the "
            "document itself."
        )
    if v >= 45:
        return (
            "<b>What this means:</b> One or more forensic signals look "
            "unusual for this type of document. That can happen with a real "
            "edit, but it can also happen innocently — for example a tilted "
            "or half-blurred phone photo, heavy WhatsApp compression, or a "
            "screenshot of a screen. Treat this as <b>\"needs a closer look\"</b>, "
            "not as a finding of forgery. <b>What to do next:</b> Ask for the "
            "original file (not a photo or chat-app copy) and re-screen it; "
            "compare the holder name and course against the institution's "
            "record via any verification link/QR code; and, if the document "
            "matters for a formal decision, verify directly with the issuer "
            "before relying on it."
        )
    return (
        "<b>What this means:</b> Several forensic signals show strong, "
        "consistent signs of editing or AI/editor regeneration. This is a "
        "serious screening flag — but still not, by itself, legal proof of "
        "forgery, and unusual capture conditions should be ruled out first. "
        "<b>What to do next:</b> Do not rely on this document for any formal "
        "decision until it is verified. Request the original file from the "
        "source, check any verification link/QR code against the holder name "
        "and course printed on the document, and confirm the record directly "
        "with the issuing institution. If the issuer has no matching record, "
        "treat the document as unverified."
    )


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------


def _image_to_rl(img_bgr, max_w_px=1200, display_w=None, display_h=None):
    """Convert a BGR numpy image to a ReportLab Image, downscaled as needed.

    Returns None if the image is missing/unusable (caller skips gracefully).
    """
    if img_bgr is None:
        return None
    try:
        if not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return None
        img = img_bgr
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        if max(h, w) > max_w_px:
            scale = max_w_px / float(max(h, w))
            img = cv2.resize(
                img, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
            h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            return None
        bio = io.BytesIO(buf.tobytes())
        rl = RLImage(bio)
        # Scale to display box while preserving aspect ratio
        if display_w is not None:
            aspect = h / float(w) if w else 1.0
            dw = display_w
            dh = dw * aspect
            if display_h is not None and dh > display_h:
                dh = display_h
                dw = dh / aspect if aspect else display_w
            rl.drawWidth = dw
            rl.drawHeight = dh
        return rl
    except Exception:
        return None


def _captioned_image(img_bgr, caption, styles, display_w, display_h=None):
    """Return a list [image, caption] (usable as story items or a table
    cell) or None. The image is shrunk slightly so padding/border fit."""
    inner_w = max(10, display_w - 6)
    rl = _image_to_rl(img_bgr, display_w=inner_w, display_h=display_h)
    if rl is None:
        return None
    cap = Paragraph(f"<i>{_esc(caption)}</i>", styles["caption"])
    # Center the image via a one-cell table
    t = Table([[rl]], colWidths=[display_w])
    t.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("BOX", (0, 0), (-1, -1), 0.5, GREY_BORDER),
    ]))
    return [t, cap]


# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------


def _make_styles():
    ss = getSampleStyleSheet()
    styles = {
        "title": ParagraphStyle(
            "cg_title", parent=ss["Title"], fontName="Helvetica-Bold",
            fontSize=18, leading=21, textColor=NAVY, alignment=TA_CENTER,
            spaceAfter=2 * mm,
        ),
        "subtitle": ParagraphStyle(
            "cg_subtitle", parent=ss["Normal"], fontName="Helvetica",
            fontSize=8.5, leading=11, textColor=GREY_TEXT, alignment=TA_CENTER,
            spaceAfter=4 * mm,
        ),
        "h1": ParagraphStyle(
            "cg_h1", parent=ss["Heading1"], fontName="Helvetica-Bold",
            fontSize=12.5, leading=15, textColor=NAVY, spaceBefore=6 * mm,
            spaceAfter=2.5 * mm, borderPadding=(0, 0, 3, 0),
        ),
        "h2": ParagraphStyle(
            "cg_h2", parent=ss["Heading2"], fontName="Helvetica-Bold",
            fontSize=10.5, leading=13, textColor=TEAL_DARK, spaceBefore=4 * mm,
            spaceAfter=2 * mm,
        ),
        "body": ParagraphStyle(
            "cg_body", parent=ss["Normal"], fontName="Helvetica",
            fontSize=9.5, leading=13.5, textColor=colors.HexColor("#222222"),
            spaceAfter=2.5 * mm,
        ),
        "body_small": ParagraphStyle(
            "cg_body_small", parent=ss["Normal"], fontName="Helvetica",
            fontSize=8.5, leading=12, textColor=GREY_TEXT, spaceAfter=2 * mm,
        ),
        "cell": ParagraphStyle(
            "cg_cell", parent=ss["Normal"], fontName="Helvetica",
            fontSize=8.5, leading=11, textColor=colors.HexColor("#222222"),
        ),
        "cell_bold": ParagraphStyle(
            "cg_cell_bold", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11, textColor=colors.HexColor("#222222"),
        ),
        "cell_header": ParagraphStyle(
            "cg_cell_header", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11, textColor=colors.white,
        ),
        "cell_center": ParagraphStyle(
            "cg_cell_center", parent=ss["Normal"], fontName="Helvetica",
            fontSize=8.5, leading=11, alignment=TA_CENTER,
            textColor=colors.HexColor("#222222"),
        ),
        "cell_center_bold": ParagraphStyle(
            "cg_cell_center_bold", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, leading=11, alignment=TA_CENTER,
            textColor=colors.HexColor("#222222"),
        ),
        "score_big": ParagraphStyle(
            "cg_score_big", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=30, leading=33, alignment=TA_CENTER,
        ),
        "score_label": ParagraphStyle(
            "cg_score_label", parent=ss["Normal"], fontName="Helvetica",
            fontSize=9, leading=11, alignment=TA_CENTER, textColor=GREY_TEXT,
        ),
        "verdict": ParagraphStyle(
            "cg_verdict", parent=ss["Normal"], fontName="Helvetica-Bold",
            fontSize=13, leading=16, alignment=TA_CENTER,
        ),
        "caption": ParagraphStyle(
            "cg_caption", parent=ss["Normal"], fontName="Helvetica-Oblique",
            fontSize=7.5, leading=9.5, alignment=TA_CENTER,
            textColor=GREY_TEXT, spaceBefore=1.2 * mm, spaceAfter=3 * mm,
        ),
        "mono": ParagraphStyle(
            "cg_mono", parent=ss["Normal"], fontName="Courier",
            fontSize=7.5, leading=9.5, textColor=colors.HexColor("#222222"),
        ),
    }
    return styles


def _header_footer(canvas, doc, doc_title="CertiGuard AI — Forensic Screening Report"):
    canvas.saveState()
    # Top bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 12 * mm, PAGE_W, 12 * mm, stroke=0, fill=1)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 13.2 * mm, PAGE_W, 1.2 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9)
    canvas.drawString(15 * mm, PAGE_H - 8 * mm, "CertiGuard AI")
    canvas.setFont("Helvetica", 7.5)
    canvas.drawRightString(PAGE_W - 15 * mm, PAGE_H - 8 * mm,
                           "Forensic Screening Report  •  Group 03")
    # Footer
    canvas.setFillColor(GREY_TEXT)
    canvas.setFont("Helvetica-Oblique", 6.5)
    # Wrap disclaimer manually into two lines
    canvas.drawCentredString(
        PAGE_W / 2, 14 * mm,
        "CertiGuard AI is a screening tool. This report is not legal proof of forgery or authenticity.",
    )
    canvas.drawCentredString(
        PAGE_W / 2, 10.5 * mm,
        "Suspicious results require verification by the issuing institution.",
    )
    canvas.setFont("Helvetica", 7)
    canvas.drawRightString(PAGE_W - 15 * mm, 6.5 * mm,
                           f"Page {doc.page}")
    canvas.drawString(15 * mm, 6.5 * mm, "CertiGuard AI v5")
    canvas.restoreState()


def _styled_table(data, col_widths, header_rows=1, zebra=True, fontsize=None):
    t = Table(data, colWidths=col_widths, repeatRows=header_rows if header_rows else 0)
    style = [
        ("BACKGROUND", (0, 0), (-1, header_rows - 1), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, header_rows - 1), colors.white),
        ("FONTNAME", (0, 0), (-1, header_rows - 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 1.2, TEAL),
    ]
    if zebra:
        for r in range(header_rows, len(data)):
            if r % 2 == 0:
                style.append(("BACKGROUND", (0, r), (-1, r), GREY_LIGHT))
    t.setStyle(TableStyle(style))
    return t


def _kv_table(pairs, styles, label_w=52 * mm):
    """Two-column key/value table (no header row)."""
    data = []
    for label, value in pairs:
        data.append([
            Paragraph(f"<b>{_esc(label)}</b>", styles["cell"]),
            Paragraph(_esc(value) if not str(value).startswith("<") else str(value),
                      styles["cell"]),
        ])
    t = Table(data, colWidths=[label_w, CONTENT_W - label_w])
    style = [
        ("BACKGROUND", (0, 0), (0, -1), NAVY_LIGHT),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, GREY_BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    t.setStyle(TableStyle(style))
    return t


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _score_block(result, styles):
    score = _safe_float(result.get("authenticity_score"))
    verdict = str(result.get("verdict") or "—")
    band, main_color, bg_color = _verdict_band(score)

    score_text = f"{score:.1f}" if score is not None else "—"

    score_para = Paragraph(
        f'<font color="{main_color.hexval()}">{score_text}</font>'
        f'<font color="#888888" size="14"> / 100</font>',
        styles["score_big"],
    )
    label_para = Paragraph("AUTHENTICITY SCORE", styles["score_label"])
    verdict_para = Paragraph(
        f'<font color="{main_color.hexval()}">{_esc(verdict)}</font>',
        styles["verdict"],
    )

    # Optional verify adjustment note
    extra_lines = []
    before = _safe_float(result.get("score_before_verify"))
    adj = _safe_float(result.get("verify_adjustment"))
    if before is not None and score is not None and abs(before - score) > 0.05:
        adj_txt = f"{adj:+.1f}" if adj is not None else f"{score - before:+.1f}"
        extra_lines.append(
            f"Forensic score before verification check: {before:.1f} "
            f"(verification adjustment {adj_txt})"
        )
    suspicion = _safe_float(result.get("tamper_suspicion"))
    if suspicion is not None:
        extra_lines.append(f"Combined tamper suspicion: {suspicion:.1f} / 100")
    if result.get("strong_signal_floor"):
        strongest = result.get("strongest_signal") or "one signal"
        extra_lines.append(
            f"Note: a single very strong signal ({_esc(strongest)}) capped this "
            "score for manual review (photo-class safeguard)."
        )

    inner = [[label_para], [score_para], [verdict_para]]
    if extra_lines:
        inner.append([Paragraph(
            "<br/>".join(_esc(l) for l in extra_lines), styles["body_small"])])
    t = Table(inner, colWidths=[CONTENT_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg_color),
        ("BOX", (0, 0), (-1, -1), 1.2, main_color),
        ("LINEBELOW", (0, 0), (-1, 0), 0, colors.white),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
    ]))
    return t


_VERIFY_STATUS_COPY = {
    "VERIFIED": (
        "The verification record matches the details printed on this document.",
        GREEN,
    ),
    "MISMATCH": (
        "The verification record does NOT match the details printed on this "
        "document. This is a serious flag — the name/course on the document "
        "differ from the issuer's record. Verify directly with the issuer "
        "before relying on this document.",
        RED,
    ),
    "NOT_FOUND": (
        "No matching record was found for this verification code. This may "
        "mean the code is wrong, mistyped, or the record does not exist. "
        "Confirm the code and check directly with the issuer.",
        AMBER,
    ),
    "UNREACHABLE": (
        "The verification service could not be reached, so the record could "
        "not be checked. This says nothing about the document itself — "
        "retry later or verify directly with the issuer.",
        AMBER,
    ),
    "NO_REFERENCE": (
        "No verification reference (link, QR code, or certificate code) was "
        "found on this document, so no record check was possible. The "
        "forensic score below stands on image analysis alone.",
        GREY_TEXT,
    ),
}


def _bool_text(v):
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "Match" if v else "Mismatch"
    s = str(v).strip().lower()
    if s in ("true", "yes", "match", "matched", "1"):
        return "Match"
    if s in ("false", "no", "mismatch", "0"):
        return "Mismatch"
    return str(v)


def _verify_section(verify, result, styles):
    elems = []
    elems.append(Paragraph("Verification-Link Check", styles["h1"]))
    if not isinstance(verify, dict):
        elems.append(Paragraph(
            "No verification result was supplied for this report.",
            styles["body"]))
        return elems

    status = str(verify.get("status") or "—").upper()
    copy_text, status_color = _VERIFY_STATUS_COPY.get(
        status,
        (str(verify.get("detail") or "Verification status recorded below."),
         NAVY),
    )

    status_para = Paragraph(
        f'<b>Status:</b> <font color="{status_color.hexval()}"><b>{_esc(status)}</b></font>'
        f"<br/>{_esc(copy_text)}",
        styles["body"],
    )
    elems.append(status_para)

    pairs = []
    if verify.get("issuer"):
        pairs.append(("Issuer / source", verify.get("issuer")))
    if verify.get("code"):
        pairs.append(("Verification code", verify.get("code")))
    if verify.get("url"):
        pairs.append(("Verification URL", verify.get("url")))

    rec_holder = verify.get("record_holder")
    doc_holder = verify.get("doc_holder")
    rec_course = verify.get("record_course")
    doc_course = verify.get("doc_course")

    if rec_holder or doc_holder:
        pairs.append(("Holder — issuer record", rec_holder or "—"))
        pairs.append(("Holder — on document", doc_holder or "—"))
        if verify.get("name_match") is not None:
            pairs.append(("Holder name check", _bool_text(verify.get("name_match"))))
    if rec_course or doc_course:
        pairs.append(("Course — issuer record", rec_course or "—"))
        pairs.append(("Course — on document", doc_course or "—"))
        if verify.get("course_match") is not None:
            pairs.append(("Course check", _bool_text(verify.get("course_match"))))

    if pairs:
        elems.append(_kv_table(pairs, styles))
        elems.append(Spacer(1, 3 * mm))

    # Adjustment explanation
    before = _safe_float(result.get("score_before_verify")) if isinstance(result, dict) else None
    adj = _safe_float(result.get("verify_adjustment")) if isinstance(result, dict) else None
    final = _safe_float(result.get("authenticity_score")) if isinstance(result, dict) else None
    adj_lines = []
    if before is not None and final is not None:
        adj_val = adj if adj is not None else (final - before)
        if abs(adj_val) > 0.05:
            adj_lines.append(
                f"The verification result adjusted the forensic score from "
                f"{before:.1f} to {final:.1f} ({adj_val:+.1f} points). "
                "A matching issuer record raises confidence; a mismatch "
                "lowers it, because the printed details disagree with the "
                "issuer's own record."
            )
        else:
            adj_lines.append(
                f"The verification result did not change the forensic score "
                f"({final:.1f})."
            )
    detail = verify.get("detail")
    if detail:
        adj_lines.append(str(detail))
    if adj_lines:
        elems.append(Paragraph(
            "<b>How this affected the score:</b> " + " ".join(
                _esc(l) for l in adj_lines),
            styles["body"]))
    return elems


_SIGNAL_DEFS = [
    (
        "ELA (Re-compression)",
        "ela_score",
        "Edited areas are re-saved differently, so they stand out when the "
        "image is re-compressed. Bright, uneven patches in the ELA heatmap "
        "suggest local editing.",
    ),
    (
        "Copy-Move (Cloning)",
        "copy_move_score",
        "Looks for regions copied from elsewhere in the same document "
        "(e.g. a cloned seal, stamp, or signature). Many matches sharing "
        "the same displacement indicate a clone.",
    ),
    (
        "Noise Inconsistency",
        "noise_score",
        "Every capture has a characteristic background noise. Unnaturally "
        "flat white-out patches, or a patch whose noise differs from its "
        "neighbours, suggest something was covered or pasted in.",
    ),
    (
        "Sharpness Inconsistency",
        "edge_score",
        "Edited text is often sharper or blurrier than the original. A wide "
        "spread of sharpness across the document suggests mixed sources.",
    ),
    (
        "AI / Editor Generation",
        "ai_score",
        "AI-regenerated or editor-exported images (e.g. Canva/Photoshop/AI "
        "tools) leave spectral fingerprints, unnaturally clean backgrounds, "
        "or metadata markers that genuine captures do not.",
    ),
]


def _signal_table(result, styles):
    header = [
        Paragraph("Signal", styles["cell_header"]),
        Paragraph("Score<br/>(0–100 tamper<br/>evidence)", styles["cell_header"]),
        Paragraph("Evidence", styles["cell_header"]),
        Paragraph("What it means (plain English)", styles["cell_header"]),
    ]
    rows = [header]
    for name, key, meaning in _SIGNAL_DEFS:
        score = result.get(key)
        level = _evidence_level(score)
        color = _evidence_color(level)
        rows.append([
            Paragraph(f"<b>{_esc(name)}</b>", styles["cell"]),
            Paragraph(_fmt_score(score), styles["cell_center_bold"]),
            Paragraph(
                f'<font color="{color.hexval()}"><b>{_esc(level)}</b></font>',
                styles["cell_center"]),
            Paragraph(_esc(meaning), styles["cell"]),
        ])

    col_w = [34 * mm, 26 * mm, 22 * mm, CONTENT_W - 82 * mm]
    return _styled_table(rows, col_w, header_rows=1)


def _signal_details(result, styles):
    """Extra per-signal detail lines (copy-move count, noise sub-scores, AI features)."""
    lines = []

    cm_count = result.get("copy_move_matches")
    if cm_count is not None:
        try:
            n = int(cm_count)
            if n >= 40:
                lines.append(
                    f"<b>Copy-move:</b> {n} matching keypoint pairs in the largest "
                    "consistent cluster — above the clone-evidence threshold "
                    "(genuine documents rarely exceed ~30 from repeated letters)."
                )
            elif n > 0:
                lines.append(
                    f"<b>Copy-move:</b> {n} matching keypoint pairs in the largest "
                    "cluster — below the clone-evidence threshold (~40), "
                    "consistent with repeated characters/seals in a genuine layout."
                )
            else:
                lines.append("<b>Copy-move:</b> no cloned-region matches found.")
        except (TypeError, ValueError):
            pass

    noise_sub = result.get("noise_sub_scores")
    if isinstance(noise_sub, dict) and noise_sub:
        parts = []
        if noise_sub.get("flat_block_score") is not None:
            parts.append(
                f"flat white-out patch score {_fmt_score(noise_sub.get('flat_block_score'))}"
                + (f" ({_fmt_int(noise_sub.get('flat_blocks'))} flat blocks)"
                   if noise_sub.get("flat_blocks") is not None else ""))
        if noise_sub.get("local_inconsistency_score") is not None:
            trio_bits = []
            for k, label in (("smooth_frac", "too-smooth blocks"),
                             ("noise_local_out", "noise outliers"),
                             ("ela_local_out", "ELA outliers")):
                if noise_sub.get(k) is not None:
                    trio_bits.append(f"{label} {noise_sub[k]}")
            parts.append(
                f"local-inconsistency score {_fmt_score(noise_sub.get('local_inconsistency_score'))}"
                + (f" ({', '.join(trio_bits)})" if trio_bits else ""))
        if noise_sub.get("noise_cv") is not None:
            parts.append(f"background-noise variation (CV) {noise_sub['noise_cv']}")
        if parts:
            lines.append("<b>Noise detail:</b> " + "; ".join(_esc(p) for p in parts) + ".")

    ai_feats = result.get("ai_features")
    if isinstance(ai_feats, dict) and ai_feats:
        parts = []
        software = str(ai_feats.get("software_tag") or "").strip()
        if software:
            parts.append(f"software tag in file metadata: “{software}”")
        markers = ai_feats.get("ai_markers")
        if markers:
            if isinstance(markers, (list, tuple)):
                parts.append("AI/editor markers found: " + ", ".join(str(m) for m in markers))
            else:
                parts.append(f"AI/editor markers found: {markers}")
        if ai_feats.get("exif_score") is not None and _safe_float(ai_feats.get("exif_score"), 0) > 0:
            parts.append(f"metadata evidence score {_fmt_score(ai_feats.get('exif_score'))}")
        if ai_feats.get("blur_score") is not None and _safe_float(ai_feats.get("blur_score"), 0) > 0:
            parts.append(
                f"global-blur (AI-smoothing) score {_fmt_score(ai_feats.get('blur_score'))}")
        if ai_feats.get("falloff_score") is not None:
            parts.append(f"spectral-falloff score {_fmt_score(ai_feats.get('falloff_score'))}")
        if parts:
            lines.append("<b>AI/editor detail:</b> " + "; ".join(_esc(p) for p in parts) + ".")
        else:
            lines.append(
                "<b>AI/editor detail:</b> no software tags or AI markers in the "
                "file metadata; the score rests on image statistics alone.")

    if not lines:
        return []
    elems = [Paragraph("Signal Details", styles["h2"])]
    for line in lines:
        elems.append(Paragraph(line, styles["body"]))
    return elems


_EVIDENCE_IMAGES = [
    ("analyzed_image", "Analyzed document (after any document-region crop)"),
    ("combined_overlay", "Combined evidence overlay (ELA + noise + sharpness heatmaps over the document)"),
    ("ela_heatmap", "ELA heatmap — re-compression error (bright = higher error)"),
    ("noise_heatmap", "Noise heatmap — background noise level per block"),
    ("edge_heatmap", "Sharpness heatmap — local sharpness (log Laplacian variance)"),
    ("copy_move_image", "Copy-move view — red links join cloned regions (only drawn when clone evidence is strong)"),
    ("ai_spectrum", "AI/editor spectrum — FFT magnitude (spectral fingerprint)"),
]


def _evidence_section(result, styles):
    elems = [Paragraph("Visual Evidence", styles["h1"])]
    elems.append(Paragraph(
        "Heatmaps use a blue→red scale: red areas show the strongest "
        "tamper evidence for that signal. Always read a heatmap together "
        "with its score — a colourful map with a low score is usually "
        "normal document texture (text, seals, borders).",
        styles["body_small"]))

    # Full-width: analyzed document + combined overlay
    full_w = CONTENT_W
    full_h = 95 * mm
    for key, caption in _EVIDENCE_IMAGES[:2]:
        block = _captioned_image(result.get(key), caption, styles,
                                 display_w=full_w, display_h=full_h)
        if block is not None:
            elems.append(KeepTogether(block))

    # Two-per-row: remaining heatmaps
    half_w = (CONTENT_W - 4 * mm) / 2
    half_h = 62 * mm
    pending = []
    for key, caption in _EVIDENCE_IMAGES[2:]:
        block = _captioned_image(result.get(key), caption, styles,
                                 display_w=half_w, display_h=half_h)
        if block is not None:
            pending.append(block)
    # Pair them up in tables (each cell is a list of flowables)
    i = 0
    while i < len(pending):
        left = pending[i]
        right = pending[i + 1] if i + 1 < len(pending) else [Paragraph("", styles["body"])]
        t = Table([[left, right]], colWidths=[half_w + 2 * mm, half_w + 2 * mm])
        t.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        elems.append(t)
        i += 2

    if len(elems) <= 2:
        elems.append(Paragraph(
            "No evidence images were available for this analysis.",
            styles["body"]))
    return elems


def _ocr_section(ocr_text, styles, max_chars=6000):
    text = str(ocr_text or "").strip()
    if not text:
        return []
    elems = [Paragraph("Extracted Text (OCR)", styles["h1"])]
    elems.append(Paragraph(
        "Text read from the document by OCR. Use it to compare the holder "
        "name, course, and dates against the issuer's record. OCR can "
        "misread characters — always confirm against the document image.",
        styles["body_small"]))
    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars]
        truncated = True
    # Escape and preserve line breaks
    safe = _esc(text).replace("\n", "<br/>")
    if truncated:
        safe += "<br/><i>… (truncated for this report)</i>"
    elems.append(Paragraph(safe, styles["mono"]))
    return elems


# ---------------------------------------------------------------------------
# Public API: single-document report
# ---------------------------------------------------------------------------


def build_report_pdf(result, verify=None, filename="", ocr_text="",
                     source_info=None) -> bytes:
    """Build a professional forensic screening report PDF.

    Args:
        result: dict from forensic.analyze_document (defensive .get access).
        verify: optional verification dict {status, issuer, code, url,
            record_holder, record_course, doc_holder, doc_course,
            name_match, course_match, detail}.
        filename: original filename for display.
        ocr_text: optional OCR-extracted text.
        source_info: optional dict from pdfio (kind/producer/creator/...).

    Returns:
        PDF bytes.
    """
    if not isinstance(result, dict):
        result = {}
    if source_info is None:
        source_info = result.get("source_info")
    styles = _make_styles()
    utc_str, pkt_str = _timestamps()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=18 * mm, bottomMargin=17 * mm,
        title="CertiGuard AI — Forensic Screening Report",
        author="CertiGuard AI (Group 03)",
    )

    story = []

    # ---- Title ----
    story.append(Paragraph("CertiGuard AI — Forensic Screening Report",
                           styles["title"]))
    story.append(Paragraph(
        "Certificate tamper-detection screening  •  Group 03, Institute of Computing",
        styles["subtitle"]))

    # ---- Document / analysis header table ----
    pairs = [
        ("Report generated", f"{utc_str}  •  {pkt_str}"),
        ("File name", filename or "—"),
        ("Input class", str(result.get("input_class") or "—")),
    ]
    if result.get("document_cropped"):
        pairs.append((
            "Document crop",
            "Yes — analysis was run on the cropped document region "
            "(the certificate occupied part of the frame)."))
    else:
        pairs.append(("Document crop", "No — full frame analyzed."))
    if isinstance(source_info, dict) and source_info.get("kind") == "pdf":
        producer = source_info.get("producer") or "—"
        creator = source_info.get("creator") or "—"
        pages = source_info.get("pages")
        page = source_info.get("page")
        pdf_bits = f"Producer: {producer}  •  Creator: {creator}"
        if pages is not None:
            pdf_bits += f"  •  Pages: {pages}"
            if page is not None:
                try:
                    pdf_bits += f" (analyzed page {int(page) + 1})"
                except (TypeError, ValueError):
                    pass
        pairs.append(("PDF source", pdf_bits))
    elif isinstance(source_info, dict) and source_info.get("kind"):
        pairs.append(("Source type", str(source_info.get("kind"))))
    story.append(_kv_table(pairs, styles))
    story.append(Spacer(1, 4 * mm))

    # ---- Score block + interpretation ----
    story.append(_score_block(result, styles))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        _interpretation(result.get("authenticity_score"), result.get("verdict")),
        styles["body"]))

    # ---- Verification section ----
    if verify is not None:
        story.extend(_verify_section(verify, result, styles))

    # ---- Signal table + details ----
    story.append(Paragraph("Forensic Signals", styles["h1"]))
    story.append(Paragraph(
        "Each signal is scored 0–100, where 100 means strong tamper "
        "evidence for that signal. The authenticity score above combines "
        "the five signals with weights calibrated for this document's "
        "input class (photo / digital render / synthetic). No single "
        "signal alone proves tampering.",
        styles["body_small"]))
    story.append(_signal_table(result, styles))
    story.extend(_signal_details(result, styles))

    # ---- Evidence images ----
    story.extend(_evidence_section(result, styles))

    # ---- OCR ----
    story.extend(_ocr_section(ocr_text, styles))

    # ---- Method / limitations ----
    story.append(Paragraph("Method & Limitations", styles["h1"]))
    story.append(Paragraph(
        "CertiGuard AI combines five image-forensic signals — Error Level "
        "Analysis (ELA), copy-move (SIFT) cloning detection, noise "
        "inconsistency, sharpness inconsistency, and AI/editor-generation "
        "likelihood (FFT spectral analysis + metadata) — into a single "
        "authenticity score. Scoring is calibrated per input class "
        "(camera photo, digital/PDF render, or synthetic render), because "
        "genuine statistics differ by capture type. When a verification "
        "link/QR record is available, it is cross-checked against the "
        "holder name and course printed on the document.",
        styles["body"]))
    story.append(Paragraph(
        "<b>Limitations:</b> calibration rests on a limited set of real-world "
        "samples; heavy recompression (e.g. WhatsApp), screenshots, and "
        "tilted/blurred photos can raise or mask signals; a uniform "
        "re-export can erase global traces. Scores are assistive screening "
        "evidence, not proof. " + DISCLAIMER,
        styles["body"]))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Public API: batch summary
# ---------------------------------------------------------------------------


def _batch_bucket(row):
    """Classify a batch row as genuine / suspicious / tampered / unknown."""
    verdict = str(row.get("verdict") or "").lower()
    if "genuine" in verdict:
        return "genuine"
    if "tamper" in verdict:
        return "tampered"
    if "suspicious" in verdict or "review" in verdict:
        return "suspicious"
    score = _safe_float(row.get("authenticity_score",
                                row.get("score")))
    if score is None:
        return "unknown"
    if score >= 70:
        return "genuine"
    if score >= 45:
        return "suspicious"
    return "tampered"


def build_batch_summary_pdf(
    rows, title="CertiGuard AI — Batch Verification Summary"
) -> bytes:
    """Build a batch verification summary PDF.

    Args:
        rows: list of dicts with (defensively accessed) keys: filename,
            authenticity_score (or score), verdict, input_class,
            verify_status (or verify / status).
        title: document title.

    Returns:
        PDF bytes.
    """
    if rows is None:
        rows = []
    rows = [r if isinstance(r, dict) else {} for r in rows]
    styles = _make_styles()
    utc_str, pkt_str = _timestamps()

    counts = {"genuine": 0, "suspicious": 0, "tampered": 0, "unknown": 0}
    for r in rows:
        counts[_batch_bucket(r)] += 1

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=15 * mm, rightMargin=15 * mm,
        topMargin=18 * mm, bottomMargin=17 * mm,
        title=title, author="CertiGuard AI (Group 03)",
    )

    story = []
    story.append(Paragraph(_esc(title), styles["title"]))
    story.append(Paragraph(
        f"Generated {utc_str}  •  {pkt_str}  •  {len(rows)} document(s) screened",
        styles["subtitle"]))

    # ---- Summary counts ----
    story.append(Paragraph("Summary", styles["h1"]))
    summary_data = [
        [Paragraph("Outcome", styles["cell_header"]),
         Paragraph("Count", styles["cell_header"]),
         Paragraph("Meaning", styles["cell_header"])],
        [Paragraph('<font color="#1b8c57"><b>Likely Genuine</b></font> (score ≥ 70)',
                   styles["cell"]),
         Paragraph(str(counts["genuine"]), styles["cell_center_bold"]),
         Paragraph("No strong tamper evidence found by screening.", styles["cell"])],
        [Paragraph('<font color="#b45309"><b>Suspicious — Manual Review</b></font> (45–69)',
                   styles["cell"]),
         Paragraph(str(counts["suspicious"]), styles["cell_center_bold"]),
         Paragraph("Unusual signals; request the original and verify with the issuer.",
                   styles["cell"])],
        [Paragraph('<font color="#c0392b"><b>Likely Tampered</b></font> (score &lt; 45)',
                   styles["cell"]),
         Paragraph(str(counts["tampered"]), styles["cell_center_bold"]),
         Paragraph("Strong tamper evidence; do not rely on these documents without issuer verification.",
                   styles["cell"])],
    ]
    if counts["unknown"]:
        summary_data.append([
            Paragraph("Unknown / incomplete", styles["cell"]),
            Paragraph(str(counts["unknown"]), styles["cell_center_bold"]),
            Paragraph("No score or verdict recorded for these rows.", styles["cell"]),
        ])
    story.append(_styled_table(
        summary_data, [62 * mm, 20 * mm, CONTENT_W - 82 * mm], header_rows=1))
    story.append(Spacer(1, 3 * mm))

    # ---- Results table ----
    story.append(Paragraph("Results by Document", styles["h1"]))
    header = [
        Paragraph("#", styles["cell_header"]),
        Paragraph("File name", styles["cell_header"]),
        Paragraph("Score<br/>/100", styles["cell_header"]),
        Paragraph("Verdict", styles["cell_header"]),
        Paragraph("Input class", styles["cell_header"]),
        Paragraph("Verify status", styles["cell_header"]),
    ]
    data = [header]
    for idx, r in enumerate(rows, start=1):
        score = r.get("authenticity_score", r.get("score"))
        bucket = _batch_bucket(r)
        color = {"genuine": GREEN, "suspicious": AMBER,
                 "tampered": RED}.get(bucket, GREY_TEXT)
        verdict = str(r.get("verdict") or "—")
        verify_status = (
            r.get("verify_status") or r.get("verify") or r.get("status") or "—"
        )
        if isinstance(verify_status, dict):
            verify_status = verify_status.get("status") or "—"
        data.append([
            Paragraph(str(idx), styles["cell_center"]),
            Paragraph(_esc(r.get("filename") or r.get("file") or "—"),
                      styles["cell"]),
            Paragraph(_fmt_score(score), styles["cell_center_bold"]),
            Paragraph(
                f'<font color="{color.hexval()}"><b>{_esc(verdict)}</b></font>',
                styles["cell"]),
            Paragraph(_esc(r.get("input_class") or "—"), styles["cell_center"]),
            Paragraph(_esc(verify_status), styles["cell_center"]),
        ])
    if len(data) == 1:
        data.append([
            Paragraph("", styles["cell"]),
            Paragraph("No documents in this batch.", styles["cell"]),
            Paragraph("", styles["cell"]), Paragraph("", styles["cell"]),
            Paragraph("", styles["cell"]), Paragraph("", styles["cell"]),
        ])
    col_w = [10 * mm, 58 * mm, 20 * mm, 42 * mm, 24 * mm,
             CONTENT_W - 154 * mm]
    story.append(_styled_table(data, col_w, header_rows=1))
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "Scores combine five forensic signals (ELA, copy-move, noise, "
        "sharpness, AI/editor likelihood), calibrated per input class. "
        "See each document's individual forensic report for evidence "
        "images and signal details. " + DISCLAIMER,
        styles["body"]))

    doc.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)
    return buf.getvalue()


__all__ = ["build_report_pdf", "build_batch_summary_pdf"]
