"""
CertiGuard AI - Issuer Verification-Link Cross-Check (v5 flagship feature)
Group 03 | Institute of Computing

When a certificate carries a public verification reference (e.g. a
Coursera verify code, a "verify at ..." URL, or a QR code pointing to
one), this module checks it against the issuer's own record and
compares holder name + course/award. A live issuer record is
effectively ground truth, so the result is weighted decisively in
apply_verify(): a mismatch caps authenticity near zero no matter how
clean the pixels look, and a confirmed match lifts a clean document
to "Likely Genuine".

Design rules:
  * Never raise. Network / OCR / QR failures degrade to UNREACHABLE
    or NO_REFERENCE and leave the pixel-forensic score untouched.
  * Privacy: only URLs/codes printed on the document itself are
    fetched. Nothing about the document is sent anywhere.
  * Honesty: if the holder/course could not be read from the
    document, a found record is reported as VERIFIED with
    name_match/course_match = None (not compared) rather than
    claiming a match that was never checked.
  * OCR reality: tiny blue hyperlink text on screenshots OCRs badly.
    Codes are therefore recovered in tiers - exact regex first, then
    a fuzzy recovery (only when Coursera/verify fragments are clearly
    present), then a bounded set of single-character OCR-confusion
    variants (0/O, 1/I, 5/S, 8/B, 4/A ...) is tried before declaring
    NOT_FOUND. PDF embedded text and QR payloads are exact and skip
    the fuzzy tiers.

CLI:  python -m src.verify <certificate.jpg|pdf>   (prints JSON)
"""
import html
import re
from difflib import SequenceMatcher

import cv2
import numpy as np

try:  # package import (normal path: run from project root)
    from src.ocr import extract_text as _ocr_extract_text
except Exception:  # pragma: no cover - direct-module fallback
    try:
        from ocr import extract_text as _ocr_extract_text
    except Exception:
        _ocr_extract_text = None

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

_COURSERA_RE = re.compile(
    r"coursera\.org/(?:account/accomplishments/)?verify/([A-Za-z0-9]{6,20})",
    re.IGNORECASE)
# Fuzzy recovery for OCR-mangled text, applied per URL-ish token,
# e.g. "coureraarg/verlyVTAFHKeSvEi", "courataarelyTAFK5VE" (verify
# mangled to "ely"), "OrgNELLIYNTAFSKeSVNn". Only used when no exact
# code was found, and only on long/glued tokens so ordinary mentions
# of "Coursera" in prose cannot produce a phantom code.
_COURSERA_FUZZY_RES = (
    re.compile(r"cour\w{0,6}r\w{0,3}\W{0,3}(?:ver\w{0,3}|ely|ly|iy|fy)?"
               r"\W{0,3}([A-Za-z0-9]{6,16})$", re.IGNORECASE),
    re.compile(r"org\w{0,4}?(?:ver|ely|ly|iy|fy)\w{0,2}?"
               r"([A-Za-z0-9]{8,16})$", re.IGNORECASE),
)
_VERIFY_URL_RE = re.compile(
    r"https?://[^\s\"'<>]*?verify[^\s\"'<>]*", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s\"'<>]+", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
                      r"[a-z]* \d{1,2}, \d{4}\b")

_rapidocr_engine = None  # lazily created singleton

# Single-character OCR confusion pairs tried (bounded) before a code
# read by OCR is declared NOT_FOUND.
_CONFUSIONS = {"0": "O", "O": "0", "1": "I", "I": "1", "5": "S", "S": "5",
               "8": "B", "B": "8", "4": "A", "A": "4", "6": "G", "G": "6",
               "2": "Z", "Z": "2", "7": "T", "T": "7"}


# ---------------------------------------------------------------- text

def _pdf_embedded_text(raw_bytes):
    """Embedded text of all PDF pages via PyMuPDF ('' if unavailable)."""
    try:
        import pymupdf
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        parts = [doc[i].get_text() for i in range(len(doc))]
        return "\n".join(parts).strip()
    except Exception:
        return ""


def _rapidocr_text(image_bgr):
    """OCR via RapidOCR (onnxruntime). Returns '' on any failure."""
    global _rapidocr_engine
    try:
        if _rapidocr_engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _rapidocr_engine = RapidOCR()
        result, _ = _rapidocr_engine(image_bgr)
        if not result:
            return ""
        # result rows: [box, text, score]; sort top-to-bottom, left-to-right
        rows = sorted(result, key=lambda r: (r[0][0][1], r[0][0][0]))
        return "\n".join(str(r[1]) for r in rows).strip()
    except Exception:
        return ""


def _document_crop(image_bgr):
    """Crop to the largest contour (the certificate band inside a
    screenshot). Returns the crop or None. Local copy of the forensic
    crop idea so this module stays independent."""
    try:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(255 - th, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        frac = (w * h) / float(image_bgr.shape[0] * image_bgr.shape[1])
        if frac < 0.10 or frac > 0.92:
            return None
        pad = 6
        return image_bgr[max(0, y - pad):y + h + pad,
                         max(0, x - pad):x + w + pad]
    except Exception:
        return None


def _all_texts(image_bgr, raw_bytes, info):
    """Progressive OCR passes. Returns [(text, source), ...] best-first.

    Stops early once an exact Coursera code is visible in a pass.
    Never raises."""
    info = info or {}
    out = []
    if info.get("kind") == "pdf" and raw_bytes:
        text = _pdf_embedded_text(raw_bytes)
        if len(text) >= 30:
            return [(text, "PDF embedded text")]
    if image_bgr is None:
        return out

    def _add(text, source):
        if text and len(text.strip()) >= 20:
            out.append((text.strip(), source))
            return bool(_COURSERA_RE.search(text))
        return False

    try:
        gray = (cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
                if image_bgr.ndim == 3 else image_bgr)
    except Exception:
        gray = image_bgr
    if _ocr_extract_text is not None:
        try:
            text, engine = _ocr_extract_text(gray)
            if engine != "None" and _add(text, engine):
                return out
        except Exception:
            pass
    if _add(_rapidocr_text(image_bgr), "RapidOCR"):
        return out
    crop = _document_crop(image_bgr)
    if crop is not None:
        for fx in (2, 3):
            try:
                up = cv2.resize(crop, None, fx=fx, fy=fx,
                                interpolation=cv2.INTER_CUBIC)
                if _add(_rapidocr_text(up),
                        f"RapidOCR (document crop {fx}x)"):
                    return out
            except Exception:
                pass
    out.sort(key=lambda t: -len(t[0]))
    return out


def extract_text_sources(image_bgr, raw_bytes, info):
    """Best available document text. Returns (text, source_name).

    Order: (a) PDF embedded text, (b) src.ocr (Tesseract/EasyOCR),
    (c) RapidOCR (full image, then document-crop 2x). Never raises."""
    texts = _all_texts(image_bgr, raw_bytes, info)
    return texts[0] if texts else ("", "none")


# ------------------------------------------------------------------ QR

def _decode_qrs(image_bgr):
    """All QR payloads decodable from the image (best effort)."""
    found = []
    if image_bgr is None:
        return found
    variants = [image_bgr]
    try:
        h, w = image_bgr.shape[:2]
        if max(h, w) < 2400:  # upscale helps small printed QRs
            variants.append(cv2.resize(image_bgr, (w * 2, h * 2),
                                       interpolation=cv2.INTER_CUBIC))
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        variants.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    except Exception:
        pass
    detectors = []
    try:
        detectors.append(cv2.QRCodeDetector())
    except Exception:
        pass
    try:
        if hasattr(cv2, "QRCodeDetectorAruco"):
            detectors.append(cv2.QRCodeDetectorAruco())
    except Exception:
        pass
    for det in detectors:
        for img in variants:
            try:
                ok, decoded, _pts, _straight = det.detectAndDecodeMulti(img)
                if ok and decoded:
                    for d in decoded:
                        if d and d not in found:
                            found.append(d)
            except Exception:
                continue
    return found


# ------------------------------------------------------- field parsing

_DESCRIPTOR_HINTS = ("authorized by", "offered through", "online course",
                     "online project", "non-credit", "coursera")
_NAME_STOP = ("certificate", "certifies", "awarded", "presented",
              "successfully", "completed", "verify", "coursera",
              "project", "course", "education", "everyone")


def _looks_like_name(line):
    """2-4 alphabetic words, no digits, not a boilerplate phrase."""
    words = line.split()
    if not (2 <= len(words) <= 4) or len(line) > 60:
        return False
    if any(ch.isdigit() for ch in line):
        return False
    low = line.lower()
    if any(s in low for s in _NAME_STOP):
        return False
    return all(w.replace(".", "").replace("-", "").isalpha() for w in words)


def _course_candidate(line):
    # Course names are multi-word (or a substantial single word);
    # this rejects OCR junk fragments like "ONFOR".
    return ((len(line.split()) >= 2 or len(line) >= 7)
            and ":" not in line
            and not re.search(r"\d{3,}", line)
            and not any(h in line.lower() for h in _DESCRIPTOR_HINTS))


def _parse_holder_course(text):
    """Heuristic (holder, course) extraction. Either may be None."""
    if not text:
        return None, None
    holder = course = None
    flat = re.sub(r"\s+", " ", text)

    # Explicit award patterns (generic certificates)
    for pat in (r"awarded to ([A-Z][A-Za-z.\-']+(?: [A-Z][A-Za-z.\-']+){1,3})",
                r"presented to ([A-Z][A-Za-z.\-']+(?: [A-Z][A-Za-z.\-']+){1,3})",
                r"certifies that ([A-Z][A-Za-z.\-']+(?: [A-Z][A-Za-z.\-']+){1,3})",
                r"this is to certify that ([A-Z][A-Za-z.\-']+(?: [A-Z][A-Za-z.\-']+){1,3})"):
        m = re.search(pat, flat)
        if m:
            holder = m.group(1).strip()
            break

    # Coursera-style layout: lines around "has successfully completed".
    # Text order varies (PDF: date, holder, course, descriptor,
    # completed-line; OCR: holder, completed-line, course), and OCR
    # mangles the anchor ("suucaafullycomgatnd"), so anchor on "succ".
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    idx = next((i for i, ln in enumerate(lines)
                if "succ" in ln.lower()), None)
    if idx is not None:
        above = lines[max(0, idx - 6):idx]
        above = [ln for ln in above
                 if not any(h in ln.lower() for h in _DESCRIPTOR_HINTS)
                 and not _DATE_RE.search(ln)]
        if holder is None:
            for ln in above:
                if _looks_like_name(ln):
                    holder = ln
                    break
        if holder is not None and holder in above:
            for ln in above[above.index(holder) + 1:]:
                if _course_candidate(ln):
                    course = ln
                    break
        if course is None and idx + 1 < len(lines):
            nxt = lines[idx + 1]
            if _course_candidate(nxt) and not _looks_like_name(nxt):
                course = nxt
    return holder, course


def _normalize_url_spaces(text):
    """Repair OCR line-breaks inside URLs without merging words:
    'coursera.org/ verify/CODE' -> 'coursera.org/verify/CODE'."""
    text = re.sub(r"\s*/\s*", "/", text)
    text = re.sub(r"\s*\.\s*", ".", text)
    return text


def extract_verify_refs(image_bgr, raw_bytes, info):
    """Collect every verification reference printed on the document.

    Returns dict: qr_urls, coursera_codes (exact), fuzzy_codes
    (OCR-recovered, lower confidence), verify_urls, doc_holder,
    doc_course, text_source. Never raises."""
    refs = {"qr_urls": [], "coursera_codes": [], "fuzzy_codes": [],
            "verify_urls": [], "doc_holder": None, "doc_course": None,
            "text_source": "none"}
    try:
        texts = _all_texts(image_bgr, raw_bytes, info)
        if texts:
            refs["text_source"] = texts[0][1]
        qr_payloads = _decode_qrs(image_bgr)
        refs["qr_urls"] = [p for p in qr_payloads if _URL_RE.search(p)]

        haystacks = [t for t, _ in texts] + qr_payloads
        haystacks += [_normalize_url_spaces(t) for t, _ in texts]

        codes, fuzzy, vurls = [], [], []
        for h in haystacks:
            for m in _COURSERA_RE.finditer(h):
                code = m.group(1).upper()
                if code not in codes:
                    codes.append(code)
            for m in _VERIFY_URL_RE.finditer(h):
                u = m.group(0).rstrip(".,);]")
                if u not in vurls:
                    vurls.append(u)
        if not codes:  # fuzzy recovery only when exact search failed
            for h in haystacks:
                for token in re.split(r"\s+", h):
                    token = token.strip(".,;:()[]\"'")
                    if len(token) < 15 and "/" not in token:
                        continue  # not URL-ish; avoid prose false hits
                    for pat in _COURSERA_FUZZY_RES:
                        m = pat.search(token)
                        if m:
                            code = m.group(1).upper()
                            if code not in fuzzy and code not in codes:
                                fuzzy.append(code)
                            break
        for p in qr_payloads:
            if "verify" in p.lower() and p not in vurls and _URL_RE.search(p):
                vurls.append(p)
        refs["coursera_codes"] = codes
        refs["fuzzy_codes"] = fuzzy
        refs["verify_urls"] = vurls

        if texts:
            holder, course = _parse_holder_course(texts[0][0])
            # a later pass may parse better; fill gaps from other passes
            for t, _ in texts[1:]:
                if holder and course:
                    break
                h2, c2 = _parse_holder_course(t)
                holder = holder or h2
                course = course or c2
            refs["doc_holder"] = holder
            refs["doc_course"] = course
    except Exception:
        pass
    return refs


# ------------------------------------------------------------ matching

_STOPWORDS = {"to", "of", "the", "for", "and", "in", "a", "an", "on",
              "with", "by", "from", "at"}


def _normalize(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return re.sub(r"\s+", " ", s).strip()


def _tokens(s):
    return [t for t in _normalize(s).split() if t not in _STOPWORDS]


def _token_match(a, b):
    if a == b:
        return True
    # initial vs full word ("m" ~ "muhammad")
    return (len(a) == 1 and b.startswith(a)) or (len(b) == 1 and a.startswith(b))


def _fields_match(doc_val, record_val):
    """Fuzzy field comparison. Returns True/False, or None when either
    side is missing (not compared - never claim an unchecked match)."""
    if not doc_val or not record_val:
        return None
    na, nb = _normalize(doc_val), _normalize(record_val)
    if na == nb:
        return True
    ta, tb = _tokens(doc_val), _tokens(record_val)
    if ta and tb:
        short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
        if all(any(_token_match(s, l) for l in long_) for s in short):
            return True
    return SequenceMatcher(None, na, nb).ratio() >= 0.8


# --------------------------------------------------------- issuer check

def check_coursera(code, timeout=25, base_url="https://coursera.org/verify"):
    """Look up a Coursera verify code on coursera.org.

    Returns {found, holder, course, date, url, http_status}, or
    {found: False, error: "unreachable", ...} on network failure.
    Invalid codes get HTTP 200 with no "Completed by" block -> found=False.
    (Default timeout is 25s: coursera.org is slow from some networks;
    measured 5-27s per request during development.)"""
    import requests
    url = f"{base_url}/{code}"
    out = {"found": False, "holder": None, "course": None, "date": None,
           "url": url, "http_status": None}
    try:
        resp = requests.get(url, headers={"User-Agent": _UA},
                            timeout=(5, timeout), allow_redirects=True)
        out["http_status"] = resp.status_code
        out["url"] = resp.url
        page = resp.text
        m = re.search(r"Completed by <strong>(.*?)</strong>", page, re.S)
        if m:
            out["found"] = True
            out["holder"] = html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
            dm = _DATE_RE.search(page, m.end(), m.end() + 400)
            if dm:
                out["date"] = dm.group(0)
        cm = (re.search(r'Completion Certificate for (.*?)"', page)
              or re.search(r'<h2 class="course-name">(.*?)</h2>', page, re.S))
        if cm:
            out["course"] = html.unescape(re.sub(r"<[^>]+>", "", cm.group(1))).strip()
    except Exception:
        out["error"] = "unreachable"
    return out


def _code_variants(code, limit=10):
    """Bounded single-character OCR-confusion variants of a code."""
    variants = []
    for i, ch in enumerate(code):
        rep = _CONFUSIONS.get(ch)
        if rep:
            v = code[:i] + rep + code[i + 1:]
            if v not in variants:
                variants.append(v)
        if len(variants) >= limit:
            break
    return variants


def _check_coursera_with_variants(code, allow_variants):
    """check_coursera, optionally retrying OCR-confusion variants.
    Returns (record, code_used). Stops at first found/unreachable."""
    rec = check_coursera(code)
    if rec.get("found") or rec.get("error") or not allow_variants:
        return rec, code
    for variant in _code_variants(code):
        rec = check_coursera(variant)
        if rec.get("found") or rec.get("error"):
            return rec, variant
    rec["url"] = f"https://coursera.org/verify/{code}"  # report original
    return rec, code


def _check_generic_url(url, doc_holder, timeout=15):
    """Weak check for non-Coursera verify URLs printed on the document:
    fetch the page; confirmed only if the holder's name tokens appear
    in the page text. Returns (confirmed: bool|None, detail: str);
    None = inconclusive/unreachable."""
    import requests
    try:
        resp = requests.get(url, headers={"User-Agent": _UA},
                            timeout=(5, timeout), allow_redirects=True)
        if resp.status_code != 200:
            return None, f"Verification page returned HTTP {resp.status_code}."
        page_text = _normalize(re.sub(r"<[^>]+>", " ", resp.text))
        if not doc_holder:
            return None, ("Verification page reachable, but the holder name "
                          "could not be read from the document to compare.")
        toks = _tokens(doc_holder)
        if toks and all(t in page_text for t in toks):
            return True, ("Holder name found on the issuer's verification page "
                          "(weak link check - page content, not a structured record).")
        return None, ("Verification page reachable but holder name not found "
                      "in its text (weak check inconclusive).")
    except Exception:
        return None, "Verification page unreachable (network error)."


# ------------------------------------------------------------ main API

def cross_check(image_bgr, raw_bytes, info):
    """Full issuer cross-check for one document. Never raises.

    Returns dict: status (VERIFIED|MISMATCH|NOT_FOUND|UNREACHABLE|
    NO_REFERENCE), issuer, code, url, record_holder, record_course,
    doc_holder, doc_course, name_match, course_match, detail.
    Only references printed on the document itself are fetched."""
    result = {"status": "NO_REFERENCE", "issuer": None, "code": None,
              "url": None, "record_holder": None, "record_course": None,
              "doc_holder": None, "doc_course": None, "name_match": None,
              "course_match": None,
              "detail": "No verification code, link or QR found on the document."}
    try:
        refs = extract_verify_refs(image_bgr, raw_bytes, info)
        result["doc_holder"] = refs["doc_holder"]
        result["doc_course"] = refs["doc_course"]

        exact = refs["coursera_codes"]
        candidates = exact or refs["fuzzy_codes"]
        if candidates:
            code = candidates[0]
            from_ocr = refs["text_source"] not in ("PDF embedded text",)
            result.update(issuer="Coursera", code=code,
                          url=f"https://coursera.org/verify/{code}")
            rec, used = _check_coursera_with_variants(
                code, allow_variants=from_ocr)
            result["code"] = used
            result["url"] = rec.get("url") or result["url"]
            if rec.get("error"):
                result["status"] = "UNREACHABLE"
                result["detail"] = ("Could not reach coursera.org to check code "
                                    f"{code} (offline or network error).")
                return result
            if not rec.get("found"):
                result["status"] = "NOT_FOUND"
                note = (" (code was read by OCR and may contain reading "
                        "errors)" if from_ocr else "")
                result["detail"] = (f"Coursera has no record for verification "
                                    f"code {used}{note}.")
                return result
            result["record_holder"] = rec.get("holder")
            result["record_course"] = rec.get("course")
            result["name_match"] = _fields_match(refs["doc_holder"], rec.get("holder"))
            result["course_match"] = _fields_match(refs["doc_course"], rec.get("course"))
            mismatches = []
            if result["name_match"] is False:
                mismatches.append(
                    f"holder name (document: {refs['doc_holder']!r}, "
                    f"issuer record: {rec.get('holder')!r})")
            if result["course_match"] is False:
                mismatches.append(
                    f"course (document: {refs['doc_course']!r}, "
                    f"issuer record: {rec.get('course')!r})")
            if mismatches:
                result["status"] = "MISMATCH"
                result["detail"] = ("Issuer record contradicts this document: "
                                    + "; ".join(mismatches) + ".")
            else:
                result["status"] = "VERIFIED"
                compared = [f for f, m in (("holder name", result["name_match"]),
                                           ("course", result["course_match"]))
                            if m is True]
                if compared:
                    result["detail"] = ("Coursera record confirms this document "
                                        f"({' and '.join(compared)} match).")
                else:
                    result["detail"] = ("Coursera record exists for this code "
                                        f"(holder: {rec.get('holder')!r}, course: "
                                        f"{rec.get('course')!r}); document fields "
                                        "could not be read, so they were not compared.")
            return result

        generic = [u for u in refs["verify_urls"]
                   if "coursera.org" not in u.lower()]
        if generic:
            url = generic[0]
            result.update(issuer="generic", url=url)
            confirmed, detail = _check_generic_url(url, refs["doc_holder"])
            if confirmed:
                result["status"] = "VERIFIED"
                result["name_match"] = True
                result["detail"] = detail
            else:
                result["status"] = "UNREACHABLE"
                result["detail"] = detail
            return result
    except Exception as e:  # belt & braces: verification must never crash analysis
        result["status"] = "UNREACHABLE"
        result["detail"] = f"Verification check could not run ({e})."
    return result


def apply_verify(result, verify):
    """Return a NEW forensic-result dict adjusted by the cross-check.

    Decisive weighting (issuer record = ground truth):
      MISMATCH    -> authenticity capped at 12
      NOT_FOUND   -> authenticity capped at 30
      VERIFIED    -> clean documents lifted to >= 88; documents with
                     strong pixel-tamper evidence keep their score
                     (other fields may still be altered)
      UNREACHABLE / NO_REFERENCE -> score untouched
    Adds: verify, score_before_verify, verify_adjustment."""
    out = dict(result)
    auth = float(result.get("authenticity_score", 0))
    out["verify"] = verify
    out["score_before_verify"] = auth
    status = (verify or {}).get("status", "NO_REFERENCE")

    if status == "MISMATCH":
        out["authenticity_score"] = round(min(auth, 12.0), 2)
        out["verdict"] = "Likely Tampered — issuer record contradicts this document"
        out["verify_adjustment"] = (
            f"Issuer record contradicts the document ({verify.get('detail', '')}) "
            f"Authenticity capped at 12 (was {auth:.1f}).")
    elif status == "NOT_FOUND":
        out["authenticity_score"] = round(min(auth, 30.0), 2)
        out["verdict"] = "Suspicious — verification code not recognized by issuer"
        out["verify_adjustment"] = (
            f"Verification code not recognized by the issuer. "
            f"Authenticity capped at 30 (was {auth:.1f}).")
    elif status == "VERIFIED":
        if auth >= 40:
            out["authenticity_score"] = round(max(auth, 88.0), 2)
            out["verdict"] = "Likely Genuine — confirmed by issuer record"
            out["verify_adjustment"] = (
                f"Issuer record confirms the document. "
                f"Authenticity raised to at least 88 (was {auth:.1f}).")
        else:
            out["verdict"] = ("Suspicious — issuer confirms holder/course, but image "
                              "shows tamper traces (other fields may be altered); "
                              "manual review recommended")
            out["verify_adjustment"] = (
                f"Issuer record confirms holder/course, but pixel forensics show "
                f"strong tamper evidence ({auth:.1f}/100); score kept for manual review.")
    else:  # UNREACHABLE / NO_REFERENCE / anything unexpected
        out["verify_adjustment"] = (
            "No adjustment — verification "
            + ("unavailable (issuer unreachable)." if status == "UNREACHABLE"
               else "not applicable (no verification reference on document)."))
    return out


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.verify <certificate.jpg|pdf>")
        raise SystemExit(1)
    try:
        from src.pdfio import load_path
    except Exception:
        from pdfio import load_path
    img, data, info = load_path(sys.argv[1])
    print(json.dumps(cross_check(img, data, info), indent=2))
