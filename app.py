"""
CertiGuard AI - Streamlit Web Application (v5)
Certificate & Document Authenticity Screening

Upload a certificate (image or PDF) and get:
  * a forensic authenticity score from 5 pixel-level signals
    (ELA, copy-move, noise, sharpness, AI/editor spectral analysis),
  * an issuer verification-link cross-check (ground truth when the
    document carries a public verify code, e.g. Coursera),
  * a downloadable forensic PDF report,
  * batch screening for up to 20 documents at once.

Built by Group 03, Institute of Computing, MNSUAM.
Run:  streamlit run app.py
"""
import cv2, numpy as np, streamlit as st, os, sys, json, glob, io, logging
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(__file__))
from src.restore import restore_document
from src.forensic import analyze_document, compare_certificates
from src.ocr import extract_text
from src.pdfio import load_any, is_pdf, pdf_page_count
from src.pipeline import full_analysis, summarize_row, HAVE_VERIFY

try:
    from src.report import build_report_pdf, build_batch_summary_pdf
    HAVE_REPORT = True
except Exception:
    HAVE_REPORT = False

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("certiguard.app")

MAX_FILE_MB = 25
MAX_BATCH = 20
UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "pdf"]

st.set_page_config(page_title="CertiGuard AI — Certificate Authenticity Screening",
                   page_icon="🛡️", layout="wide")

# ---------------------------------------------------------------------------
# Header / landing
# ---------------------------------------------------------------------------
st.title("🛡️ CertiGuard AI")
st.markdown("### Certificate & Document Authenticity Screening")
st.write("Upload a certificate and get a **forensic authenticity score**, an "
         "**issuer verification cross-check**, and a **downloadable report** — in seconds. "
         "Built for universities, employers, and anyone who needs to trust a document.")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forensic signals", "5", help="ELA · Copy-Move · Noise · Sharpness · AI/Editor spectral")
c2.metric("Issuer verification", "Live", help="Checks public verify codes (e.g. Coursera) against the issuer's record")
c3.metric("Formats", "Image + PDF", help="PNG, JPG, BMP and PDF (multi-page supported)")
c4.metric("Batch screening", f"≤ {MAX_BATCH} files", help="Screen a whole admission batch at once, export CSV/Excel/PDF")
with st.expander("⚠️ Please read — what CertiGuard can and cannot do"):
    st.markdown("""
CertiGuard AI is a **screening tool**, not legal proof. It combines pixel-level image
forensics with issuer verification-link checks to estimate how trustworthy a document is.

* A high score means *no tamper traces were found* — it cannot guarantee authenticity.
* A low score means *traces consistent with editing were found* — heavy recompression
  (e.g. WhatsApp forwards) or poor scans can also lower scores.
* When a document carries a public verification code, the issuer's own record is treated
  as ground truth and weighted decisively.
* **Suspicious results must be confirmed with the issuing institution.**

Educational project by Group 03, Institute of Computing, MNSUAM (Digital Image Processing).
""")

# Auto-generate built-in samples on first run (e.g. fresh cloud deploy)
_samples_dir = os.path.join(os.path.dirname(__file__), "samples", "genuine")
if not os.path.isdir(_samples_dir) or not os.listdir(_samples_dir):
    with st.spinner("Preparing built-in sample certificates (first run only)..."):
        from src.certificate import generate_dataset
        generate_dataset(n_genuine=20, n_tampered=20)

# ---------------------------------------------------------------------------
# Sidebar: settings + history
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Settings")
    run_ocr = st.checkbox("Extract certificate data (OCR)", True)
    show_restored = st.checkbox("Show restored document", True)
    do_verify = st.checkbox("Check issuer verification link (needs internet)", True,
                            disabled=not HAVE_VERIFY,
                            help="Looks for a public verify code/URL or QR on the document "
                                 "and compares it with the issuer's record (e.g. Coursera).")
    st.divider()
    st.header("🕘 Recent analyses")
    if st.session_state.history:
        for h in reversed(st.session_state.history[-8:]):
            icon = "🟢" if h["authenticity_score"] >= 70 else ("🟡" if h["authenticity_score"] >= 45 else "🔴")
            st.caption(f"{icon} **{h['filename']}** — {h['authenticity_score']:.0f}/100"
                       + (f" · verify: {h['verify_status']}" if h.get("verify_status") not in (None, "NOT_RUN") else ""))
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()
    else:
        st.caption("No analyses yet this session.")


def remember(filename, result):
    row = summarize_row(filename, result)
    row["time"] = datetime.now(timezone.utc).isoformat()
    st.session_state.history.append(row)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_upload(uploaded, key_prefix):
    """Read an uploaded image/PDF. Returns (img_bgr, raw_bytes, info) or (None,None,None)."""
    if uploaded is None:
        return None, None, None
    if uploaded.size and uploaded.size > MAX_FILE_MB * 1024 * 1024:
        st.error(f"File too large ({uploaded.size/1e6:.1f} MB). Limit is {MAX_FILE_MB} MB.")
        return None, None, None
    data = uploaded.read()
    page = 0
    if is_pdf(data):
        try:
            n = pdf_page_count(data)
        except Exception:
            st.error("Could not read this PDF (corrupt or unsupported).")
            return None, None, None
        if n > 1:
            page = st.selectbox(f"PDF page ({uploaded.name})", list(range(1, n + 1)),
                                key=f"{key_prefix}_page") - 1
    try:
        img, info = load_any(data, filename=uploaded.name, page=page)
    except Exception:
        st.error("Could not load this file. Supported: PNG, JPG, BMP, PDF.")
        return None, None, None
    return img, data, info


def safe_analyze(img_bgr, img_bytes, info, verify_on):
    """Run the full pipeline with friendly error handling. None on failure."""
    try:
        return full_analysis(img_bgr, image_bytes=img_bytes, source_info=info,
                             do_verify=verify_on)
    except Exception as e:
        log.exception("analysis failed")
        st.error(f"Analysis could not be completed for this file ({type(e).__name__}). "
                 "Try a clearer image or a different format.")
        return None


def explain_verdict(result):
    """Plain-English 'what this means / what to do next'."""
    score = result["authenticity_score"]
    verify = result.get("verify") or {}
    status = verify.get("status")
    if status == "MISMATCH":
        return ("🚨 **The issuer's record contradicts this document.** The verification code on "
                "this certificate belongs to a different person/course in the issuer's database. "
                "Treat this document as altered unless the issuer confirms otherwise in writing.")
    if status == "VERIFIED" and score >= 70:
        return ("✅ **Confirmed by the issuer.** The verification code resolves to the same holder "
                "and course shown on this document, and pixel forensics found no strong tamper "
                "traces. This is as trustworthy as a document screening gets.")
    if score >= 70:
        return ("🟢 **No strong signs of tampering were found.** The document's pixels look "
                "consistent with an original. This is a screening result, not a guarantee — "
                "for high-stakes decisions (admissions, hiring), still confirm with the issuer.")
    if score >= 45:
        return ("🟡 **Some forensic traces look unusual.** This can mean editing — but heavy "
                "recompression (WhatsApp/Telegram forwards), screenshots, or poor scans can "
                "cause it too. **Next step:** ask for the original file (PDF preferred) or "
                "verify directly with the issuing institution before trusting it.")
    return ("🔴 **Strong forensic evidence of editing.** Multiple independent signals point to "
            "tampering. Do not rely on this document — request the original from the issuer "
            "or an official verification.")


def show_verify_section(result):
    verify = result.get("verify")
    if not verify:
        return
    status = verify.get("status", "NO_REFERENCE")
    st.subheader("🔗 Issuer Verification Cross-Check")
    if status == "VERIFIED":
        st.success(f"**VERIFIED** — {verify.get('detail') or 'Issuer record matches this document.'}")
    elif status == "MISMATCH":
        st.error(f"**MISMATCH** — {verify.get('detail') or 'Issuer record does NOT match this document.'}")
    elif status == "NOT_FOUND":
        st.warning(f"**CODE NOT RECOGNIZED** — {verify.get('detail') or 'The issuer has no record for this code.'}")
    elif status == "UNREACHABLE":
        st.info(f"**COULD NOT CHECK** — {verify.get('detail') or 'Issuer site unreachable (offline?). Pixel score only.'}")
    else:  # NO_REFERENCE
        st.info("No public verification code, link, or QR was found on this document — "
                "pixel forensics only. Tip: ask the holder for the issuer's verification link.")
        return
    rows = []
    if verify.get("code") or verify.get("url"):
        rows.append({"Field": "Verification reference", "On document": verify.get("code") or verify.get("url"),
                     "Issuer record": verify.get("url") or "—"})
    if verify.get("doc_holder") or verify.get("record_holder"):
        rows.append({"Field": "Holder name", "On document": verify.get("doc_holder") or "(not read)",
                     "Issuer record": verify.get("record_holder") or "—"})
    if verify.get("doc_course") or verify.get("record_course"):
        rows.append({"Field": "Course / award", "On document": verify.get("doc_course") or "(not read)",
                     "Issuer record": verify.get("record_course") or "—"})
    if rows:
        st.table(rows)
    if result.get("score_before_verify") is not None and result.get("verify_adjustment"):
        st.caption(f"Pixel-forensic score before verification: {result['score_before_verify']:.1f}/100. "
                   f"{result['verify_adjustment']}")


def show_result(result, heading=""):
    score = result["authenticity_score"]
    verdict = result["verdict"]
    color = "🟢" if score >= 70 else ("🟡" if score >= 45 else "🔴")
    if heading:
        st.markdown(f"### {heading}")
    st.subheader(f"{color} Authenticity Score: {score:.1f} / 100 — {verdict}")
    st.progress(int(max(0, min(100, score))))
    st.info(explain_verdict(result))
    st.caption(f"Input class: **{result['input_class']}**"
               + ("  •  document region auto-cropped" if result["document_cropped"] else "")
               + f"  •  ELA {result['ela_score']} · Copy-Move {result['copy_move_score']} · "
                 f"Noise {result['noise_score']} · Sharpness {result['edge_score']} · AI/Editor {result['ai_score']}")
    if result.get("strong_signal_floor"):
        st.warning(f"⚠️ Strong single-signal evidence: **{result.get('strongest_signal', '')}** "
                   "is overwhelming for a photo-class document, so the score was capped at "
                   "Suspicious for manual review (heavy recompression such as WhatsApp "
                   "forwards can hide other traces).")

    show_verify_section(result)

    st.subheader("Forensic Evidence")
    cols = st.columns(3)
    cols[0].image(cv2.cvtColor(result["analyzed_image"], cv2.COLOR_BGR2RGB),
                  caption="Analyzed document" + (" (auto-cropped)" if result["document_cropped"] else ""),
                  use_container_width=True)
    cols[1].image(cv2.cvtColor(result["combined_overlay"], cv2.COLOR_BGR2RGB),
                  caption="Combined forensic overlay (hot = suspicious)", use_container_width=True)
    cols[2].image(cv2.cvtColor(result["copy_move_image"], cv2.COLOR_BGR2RGB),
                  caption=f"Copy-move detection ({result['copy_move_matches']} clone pairs)", use_container_width=True)
    cols2 = st.columns(3)
    cols2[0].image(cv2.cvtColor(result["ela_heatmap"], cv2.COLOR_BGR2RGB),
                   caption=f"ELA heatmap (score {result['ela_score']})", use_container_width=True)
    cols2[1].image(cv2.cvtColor(result["noise_heatmap"], cv2.COLOR_BGR2RGB),
                   caption=f"Noise inconsistency (score {result['noise_score']})", use_container_width=True)
    cols2[2].image(cv2.cvtColor(result["edge_heatmap"], cv2.COLOR_BGR2RGB),
                   caption=f"Edge/sharpness inconsistency (score {result['edge_score']})", use_container_width=True)
    cols3 = st.columns(3)
    cols3[0].image(cv2.cvtColor(result["ai_spectrum"], cv2.COLOR_BGR2RGB),
                   caption=f"AI/Editor FFT spectrum (score {result['ai_score']})", use_container_width=True)
    cols3[1].metric("AI/Editor-Generation Likelihood", f"{result['ai_score']:.1f} / 100",
                    help="FFT spectral fingerprints + unnaturally low noise + metadata markers. "
                         "High values suggest the image was AI-generated/regenerated or editor-exported.")
    cols3[2].json(result["ai_features"])
    with st.expander("Noise sub-scores (flat blocks / noise CV / local inconsistency)"):
        st.json(result["noise_sub_scores"])
    with st.expander("Full numeric report (JSON)"):
        st.json({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})


def downloads_block(result, filename, ocr_text="", info=None, key="dl"):
    cols = st.columns(3)
    report = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
    cols[0].download_button("⬇ Forensic report (JSON)", json.dumps(report, indent=2),
                            file_name="certiguard_report.json", mime="application/json",
                            key=f"{key}_json")
    if HAVE_REPORT:
        try:
            pdf_bytes = build_report_pdf(result, verify=result.get("verify"),
                                         filename=filename, ocr_text=ocr_text,
                                         source_info=info)
            cols[1].download_button("⬇ Forensic report (PDF)", pdf_bytes,
                                    file_name="certiguard_report.pdf", mime="application/pdf",
                                    key=f"{key}_pdf")
        except Exception as e:
            log.warning("PDF report failed: %s", e)
            cols[1].caption("PDF report unavailable for this file.")
    cols[2].caption("⚠️ Screening tool — suspicious results require verification by the issuing institution.")


# ---------------------------------------------------------------------------
tab_single, tab_compare, tab_batch, tab_how = st.tabs(
    ["🔍 Verify a Certificate", "⚖️ Compare Two", "📦 Batch Verify", "ℹ️ How It Works"])

# ---------------------------------------------------------------------------
with tab_single:
    uploaded = st.file_uploader("Upload a certificate / official document (image or PDF)",
                                type=UPLOAD_TYPES, key="single_upload")
    c1, c2 = st.columns(2)
    use_genuine = c1.button("Try sample: GENUINE certificate")
    use_tampered = c2.button("Try sample: TAMPERED certificate")

    img_bgr, img_bytes, info = read_upload(uploaded, "single")
    filename = uploaded.name if uploaded else ""
    if img_bgr is None and (use_genuine or use_tampered):
        if use_genuine:
            p = os.path.join(os.path.dirname(__file__), "samples", "genuine", "genuine_01.jpg")
            candidates = [p] if os.path.exists(p) else []
        else:
            candidates = sorted(glob.glob(os.path.join(
                os.path.dirname(__file__), "samples", "tampered", "*.jpg")))
        if candidates:
            filename = os.path.basename(candidates[0])
            img_bytes = open(candidates[0], "rb").read()
            img_bgr, info = load_any(img_bytes, filename=candidates[0])
        else:
            st.error("Samples not found. Run: python generate_samples.py")

    if info and info.get("kind") == "pdf":
        st.info(f"📄 PDF loaded: page {info['page'] + 1} of {info['pages']} "
                f"(producer: {info.get('producer') or 'unknown'}, creator: {info.get('creator') or 'unknown'})")

    if img_bgr is not None:
        with st.spinner("Running forensic analysis + issuer verification..."):
            result = safe_analyze(img_bgr, img_bytes, info, do_verify)
        if result is not None:
            remember(filename or "upload", result)
            show_result(result)

            ocr_text = ""
            if show_restored:
                st.subheader("Restored Document")
                try:
                    stages, _info = restore_document(result["analyzed_image"])
                    a, b = st.columns(2)
                    a.image(stages["restored_gray"], caption="Restored (grayscale)", use_container_width=True)
                    b.image(stages["final_binary"], caption="Binarized (OCR-ready)", use_container_width=True)
                    ok, buf = cv2.imencode(".png", stages["final_binary"])
                    if ok:
                        st.download_button("⬇ Download restored document", buf.tobytes(),
                                           file_name="restored_certificate.png", mime="image/png")
                    if run_ocr:
                        ocr_text, engine = extract_text(stages["final_binary"])
                        st.text_area(f"Extracted certificate data ({engine})", ocr_text, height=220)
                except Exception as e:
                    log.warning("restoration failed: %s", e)
                    st.caption("Restoration preview unavailable for this file.")

            downloads_block(result, filename or "upload", ocr_text=ocr_text, info=info, key="single")
    else:
        st.info("Upload a certificate (image or PDF), or try a built-in sample to see detection in action.")
        st.markdown("""
        **What happens when you upload:**
        1. The document region is located and its capture type identified (render / photo / digital).
        2. Five forensic signals scan the pixels for editing traces.
        3. If the document carries a verification code/link/QR, it is checked against the issuer's record.
        4. You get a score, a plain-English verdict, visual evidence, and a downloadable report.
        """)

# ---------------------------------------------------------------------------
with tab_compare:
    st.markdown("Upload **two versions** of a certificate (e.g. the original PDF and a suspected "
                "edited copy). CertiGuard scores both, aligns them, and highlights where they differ.")
    ca, cb = st.columns(2)
    up_a = ca.file_uploader("Certificate A (image or PDF)", type=UPLOAD_TYPES, key="cmp_a")
    up_b = cb.file_uploader("Certificate B (image or PDF)", type=UPLOAD_TYPES, key="cmp_b")
    img_a, bytes_a, info_a = read_upload(up_a, "cmpa")
    img_b, bytes_b, info_b = read_upload(up_b, "cmpb")

    if img_a is not None and img_b is not None:
        try:
            with st.spinner("Analyzing both certificates..."):
                cmp = compare_certificates(img_a, img_b, bytes_a=bytes_a, bytes_b=bytes_b,
                                           info_a=info_a, info_b=info_b,
                                           label_a="Certificate A", label_b="Certificate B")
        except Exception as e:
            log.exception("comparison failed")
            st.error(f"Comparison could not be completed ({type(e).__name__}).")
            cmp = None
        if cmp is not None:
            st.subheader("⚖️ Comparison Verdict")
            st.markdown(f"**{cmp['summary']}**")
            st.caption(f"Changed pixels: {cmp['changed_pixel_fraction']*100:.1f}%  •  "
                       f"Mean pixel difference: {cmp['mean_pixel_diff']}  •  "
                       f"Most different regions: {', '.join(cmp['hottest_regions']) or '—'}")

            if do_verify and HAVE_VERIFY:
                try:
                    from src.verify import cross_check
                    va = cross_check(img_a, bytes_a, info_a)
                    vb = cross_check(img_b, bytes_b, info_b)
                    st.markdown(f"**Issuer verification:** A → `{va.get('status')}` · B → `{vb.get('status')}`")
                except Exception:
                    pass

            st.subheader("Per-Signal Comparison (0 = clean, 100 = strong tamper evidence)")
            st.table(cmp["signal_table"])

            st.subheader("Difference Highlights")
            d1, d2, d3 = st.columns(3)
            d1.image(cv2.cvtColor(cmp["aligned_a"], cv2.COLOR_BGR2RGB), caption="Certificate A (aligned)", use_container_width=True)
            d2.image(cv2.cvtColor(cmp["aligned_b"], cv2.COLOR_BGR2RGB), caption="Certificate B (aligned)", use_container_width=True)
            d3.image(cv2.cvtColor(cmp["diff_heatmap"], cv2.COLOR_BGR2RGB),
                     caption="Pixel difference heatmap (hot = changed)", use_container_width=True)
            d4, d5 = st.columns(2)
            d4.image(cv2.cvtColor(cmp["ela_diff_heatmap"], cv2.COLOR_BGR2RGB),
                     caption="ELA difference (compression-trace mismatch)", use_container_width=True)
            d5.markdown(f"**Certificate A:** {cmp['result_a']['authenticity_score']:.1f}/100 — {cmp['result_a']['verdict']}  \n"
                        f"**Certificate B:** {cmp['result_b']['authenticity_score']:.1f}/100 — {cmp['result_b']['verdict']}")

            with st.expander("Full forensic evidence — Certificate A"):
                show_result(cmp["result_a"])
            with st.expander("Full forensic evidence — Certificate B"):
                show_result(cmp["result_b"])

            report = {
                "summary": cmp["summary"],
                "more_authentic": cmp["more_authentic"],
                "changed_pixel_fraction": cmp["changed_pixel_fraction"],
                "mean_pixel_diff": cmp["mean_pixel_diff"],
                "hottest_regions": cmp["hottest_regions"],
                "signal_table": cmp["signal_table"],
                "certificate_a": {k: v for k, v in cmp["result_a"].items() if not isinstance(v, np.ndarray)},
                "certificate_b": {k: v for k, v in cmp["result_b"].items() if not isinstance(v, np.ndarray)},
            }
            st.download_button("⬇ Download comparison report (JSON)", json.dumps(report, indent=2),
                               file_name="certiguard_comparison.json", mime="application/json")
    else:
        st.info("Upload both certificates to run the comparison.")

# ---------------------------------------------------------------------------
with tab_batch:
    st.markdown(f"Screen **up to {MAX_BATCH} certificates at once** (images and/or PDFs) — "
                "ideal for admission or hiring batches. Results export to CSV, Excel, and a PDF summary.")
    batch_files = st.file_uploader("Upload certificates", type=UPLOAD_TYPES,
                                   accept_multiple_files=True, key="batch_upload")
    if batch_files:
        if len(batch_files) > MAX_BATCH:
            st.warning(f"{len(batch_files)} files selected — only the first {MAX_BATCH} will be processed.")
            batch_files = batch_files[:MAX_BATCH]
        if st.button(f"▶ Screen {len(batch_files)} file(s)"):
            rows = []
            progress = st.progress(0.0)
            for i, f in enumerate(batch_files):
                progress.progress((i + 1) / len(batch_files), text=f"Screening {f.name} ({i+1}/{len(batch_files)})")
                if f.size and f.size > MAX_FILE_MB * 1024 * 1024:
                    rows.append({"filename": f.name, "authenticity_score": None,
                                 "verdict": f"ERROR: file too large (>{MAX_FILE_MB} MB)",
                                 "input_class": None, "verify_status": "NOT_RUN"})
                    continue
                data = f.read()
                try:
                    img, info = load_any(data, filename=f.name)
                    result = full_analysis(img, image_bytes=data, source_info=info,
                                           do_verify=do_verify)
                    row = summarize_row(f.name, result)
                    rows.append(row)
                    remember(f.name, result)
                except Exception as e:
                    log.warning("batch file failed %s: %s", f.name, e)
                    rows.append({"filename": f.name, "authenticity_score": None,
                                 "verdict": "ERROR: could not process file",
                                 "input_class": None, "verify_status": "NOT_RUN"})
            progress.empty()
            st.session_state.batch_rows = rows

    rows = st.session_state.get("batch_rows")
    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        scored = df[df["authenticity_score"].notna()]
        n_genuine = int((scored["authenticity_score"] >= 70).sum())
        n_susp = int(((scored["authenticity_score"] >= 45) & (scored["authenticity_score"] < 70)).sum())
        n_tamp = int((scored["authenticity_score"] < 45).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Screened", len(rows))
        m2.metric("🟢 Likely genuine", n_genuine)
        m3.metric("🟡 Suspicious", n_susp)
        m4.metric("🔴 Likely tampered", n_tamp)
        st.dataframe(df, use_container_width=True)

        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Results (CSV)", df.to_csv(index=False),
                           file_name="certiguard_batch_results.csv", mime="text/csv")
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as xl:
                df.to_excel(xl, index=False, sheet_name="CertiGuard Batch")
            d2.download_button("⬇ Results (Excel)", buf.getvalue(),
                               file_name="certiguard_batch_results.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        except Exception:
            d2.caption("Excel export unavailable (openpyxl missing) — CSV works.")
        if HAVE_REPORT:
            try:
                pdf_bytes = build_batch_summary_pdf(rows)
                d3.download_button("⬇ Summary (PDF)", pdf_bytes,
                                  file_name="certiguard_batch_summary.pdf", mime="application/pdf")
            except Exception as e:
                log.warning("batch PDF failed: %s", e)
                d3.caption("PDF summary unavailable.")
        st.caption("Files scoring below 70 should be manually verified with the issuing institution.")

# ---------------------------------------------------------------------------
with tab_how:
    st.markdown("""
## How CertiGuard AI works

**Step 1 — Understand the document.** The certificate region is located (phone screenshots
include borders and UI) and its capture type is classified: *synthetic render*, *photo*, or
*digital document* (PDF/vector). Genuine statistics differ by capture type, so every later
check is calibrated per class.

**Step 2 — Five forensic signals scan the pixels** (each 0–100, higher = stronger tamper evidence):

| Signal | What it looks for |
|---|---|
| **ELA** (Error Level Analysis) | Re-compression traces — edited regions compress differently from the rest |
| **Copy-Move** | Cloned regions (e.g. a seal pasted twice) via SIFT feature matching |
| **Noise inconsistency** | White-out patches, unnaturally flat areas, and *local* inconsistencies left by AI/Canva edits |
| **Sharpness inconsistency** | Edited text is usually blurred or sharpened differently from original text |
| **AI/Editor likelihood** | FFT spectral fingerprints of AI regeneration + editor-export metadata markers |

**Step 3 — Issuer verification cross-check (ground truth).** If the document carries a
public verification code, link, or QR (e.g. `coursera.org/verify/...`), CertiGuard checks it
against the issuer's own record and compares holder name + course. A mismatch is decisive:
the score is capped low no matter how clean the pixels look. A match confirms identity —
but pixel anomalies can still flag other altered fields.

**Step 4 — Verdict + report.** Signals combine into an Authenticity Score (0–100):
🟢 ≥70 Likely Genuine · 🟡 45–69 Suspicious · 🔴 <45 Likely Tampered — with visual evidence
and a downloadable forensic PDF report.

### Honest limitations
* Same-source splices (a patch copied from an identically-produced document) can be
  undetectable from pixels alone — comparison against a reference copy is the answer there.
* Heavy recompression (WhatsApp/Telegram forwards) erases some traces; scores on such
  files carry more uncertainty.
* Thresholds are calibrated on synthetic sets plus a small number of real samples.
* CertiGuard is a **screening** tool. It is not legal proof of forgery or authenticity.

### For institutions
A REST API (`api.py`, FastAPI) exposes the same pipeline for integration into admission /
HR systems: `POST /analyze`, `POST /compare`, `GET /health`.
""")

# ---------------------------------------------------------------------------
st.divider()
st.caption("CertiGuard AI v5 · Built by Group 03 — Institute of Computing, MNSUAM "
           "(Touseef · M. Ahmad · Fawad Ahmad · Qumber Ali) · "
           "Screening tool only — suspicious results require verification by the issuing institution.")
