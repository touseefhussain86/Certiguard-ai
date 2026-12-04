"""
CertiGuard AI - Streamlit Web Application (v4)
Group 03 | MNSUAM — BS CS 5th Semester, Section B
Members: Touseef, M. Ahmad, Fawad Ahmad, Qumber Ali
Topic: Document Image Processing and Restoration

Restoration + Forgery Detection of Academic Certificates & Official Documents.
Supports image + PDF uploads, source-class-aware forensic scoring
(synthetic render / photo / digital document), and two-certificate comparison.
Run:  streamlit run app.py
"""
import cv2, numpy as np, streamlit as st, os, sys, json, re
sys.path.insert(0, os.path.dirname(__file__))
from src.restore import restore_document
from src.forensic import analyze_document, compare_certificates
from src.ocr import extract_text
from src.pdfio import load_any, is_pdf, pdf_page_count

st.set_page_config(page_title="CertiGuard AI - Group 03", layout="wide")
st.title("🛡️ CertiGuard AI")
st.caption("Restoration & Forgery Detection of Academic Certificates  •  Group 03 — MNSUAM, BS CS 5th Semester Section B")
st.write("**Members:** Touseef • M. Ahmad • Fawad Ahmad • Qumber Ali")
st.warning("🎓 **Educational demo** — a university course project (Digital Image Processing, Group 03). "
           "Scores are assistive estimates from image-forensics signals, **not** official verification. "
           "Suspicious results require manual verification by the issuing institution.")

# Auto-generate built-in samples on first run (e.g. fresh cloud deploy)
_samples_dir = os.path.join(os.path.dirname(__file__), "samples", "genuine")
if not os.path.isdir(_samples_dir) or not os.listdir(_samples_dir):
    with st.spinner("Preparing built-in sample certificates (first run only)..."):
        from src.certificate import generate_dataset
        generate_dataset(n_genuine=20, n_tampered=20)

with st.sidebar:
    st.header("Settings")
    run_ocr = st.checkbox("Extract certificate data (OCR)", True)
    show_restored = st.checkbox("Show restored document", True)

UPLOAD_TYPES = ["png", "jpg", "jpeg", "bmp", "pdf"]


def read_upload(uploaded, key_prefix):
    """Read an uploaded image/PDF. Returns (img_bgr, raw_bytes, info) or (None,None,None)."""
    if uploaded is None:
        return None, None, None
    data = uploaded.read()
    page = 0
    if is_pdf(data):
        try:
            n = pdf_page_count(data)
        except Exception as e:
            st.error(f"Could not read PDF: {e}")
            return None, None, None
        if n > 1:
            page = st.selectbox(f"PDF page ({uploaded.name})", list(range(1, n + 1)),
                                key=f"{key_prefix}_page") - 1
    try:
        img, info = load_any(data, filename=uploaded.name, page=page)
    except Exception as e:
        st.error(f"Could not load file: {e}")
        return None, None, None
    return img, data, info


def find_verify_links(text):
    links = re.findall(r"(?:https?://)?(?:www\.)?[\w.-]+\.[a-z]{2,}/verify[^\s\"']*", text, flags=re.I)
    codes = re.findall(r"verify[/: ]+([A-Za-z0-9]{6,})", text)
    return links, codes


def show_result(result, img_bgr, heading=""):
    score = result["authenticity_score"]
    verdict = result["verdict"]
    color = "🟢" if score >= 70 else ("🟡" if score >= 45 else "🔴")
    if heading:
        st.markdown(f"### {heading}")
    st.subheader(f"{color} Authenticity Score: {score:.1f} / 100 — {verdict}")
    st.progress(int(score))
    st.caption(f"Input class: **{result['input_class']}**"
               + ("  •  document region auto-cropped" if result["document_cropped"] else "")
               + f"  •  ELA {result['ela_score']} · Copy-Move {result['copy_move_score']} · "
                 f"Noise {result['noise_score']} · Sharpness {result['edge_score']} · AI/Editor {result['ai_score']}")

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
    st.json({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})


tab_single, tab_compare = st.tabs(["🔍 Single Certificate", "⚖️ Compare Two Certificates"])

# ---------------------------------------------------------------------------
with tab_single:
    uploaded = st.file_uploader("Upload a certificate / official document (image or PDF)",
                                type=UPLOAD_TYPES, key="single_upload")
    c1, c2 = st.columns(2)
    use_genuine = c1.button("Use sample: GENUINE certificate")
    use_tampered = c2.button("Use sample: TAMPERED certificate")

    img_bgr, img_bytes, info = read_upload(uploaded, "single")
    if img_bgr is None and use_genuine:
        p = os.path.join(os.path.dirname(__file__), "samples", "genuine", "genuine_01.jpg")
        if os.path.exists(p):
            img_bytes = open(p, "rb").read()
            img_bgr, info = load_any(img_bytes, filename=p)
        else:
            st.error("Samples not found. Run: python generate_samples.py")
    elif img_bgr is None and use_tampered:
        import glob
        files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "samples", "tampered", "*.jpg")))
        if files:
            img_bytes = open(files[0], "rb").read()
            img_bgr, info = load_any(img_bytes, filename=files[0])
        else:
            st.error("Samples not found. Run: python generate_samples.py")

    if info and info.get("kind") == "pdf":
        st.info(f"📄 PDF loaded: page {info['page'] + 1} of {info['pages']} "
                f"(producer: {info.get('producer') or 'unknown'}, creator: {info.get('creator') or 'unknown'})")

    if img_bgr is not None:
        with st.spinner("Running forensic analysis..."):
            result = analyze_document(img_bgr, image_bytes=img_bytes, source_info=info)
        show_result(result, img_bgr)

        if show_restored:
            st.subheader("Restored Document")
            stages, _info = restore_document(result["analyzed_image"])
            a, b = st.columns(2)
            a.image(stages["restored_gray"], caption="Restored (grayscale)", use_container_width=True)
            b.image(stages["final_binary"], caption="Binarized (OCR-ready)", use_container_width=True)
            ok, buf = cv2.imencode(".png", stages["final_binary"])
            st.download_button("⬇ Download restored document", buf.tobytes(),
                               file_name="restored_certificate.png", mime="image/png")
            if run_ocr:
                text, engine = extract_text(stages["final_binary"])
                st.text_area(f"Extracted certificate data ({engine})", text, height=220)
                links, codes = find_verify_links(text)
                if links or codes:
                    st.info("🔗 Verification reference found in document: "
                            + ", ".join(links + [f"code {c}" for c in codes])
                            + " — always confirm it on the issuer's official website.")

        report = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
        st.download_button("⬇ Download forensic report (JSON)", json.dumps(report, indent=2),
                           file_name="certiguard_report.json", mime="application/json")
        st.caption("⚠️ CertiGuard AI is an assistive forensic tool. Suspicious results require manual verification by the issuing institution.")
    else:
        st.info("Upload a certificate (image or PDF), or use a built-in genuine/tampered sample to see the detection in action.")
        st.markdown("""
        **How it works:** Document auto-crop → Source-class detection (render / photo / digital) →
        ELA Heatmap → Copy-Move (SIFT) → Noise Inconsistency (incl. local AI/Canva-edit traces) →
        Sharpness Inconsistency → AI/Editor Spectral Analysis → Class-weighted Authenticity Score →
        Restoration → OCR Extraction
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
        with st.spinner("Analyzing both certificates..."):
            cmp = compare_certificates(img_a, img_b, bytes_a=bytes_a, bytes_b=bytes_b,
                                       info_a=info_a, info_b=info_b,
                                       label_a="Certificate A", label_b="Certificate B")
        st.subheader("⚖️ Comparison Verdict")
        st.markdown(f"**{cmp['summary']}**")
        st.caption(f"Changed pixels: {cmp['changed_pixel_fraction']*100:.1f}%  •  "
                   f"Mean pixel difference: {cmp['mean_pixel_diff']}  •  "
                   f"Most different regions: {', '.join(cmp['hottest_regions']) or '—'}")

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
            show_result(cmp["result_a"], img_a)
        with st.expander("Full forensic evidence — Certificate B"):
            show_result(cmp["result_b"], img_b)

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
