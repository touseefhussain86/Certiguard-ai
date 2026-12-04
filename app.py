"""
CertiGuard AI - Streamlit Web Application
Group 03 | MNSUAM — BS CS 5th Semester, Section B
Members: Touseef, M. Ahmad, Fawad Ahmad, Qumber Ali
Topic: Document Image Processing and Restoration

Restoration + Forgery Detection of Academic Certificates & Official Documents.
Run:  streamlit run app.py
"""
import cv2, numpy as np, streamlit as st, os, sys, json
sys.path.insert(0, os.path.dirname(__file__))
from src.restore import restore_document
from src.forensic import analyze_document
from src.ocr import extract_text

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

uploaded = st.file_uploader("Upload a certificate / official document image", type=["png", "jpg", "jpeg", "bmp"])
c1, c2 = st.columns(2)
use_genuine = c1.button("Use sample: GENUINE certificate")
use_tampered = c2.button("Use sample: TAMPERED certificate")

img_bgr = None
img_bytes = None
if uploaded:
    img_bytes = uploaded.read()
    img_bgr = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
elif use_genuine:
    p = os.path.join(os.path.dirname(__file__), "samples", "genuine", "genuine_01.jpg")
    img_bgr = cv2.imread(p) if os.path.exists(p) else None
    if img_bgr is None: st.error("Samples not found. Run: python generate_samples.py")
    else: img_bytes = open(p, "rb").read()
elif use_tampered:
    import glob
    files = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "samples", "tampered", "*.jpg")))
    img_bgr = cv2.imread(files[0]) if files else None
    if img_bgr is None: st.error("Samples not found. Run: python generate_samples.py")
    else: img_bytes = open(files[0], "rb").read()

if img_bgr is not None:
    with st.spinner("Running forensic analysis..."):
        result = analyze_document(img_bgr, image_bytes=img_bytes)

    score = result["authenticity_score"]
    verdict = result["verdict"]
    color = "🟢" if score >= 70 else ("🟡" if score >= 45 else "🔴")
    st.subheader(f"{color} Authenticity Score: {score:.1f} / 100 — {verdict}")
    st.progress(int(score))

    st.subheader("Forensic Evidence")
    cols = st.columns(3)
    cols[0].image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Uploaded document", use_container_width=True)
    cols[1].image(cv2.cvtColor(result["combined_overlay"], cv2.COLOR_BGR2RGB), caption="Combined forensic overlay (hot = suspicious)", use_container_width=True)
    cols[2].image(cv2.cvtColor(result["copy_move_image"], cv2.COLOR_BGR2RGB), caption=f"Copy-move detection ({result['copy_move_matches']} clone pairs)", use_container_width=True)
    cols2 = st.columns(3)
    cols2[0].image(cv2.cvtColor(result["ela_heatmap"], cv2.COLOR_BGR2RGB), caption=f"ELA heatmap (score {result['ela_score']})", use_container_width=True)
    cols2[1].image(cv2.cvtColor(result["noise_heatmap"], cv2.COLOR_BGR2RGB), caption=f"Noise inconsistency (score {result['noise_score']})", use_container_width=True)
    cols2[2].image(cv2.cvtColor(result["edge_heatmap"], cv2.COLOR_BGR2RGB), caption=f"Edge/sharpness inconsistency (score {result['edge_score']})", use_container_width=True)
    cols3 = st.columns(3)
    cols3[0].image(cv2.cvtColor(result["ai_spectrum"], cv2.COLOR_BGR2RGB), caption=f"AI-generation FFT spectrum (AI score {result['ai_score']})", use_container_width=True)
    cols3[1].metric("AI-Generation Likelihood", f"{result['ai_score']:.1f} / 100",
                    help="FFT spectral fingerprints + unnaturally low noise + metadata markers. "
                         "High values suggest the image was AI-generated/regenerated.")
    cols3[2].json(result["ai_features"])

    st.json({k: v for k, v in result.items() if not isinstance(v, np.ndarray)})

    if show_restored:
        st.subheader("Restored Document")
        stages, info = restore_document(img_bgr)
        a, b = st.columns(2)
        a.image(stages["restored_gray"], caption="Restored (grayscale)", use_container_width=True)
        b.image(stages["final_binary"], caption="Binarized (OCR-ready)", use_container_width=True)
        ok, buf = cv2.imencode(".png", stages["final_binary"])
        st.download_button("⬇ Download restored document", buf.tobytes(), file_name="restored_certificate.png", mime="image/png")
        if run_ocr:
            text, engine = extract_text(stages["final_binary"])
            st.text_area(f"Extracted certificate data ({engine})", text, height=220)

    report = {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}
    st.download_button("⬇ Download forensic report (JSON)", json.dumps(report, indent=2),
                       file_name="certiguard_report.json", mime="application/json")
    st.caption("⚠️ CertiGuard AI is an assistive forensic tool. Suspicious results require manual verification by the issuing institution.")
else:
    st.info("Upload a certificate, or use a built-in genuine/tampered sample to see the detection in action.")
    st.markdown("""
    **How it works:** ELA Heatmap → Copy-Move (SIFT) Detection → Noise Inconsistency →
    Edge Inconsistency → Weighted Authenticity Score → Restoration → OCR Extraction
    """)
