# CertiGuard AI — Restoration & Forgery Detection of Academic Certificates

**Group 03 | Muhammad Nawaz Sharif University of Agriculture, Multan — Department of Computer Science**
**BS Computer Science, 5th Semester, Section B | Subject: Digital Image Processing | Teacher: Sir Shehryar**
**Topic:** Document Image Processing and Restoration
**Members:** Touseef (2024-uam-1877) · M. Ahmad (2024-uam-1885) · Fawad Ahmad (2024-uam-1857) · Qumber Ali (2024-uam-1904)

CertiGuard AI first **restores** a degraded certificate/official document, then
**checks whether it has been forged** — producing an authenticity score (0–100)
with visual forensic evidence. **v5** adds the decisive layer: an **issuer
verification-link cross-check** (public verify codes checked against the
issuer's own record), **batch screening**, **forensic PDF reports**, and a
**REST API** for institutional integration — taking CertiGuard from a semester
project toward a deployable screening product.

## How It Works

```
Certificate Image or PDF
  ├─ FORENSIC ANALYSIS (on original)
  │    0. Input classification — SYNTHETIC / PHOTO / DIGITAL capture class
  │    1. ELA (Error Level Analysis) — background-region re-compression error
  │    2. Copy-Move Detection — SIFT self-matching, consistent-offset clustering
  │    3. AI-Generation Likelihood — FFT spectrum, noise level, EXIF check
  │    4. Noise Inconsistency — flat white-out patches + local inconsistency
  │    5. Sharpness Inconsistency — Laplacian-variance spread across text blocks
  │    → Class-weighted Authenticity Score + Verdict + Heatmaps
  ├─ ISSUER VERIFICATION CROSS-CHECK (v5, ground truth when available)
  │    Extract verify code/URL/QR (PDF text layer → OCR → QR decode)
  │    → check issuer record (Coursera live; generic verify URLs)
  │    → VERIFIED / MISMATCH / NOT_FOUND / UNREACHABLE / NO_REFERENCE
  │    → decisive score adjustment (MISMATCH caps at 12, NOT_FOUND at 30,
  │      VERIFIED floors at 88 unless pixel evidence is extreme)
  ├─ COMPARISON MODE — two certificates side by side (scores, diff heatmaps)
  ├─ BATCH MODE (v5) — up to 20 files, results table, CSV/Excel/PDF export
  ├─ FORENSIC PDF REPORT (v5) — per-analysis downloadable report
  ├─ REST API (v5) — FastAPI: POST /analyze, POST /compare, GET /health
  └─ RESTORATION (for readability & OCR)
       Perspective/Deskew → Shadow Removal → Denoise → CLAHE → Binarize → OCR
```

**Signal weights (per input class, ELA / Copy-Move / Noise / Sharpness / AI):**
SYNTHETIC 18/22/32/8/20 · PHOTO 15/22/18/8/37 · DIGITAL 10/20/35/10/25

**New in v4:** source-class-aware scoring, document auto-crop, background-ELA,
rebuilt noise signal (largest connected flat-block cluster), DIGITAL
local-inconsistency analysis (catches Canva/AI edits), PDF upload (PyMuPDF,
200 DPI render, page picker, producer-metadata check), and a
two-certificate comparison mode.

**New in v4.2/v5:** PHOTO-class strong-signal floor (WhatsApp-compressed
forgeries: one overwhelming signal can no longer be averaged away),
Copy-Move + SYNTHETIC-Noise strong-evidence floors (from test suite v2),
issuer verification-link cross-check with decisive weighting, batch
screening (≤20 files + CSV/Excel/PDF export), forensic PDF reports,
FastAPI REST API, product-grade UI with plain-English verdicts and
session history, and a nastier 80-image test suite v2 with per-type
catch rates.

**Verdicts:** ≥70 Likely Genuine · 45–69 Suspicious (manual review) · <45 Likely Tampered

## Verified Results (synthetic dataset: 20 genuine + 20 tampered certificates)

Tampering types: edited marks, edited name, edited grade, copy-moved seal.

| Metric | Result |
|---|---|
| Accuracy | **100%** |
| Precision | **100%** |
| Recall | **100%** |
| F1-Score | **100%** |
| Confusion matrix | TP=20, TN=20, FP=0, FN=0 |
| Genuine authenticity scores | 99.2 – 100 (avg 99.9) |
| Tampered authenticity scores | 42.0 – 67.6 (avg 56.0) |
| Score margin (genuine min − tampered max) | 31.6 points |
| Detection per tamper type | 100% for all 4 types |
| Hard set (25 images, built to break it) | 76% accuracy · 100% precision (0 false positives) · 60% recall — genuine variants 10/10 pass; matched-font edits, Canva-sim & AI-smooth-sim all caught; same-source splice/clone missed (honest limit) |
| Real-world case studies (4/4 correct) | CBS genuine photo 96.3 Likely Genuine vs AI-edited 64.7 Suspicious; genuine Coursera certificate PDF 91.3 Likely Genuine vs Canva-AI-edited certificate 65.0 Suspicious (caught) |
| Test suite v2 (80 images: 45 tampered / 35 genuine, 9 tamper types + 7 genuine variants) | **62.5% accuracy · 100% precision (0 false positives) · 33.3% recall** — font_edit 100%, seal_clone 100%, screenshot 100% caught; same-source splice, AI-region sim, single-digit grade change, and edits laundered via print-scan/WhatsApp/Telegram recompression remain undetectable by pixel signals (0/5 each, stated plainly). v5 floors lifted recall 17.8% → 33.3% with zero regressions on all other suites |
| Issuer verification demo (real Coursera pair) | Genuine PDF → **VERIFIED** (holder + course match issuer record, 91.3); Canva-AI-edited copy → **NOT_FOUND** (its verify code has no issuer record; pixel 65.0 → capped 30.0) |
| Restoration PSNR | 12.86 → **18.38 dB** |
| Restoration SSIM | 0.796 → **0.830** |

> ⚠️ Honest scope note: these results are on our controlled synthetic dataset,
> where ground truth is known. Real-world forgeries vary in sophistication;
> CertiGuard AI is an *assistive* screening tool — suspicious documents still
> require verification by the issuing institution. See the report, Section 6.

## How to Run

```bash
pip install -r requirements.txt
# Install Tesseract OCR: https://github.com/tesseract-ocr/tesseract

python generate_samples.py     # 20 genuine + 20 tampered certificates
python evaluate.py             # full evaluation -> output/evaluation_results.json
python generate_hard2.py       # test suite v2 (80 nastier images)
python evaluate_hard2.py       # per-type catch/FP rates -> output/evaluation_hard2.json
streamlit run app.py           # web app (verify, compare, batch, how-it-works)
python run_cli.py samples/tampered/tampered_01_edited_marks.jpg output/
python run_cli.py certificate.pdf output/ --page=1      # PDF input
python run_cli.py cert_a.jpg output/ --compare cert_b.jpg  # two-certificate comparison
python run_cli.py certificate.pdf output/ --report-pdf  # + forensic PDF report (verify on by default)
python run_cli.py certificate.jpg output/ --no-verify   # skip issuer network check
python -m src.verify certificate.pdf                    # verification cross-check only (JSON)

# REST API (separate deps; Streamlit Cloud serves the UI)
pip install -r requirements-api.txt
uvicorn api:app --host 0.0.0.0 --port 8000
curl -F file=@certificate.pdf http://localhost:8000/analyze
```

## Project Structure

```
CertiGuard_AI_Group03/
├── app.py                  # Streamlit web application (verify / compare / batch / how-it-works)
├── api.py                  # FastAPI REST API (POST /analyze, /compare, GET /health)
├── run_cli.py              # Command-line interface (verify + PDF report flags)
├── generate_samples.py     # Genuine + tampered dataset generator
├── generate_hard2.py       # Test suite v2 generator (80 nastier images)
├── evaluate.py             # Detection + restoration evaluation
├── evaluate_hard2.py       # Test suite v2 per-type catch/FP evaluation
├── requirements.txt
├── requirements-api.txt    # API-only deps (fastapi, uvicorn)
├── src/
│   ├── forensic.py         # Class-aware ELA, copy-move (SIFT), AI-generation (FFT), noise & sharpness analysis + strong-evidence floors
│   ├── verify.py           # Issuer verification-link cross-check (Coursera live, QR, OCR code recovery)
│   ├── pipeline.py         # Full pipeline: forensic + verification + decisive score adjustment
│   ├── report.py           # Forensic PDF report + batch summary PDF (reportlab)
│   ├── pdfio.py            # PDF rendering (PyMuPDF) + producer-metadata check
│   ├── certificate.py      # Certificate generator + tampering simulator
│   ├── restore.py          # Restoration pipeline (8 stages)
│   ├── metrics.py          # PSNR, SSIM, MSE
│   └── ocr.py              # Tesseract/EasyOCR wrapper
├── samples/genuine/        # 20 genuine certificates (JPG)
├── samples/tampered/       # 20 tampered certificates (4 tamper types)
├── output/                 # Forensic heatmaps, restored images, results JSON
├── docs/                   # Complete project report (PDF)
└── presentation/           # Viva presentation (PPTX)
```

## Work Division

| Member | Responsibility |
|---|---|
| Touseef | Project lead, restoration pipeline, authenticity scoring, Streamlit app |
| M. Ahmad | ELA + noise inconsistency detection |
| Fawad Ahmad | Copy-move (SIFT) + sharpness inconsistency detection |
| Qumber Ali | OCR extraction, evaluation (accuracy/precision/recall), documentation |

## Limitations & Future Work

- Thresholds are calibrated on synthetic data plus a few real samples
  (1 genuine PDF, 1 Canva-AI edit, 1 AI edit, 1 genuine photo); real-world
  validation needs a larger, diverse forgery dataset.
- Same-source splice and texture-clone inpainting are missed (0/3 each on
  the hard set; 0/5 splice + 0/5 AI-region sim on test suite v2): when a
  patch comes from an identically-generated source, single-image forensics
  has almost nothing to detect. Comparison mode against a reference
  certificate is the practical answer.
- Edits laundered through print-scan or WhatsApp/Telegram recompression
  are missed on the synthetic pathway (0/5 each on test suite v2): the
  transform erases the flat-patch/noise traces. On real documents the
  verification-link cross-check is the decisive counter.
- Verification cross-check needs a legible code (PDF text layer, high-res
  image, or QR). Low-resolution screenshots may yield NO_REFERENCE;
  OCR-read codes are checked with confusion-variant retries and the
  uncertainty is disclosed in the result.
- Canva/AI edit detection currently lands at "Suspicious — manual review",
  not "Likely Tampered" — appropriate for a single-image claim.
- Heavily warped genuine photos are the main false-positive risk
  (genuine minimum across all suites: 74.0/100 — zero false positives
  measured on 65 genuine test images + 4 real samples).
- Deep-learning forgery detectors remain future work.
- Next steps: more issuer integrations (edX, Udemy, university portals),
  JPEG-ghost analysis, PRNU sensor fingerprinting, Urdu-script
  certificate support, API auth/rate-limiting for public deployment.
