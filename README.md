# CertiGuard AI — Restoration & Forgery Detection of Academic Certificates

**Group 03 | Muhammad Nawaz Sharif University of Agriculture, Multan — Department of Computer Science**
**BS Computer Science, 5th Semester, Section B | Subject: Digital Image Processing | Teacher: Sir Shehryar**
**Topic:** Document Image Processing and Restoration
**Members:** Touseef (2024-uam-1877) · M. Ahmad (2024-uam-1885) · Fawad Ahmad (2024-uam-1857) · Qumber Ali (2024-uam-1904)

CertiGuard AI first **restores** a degraded certificate/official document, then
**checks whether it has been forged** — producing an authenticity score (0–100)
with visual forensic evidence.

## How It Works

```
Certificate Image
  ├─ FORENSIC ANALYSIS (on original)
  │    1. ELA (Error Level Analysis) — re-compression error statistics
  │    2. Copy-Move Detection — SIFT self-matching, consistent-offset clustering
  │    3. AI-Generation Likelihood — FFT spectrum, noise level, EXIF check
  │    4. Noise Inconsistency — unnaturally flat white-out patch detection
  │    5. Sharpness Inconsistency — Laplacian-variance spread across text blocks
  │    → Weighted Authenticity Score + Verdict + Heatmaps
  └─ RESTORATION (for readability & OCR)
       Perspective/Deskew → Shadow Removal → Denoise → CLAHE → Binarize → OCR
```

**Signal weights:** ELA 32% · Copy-Move 24% · AI-Generation 20% · Noise 16% · Sharpness 8%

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
| Genuine authenticity scores | 92.8 – 100 (avg 97.2) |
| Tampered authenticity scores | 44.1 – 68.0 (avg 57.3) |
| Detection per tamper type | 100% for all 4 types |
| Real-world case study | AI-edited cert 63.6 Suspicious (AI score 88.9) vs genuine 78.4 Likely Genuine (AI score 12.0) |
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
streamlit run app.py           # web app
python run_cli.py samples/tampered/tampered_01_edited_marks.jpg output/
```

## Project Structure

```
CertiGuard_AI_Group03/
├── app.py                  # Streamlit web application
├── run_cli.py              # Command-line interface
├── generate_samples.py     # Genuine + tampered dataset generator
├── evaluate.py             # Detection + restoration evaluation
├── requirements.txt
├── src/
│   ├── forensic.py         # ELA, copy-move (SIFT), AI-generation (FFT), noise & sharpness analysis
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

- Thresholds are calibrated on synthetic data; real-world validation needs a
  larger, diverse forgery dataset.
- The AI-generation signal separates the one real AI-edited example available
  to us, but its thresholds are calibrated on that single example —
  generalization to other AI generators/editors is unproven. Deep-learning
  forgery detectors remain future work.
- Next steps: JPEG-ghost analysis, PRNU sensor fingerprinting, QR/blockchain
  certificate verification, Urdu-script certificate support.
