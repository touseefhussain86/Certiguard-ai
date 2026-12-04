"""
CertiGuard AI - Forensic Tamper Detection (v3: calibrated feature scoring)
Group 03 | Institute of Computing

Four forensic signals, each scored 0-100 (100 = strong tamper evidence),
combined into an Authenticity Score (100 = likely genuine, 0 = likely tampered):

1. ELA (Error Level Analysis): mean + max-block re-compression error.
   Double-compressed / edited images show systematically higher ELA error.
2. Copy-Move: SIFT self-matching, scored by the largest *consistent-offset*
   cluster of matches (a cloned region produces many matches sharing the
   same displacement vector; repeated letters do not).
3. Noise Inconsistency: count of unnaturally flat background blocks
   (white-out patches used to cover original text have ~zero paper noise).
4. Sharpness Inconsistency: spread of log Laplacian-variance across text
   blocks (edited text is blurred/sharpened differently).
5. AI-Generation Likelihood: FFT spectral fingerprints (excess very-high-
   frequency energy, flattened falloff), unnaturally low background noise,
   and metadata markers. Added after a real-world test (2026-12-04) showed
   signals 1-4 cannot detect AI-regenerated certificates, which have
   uniform compression/noise across the whole image.

Score calibration: thresholds below were calibrated on the project's
synthetic genuine/tampered certificate dataset (see evaluate.py), where
genuine ELA-mean ≈ 8.1 vs tampered ≈ 11.4-12.4, genuine copy-move cluster
≤ 18 vs cloned-seal ≈ 70-76, genuine flat blocks = 0 vs edited ≥ 2.
"""
import cv2
import numpy as np
import io
from PIL import Image

BLOCK = 32


def _block_stats(gray, func, block=BLOCK):
    h, w = gray.shape
    sh, sw = max(1, h // block), max(1, w // block)
    small = np.zeros((sh, sw), np.float32)
    for i in range(sh):
        for j in range(sw):
            small[i, j] = func(gray[i*block:(i+1)*block, j*block:(j+1)*block])
    full = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return full, small


def ela_analysis(image_bgr, quality=90, scale=15):
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=quality); buf.seek(0)
    recompressed = np.array(Image.open(buf)).astype(np.int16)
    diff = np.abs(np.array(pil).astype(np.int16) - recompressed).astype(np.float32)
    ela_gray = np.clip(diff.max(axis=2) * scale, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(ela_gray, cv2.COLORMAP_JET)
    _, small = _block_stats(ela_gray.astype(np.float32), lambda p: float(p.mean()))
    mean_score = np.clip((float(ela_gray.mean()) - 8.5) / 3.5 * 100, 0, 100)
    max_score = np.clip((float(small.max()) - 62) / 13 * 100, 0, 100)
    score = float(0.6 * mean_score + 0.4 * max_score)
    return heatmap, score, ela_gray


def copy_move_detection(image_bgr, min_distance=60):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(gray, None)
    annotated = image_bgr.copy()
    if des is None or len(kp) < 10:
        return annotated, 0, 0.0
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des, des, k=3)  # [0]=self, [1]=nearest other
    clusters = {}
    for group in matches:
        if len(group) < 3:
            continue
        m, n = group[1], group[2]
        if m.distance < 0.75 * n.distance:
            p1, p2 = kp[m.queryIdx].pt, kp[m.trainIdx].pt
            if np.hypot(p1[0]-p2[0], p1[1]-p2[1]) > min_distance:
                key = (round((p2[0]-p1[0]) / 15), round((p2[1]-p1[1]) / 15))
                clusters.setdefault(key, []).append((p1, p2))
    if not clusters:
        return annotated, 0, 0.0
    best_key = max(clusters, key=lambda k: len(clusters[k]))
    best = clusters[best_key]
    # Deduplicate symmetric pairs within the best cluster
    uniq, seen = [], set()
    for p1, p2 in best:
        key = tuple(sorted([(round(p1[0]/10), round(p1[1]/10)), (round(p2[0]/10), round(p2[1]/10))]))
        if key not in seen:
            seen.add(key); uniq.append((p1, p2))
    cluster_size = len(best)  # raw consistent-offset matches (calibration basis)
    if cluster_size >= 25:  # only annotate when there is real clone evidence
        for p1, p2 in uniq[:40]:
            cv2.circle(annotated, (int(p1[0]), int(p1[1])), 8, (0, 0, 255), 2)
            cv2.circle(annotated, (int(p2[0]), int(p2[1])), 8, (0, 0, 255), 2)
            cv2.line(annotated, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 0, 255), 1)
    score = float(np.clip((cluster_size - 20) / 50 * 100, 0, 100))
    return annotated, cluster_size, score


def noise_inconsistency(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    def noise_est(patch):
        return float(np.median(np.abs(cv2.Laplacian(patch, cv2.CV_32F))) * 1.4826)
    full, small = _block_stats(gray, noise_est)
    _, grad_small = _block_stats(gray, lambda p: float(np.mean(np.abs(cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)))))
    bg_mask = grad_small < np.percentile(grad_small, 60)
    med = float(np.median(small[bg_mask])) if bg_mask.sum() else 1.0
    flat_count = int(np.sum(small[bg_mask] < 0.35 * med)) if med > 0 else 0
    score = float(np.clip(flat_count * 25, 0, 100))
    norm = cv2.normalize(full, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET), score, full


def edge_inconsistency(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    full, small = _block_stats(gray, lambda p: float(cv2.Laplacian(p, cv2.CV_32F).var()))
    content = small[small > np.percentile(small, 55)]
    std_log = float(np.log1p(content).std()) if len(content) else 0.0
    score = float(np.clip((std_log - 2.25) / 0.15 * 100, 0, 100))
    norm = cv2.normalize(np.log1p(full), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET), score, full


def ai_generation_analysis(image_bgr, image_bytes=None):
    """Estimate likelihood that the image was AI-generated / AI-regenerated.

    Classic tamper signals (ELA, noise inconsistency) fail on AI-edited
    images because the whole image is regenerated with uniform compression
    and noise. This signal instead looks for statistical fingerprints of
    AI generation:

    a. FFT frequency analysis (512x512): AI upsampling leaves excess
       very-high-frequency energy and a flattened spectral falloff.
    b. Unnaturally low background noise: regenerated images are far
       cleaner than camera photos / screenshots of real documents.
    c. Spectral peakiness: AI spectra are smoother (fewer sharp peaks).
    d. Metadata: an AI-editor Software tag / embedded AI marker in the
       file bytes is strong evidence (missing EXIF alone is NOT scored,
       since screenshots and synthetic renders also lack EXIF).

    Returns (spectrum_image, score 0-100, features dict).
    Calibration basis (measured 2026-12-04): AI-edited real certificate
    vhf_ratio=0.132, falloff_dev=+0.43, noise_mean=0.15 vs genuine real
    certificate 0.052 / -0.13 / 0.93 and synthetic dataset (40 imgs)
    0.059-0.062 / -1.45..-1.30 / 3.05-3.20. NOTE: thresholds are anchored
    on a single AI-edited example - treat as indicative, not proof.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(gray, (512, 512)).astype(np.float32)
    g = g - g.mean()
    F = np.fft.fftshift(np.fft.fft2(g))
    mag = np.abs(F)
    logmag = np.log1p(mag)
    spectrum = cv2.applyColorMap(
        cv2.normalize(logmag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        cv2.COLORMAP_JET)
    y, x = np.ogrid[:512, :512]
    r = np.hypot(x - 256, y - 256) / 256.0
    power = mag ** 2
    total = float(power[r > 0.02].sum()) or 1.0
    hf_ratio = float(power[r > 0.5].sum() / total)
    vhf_ratio = float(power[r > 0.75].sum() / total)
    annulus = mag[(r > 0.45) & (r < 1.0)]
    peakiness = float(annulus.max() / (np.median(annulus) + 1e-9))
    radii = np.linspace(0.02, 1.0, 40)
    prof = np.array([float(np.mean(power[(r >= radii[i]) & (r < radii[i + 1])]))
                     if ((r >= radii[i]) & (r < radii[i + 1])).sum() else 0.0
                     for i in range(len(radii) - 1)])
    mid = (radii[:-1] > 0.05) & (radii[:-1] < 0.3)
    slope, intercept = np.polyfit(np.log(radii[:-1][mid]), np.log(prof[mid] + 1e-9), 1)
    high = (radii[:-1] > 0.5) & (radii[:-1] < 1.0)
    pred = np.exp(intercept + slope * np.log(radii[:-1][high]))
    falloff_dev = float(np.mean(np.log(prof[high] + 1e-9) - np.log(pred + 1e-9)))

    gray_f = gray.astype(np.float32)
    _, small = _block_stats(gray_f, lambda p: float(np.median(np.abs(cv2.Laplacian(p, cv2.CV_32F))) * 1.4826))
    _, grad_small = _block_stats(gray_f, lambda p: float(np.mean(np.abs(cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)))))
    bg = grad_small < np.percentile(grad_small, 60)
    vals = small[bg]
    noise_mean = float(np.mean(vals)) if len(vals) else 0.0
    noise_cv = float(np.std(vals) / noise_mean) if noise_mean > 0 else 0.0

    # Component scores (0-100), thresholds from measured calibration data above
    hf_score = float(np.clip((vhf_ratio - 0.07) / 0.06 * 100, 0, 100))
    falloff_score = float(np.clip((falloff_dev + 0.2) / 0.6 * 100, 0, 100))
    noise_score_ai = float(np.clip((1.2 - noise_mean) / 1.0 * 100, 0, 100))
    peak_score = float(np.clip((30 - peakiness) / 15 * 100, 0, 100))

    exif_score = 0.0
    software_tag = ""
    ai_markers = []
    if image_bytes is not None:
        try:
            pil = Image.open(io.BytesIO(image_bytes))
            software_tag = str((pil.getexif() or {}).get(305, ""))
        except Exception:
            pass
        for marker in (b"Stable Diffusion", b"Midjourney", b"DALL", b"Firefly",
                       b"Imagen", b"Gemini", b"ChatGPT", b"OpenAI", b"SynthID", b"c2pa"):
            if marker in image_bytes:
                ai_markers.append(marker.decode())
        if ai_markers or any(k in software_tag.lower() for k in ("ai", "gemini", "chatgpt", "midjourney", "stable")):
            exif_score = 100.0
        elif software_tag:
            exif_score = 30.0  # edited in software, not necessarily AI

    score = float(0.30 * hf_score + 0.30 * falloff_score + 0.25 * noise_score_ai
                  + 0.05 * peak_score + 0.10 * exif_score)
    features = {
        "hf_ratio": round(hf_ratio, 4), "vhf_ratio": round(vhf_ratio, 4),
        "peakiness": round(peakiness, 2), "spectral_slope": round(float(slope), 3),
        "falloff_dev": round(falloff_dev, 3),
        "noise_mean": round(noise_mean, 4), "noise_cv": round(noise_cv, 3),
        "hf_score": round(hf_score, 1), "falloff_score": round(falloff_score, 1),
        "low_noise_score": round(noise_score_ai, 1), "peak_score": round(peak_score, 1),
        "exif_score": round(exif_score, 1),
        "software_tag": software_tag, "ai_markers": ai_markers,
    }
    return spectrum, score, features


def analyze_document(image_bgr, image_bytes=None):
    ela_heat, ela_score, _ = ela_analysis(image_bgr)
    cm_img, cm_count, cm_score = copy_move_detection(image_bgr)
    noise_heat, noise_score, _ = noise_inconsistency(image_bgr)
    edge_heat, edge_score, _ = edge_inconsistency(image_bgr)
    ai_spectrum, ai_score, ai_features = ai_generation_analysis(image_bgr, image_bytes)

    # Original 4-signal weights scaled by 0.8; AI-generation signal takes 0.20
    suspicion = (0.32 * ela_score + 0.24 * cm_score + 0.16 * noise_score
                 + 0.08 * edge_score + 0.20 * ai_score)
    authenticity = float(np.clip(100 - suspicion, 0, 100))
    verdict = ("Likely Genuine" if authenticity >= 70 else
               "Suspicious - Manual Review Recommended" if authenticity >= 45 else "Likely Tampered")
    combined = cv2.addWeighted(ela_heat, 0.4, noise_heat, 0.3, 0)
    combined = cv2.addWeighted(combined, 0.7, edge_heat, 0.3, 0)
    overlay = cv2.addWeighted(image_bgr, 0.55, combined, 0.45, 0)
    return {
        "ela_heatmap": ela_heat, "ela_score": round(ela_score, 2),
        "copy_move_image": cm_img, "copy_move_matches": cm_count, "copy_move_score": round(cm_score, 2),
        "noise_heatmap": noise_heat, "noise_score": round(noise_score, 2),
        "edge_heatmap": edge_heat, "edge_score": round(edge_score, 2),
        "ai_spectrum": ai_spectrum, "ai_score": round(ai_score, 2),
        "ai_features": ai_features,
        "combined_overlay": overlay,
        "tamper_suspicion": round(float(suspicion), 2),
        "authenticity_score": round(authenticity, 2),
        "verdict": verdict,
    }
