"""
CertiGuard AI - Forensic Tamper Detection (v4: source-class-aware scoring)
Group 03 | Institute of Computing

Five forensic signals, each scored 0-100 (100 = strong tamper evidence),
combined into an Authenticity Score (100 = likely genuine, 0 = likely tampered):

1. ELA (Error Level Analysis): re-compression error. Absolute ELA level is
   only meaningful when the image has a prior JPEG history; for
   never-compressed digital renders (PDF/vector/screenshot) it is gated down.
2. Copy-Move: SIFT self-matching, scored by the largest consistent-offset
   cluster of matches (a cloned region produces many matches sharing the
   same displacement vector; repeated letters do not).
3. Noise Inconsistency: (a) unnaturally flat background blocks (white-out
   patches), (b) background-noise coefficient of variation (uniform-noise
   renders), (c) LOCAL inconsistency trio - too-smooth blocks, noise local
   outliers, ELA local outliers (digital-class images: AI/Canva edits leave
   a locally inconsistent patch even after uniform re-export).
4. Sharpness Inconsistency: robust spread (IQR) of log Laplacian-variance
   across content blocks (edited text is blurred/sharpened differently).
5. AI/Editor-Generation Likelihood: FFT spectral fingerprints (excess
   very-high-frequency energy, flattened falloff), unnaturally low
   background noise, metadata markers. The "too clean" components are
   gated OFF for digital-native inputs, where cleanliness is expected.

v4 change (2026-12-05): SOURCE-CLASS-AWARE calibration. Real-world tests
showed a single global calibration fails both ways: a genuine Coursera
PDF render scored "Suspicious" (ELA=100, AI=55 - digital renders are
never JPEG-compressed and are naturally clean), while a Canva-AI edited
certificate scored "Likely Genuine" (uniform re-export erases global
traces). Genuine statistics differ by capture type, so the input is first
classified (quantized color count + tiny-gradient fraction):
  - SYNTHETIC: uniform-noise renders (the project's synthetic dataset)
  - PHOTO:     camera photos / screenshots of photos (rich color palette)
  - DIGITAL:   vector renders, PDF renders, screenshots of digital docs
Signal gates and combination weights then follow the class. Thresholds
were set from measured distributions on the synthetic set (40 images),
a harder synthetic set, and 4 real-world samples (2 genuine / 2 tampered:
CBS pair + Coursera PDF / Canva-AI JPG). Real-world calibration rests on
few samples - treat scores as assistive, not proof.

v4.2 change (2026-12-05): PHOTO-class strong-signal floor. A WhatsApp-
compressed copy of the Canva-AI tampered certificate scored 82.3
"Likely Genuine" on the live app: WA recompression (resize to 1600px,
JPEG ~q75, metadata stripped) homogenizes the ELA/noise traces the
DIGITAL pathway relies on, and the richer palette after recompression
(uniq 481) routes the image to PHOTO, where the one surviving signal -
sharpness inconsistency (Edge=100, edited text rendered at a different
effective sharpness) - carried only 0.08 weight and was averaged away.
Measured genuine PHOTO-class images (CBS genuine photo + WhatsApp
simulations of genuine samples) never exceed ~22 on any single signal,
while both tampered PHOTO samples max out a signal (Edge=100). So in
PHOTO class only, a single signal >= 85 now floors suspicion at 35
(authenticity capped at 65 = "Suspicious - manual review", never
"Likely Tampered" on one signal alone): overwhelming evidence in one
channel cannot be diluted by averaging. The floor is PHOTO-only
because SYNTHETIC-class genuine photo simulations legitimately reach
ELA=100 / Edge=100 (measured) - genuine statistics differ by class,
which is the premise of the v4 design. Trade-off: a genuine photo with
extreme sharpness inconsistency (e.g. a tilted, half-blurred photo of
a certificate) will land in "Suspicious" for manual review.

v5 change (2026-12-05): two more strong-evidence floors, from test
suite v2 (samples_hard2: 45 tampered + 35 genuine nastier variants;
baseline catch 8/45, FP 0/35). (1) Copy-Move >= 85 floors suspicion
at 35 in ALL classes: Copy-Move measures 0.0 on all 65 genuine test
images, while seal-clone forgeries measure 100 - averaging had
diluted them to authenticity 78 (missed). (2) SYNTHETIC-class Noise
>= 50 floors suspicion at 35: genuine flat-block clusters measure
<= 4 blocks (score <= 20); white-out text edits measure >= 12 blocks
(score >= 60). Both floors cap at "Suspicious" (authenticity 65),
never "Likely Tampered" on one signal alone. Types that remain
undetectable on the synthetic pathway (measured, stated plainly):
same-source splice, AI-region simulation, single-digit grade change,
and any edit laundered through print-scan / WhatsApp / Telegram
recompression - the transform erases the flat-patch trace. The
issuer verification-link cross-check (src/verify.py) is the decisive
layer for real documents carrying public verify codes.
"""
import cv2
import numpy as np
import io
from PIL import Image

BLOCK = 32

CLASS_WEIGHTS = {
    #            ELA   CM    Noise Edge  AI
    "SYNTHETIC": (0.18, 0.22, 0.32, 0.08, 0.20),
    "PHOTO":     (0.15, 0.22, 0.18, 0.08, 0.37),
    "DIGITAL":   (0.10, 0.20, 0.35, 0.10, 0.25),
}


def _block_stats(gray, func, block=BLOCK):
    h, w = gray.shape
    sh, sw = max(1, h // block), max(1, w // block)
    small = np.zeros((sh, sw), np.float32)
    for i in range(sh):
        for j in range(sw):
            small[i, j] = func(gray[i*block:(i+1)*block, j*block:(j+1)*block])
    full = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return full, small


def _neighbor_median(small):
    pad = np.pad(small, 1, mode='edge')
    med = np.zeros_like(small)
    for i in range(small.shape[0]):
        for j in range(small.shape[1]):
            med[i, j] = np.median(pad[i:i+3, j:j+3])
    return med


def crop_document(image_bgr):
    """Crop to the document region (largest contour) when the certificate
    occupies only part of the frame (e.g. phone screenshots with borders).
    Returns (cropped_image, was_cropped). Falls back to the full image.
    Crop offsets are snapped to multiples of 8 to preserve JPEG DCT block
    alignment (an unaligned crop destroys ELA/noise statistics)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    cnts, _ = cv2.findContours(255 - th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return image_bgr, False
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    frac = (w * h) / float(image_bgr.shape[0] * image_bgr.shape[1])
    if frac < 0.15 or frac > 0.85:
        return image_bgr, False
    pad = 8
    x0 = max(0, (x - pad) // 8 * 8)
    y0 = max(0, (y - pad) // 8 * 8)
    x1 = min(image_bgr.shape[1], (x + w + pad + 7) // 8 * 8)
    y1 = min(image_bgr.shape[0], (y + h + pad + 7) // 8 * 8)
    return image_bgr[y0:y1, x0:x1], True


def classify_input(image_bgr, source_info=None):
    """Classify capture type from palette richness + micro-gradient density.
    Measured: synthetic renders uniq~250/tiny~0.53; digital renders
    uniq 150-176/tiny 0.03-0.10; photos uniq 721-1069/tiny 0.24-0.36."""
    if source_info and source_info.get("kind") == "pdf":
        return "DIGITAL", {"uniq_colors": None, "tiny_grad_frac": None, "flat_frac": None}
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    q = (image_bgr // 16).reshape(-1, 3)
    uniq = len(np.unique(q, axis=0))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(gx, gy)
    tiny = float(np.mean((gm > 0.5) & (gm < 8)))
    flat = float(np.mean(gm < 1))
    feats = {"uniq_colors": int(uniq), "tiny_grad_frac": round(tiny, 4), "flat_frac": round(flat, 4)}
    if uniq >= 400:
        return "PHOTO", feats
    if tiny >= 0.15:
        return "SYNTHETIC", feats
    return "DIGITAL", feats


def ela_analysis(image_bgr, quality=90, scale=15):
    """ELA with background-focused scoring (v4.1).

    Global mean ELA measures 'was this image reprocessed', which benign
    resampling (resize/warp/screenshot) also triggers - causing false
    positives on genuine processed images. The score therefore uses the
    mean ELA error in BACKGROUND blocks only (double-compression leaves
    quantization error even in flat areas; single-compression genuine
    images have near-zero background error), soft-gated by block-error
    dispersion (genuine resampled images keep high dispersion because
    text error scales with content; edited+resaved images show elevated
    background error with compressed dispersion). Measured: synthetic
    genuine bg_ela 0.30-0.32/disp ~15, tampered 0.42-0.44/disp ~6,
    genuine photo-sim 0.17-0.19, resized genuine 0.42/disp 9.0."""
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=quality); buf.seek(0)
    recompressed = np.array(Image.open(buf)).astype(np.int16)
    diff = np.abs(np.array(pil).astype(np.int16) - recompressed).astype(np.float32)
    ela_gray = np.clip(diff.max(axis=2) * scale, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(ela_gray, cv2.COLORMAP_JET)
    gray_f = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    _, eb = _block_stats(diff.max(axis=2), lambda p: float(p.mean()), block=16)
    _, grad16 = _block_stats(gray_f, lambda p: float(np.mean(np.abs(cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)))), block=16)
    bg = grad16 < np.percentile(grad16, 50)
    bg_ela = float(eb[bg].mean()) if bg.sum() else 0.0
    dispersion = float(np.percentile(eb, 95) / (np.median(eb) + 0.3))
    gate = float(np.clip((9.0 - dispersion) / 3.0, 0.2, 1.0))
    score = float(np.clip((bg_ela - 0.33) / 0.08 * 100, 0, 100) * gate)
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
    uniq, seen = [], set()
    for p1, p2 in best:
        key = tuple(sorted([(round(p1[0]/10), round(p1[1]/10)), (round(p2[0]/10), round(p2[1]/10))]))
        if key not in seen:
            seen.add(key); uniq.append((p1, p2))
    cluster_size = len(best)
    if cluster_size >= 40:  # only annotate with real clone evidence
        for p1, p2 in uniq[:40]:
            cv2.circle(annotated, (int(p1[0]), int(p1[1])), 8, (0, 0, 255), 2)
            cv2.circle(annotated, (int(p2[0]), int(p2[1])), 8, (0, 0, 255), 2)
            cv2.line(annotated, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 0, 255), 1)
    # v4: threshold raised (genuine renders reach ~29 from repeated glyphs;
    # true clones measure 69-82 on the synthetic set)
    score = float(np.clip((cluster_size - 30) / 40 * 100, 0, 100))
    return annotated, cluster_size, score


def noise_inconsistency(image_bgr, input_class="SYNTHETIC"):
    """Combined noise signal. Sub-scores:
    (a) flat background blocks at 16px (Laplacian-MAD) - white-out patches.
        SYNTHETIC class only: photos/digital renders have naturally flat
        regions. Band-gated: a white-out patch is a SMALL fraction of
        background blocks; globally smooth images (blur/warp) are a
        capture property, not tampering.
    (c) local inconsistency trio - DIGITAL class only (AI/Canva edits are
        locally inconsistent vs their neighborhood even after re-export).
    (v4.1 dropped the median-residual noise-CV sub-score: it exploded
    under any benign resampling/recompression - genuine photo-sim CV
    measured 2.5-3.1 vs tampered 0.13-0.17.)
    Returns (heatmap, score, full_noise_map, sub_scores dict)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    def noise_est(patch):
        return float(np.median(np.abs(cv2.Laplacian(patch, cv2.CV_32F))) * 1.4826)
    full, small = _block_stats(gray, noise_est)
    _, grad_small = _block_stats(gray, lambda p: float(np.mean(np.abs(cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)))))

    # (a) 16px flat-block LARGEST CONNECTED CLUSTER, SYNTHETIC only,
    # band-gated by fraction. A white-out patch is one contiguous cluster
    # (measured 9-36 blocks); benign downscale scatter produces isolated
    # singletons (measured max cluster 2 on genuine screenshot-sim).
    score_a = 0.0
    flat_count = 0
    flat_frac = 0.0
    if input_class == "SYNTHETIC":
        _, lap16 = _block_stats(gray, noise_est, block=16)
        _, grad16 = _block_stats(gray, lambda p: float(np.mean(np.abs(cv2.Sobel(p, cv2.CV_32F, 1, 0, ksize=3)))), block=16)
        bg16 = grad16 < np.percentile(grad16, 60)
        med16 = float(np.median(lap16[bg16])) if bg16.sum() else 0.0
        cluster_max = 0
        if med16 > 0:
            flat_mask = (lap16 < 0.35 * med16) & bg16
            flat_count = int(flat_mask.sum())
            flat_frac = float(np.mean(lap16[bg16] < 0.35 * med16))
            n_lab, _, stats, _ = cv2.connectedComponentsWithStats(
                flat_mask.astype(np.uint8), connectivity=4)
            if n_lab > 1:
                cluster_max = int(stats[1:, cv2.CC_STAT_AREA].max())
        band = 1.0 if flat_frac < 0.08 else 0.2
        score_a = float(np.clip(cluster_max * 5, 0, 100) * band)

    # median-residual noise map (used by the DIGITAL local trio below)
    gray_u8 = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resid = np.abs(gray - cv2.medianBlur(gray_u8, 5).astype(np.float32))
    _, nb = _block_stats(resid, lambda p: float(p.std()))
    bg_mask = grad_small < np.percentile(grad_small, 60)
    vals = nb[bg_mask]
    nmed = float(np.median(vals)) if len(vals) else 0.0
    cv_noise = float(vals.std() / nmed) if nmed > 0 else 0.0
    score_b = 0.0  # dropped in v4.1 (not robust to benign resampling)

    # (c) local inconsistency trio (DIGITAL only)
    score_c = 0.0
    trio = {}
    if input_class == "DIGITAL":
        nmed_map = _neighbor_median(nb)
        smooth_frac = float(np.mean(nb < nmed_map / 2.5))
        noise_local_out = float(np.mean((nb > nmed_map * 2.5) | (nb < nmed_map / 2.5)))
        # ELA local outliers (16px blocks, pure ratio vs neighbor median)
        pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=90); buf.seek(0)
        rec = np.array(Image.open(buf)).astype(np.int16)
        diff = np.abs(np.array(pil).astype(np.int16) - rec).max(axis=2).astype(np.float32)
        _, eb = _block_stats(diff, lambda p: float(p.mean()), block=16)
        emed_map = _neighbor_median(eb)
        valid = emed_map > 1e-6
        ela_local_out = float(np.mean(valid & ((eb > emed_map * 2.0) |
                                               (eb < emed_map / 2.0))))
        trio = {"smooth_frac": round(smooth_frac, 3),
                "noise_local_out": round(noise_local_out, 3),
                "ela_local_out": round(ela_local_out, 3)}
        # max (not mean): an edit may show in only one channel. Genuine
        # digital reference (Coursera PDF) measures 0 on all three.
        parts = [np.clip((smooth_frac - 0.05) / 0.08, 0, 1),
                 np.clip((noise_local_out - 0.10) / 0.08, 0, 1),
                 np.clip((ela_local_out - 0.10) / 0.08, 0, 1)]
        score_c = float(np.clip(np.max(parts) * 100, 0, 100))

    score = float(max(score_a, score_b, score_c))
    norm = cv2.normalize(full, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    sub = {"flat_block_score": round(score_a, 1), "flat_blocks": flat_count,
           "noise_cv": round(cv_noise, 3), "noise_cv_score": round(score_b, 1),
           "local_inconsistency_score": round(score_c, 1), **trio}
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET), score, full, sub


def edge_inconsistency(image_bgr):
    """Sharpness inconsistency via robust spread of log Laplacian-variance.
    v4: IQR-based (std was too noisy - genuine renders scattered 0-70)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    full, small = _block_stats(gray, lambda p: float(cv2.Laplacian(p, cv2.CV_32F).var()))
    content = small[small > np.percentile(small, 55)]
    if len(content):
        lc = np.log1p(content)
        std_log = float(lc.std())
        iqr_log = float(np.percentile(lc, 75) - np.percentile(lc, 25))
    else:
        std_log, iqr_log = 0.0, 0.0
    # Genuine synthetic renders: std_log <= 2.35, iqr_log <= 1.90 (measured)
    score = float(max(np.clip((std_log - 2.38) / 0.12 * 100, 0, 100),
                      np.clip((iqr_log - 1.95) / 0.50 * 100, 0, 100)))
    norm = cv2.normalize(np.log1p(full), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_JET), score, full


def ai_generation_analysis(image_bgr, image_bytes=None, input_class="PHOTO", source_info=None):
    """Estimate likelihood that the image was AI-generated / AI-regenerated
    or exported from an editor (Canva/Photoshop-style pipeline).

    Features: FFT spectral fingerprints (excess very-high-frequency energy,
    flattened falloff), unnaturally low background noise, spectral
    peakiness, metadata markers (AI software tags, C2PA, PDF producer).
    v4: the "too clean" components (VHF excess, low noise) are gated down
    for DIGITAL-class inputs - genuine vector/PDF renders are naturally
    clean and crisp, which previously caused false positives.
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

    hf_score = float(np.clip((vhf_ratio - 0.07) / 0.06 * 100, 0, 100))
    falloff_score = float(np.clip((falloff_dev + 0.2) / 0.6 * 100, 0, 100))
    noise_score_ai = float(np.clip((1.2 - noise_mean) / 1.0 * 100, 0, 100))
    peak_score = float(np.clip((30 - peakiness) / 15 * 100, 0, 100))
    # Global-blur component (DIGITAL only): AI-regenerated/smoothed images
    # lack the crisp text edges of genuine digital documents. Measured
    # content-block sharpness p90: genuine digital >= 4094, AI-smoothed
    # simulation ~1322-1358.
    blur_score = 0.0
    sharp_p90 = 0.0
    if input_class == "DIGITAL":
        _, sb = _block_stats(gray_f, lambda p: float(cv2.Laplacian(p, cv2.CV_32F).var()))
        content = sb[sb > np.percentile(sb, 55)]
        sharp_p90 = float(np.percentile(content, 90)) if len(content) else 0.0
        blur_score = float(np.clip((2500 - sharp_p90) / 1500 * 100, 0, 100))
        # Genuine digital renders are naturally clean/crisp - suppress the
        # "too clean" evidence; spectral falloff + metadata still count.
        hf_score *= 0.2
        noise_score_ai *= 0.2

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
            exif_score = 30.0
    if source_info and source_info.get("kind") == "pdf":
        producer = str(source_info.get("producer", "")).lower()
        creator = str(source_info.get("creator", "")).lower()
        if any(k in producer or k in creator for k in ("canva", "photoshop", "illustrator", "figma")):
            exif_score = max(exif_score, 60.0)
            ai_markers.append("editor-pdf-producer")

    score = float(0.25 * hf_score + 0.25 * falloff_score + 0.20 * noise_score_ai
                  + 0.05 * peak_score + 0.15 * blur_score + 0.10 * exif_score)
    features = {
        "hf_ratio": round(hf_ratio, 4), "vhf_ratio": round(vhf_ratio, 4),
        "peakiness": round(peakiness, 2), "spectral_slope": round(float(slope), 3),
        "falloff_dev": round(falloff_dev, 3),
        "noise_mean": round(noise_mean, 4), "noise_cv": round(noise_cv, 3),
        "hf_score": round(hf_score, 1), "falloff_score": round(falloff_score, 1),
        "low_noise_score": round(noise_score_ai, 1), "peak_score": round(peak_score, 1),
        "blur_score": round(blur_score, 1), "sharp_p90": round(sharp_p90, 1),
        "exif_score": round(exif_score, 1),
        "software_tag": software_tag, "ai_markers": ai_markers,
    }
    return spectrum, score, features


def analyze_document(image_bgr, image_bytes=None, source_info=None, auto_crop=True):
    """Full forensic analysis. v4: auto-crops to the document region,
    classifies the capture type, applies class-aware gates/weights."""
    orig_shape = image_bgr.shape
    cropped = False
    if auto_crop:
        image_bgr, cropped = crop_document(image_bgr)
    input_class, class_feats = classify_input(image_bgr, source_info)

    ela_heat, ela_raw, _ = ela_analysis(image_bgr)
    ela_score = ela_raw * 0.1 if input_class == "DIGITAL" else ela_raw
    cm_img, cm_count, cm_score = copy_move_detection(image_bgr)
    noise_heat, noise_score, _, noise_sub = noise_inconsistency(image_bgr, input_class)
    edge_heat, edge_score, _ = edge_inconsistency(image_bgr)
    ai_spectrum, ai_score, ai_features = ai_generation_analysis(
        image_bgr, image_bytes, input_class, source_info)

    w_ela, w_cm, w_noise, w_edge, w_ai = CLASS_WEIGHTS[input_class]
    suspicion = (w_ela * ela_score + w_cm * cm_score + w_noise * noise_score
                 + w_edge * edge_score + w_ai * ai_score)
    # v4.2 PHOTO-class strong-signal floor (see module docstring): in
    # PHOTO class, genuine images measure <= ~22 on every signal, so a
    # single signal >= 85 is overwhelming evidence that averaging must
    # not dilute. Floors suspicion at 35 (authenticity <= 65).
    signal_values = {"ELA": ela_score, "Copy-Move": cm_score, "Noise": noise_score,
                     "Sharpness": edge_score, "AI/Editor": ai_score}
    strongest_signal = max(signal_values, key=signal_values.get)
    strong_floor_applied = False
    if input_class == "PHOTO" and signal_values[strongest_signal] >= 85:
        if suspicion < 35.0:
            suspicion = 35.0
            strong_floor_applied = True
    # v5 strong-evidence floors (measured on main+hard+hard2, 65 genuine):
    # Copy-Move is 0.0 on EVERY genuine image (repeated glyphs reach ~29
    # pairs, inside the score's 30-pair dead zone), while seal-clone
    # forgeries measure 100 (>=70 consistent-offset pairs). Weighted
    # averaging diluted that to authenticity 78 (missed). A Copy-Move
    # score >= 85 (>=64 pairs sharing one displacement) is a cloned
    # region, not a capture artifact - floor suspicion at 35 in ALL
    # classes (authenticity <= 65, "Suspicious", never "Tampered" alone).
    if cm_score >= 85 and suspicion < 35.0:
        suspicion = 35.0
        strong_floor_applied = True
        strongest_signal = "Copy-Move"
    # SYNTHETIC-class Noise floor: genuine flat-block clusters measure
    # <= 4 blocks (score <= 20, n=65 genuine incl. blurred/photo-sim
    # variants); white-out text edits measure >= 12 blocks (score >= 60).
    # Noise >= 50 (>= 10 contiguous flat blocks) is a white-out patch.
    # SYNTHETIC only: PHOTO is covered by the any-signal floor above and
    # DIGITAL noise is the local-inconsistency trio (different scale).
    if input_class == "SYNTHETIC" and noise_score >= 50 and suspicion < 35.0:
        suspicion = 35.0
        strong_floor_applied = True
        strongest_signal = "Noise"
    authenticity = float(np.clip(100 - suspicion, 0, 100))
    verdict = ("Likely Genuine" if authenticity >= 70 else
               "Suspicious - Manual Review Recommended" if authenticity >= 45 else "Likely Tampered")
    combined = cv2.addWeighted(ela_heat, 0.4, noise_heat, 0.3, 0)
    combined = cv2.addWeighted(combined, 0.7, edge_heat, 0.3, 0)
    overlay = cv2.addWeighted(image_bgr, 0.55, combined, 0.45, 0)
    return {
        "ela_heatmap": ela_heat, "ela_score": round(float(ela_score), 2),
        "ela_raw_score": round(float(ela_raw), 2),
        "copy_move_image": cm_img, "copy_move_matches": cm_count, "copy_move_score": round(cm_score, 2),
        "noise_heatmap": noise_heat, "noise_score": round(noise_score, 2),
        "noise_sub_scores": noise_sub,
        "edge_heatmap": edge_heat, "edge_score": round(edge_score, 2),
        "ai_spectrum": ai_spectrum, "ai_score": round(ai_score, 2),
        "ai_features": ai_features,
        "combined_overlay": overlay,
        "analyzed_image": image_bgr,
        "input_class": input_class, "class_features": class_feats,
        "document_cropped": cropped,
        "tamper_suspicion": round(float(suspicion), 2),
        "strong_signal_floor": strong_floor_applied,
        "strongest_signal": strongest_signal,
        "authenticity_score": round(authenticity, 2),
        "verdict": verdict,
    }


def compare_certificates(img_a, img_b, bytes_a=None, bytes_b=None,
                         info_a=None, info_b=None, label_a="Certificate A", label_b="Certificate B"):
    """Compare two certificates: per-signal scores, aligned difference
    heatmaps, changed-region summary, and which looks more authentic."""
    ra = analyze_document(img_a, image_bytes=bytes_a, source_info=info_a)
    rb = analyze_document(img_b, image_bytes=bytes_b, source_info=info_b)
    A, B = ra["analyzed_image"], rb["analyzed_image"]

    # Align B to A's size for pixel diff (cap width for speed)
    h, w = A.shape[:2]
    scale = min(1.0, 1600 / max(w, 1))
    if scale < 1.0:
        A_d = cv2.resize(A, (int(w * scale), int(h * scale)))
    else:
        A_d = A
    B_d = cv2.resize(B, (A_d.shape[1], A_d.shape[0]))
    diff = cv2.absdiff(A_d, B_d)
    diff_gray = diff.max(axis=2)
    diff_heat = cv2.applyColorMap(np.clip(diff_gray * 2, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    changed_frac = float(np.mean(diff_gray > 30))
    mean_diff = float(diff_gray.mean())

    # ELA difference (on aligned images)
    ea = cv2.resize(ra["ela_heatmap"], (A_d.shape[1], A_d.shape[0]))
    eb = cv2.resize(rb["ela_heatmap"], (A_d.shape[1], A_d.shape[0]))
    ela_diff = cv2.absdiff(ea, eb)

    # Hottest 3x3 cells of the pixel diff (where the documents differ most)
    cells = []
    gh, gw = A_d.shape[0] // 3, A_d.shape[1] // 3
    names = [["top-left", "top-center", "top-right"],
             ["middle-left", "center", "middle-right"],
             ["bottom-left", "bottom-center", "bottom-right"]]
    for i in range(3):
        for j in range(3):
            cell = diff_gray[i*gh:(i+1)*gh, j*gw:(j+1)*gw]
            cells.append((names[i][j], float(cell.mean())))
    cells.sort(key=lambda c: -c[1])
    hottest = [c[0] for c in cells[:3] if c[1] > 5]

    signals = [
        ("ELA (re-compression)", "ela_score"),
        ("Copy-Move (cloning)", "copy_move_score"),
        ("Noise inconsistency", "noise_score"),
        ("Sharpness inconsistency", "edge_score"),
        ("AI/Editor generation", "ai_score"),
    ]
    table = []
    reasons = []
    for name, key in signals:
        va, vb = ra[key], rb[key]
        table.append({"signal": name, label_a: va, label_b: vb, "difference": round(abs(va - vb), 1)})
        if abs(va - vb) >= 15:
            worse = label_a if va > vb else label_b
            reasons.append(f"{name}: {worse} shows much stronger tamper evidence "
                           f"({max(va, vb):.0f} vs {min(va, vb):.0f})")
    sa, sb = ra["authenticity_score"], rb["authenticity_score"]
    if abs(sa - sb) < 5:
        summary = (f"Both certificates look similarly authentic "
                   f"({label_a}: {sa:.0f}/100, {label_b}: {sb:.0f}/100).")
        more_authentic = None
    else:
        more_authentic = label_a if sa > sb else label_b
        less = label_b if sa > sb else label_a
        summary = (f"{more_authentic} looks more authentic "
                   f"({max(sa, sb):.0f}/100 vs {min(sa, sb):.0f}/100 for {less}).")
    if changed_frac > 0.02:
        summary += (f" The documents differ in {changed_frac*100:.1f}% of pixels"
                    + (f", most strongly in the {', '.join(hottest)} region(s)." if hottest else "."))
    else:
        summary += " The documents are pixel-wise very similar (same certificate, minor capture differences)."
    if reasons:
        summary += " Key signal differences: " + "; ".join(reasons) + "."

    return {
        "result_a": ra, "result_b": rb,
        "diff_heatmap": diff_heat, "ela_diff_heatmap": ela_diff,
        "aligned_a": A_d, "aligned_b": B_d,
        "changed_pixel_fraction": round(changed_frac, 4),
        "mean_pixel_diff": round(mean_diff, 2),
        "hottest_regions": hottest,
        "signal_table": table,
        "more_authentic": more_authentic,
        "summary": summary,
    }
