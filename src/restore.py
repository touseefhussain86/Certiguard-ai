"""
DocuRestore AI - Core Restoration Pipeline
Group 03 | Institute of Computing
Topic: Document Image Processing and Restoration

Pipeline stages:
1. Document detection & perspective correction
2. Deskew
3. Shadow / uneven illumination removal
4. Denoising
5. Contrast enhancement (CLAHE)
6. Adaptive binarization (Sauvola-style + adaptive Gaussian)
7. Inpainting for stains / tears (Telea)
8. Sharpening & super-resolution upscale
"""
import cv2
import numpy as np


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def perspective_correction(image):
    """Detect document contour and warp to top-down view. Falls back to original."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image, False
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    h, w = gray.shape
    for cnt in contours[:5]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.25 * h * w:
            rect = order_points(approx.reshape(4, 2).astype("float32"))
            (tl, tr, br, bl) = rect
            width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
            height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
            if width < 100 or height < 100:
                continue
            dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype="float32")
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(image, M, (width, height))
            return warped, True
    return image, False


def deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(bw)
    if coords is None:
        return image, 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return image, float(angle)
    (h, w) = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, float(angle)


def remove_shadow(image):
    """Remove uneven illumination/shadow via background estimation (division).
    Background is estimated with a large morphological closing so text strokes
    do not leak into the background estimate."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (0, 0), 8)
    bg = np.maximum(bg, 1)
    normalized = cv2.divide(gray, bg, scale=255)
    return normalized


def denoise(gray):
    return cv2.fastNlMeansDenoising(gray, None, h=7, templateWindowSize=7, searchWindowSize=21)


def enhance_contrast(gray):
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    return clahe.apply(gray)


def adaptive_binarize(gray, block_size=31, C=12):
    gray = cv2.medianBlur(gray, 3)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block_size, C)
    # Remove isolated speckle noise
    return cv2.medianBlur(binary, 3)


def sauvola_binarize(gray, window=25, k=0.2, R=128):
    """Sauvola local thresholding - classic document binarization."""
    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, -1, (window, window))
    sqmean = cv2.boxFilter(gray_f ** 2, -1, (window, window))
    std = np.sqrt(np.maximum(sqmean - mean ** 2, 0))
    thresh = mean * (1 + k * (std / R - 1))
    return np.where(gray_f > thresh, 255, 0).astype(np.uint8)


def inpaint_stains(image_bgr, gray):
    """Detect large stain blobs (connected components >> text stroke size) and inpaint them.
    Text strokes are small/thin, stains are large filled regions, so we keep only
    very large components to avoid damaging text."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    closed = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    diff = cv2.absdiff(closed, gray)
    _, mask = cv2.threshold(diff, 60, 255, cv2.THRESH_BINARY)
    # Keep only large filled components (stains), drop text-sized components
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] > 8000:  # stain-sized only
            clean_mask[labels == i] = 255
    clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    ratio = np.count_nonzero(clean_mask) / clean_mask.size
    if ratio < 0.002 or ratio > 0.30:
        return image_bgr, clean_mask, False
    inpainted = cv2.inpaint(image_bgr, clean_mask, 10, cv2.INPAINT_TELEA)
    return inpainted, clean_mask, True


def sharpen(gray):
    """Mild unsharp masking - enhances edges without halo artifacts."""
    blurred = cv2.GaussianBlur(gray, (0, 0), 2)
    return cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)


def upscale(gray, scale=2):
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def restore_document(image_bgr, do_perspective=True, do_inpaint=True, binarize_method="adaptive"):
    """
    Full restoration pipeline. Returns dict with every intermediate stage
    so the UI/report can show before/after for each step.
    """
    stages = {}
    stages["original"] = image_bgr.copy()
    current = image_bgr.copy()
    info = {}

    if do_perspective:
        current, ok = perspective_correction(current)
        info["perspective_corrected"] = ok
        stages["perspective"] = current.copy()

    current, angle = deskew(current)
    info["deskew_angle"] = round(angle, 2)
    stages["deskewed"] = current.copy()

    if do_inpaint:
        gray_tmp = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        current, mask, applied = inpaint_stains(current, gray_tmp)
        info["inpainting_applied"] = applied
        stages["inpainted"] = current.copy()

    gray = remove_shadow(current)
    stages["shadow_removed"] = gray.copy()

    gray = denoise(gray)
    stages["denoised"] = gray.copy()

    gray = enhance_contrast(gray)
    stages["contrast_enhanced"] = gray.copy()

    if binarize_method == "sauvola":
        binary = sauvola_binarize(gray)
    elif binarize_method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        binary = adaptive_binarize(gray)
    stages["binarized"] = binary.copy()

    restored = sharpen(gray)
    stages["restored_gray"] = restored.copy()
    stages["final_binary"] = binary.copy()

    info["input_size"] = f"{image_bgr.shape[1]}x{image_bgr.shape[0]}"
    info["output_size"] = f"{restored.shape[1]}x{restored.shape[0]}"
    return stages, info
