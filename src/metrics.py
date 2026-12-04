"""Image quality metrics: PSNR, SSIM, MSE - implemented with NumPy/OpenCV."""
import cv2
import numpy as np


def _to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img


def _match_size(a, b):
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return a, b


def mse(reference, test):
    ref, tst = _match_size(_to_gray(reference).astype(np.float64), _to_gray(test).astype(np.float64))
    return float(np.mean((ref - tst) ** 2))


def psnr(reference, test):
    m = mse(reference, test)
    if m == 0:
        return float("inf")
    return float(20 * np.log10(255.0 / np.sqrt(m)))


def ssim(reference, test):
    """Single-scale SSIM (Wang et al.) with 11x11 Gaussian window."""
    ref, tst = _match_size(_to_gray(reference).astype(np.float64), _to_gray(test).astype(np.float64))
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(ref, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(tst, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    s1 = cv2.GaussianBlur(ref ** 2, (11, 11), 1.5) - mu1_sq
    s2 = cv2.GaussianBlur(tst ** 2, (11, 11), 1.5) - mu2_sq
    s12 = cv2.GaussianBlur(ref * tst, (11, 11), 1.5) - mu12
    num = (2 * mu12 + C1) * (2 * s12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (s1 + s2 + C2)
    return float(np.mean(num / den))


def evaluate(reference, degraded, restored):
    return {
        "degraded": {"PSNR": round(psnr(reference, degraded), 2), "SSIM": round(ssim(reference, degraded), 4), "MSE": round(mse(reference, degraded), 2)},
        "restored": {"PSNR": round(psnr(reference, restored), 2), "SSIM": round(ssim(reference, restored), 4), "MSE": round(mse(reference, restored), 2)},
    }
