"""CertiGuard test suite v2 generator (hard2) — bigger, nastier evaluation set.

Generates samples_hard2/genuine/ and samples_hard2/tampered/ with
deterministic seeds and FRESH names/courses/seeds (disjoint from the main
samples/ and samples_hard/ sets). Reuses src.certificate.make_certificate
renderer and make_photo_like where they exist; all other tampers/transforms
are implemented here so genuine and tampered variants share identical
transform code (paired comparison).

Tampered (5 each, h2_<type>_<nn>.jpg):
  font_edit, grade_change, seal_clone, ai_region, splice,
  print_scan, whatsapp, telegram, screenshot (0.6x/1.4x mixed)
Genuine (5 each, h2g_<type>_<nn>.jpg), same transforms, NO tampering:
  print_scan, whatsapp, telegram, screenshot (0.6x/1.4x mixed),
  photo, recompressed (double JPEG q85->q75), resized (0.5x)

Pipeline note (mirrors generate_dataset/generate_hard_dataset):
  tampered = base cert -> JPEG q90 roundtrip -> tamper -> [transform] -> save
  genuine  = base cert -> [transform] -> save
  (recompressed genuine is explicitly double-JPEG q85->q75)
The extra JPEG generation for tampered files is inherent to editing a
prior file and is part of the measured trace. See manifest.json.

WhatsApp note: base certs are 1400px on the long edge, already <=1600,
so the WA resize is a no-op here (WA never upscales); WA = recompress
to JPEG q70 via PIL with no EXIF. Telegram resizes 1400->1280, q82.

Run: ~/workspace/.venv_docurestore/bin/python generate_hard2.py
Only writes under samples_hard2/. Does not modify any existing file.
"""
import os
import sys
import io
import json
import time
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.certificate import make_certificate, make_photo_like

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_GENUINE = os.path.join(BASE_DIR, "samples_hard2", "genuine")
OUT_TAMPERED = os.path.join(BASE_DIR, "samples_hard2", "tampered")
MANIFEST_PATH = os.path.join(BASE_DIR, "samples_hard2", "manifest.json")

# Fresh pools — disjoint from src.certificate.NAMES / COURSES.
FRESH_NAMES = [
    "Hassan Raza", "Mahnoor Fatima", "Ahmed Raza", "Zainab Tariq",
    "Hamza Sheikh", "Iqra Bibi", "Shahid Mehmood", "Areeba Khan",
    "Danish Ali", "Maryam Aslam", "Waqas Ahmad", "Sana Tariq",
]
FRESH_COURSES = [
    "Data Structures", "Operating Systems", "Database Systems",
    "Computer Networks", "Artificial Intelligence", "Software Engineering",
]

SEED_BASE = 77000  # disjoint from main (42..) / hard (123..) / restore (999)

FONT_CANDIDATES_SERIF = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]
FONT_CANDIDATES_SANS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]


def find_font_path(serif=False):
    cands = FONT_CANDIDATES_SERIF if serif else FONT_CANDIDATES_SANS
    for p in cands:
        if os.path.exists(p):
            return p
    # matplotlib fallback (DejaVu ships with matplotlib)
    try:
        import matplotlib
        mp = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf",
                          "DejaVuSerif.ttf" if serif else "DejaVuSans.ttf")
        if os.path.exists(mp):
            return mp
    except Exception:
        pass
    return None


SERIF_PATH = find_font_path(serif=True)
SANS_PATH = find_font_path(serif=False)


def load_pil_font(size, serif=False):
    path = SERIF_PATH if serif else SANS_PATH
    if path is None:
        return None
    return ImageFont.truetype(path, int(size))


def fit_pil_font(text, target_w, serif=False):
    """Pick a PIL font size whose rendered width best matches target_w."""
    path = SERIF_PATH if serif else SANS_PATH
    if path is None:
        return None
    best, best_err = None, None
    for size in range(18, 91):
        f = ImageFont.truetype(path, size)
        bbox = f.getbbox(text)
        w = bbox[2] - bbox[0]
        err = abs(w - target_w)
        if best_err is None or err < best_err:
            best, best_err = f, err
    return best


def jpeg_roundtrip(img_bgr, quality=90):
    ok, enc = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def save_jpeg_cv2(img_bgr, path, quality=90):
    ok = cv2.imwrite(path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"cv2.imwrite failed: {path}")


def save_jpeg_pil(img_bgr, path, quality=70):
    """Save via PIL with no EXIF (messaging-app style)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, format="JPEG", quality=int(quality))


def draw_pil_text(img_bgr, text, x, y, font, color_rgb=(20, 20, 20)):
    """Draw text with PIL at top-left (x, y). Returns new BGR image."""
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.text((int(x), int(y)), text, font=font, fill=color_rgb)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def blur_patch(img_bgr, x0, y0, x1, y1, k=3):
    """Slight Gaussian blur over a patch (edge blending, as in tamper_marks)."""
    out = img_bgr.copy()
    h, w = out.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    patch = out[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = cv2.GaussianBlur(patch, (k, k), 0)
    return out


def base_cert(seed, rng):
    """Fresh certificate via the shared renderer. Returns (img, meta)."""
    name = rng.choice(FRESH_NAMES)
    marks_int = rng.randint(55, 95)
    grade = "A" if marks_int >= 85 else ("B" if marks_int >= 70 else "C")
    course = rng.choice(FRESH_COURSES)
    roll = f"CS-2024-{rng.randint(1, 999):03d}"
    img = make_certificate(name=name, roll=roll, marks=str(marks_int),
                           grade=grade, course=course, seed=int(seed))
    meta = {"name": name, "roll": roll, "marks": str(marks_int),
            "grade": grade, "course": course, "cert_seed": int(seed)}
    return img, meta


# ---------------------------------------------------------------- tampers

def tamper_font_edit(img_bgr, meta, rng, target="name"):
    """White-out name or marks region, re-render with PIL ImageFont
    (DejaVu; cv2 Hershey fallback), matched size/color, blur patch edges."""
    out = img_bgr.copy()
    detail = {"target": target}
    if target == "name":
        old = meta["name"]
        choices = [n for n in FRESH_NAMES if n != old]
        new = rng.choice(choices)
        (tw, th), _ = cv2.getTextSize(old, cv2.FONT_HERSHEY_COMPLEX, 1.4, 3)
        # White-out box matches tamper_name geometry.
        cv2.rectangle(out, (470, 375), (980, 430), (252, 252, 252), -1)
        font = fit_pil_font(new, tw, serif=True)
        if font is not None:
            out = draw_pil_text(out, new, 480, 382, font)
            detail["renderer"] = f"PIL:{os.path.basename(SERIF_PATH)}"
        else:
            cv2.putText(out, new, (480, 420), cv2.FONT_HERSHEY_COMPLEX, 1.4, (20, 20, 20), 3)
            detail["renderer"] = "cv2:HersheyComplex(fallback)"
        out = blur_patch(out, 465, 370, 985, 435, k=3)
        detail.update({"old": old, "new": new})
    else:  # marks
        old_m = meta["marks"]
        new_int = min(99, int(old_m) + rng.randint(8, 20))
        if new_int == int(old_m):
            new_int = int(old_m) - 5
        new_m = str(new_int)
        old_line = f"Marks Obtained: {old_m} / 100"
        new_line = f"Marks Obtained: {new_m} / 100"
        (tw, th), _ = cv2.getTextSize(old_line, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        cv2.rectangle(out, (495, 645), (920, 690), (252, 252, 252), -1)
        font = fit_pil_font(new_line, tw, serif=False)
        if font is not None:
            out = draw_pil_text(out, new_line, 500, 650, font)
            detail["renderer"] = f"PIL:{os.path.basename(SANS_PATH)}"
        else:
            cv2.putText(out, new_line, (500, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
            detail["renderer"] = "cv2:HersheySimplex(fallback)"
        out = blur_patch(out, 490, 640, 925, 695, k=3)
        detail.update({"old": old_m, "new": new_m})
    return out, detail


def tamper_grade_change(img_bgr, meta, rng, mode="marks_digit"):
    """Alter a single marks digit or grade character: cover only the
    digit/character bbox, redraw with the SAME Hershey style as the
    original renderer (hardest small-footprint edit). No blur."""
    out = img_bgr.copy()
    detail = {"mode": mode}
    if mode == "marks_digit":
        old_m = meta["marks"]  # always 2 digits (55-95)
        pos = rng.randint(0, 1)
        old_d = old_m[pos]
        # Prefer inflating the mark.
        if pos == 0 and old_d != "9":
            new_d = "9"
        elif pos == 1 and old_d != "9":
            new_d = str(min(9, int(old_d) + rng.randint(2, 5)))
            if new_d == old_d:
                new_d = "9"
        else:
            new_d = rng.choice([d for d in "0123456789" if d != old_d])
        new_m = old_m[:pos] + new_d + old_m[pos + 1:]
        if new_m == old_m:  # safety
            new_m = "99" if old_m != "99" else "88"
            pos = 0
        prefix = "Marks Obtained: "
        (pw, _), _ = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        (dw, _), _ = cv2.getTextSize(old_m[0], cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        x = 500 + pw + pos * dw
        # Cover only the digit cell (baseline y=680, cap height ~27).
        cv2.rectangle(out, (x - 2, 680 - 30), (x + dw + 2, 680 + 6), (252, 252, 252), -1)
        cv2.putText(out, new_m[pos], (x, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
        detail.update({"old": old_m, "new": new_m, "digit_pos": pos})
    else:  # grade_letter
        old_g = meta["grade"]
        new_g = {"C": "A", "B": "A", "A": "A+"}.get(old_g, "A")
        prefix = "Grade: "
        (pw, _), _ = cv2.getTextSize(prefix, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        (gw, _), _ = cv2.getTextSize(old_g, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        x = 620 + pw
        cv2.rectangle(out, (x - 2, 740 - 30), (x + gw + 26, 740 + 6), (252, 252, 252), -1)
        cv2.putText(out, new_g, (x, 740), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
        detail.update({"old": old_g, "new": new_g})
    detail["renderer"] = "cv2:HersheySimplex(same-style)"
    return out, detail


def tamper_seal_clone(img_bgr, rng, mode="seal", idx=0):
    """Copy-move: paste seal region to a second location, or duplicate
    the signature block. Hard paste (no feathering), as in the main set."""
    out = img_bgr.copy()
    detail = {"mode": mode}
    if mode == "seal":
        seal = img_bgr[725:895, 145:315].copy()  # 170x170, seal center (230,810)
        dests = [(1085, 725), (1100, 120), (1050, 450), (1085, 725), (1100, 120)]
        dx, dy = dests[idx % len(dests)]
        out[dy:dy + 170, dx:dx + 170] = seal
        detail.update({"src": [145, 725, 315, 895], "dst_xy": [dx, dy]})
    else:  # signature duplicate
        sig = img_bgr[800:890, 940:1260].copy()  # 90x320: line + caption
        dests = [(100, 880), (480, 880)]
        dx, dy = dests[idx % len(dests)]
        out[dy:dy + 90, dx:dx + 320] = sig
        detail.update({"src": [940, 800, 1260, 890], "dst_xy": [dx, dy]})
    return out, detail


def tamper_ai_region(img_bgr, meta, rng, seed, target="name"):
    """Simulate AI regeneration of one text region: inpaint over the
    text strokes, re-render with PIL, add noise matched to the paper
    (sigma=3, as in make_certificate), mild blur + sharpen."""
    nrng = np.random.default_rng(int(seed) + 4242)
    out = img_bgr.copy()
    detail = {"target": target}
    if target == "name":
        x0, y0, x1, y1 = 465, 370, 985, 435
        old = meta["name"]
        new = rng.choice([n for n in FRESH_NAMES if n != old])
        (tw, _), _ = cv2.getTextSize(old, cv2.FONT_HERSHEY_COMPLEX, 1.4, 3)
        detail.update({"old": old, "new": new})
    else:
        x0, y0, x1, y1 = 490, 640, 925, 695
        old_m = meta["marks"]
        new_int = min(99, int(old_m) + rng.randint(8, 20))
        if new_int == int(old_m):
            new_int = int(old_m) - 5
        new = f"Marks Obtained: {new_int} / 100"
        (tw, _), _ = cv2.getTextSize(f"Marks Obtained: {old_m} / 100",
                                      cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
        detail.update({"old": old_m, "new": str(new_int)})
    # Inpaint mask: dark text pixels inside the region, dilated.
    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, np.uint8)
    region_gray = gray[y0:y1, x0:x1]
    mask[y0:y1, x0:x1] = np.where(region_gray < 140, 255, 0).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
    out = cv2.inpaint(out, mask, 6, cv2.INPAINT_TELEA)
    # Re-render text.
    if target == "name":
        font = fit_pil_font(new, tw, serif=True)
        if font is not None:
            out = draw_pil_text(out, new, 480, 382, font)
            detail["renderer"] = f"PIL:{os.path.basename(SERIF_PATH)}"
        else:
            cv2.putText(out, new, (480, 420), cv2.FONT_HERSHEY_COMPLEX, 1.4, (20, 20, 20), 3)
            detail["renderer"] = "cv2:HersheyComplex(fallback)"
    else:
        font = fit_pil_font(new, tw, serif=False)
        if font is not None:
            out = draw_pil_text(out, new, 500, 650, font)
            detail["renderer"] = f"PIL:{os.path.basename(SANS_PATH)}"
        else:
            cv2.putText(out, new, (500, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
            detail["renderer"] = "cv2:HersheySimplex(fallback)"
    # Matched noise + mild blur/sharpen over the regenerated patch.
    patch = out[y0:y1, x0:x1].astype(np.float32)
    patch = patch + nrng.normal(0, 3.0, patch.shape).astype(np.float32)
    patch = np.clip(patch, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(patch, (3, 3), 0)
    patch = cv2.addWeighted(patch, 1.4, blurred, -0.4, 0)  # mild unsharp
    out[y0:y1, x0:x1] = patch
    detail["inpaint"] = "cv2.INPAINT_TELEA r=6, text-pixel mask dilated x2"
    detail["post"] = "noise sigma=3.0 + unsharp(1.4/-0.4, blur 3x3)"
    return out, detail


def tamper_splice(img_bgr, donor_bgr, region="name"):
    """Same-source splice: paste a block from ANOTHER certificate made
    by the same renderer. Hard paste, no blending (hardest case)."""
    out = img_bgr.copy()
    if region == "name":
        patch = donor_bgr[370:435, 465:985].copy()
        out[370:435, 465:985] = patch
        box = [465, 370, 985, 435]
    else:
        patch = donor_bgr[640:695, 490:925].copy()
        out[640:695, 490:925] = patch
        box = [490, 640, 925, 695]
    return out, {"region": region, "box": box}


# ------------------------------------------------------------- transforms

def transform_print_scan(img_bgr, seed):
    """Print-and-scan simulation: perspective warp, slight rotation,
    brightness gradient, Gaussian blur, sensor noise. (Saved q80.)"""
    rng = np.random.default_rng(int(seed) + 777)
    h, w = img_bgr.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    off = rng.integers(-22, 23, size=(4, 2)).astype(np.float32)
    dst = src + off
    dst[:, 0] = np.clip(dst[:, 0], 0, w - 1)
    dst[:, 1] = np.clip(dst[:, 1], 0, h - 1)
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img_bgr, M, (w, h), borderValue=(255, 255, 255))
    angle = float(rng.uniform(-1.5, 1.5))
    R = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(out, R, (w, h), borderValue=(255, 255, 255))
    grad = np.linspace(0.85, 1.05, w, dtype=np.float32)[None, :, None]
    if rng.random() < 0.5:
        grad = grad[:, ::-1, :]
    out = np.clip(out.astype(np.float32) * grad + rng.normal(0, 4.5, out.shape),
                  0, 255).astype(np.uint8)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return out, {"angle_deg": round(angle, 2), "noise_sigma": 4.5,
                 "gradient": "0.85->1.05 across width"}


def resize_long_edge(img_bgr, max_edge):
    h, w = img_bgr.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img_bgr.copy(), 1.0
    s = max_edge / float(long_edge)
    return cv2.resize(img_bgr, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA), s


def transform_screenshot(img_bgr, scale):
    """Phone-screenshot simulation: cert scaled (0.6x or 1.4x) centered
    on a plain white canvas with margins. (Saved q90.)"""
    h, w = img_bgr.shape[:2]
    nw, nh = int(round(w * scale)), int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    small = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    mx, my = 50, 100
    canvas = np.full((nh + 2 * my, nw + 2 * mx, 3), 255, np.uint8)
    canvas[my:my + nh, mx:mx + nw] = small
    return canvas, {"scale": scale, "margin_xy": [mx, my], "canvas": "white 255"}


# ------------------------------------------------------------------- main

def main():
    t0 = time.time()
    os.makedirs(OUT_GENUINE, exist_ok=True)
    os.makedirs(OUT_TAMPERED, exist_ok=True)
    print(f"PIL fonts: serif={SERIF_PATH} sans={SANS_PATH}")

    records = []

    tamper_types = ["font_edit", "grade_change", "seal_clone", "ai_region",
                    "splice", "print_scan", "whatsapp", "telegram", "screenshot"]
    genuine_types = ["print_scan", "whatsapp", "telegram", "screenshot",
                     "photo", "recompressed", "resized"]
    shot_scales = [0.6, 1.4, 0.6, 1.4, 0.6]  # nn=1..5, both scales covered

    # ---------------- tampered ----------------
    for ti, ttype in enumerate(tamper_types):
        for nn in range(1, 6):
            seed = SEED_BASE + ti * 1000 + nn * 17
            rng = random.Random(seed)
            base, meta = base_cert(seed, rng)
            base_rt = jpeg_roundtrip(base, 90)
            detail = {}
            save_quality, saver = 90, "cv2"
            if ttype == "font_edit":
                target = "name" if nn % 2 == 1 else "marks"
                img, detail = tamper_font_edit(base_rt, meta, rng, target=target)
            elif ttype == "grade_change":
                mode = "marks_digit" if nn in (1, 3, 5) else "grade_letter"
                img, detail = tamper_grade_change(base_rt, meta, rng, mode=mode)
            elif ttype == "seal_clone":
                mode = "seal" if nn in (1, 2, 3) else "signature"
                img, detail = tamper_seal_clone(base_rt, rng, mode=mode, idx=nn - 1)
            elif ttype == "ai_region":
                target = "name" if nn % 2 == 1 else "marks"
                img, detail = tamper_ai_region(base_rt, meta, rng, seed, target=target)
            elif ttype == "splice":
                donor_seed = seed + 900000  # disjoint from tampered (77k) & genuine (577k) ranges
                drng = random.Random(donor_seed)
                donor, dmeta = base_cert(donor_seed, drng)
                # Guarantee donor differs in the spliced field.
                tries = 0
                while dmeta["name"] == meta["name"] and tries < 20:
                    donor, dmeta = base_cert(donor_seed + tries + 1, drng)
                    tries += 1
                donor_rt = jpeg_roundtrip(donor, 90)
                region = "name" if nn in (1, 2, 3) else "marks"
                img, detail = tamper_splice(base_rt, donor_rt, region=region)
                detail["donor"] = dmeta
            elif ttype in ("print_scan", "whatsapp", "telegram", "screenshot"):
                target = "name" if nn % 2 == 1 else "marks"
                edited, ed = tamper_font_edit(base_rt, meta, rng, target=target)
                detail["font_edit"] = ed
                if ttype == "print_scan":
                    img, td = transform_print_scan(edited, seed)
                    detail["transform"] = td
                    save_quality, saver = 80, "cv2"
                elif ttype == "whatsapp":
                    img, s = resize_long_edge(edited, 1600)
                    detail["transform"] = {"max_edge": 1600, "scale_applied": s}
                    save_quality, saver = 70, "pil"
                elif ttype == "telegram":
                    img, s = resize_long_edge(edited, 1280)
                    detail["transform"] = {"max_edge": 1280, "scale_applied": round(s, 4)}
                    save_quality, saver = 82, "pil"
                else:  # screenshot
                    scale = shot_scales[nn - 1]
                    img, td = transform_screenshot(edited, scale)
                    detail["transform"] = td
                    save_quality, saver = 90, "cv2"
            else:
                raise ValueError(ttype)
            fname = f"h2_{ttype}_{nn:02d}.jpg"
            path = os.path.join(OUT_TAMPERED, fname)
            if saver == "pil":
                save_jpeg_pil(img, path, quality=save_quality)
            else:
                save_jpeg_cv2(img, path, quality=save_quality)
            records.append({"file": f"samples_hard2/tampered/{fname}", "label": 1,
                            "type": ttype, "seed": seed, "base": meta,
                            "detail": detail, "save_quality": save_quality,
                            "saver": saver, "shape_hw": list(img.shape[:2])})
            print(f"TAMPERED {fname:32s} seed={seed} q={save_quality}({saver}) {img.shape[1]}x{img.shape[0]}")

    # ---------------- genuine ----------------
    for vi, vtype in enumerate(genuine_types):
        for nn in range(1, 6):
            seed = SEED_BASE + 500000 + vi * 1000 + nn * 17
            rng = random.Random(seed)
            base, meta = base_cert(seed, rng)
            detail = {}
            save_quality, saver = 90, "cv2"
            if vtype == "print_scan":
                img, td = transform_print_scan(base, seed)
                detail["transform"] = td
                save_quality, saver = 80, "cv2"
            elif vtype == "whatsapp":
                img, s = resize_long_edge(base, 1600)
                detail["transform"] = {"max_edge": 1600, "scale_applied": s}
                save_quality, saver = 70, "pil"
            elif vtype == "telegram":
                img, s = resize_long_edge(base, 1280)
                detail["transform"] = {"max_edge": 1280, "scale_applied": round(s, 4)}
                save_quality, saver = 82, "pil"
            elif vtype == "screenshot":
                scale = shot_scales[nn - 1]
                img, td = transform_screenshot(base, scale)
                detail["transform"] = td
                save_quality, saver = 90, "cv2"
            elif vtype == "photo":
                img = make_photo_like(base, seed=int(seed))
                detail["transform"] = {"fn": "src.certificate.make_photo_like"}
                save_quality, saver = 82, "cv2"
            elif vtype == "recompressed":
                img = jpeg_roundtrip(base, 85)  # first generation; saved q75 below
                detail["transform"] = {"double_jpeg": "q85 roundtrip -> save q75"}
                save_quality, saver = 75, "cv2"
            elif vtype == "resized":
                img = cv2.resize(base, (base.shape[1] // 2, base.shape[0] // 2),
                                 interpolation=cv2.INTER_AREA)
                detail["transform"] = {"scale": 0.5}
                save_quality, saver = 90, "cv2"
            else:
                raise ValueError(vtype)
            fname = f"h2g_{vtype}_{nn:02d}.jpg"
            path = os.path.join(OUT_GENUINE, fname)
            if saver == "pil":
                save_jpeg_pil(img, path, quality=save_quality)
            else:
                save_jpeg_cv2(img, path, quality=save_quality)
            records.append({"file": f"samples_hard2/genuine/{fname}", "label": 0,
                            "type": vtype, "seed": seed, "base": meta,
                            "detail": detail, "save_quality": save_quality,
                            "saver": saver, "shape_hw": list(img.shape[:2])})
            print(f"GENUINE  {fname:32s} seed={seed} q={save_quality}({saver}) {img.shape[1]}x{img.shape[0]}")

    comp_t = {t: sum(1 for r in records if r["label"] == 1 and r["type"] == t) for t in tamper_types}
    comp_g = {t: sum(1 for r in records if r["label"] == 0 and r["type"] == t) for t in genuine_types}
    manifest = {
        "suite": "CertiGuard hard2 (v2)",
        "seed_base": SEED_BASE,
        "fonts": {"serif": SERIF_PATH, "sans": SANS_PATH},
        "fresh_names": FRESH_NAMES, "fresh_courses": FRESH_COURSES,
        "composition": {"tampered": comp_t, "genuine": comp_g,
                        "tampered_total": sum(comp_t.values()),
                        "genuine_total": sum(comp_g.values())},
        "pipeline": ("tampered: base -> JPEG q90 roundtrip -> tamper -> [transform] -> save; "
                     "genuine: base -> [transform] -> save (recompressed: q85 roundtrip -> q75)"),
        "notes": ("WhatsApp resize is a no-op at 1400px (<=1600, never upscales): WA = PIL JPEG q70, no EXIF. "
                  "Telegram resizes 1400->1280, PIL q82. Screenshot scales by nn: "
                  "01=0.6x, 02=1.4x, 03=0.6x, 04=1.4x, 05=0.6x (both genuine and tampered)."),
        "records": records,
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nComposition tampered: {comp_t} total={sum(comp_t.values())}")
    print(f"Composition genuine:  {comp_g} total={sum(comp_g.values())}")
    print(f"Manifest: {MANIFEST_PATH}")
    print(f"Generation time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
