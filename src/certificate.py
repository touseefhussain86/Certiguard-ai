"""Synthetic certificate generator + tampering simulator.
Creates realistic academic certificates and tampered versions with known ground truth,
so forgery detection can be evaluated objectively (accuracy / precision / recall)."""
import cv2
import numpy as np
import random

NAMES = ["Touseef Ahmad", "M. Ahmad Khan", "Fawad Ahmad", "Qumber Ali", "Ali Hassan", "Fatima Noor",
         "Usman Tariq", "Ayesha Malik", "Bilal Hussain", "Hira Shahid"]
COURSES = ["Document Image Processing", "Computer Vision", "Digital Image Processing", "Machine Learning"]


def make_certificate(name="Touseef Ahmad", roll="CS-2023-047", marks="92", grade="A",
                     course="Document Image Processing", seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((1000, 1400, 3), 252, np.uint8)
    # Border
    cv2.rectangle(img, (40, 40), (1360, 960), (92, 58, 27), 6)
    cv2.rectangle(img, (60, 60), (1340, 940), (182, 117, 46), 2)
    font = cv2.FONT_HERSHEY_SIMPLEX
    serif = cv2.FONT_HERSHEY_COMPLEX
    cv2.putText(img, "INSTITUTE OF COMPUTING", (380, 160), serif, 1.5, (92, 58, 27), 4)
    cv2.putText(img, "Certificate of Achievement", (430, 240), serif, 1.2, (182, 117, 46), 3)
    cv2.line(img, (350, 270), (1050, 270), (182, 117, 46), 2)
    cv2.putText(img, "This is to certify that", (520, 340), font, 0.9, (60, 60, 60), 2)
    cv2.putText(img, name, (480, 420), serif, 1.4, (20, 20, 20), 3)
    cv2.putText(img, f"Roll No: {roll}", (560, 480), font, 0.9, (40, 40, 40), 2)
    cv2.putText(img, f"has successfully completed the course", (430, 550), font, 0.85, (60, 60, 60), 2)
    cv2.putText(img, course, (480, 610), serif, 1.0, (20, 20, 20), 2)
    cv2.putText(img, f"Marks Obtained: {marks} / 100", (500, 680), font, 1.0, (20, 20, 20), 3)
    cv2.putText(img, f"Grade: {grade}", (620, 740), font, 1.0, (20, 20, 20), 3)
    # Seal (circle with text) - bottom left
    cv2.circle(img, (230, 810), 85, (92, 58, 27), 4)
    cv2.circle(img, (230, 810), 68, (182, 117, 46), 2)
    cv2.putText(img, "SEAL", (195, 820), font, 0.8, (92, 58, 27), 3)
    # Signature - bottom right
    cv2.putText(img, "Controller of Examinations", (950, 870), font, 0.7, (40, 40, 40), 2)
    cv2.line(img, (950, 830), (1250, 830), (40, 40, 40), 2)
    # Slight paper texture noise so ELA/noise analysis has a realistic baseline
    noise = rng.normal(0, 3, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img


def save_jpeg(img, path, quality=90):
    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def tamper_marks(img, new_marks="98", seed=7):
    """Edit marks: white-out the whole marks line and rewrite it (slightly
    different rendering + local blur). Simulates Photoshop-style text editing."""
    out = img.copy()
    cv2.rectangle(out, (495, 645), (920, 690), (252, 252, 252), -1)
    cv2.putText(out, f"Marks Obtained: {new_marks} / 100", (500, 680), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
    patch = out[640:695, 490:925]
    out[640:695, 490:925] = cv2.GaussianBlur(patch, (3, 3), 0)
    return out


def tamper_name(img, new_name="Ali Hassan"):
    out = img.copy()
    cv2.rectangle(out, (470, 375), (980, 430), (252, 252, 252), -1)
    cv2.putText(out, new_name, (500, 420), cv2.FONT_HERSHEY_COMPLEX, 1.35, (15, 15, 15), 3)
    patch = out[370:435, 465:985]
    out[370:435, 465:985] = cv2.GaussianBlur(patch, (3, 3), 0)
    return out


def tamper_copy_move_seal(img):
    """Copy the seal to a second location (copy-move forgery)."""
    out = img.copy()
    seal = img[725:895, 145:315].copy()
    out[725:895, 1085:1255] = seal  # paste over signature area region
    return out


def tamper_grade(img, new_grade="A+"):
    out = img.copy()
    cv2.rectangle(out, (615, 705), (800, 750), (252, 252, 252), -1)
    cv2.putText(out, f"Grade: {new_grade}", (620, 740), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (10, 10, 10), 3)
    patch = out[700:755, 610:805]
    out[700:755, 610:805] = cv2.GaussianBlur(patch, (3, 3), 0)
    return out


TAMPER_FUNCS = [tamper_marks, tamper_name, tamper_copy_move_seal, tamper_grade]
TAMPER_NAMES = ["edited_marks", "edited_name", "copy_move_seal", "edited_grade"]


# ---------------------------------------------------------------------------
# Harder synthetic cases (v4 robustness set): photo-like / screenshot-like
# genuine captures (false-positive guards) and subtler tampering styles
# (matched-font edit, cross-certificate splice, Canva-style resampled text
# replacement + screenshot, AI-style smooth regeneration, inpaint-style fill).
# ---------------------------------------------------------------------------

def make_photo_like(img, seed=3):
    """Simulate a phone photo of a printed certificate: perspective warp,
    lighting gradient, slight blur. Genuine, but messy (PHOTO class)."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[30, 20], [w - 45, 35], [w - 25, h - 30], [40, h - 45]])
    M = cv2.getPerspectiveTransform(src, dst)
    out = cv2.warpPerspective(img, M, (w, h), borderValue=(240, 240, 240))
    grad = np.linspace(0.82, 1.05, w, dtype=np.float32)[None, :, None]
    out = np.clip(out.astype(np.float32) * grad + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (3, 3), 0)


def make_screenshot_like(img, scale=0.72):
    """Simulate a phone screenshot: certificate on a white canvas with
    borders, downscaled. Genuine, but digital-clean (DIGITAL class)."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.full((int(h * 1.6), w, 3), 255, np.uint8)
    y0 = (canvas.shape[0] - small.shape[0]) // 2
    x0 = (canvas.shape[1] - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas


def tamper_matched_text(img, new_marks="98"):
    """Careful edit: same font/size/color as original, no blur."""
    out = img.copy()
    cv2.rectangle(out, (495, 645), (920, 690), (252, 252, 252), -1)
    cv2.putText(out, f"Marks Obtained: {new_marks} / 100", (500, 680),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    return out


def tamper_splice(img, other_img):
    """Splice: paste the name region from a DIFFERENT certificate."""
    out = img.copy()
    patch = other_img[370:435, 465:985].copy()
    out[370:435, 465:985] = patch
    return out


def tamper_canva_sim(img, new_name="Muhammad Sufyan"):
    """Canva-style: replace the name with text rendered at a different scale
    (resampling traces) on a flat fill, then screenshot the result."""
    out = img.copy()
    # Render replacement text big, then downscale (resampling)
    big = np.full((260, 2080, 3), 252, np.uint8)
    cv2.putText(big, new_name, (40, 170), cv2.FONT_HERSHEY_COMPLEX, 5.2, (15, 15, 15), 10)
    small = cv2.resize(big, (520, 65), interpolation=cv2.INTER_AREA)
    cv2.rectangle(out, (465, 370), (985, 435), (252, 252, 252), -1)
    out[370:435, 465:985] = small
    return make_screenshot_like(out)


def tamper_ai_sim(img, new_name="Ali Hassan"):
    """AI-regeneration simulation: edit the name, then denoise + smooth the
    WHOLE image (uniform smoothness, like an AI editor's full regeneration)."""
    out = tamper_name(img, new_name)
    out = cv2.fastNlMeansDenoisingColored(out, None, 12, 12, 7, 21)
    out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def tamper_inpaint_sim(img, new_marks="99"):
    """Inpaint/clone-stamp simulation: fill the marks area with background
    texture cloned from a nearby clean region instead of flat white."""
    out = img.copy()
    texture = img[760:805, 480:905].copy()  # clean background strip
    texture = cv2.resize(texture, (425, 45))
    out[645:690, 495:920] = texture
    cv2.putText(out, f"Marks Obtained: {new_marks} / 100", (500, 680),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 3)
    return out


def generate_hard_dataset(seed=123):
    """Generate samples_hard/genuine + samples_hard/tampered.
    Genuine-hard: photo-like, screenshot-like, recompressed/resized renders.
    Tampered-hard: matched text, splice, canva-sim, ai-sim, inpaint-sim."""
    import os
    os.makedirs("samples_hard/genuine", exist_ok=True)
    os.makedirs("samples_hard/tampered", exist_ok=True)
    random.seed(seed)
    records = []

    def base_cert(i):
        name = random.choice(NAMES); marks = str(random.randint(55, 95))
        grade = "A" if int(marks) >= 85 else ("B" if int(marks) >= 70 else "C")
        return make_certificate(name=name, roll=f"CS-2023-{i+1:03d}", marks=marks,
                                grade=grade, course=random.choice(COURSES), seed=seed + i)

    # Genuine-hard
    for i in range(4):
        p = f"samples_hard/genuine/hard_genuine_{i+1:02d}_photo.jpg"
        save_jpeg(make_photo_like(base_cert(i), seed=seed + i), p, quality=82)
        records.append((p, 0, "photo"))
    for i in range(3):
        p = f"samples_hard/genuine/hard_genuine_{5+i:02d}_screenshot.jpg"
        save_jpeg(make_screenshot_like(base_cert(10 + i)), p, quality=88)
        records.append((p, 0, "screenshot"))
    for i in range(3):
        img = base_cert(20 + i)
        if i == 0:
            p = "samples_hard/genuine/hard_genuine_08_recompressed.jpg"
            save_jpeg(img, p, quality=68)
            records.append((p, 0, "recompressed"))
        elif i == 1:
            p = "samples_hard/genuine/hard_genuine_09_resized.jpg"
            save_jpeg(cv2.resize(img, (840, 600), interpolation=cv2.INTER_AREA), p, quality=85)
            records.append((p, 0, "resized"))
        else:
            p = "samples_hard/genuine/hard_genuine_10_blurred.jpg"
            save_jpeg(cv2.GaussianBlur(img, (5, 5), 0), p, quality=88)
            records.append((p, 0, "blurred"))

    # Tampered-hard (base saved as JPEG first, then tampered & re-saved)
    hard_funcs = [
        ("matched_text", lambda im, o: tamper_matched_text(im)),
        ("splice", lambda im, o: tamper_splice(im, o)),
        ("canva_sim", lambda im, o: tamper_canva_sim(im)),
        ("ai_sim", lambda im, o: tamper_ai_sim(im)),
        ("inpaint_sim", lambda im, o: tamper_inpaint_sim(im)),
    ]
    idx = 0
    for tname, fn in hard_funcs:
        for k in range(3):
            idx += 1
            img = base_cert(100 + idx)
            other = base_cert(200 + idx)
            tmp = f"samples_hard/tampered/_tmp_{idx}.jpg"
            save_jpeg(img, tmp, quality=90)
            base = cv2.imread(tmp)
            tampered = fn(base, other)
            p = f"samples_hard/tampered/hard_tampered_{idx:02d}_{tname}.jpg"
            save_jpeg(tampered, p, quality=90)
            os.remove(tmp)
            records.append((p, 1, tname))
    return records


def generate_dataset(n_genuine=20, n_tampered=20, seed=42):
    """Generate dataset in samples/genuine and samples/tampered. Returns list of (path, label, tamper_type)."""
    import os
    os.makedirs("samples/genuine", exist_ok=True)
    os.makedirs("samples/tampered", exist_ok=True)
    random.seed(seed)
    records = []
    for i in range(n_genuine):
        name = random.choice(NAMES); marks = str(random.randint(55, 95))
        grade = "A" if int(marks) >= 85 else ("B" if int(marks) >= 70 else "C")
        img = make_certificate(name=name, roll=f"CS-2023-{i+1:03d}", marks=marks, grade=grade,
                               course=random.choice(COURSES), seed=seed + i)
        path = f"samples/genuine/genuine_{i+1:02d}.jpg"
        save_jpeg(img, path, quality=90)
        records.append((path, 0, "genuine"))
    for i in range(n_tampered):
        name = random.choice(NAMES); marks = str(random.randint(55, 80))
        img = make_certificate(name=name, roll=f"CS-2023-{i+1:03d}", marks=marks, grade="C",
                               course=random.choice(COURSES), seed=seed + 100 + i)
        # Genuine base saved as JPEG first (so ELA baseline is realistic), then tampered & re-saved
        tmp = f"samples/tampered/_tmp_{i}.jpg"
        save_jpeg(img, tmp, quality=90)
        base = cv2.imread(tmp)
        t_idx = i % len(TAMPER_FUNCS)
        tampered = TAMPER_FUNCS[t_idx](base)
        path = f"samples/tampered/tampered_{i+1:02d}_{TAMPER_NAMES[t_idx]}.jpg"
        save_jpeg(tampered, path, quality=92)
        os.remove(tmp)
        records.append((path, 1, TAMPER_NAMES[t_idx]))
    return records
