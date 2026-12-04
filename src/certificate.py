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
