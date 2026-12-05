"""Evaluate CertiGuard forensic detection on the synthetic dataset.
Computes accuracy, precision, recall, F1, confusion matrix + per-tamper-type breakdown.
Also evaluates restoration (PSNR/SSIM) on a degraded certificate.
v4: also evaluates the harder synthetic set (samples_hard/) and the
real-world test pairs (CBS certificates + Coursera PDF / Canva-AI JPG)
when those files are present."""
import cv2, os, sys, json, glob
sys.path.insert(0, os.path.dirname(__file__))
from src.forensic import analyze_document
from src.restore import restore_document
from src.metrics import psnr, ssim
from src.certificate import make_certificate, generate_hard_dataset
from src.pdfio import load_path
import numpy as np

THRESHOLD = 45  # authenticity < 45 -> predicted tampered; 45-69 suspicious counts as flagged

def predict(authenticity):
    return 1 if authenticity < 70 else 0  # flagged (suspicious or tampered) = positive


def score_files(genuine_files, tampered_files, label):
    rows = []
    for f in genuine_files:
        r = analyze_document(cv2.imread(f), image_bytes=open(f, "rb").read())
        ttype = f.rsplit("_", 1)[-1].replace(".jpg", "") if "hard" in f else "genuine"
        rows.append({"file": f, "label": 0, "type": ttype, "authenticity": r["authenticity_score"],
                     "class": r["input_class"], "ela": r["ela_score"], "copy_move": r["copy_move_score"],
                     "noise": r["noise_score"], "edge": r["edge_score"], "ai": r["ai_score"]})
        print(f"{label} GENUINE  {os.path.basename(f):45s} authenticity={r['authenticity_score']:.1f}  {r['verdict']}")
    for f in tampered_files:
        r = analyze_document(cv2.imread(f), image_bytes=open(f, "rb").read())
        ttype = f.rsplit("_", 1)[-1].replace(".jpg", "") if "hard" in f else f.split("_", 2)[-1].replace(".jpg", "")
        rows.append({"file": f, "label": 1, "type": ttype, "authenticity": r["authenticity_score"],
                     "class": r["input_class"], "ela": r["ela_score"], "copy_move": r["copy_move_score"],
                     "noise": r["noise_score"], "edge": r["edge_score"], "ai": r["ai_score"]})
        print(f"{label} TAMPERED {os.path.basename(f):45s} authenticity={r['authenticity_score']:.1f}  {r['verdict']}")
    TP = sum(1 for r in rows if r["label"] == 1 and predict(r["authenticity"]) == 1)
    TN = sum(1 for r in rows if r["label"] == 0 and predict(r["authenticity"]) == 0)
    FP = sum(1 for r in rows if r["label"] == 0 and predict(r["authenticity"]) == 1)
    FN = sum(1 for r in rows if r["label"] == 1 and predict(r["authenticity"]) == 0)
    acc = (TP + TN) / len(rows) * 100 if rows else 0
    prec = TP / (TP + FP) * 100 if TP + FP else 0
    rec = TP / (TP + FN) * 100 if TP + FN else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    per_type = {}
    for r in rows:
        per_type.setdefault(r["type"], []).append(predict(r["authenticity"]) == r["label"])
    per_type_acc = {k: round(sum(v) / len(v) * 100, 1) for k, v in per_type.items()}
    gen = [r["authenticity"] for r in rows if r["label"] == 0]
    tam = [r["authenticity"] for r in rows if r["label"] == 1]
    return {
        "confusion_matrix": {"TP": TP, "TN": TN, "FP": FP, "FN": FN},
        "accuracy_%": round(acc, 2), "precision_%": round(prec, 2),
        "recall_%": round(rec, 2), "f1_%": round(f1, 2),
        "per_type_accuracy_%": per_type_acc,
        "genuine_authenticity": {"min": round(min(gen), 1), "max": round(max(gen), 1),
                                 "avg": round(sum(gen) / len(gen), 1)} if gen else None,
        "tampered_authenticity": {"min": round(min(tam), 1), "max": round(max(tam), 1),
                                  "avg": round(sum(tam) / len(tam), 1)} if tam else None,
        "margin_genuine_min_minus_tampered_max": round(min(gen) - max(tam), 1) if gen and tam else None,
        "rows": rows,
    }

if __name__ == "__main__":
    os.makedirs("output", exist_ok=True)
    genuine_files = sorted(glob.glob("samples/genuine/*.jpg"))
    tampered_files = sorted(glob.glob("samples/tampered/*.jpg"))
    if not genuine_files:
        print("No samples. Run: python generate_samples.py"); sys.exit(1)

    main = score_files(genuine_files, tampered_files, "MAIN")
    rows = main["rows"]
    per_type_acc = {k: v for k, v in main["per_type_accuracy_%"].items() if k != "genuine"}

    # Hard synthetic set (photo/screenshot genuine + subtler tampering)
    if not glob.glob("samples_hard/genuine/*.jpg"):
        print("Generating hard dataset...")
        generate_hard_dataset()
    hard = score_files(sorted(glob.glob("samples_hard/genuine/*.jpg")),
                       sorted(glob.glob("samples_hard/tampered/*.jpg")), "HARD")

    # Real-world pairs (only when the user's private sample files exist)
    real_world = {}
    real_specs = [
        ("cbs_genuine", os.path.expanduser("~/workspace/user/files/Screenshot_20260529-222825_13_oz7j.jpg"), 0),
        ("cbs_ai_edited", os.path.expanduser("~/workspace/user/files/file_0000000067bc71f48c6cbd94defcab59_12_q5mf.png"), 1),
        ("coursera_pdf_genuine", os.path.expanduser("~/workspace/user/files/Coursera_4QIMWCD6WN7V_21_q5ff.pdf"), 0),
        ("coursera_canva_tampered", os.path.expanduser("~/workspace/user/files/1000197362_22_o2nr.jpg"), 1),
    ]
    for name, path, label in real_specs:
        if os.path.exists(path):
            img, bts, info = load_path(path)
            r = analyze_document(img, image_bytes=bts, source_info=info)
            ok = predict(r["authenticity_score"]) == label
            real_world[name] = {"label": label, "authenticity": r["authenticity_score"],
                                "verdict": r["verdict"], "class": r["input_class"],
                                "correct": bool(ok),
                                "ela": r["ela_score"], "copy_move": r["copy_move_score"],
                                "noise": r["noise_score"], "edge": r["edge_score"], "ai": r["ai_score"]}
            print(f"REAL {name:26s} authenticity={r['authenticity_score']:.1f}  {r['verdict']}  correct={ok}")

    # Restoration evaluation on a degraded certificate
    clean = make_certificate(seed=999)
    rng = np.random.default_rng(0)
    degraded = np.clip(clean.astype(np.float32) * np.linspace(1.0, 0.6, clean.shape[1], dtype=np.float32)[None, :, None]
                       + rng.normal(0, 15, clean.shape).astype(np.float32), 0, 255).astype(np.uint8)
    degraded = cv2.GaussianBlur(degraded, (3, 3), 0)
    stages, info = restore_document(degraded, do_perspective=False)
    for name, im in stages.items():
        cv2.imwrite(f"output/restore_{name}.png", im)
    cv2.imwrite("output/certificate_clean.png", clean)
    cv2.imwrite("output/certificate_degraded.png", degraded)

    # Save forensic visuals: edited-marks example (ELA/noise) + copy-move seal example
    marks_file = next(f for f in tampered_files if "edited_marks" in f)
    seal_file = next(f for f in tampered_files if "copy_move" in f)
    ex = analyze_document(cv2.imread(marks_file))
    for key in ["ela_heatmap", "noise_heatmap", "edge_heatmap", "combined_overlay"]:
        cv2.imwrite(f"output/forensic_{key}.png", ex[key])
    cv2.imwrite("output/forensic_example_input.jpg", cv2.imread(marks_file))
    ex_seal = analyze_document(cv2.imread(seal_file))
    cv2.imwrite("output/forensic_copy_move_image.png", ex_seal["copy_move_image"])
    cv2.imwrite("output/forensic_copymove_input.jpg", cv2.imread(seal_file))
    ex_g = analyze_document(cv2.imread(genuine_files[0]))
    cv2.imwrite("output/forensic_genuine_overlay.png", ex_g["combined_overlay"])

    results = {
        "dataset": {"genuine": len(genuine_files), "tampered": len(tampered_files)},
        "confusion_matrix": main["confusion_matrix"],
        "accuracy_%": main["accuracy_%"], "precision_%": main["precision_%"],
        "recall_%": main["recall_%"], "f1_%": main["f1_%"],
        "per_tamper_type_detection_%": per_type_acc,
        "genuine_authenticity": main["genuine_authenticity"],
        "tampered_authenticity": main["tampered_authenticity"],
        "margin_genuine_min_minus_tampered_max": main["margin_genuine_min_minus_tampered_max"],
        "hard_dataset": {k: v for k, v in hard.items() if k != "rows"},
        "real_world": real_world,
        "restoration": {"PSNR_degraded": round(psnr(clean, degraded), 2), "PSNR_restored": round(psnr(clean, stages["restored_gray"]), 2),
                        "SSIM_degraded": round(ssim(clean, degraded), 4), "SSIM_restored": round(ssim(clean, stages["restored_gray"]), 4)},
        "rows": rows,
        "hard_rows": hard["rows"],
    }
    print(json.dumps({k: v for k, v in results.items() if k not in ("rows", "hard_rows")}, indent=2))
    with open("output/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
