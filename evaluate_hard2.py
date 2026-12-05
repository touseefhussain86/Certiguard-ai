"""Evaluate CertiGuard forensic detection on the hard2 suite (v2).

Scores every file in samples_hard2/ with src.forensic.analyze_document
(passing image_bytes, as in evaluate.py). Flagged = authenticity < 70
(suspicious or tampered counts as positive), matching evaluate.py.

Outputs output/evaluation_hard2.json with:
  - per-tamper-type catch rate  TP/(TP+FN) within each tamper type
  - per-genuine-variant false-positive rate  FP/(FP+TN) within each variant
  - overall accuracy / precision / recall / F1 + confusion matrix
  - authenticity score ranges per type + genuine-min vs tampered-max margins
  - per-file rows (all five signal scores)
  - the 4 real-world reference samples from evaluate.py (scores only,
    read-only; files are never copied)

Run: ~/workspace/.venv_docurestore/bin/python evaluate_hard2.py
Only writes output/evaluation_hard2.json. Does not modify forensic.py.
"""
import os
import sys
import json
import glob
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.forensic import analyze_document
from src.pdfio import load_path

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GENUINE_GLOB = os.path.join(BASE_DIR, "samples_hard2", "genuine", "*.jpg")
TAMPERED_GLOB = os.path.join(BASE_DIR, "samples_hard2", "tampered", "*.jpg")
OUT_PATH = os.path.join(BASE_DIR, "output", "evaluation_hard2.json")

FLAG_BELOW = 70  # authenticity < 70 -> flagged (predicted tampered)


def flagged(authenticity):
    return 1 if authenticity < FLAG_BELOW else 0


def parse_type(path, prefix):
    """h2_font_edit_01.jpg -> font_edit ; h2g_print_scan_01.jpg -> print_scan"""
    stem = os.path.basename(path)[:-4]  # strip .jpg
    assert stem.startswith(prefix), f"unexpected filename: {path}"
    rest = stem[len(prefix):]
    return rest.rsplit("_", 1)[0]


def score_hard2_file(path, label, prefix):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"could not read {path}")
    with open(path, "rb") as fh:
        bts = fh.read()
    r = analyze_document(img, image_bytes=bts)
    pred = flagged(r["authenticity_score"])
    rel = os.path.relpath(path, BASE_DIR)
    return {
        "file": rel,
        "label": label,  # 0 genuine, 1 tampered
        "type": parse_type(path, prefix),
        "authenticity": r["authenticity_score"],
        "verdict": r["verdict"],
        "input_class": r["input_class"],
        "flagged": bool(pred),
        "correct": bool(pred == label),
        "ela": r["ela_score"],
        "copy_move": r["copy_move_score"],
        "noise": r["noise_score"],
        "edge": r["edge_score"],
        "ai": r["ai_score"],
        "strongest_signal": r.get("strongest_signal"),
        "strong_signal_floor": r.get("strong_signal_floor"),
    }


def stats_block(scores):
    if not scores:
        return None
    return {"n": len(scores), "min": round(min(scores), 1), "max": round(max(scores), 1),
            "avg": round(sum(scores) / len(scores), 1),
            "scores": [round(s, 1) for s in sorted(scores)]}


def main():
    t0 = time.time()
    genuine_files = sorted(glob.glob(GENUINE_GLOB))
    tampered_files = sorted(glob.glob(TAMPERED_GLOB))
    if not genuine_files or not tampered_files:
        print("No hard2 samples. Run: python generate_hard2.py")
        sys.exit(1)
    print(f"hard2: {len(genuine_files)} genuine + {len(tampered_files)} tampered "
          f"= {len(genuine_files) + len(tampered_files)} files; flagged = authenticity < {FLAG_BELOW}\n")

    rows = []
    for f in genuine_files:
        row = score_hard2_file(f, 0, "h2g_")
        rows.append(row)
        mark = "OK " if row["correct"] else "FP!"
        print(f"GENUINE  [{mark}] {os.path.basename(f):34s} auth={row['authenticity']:5.1f} "
              f"class={row['input_class']:9s} ela={row['ela']:.0f} cm={row['copy_move']:.0f} "
              f"noise={row['noise']:.0f} edge={row['edge']:.0f} ai={row['ai']:.0f}")
    for f in tampered_files:
        row = score_hard2_file(f, 1, "h2_")
        rows.append(row)
        mark = "OK " if row["correct"] else "FN!"
        print(f"TAMPERED [{mark}] {os.path.basename(f):34s} auth={row['authenticity']:5.1f} "
              f"class={row['input_class']:9s} ela={row['ela']:.0f} cm={row['copy_move']:.0f} "
              f"noise={row['noise']:.0f} edge={row['edge']:.0f} ai={row['ai']:.0f}")

    TP = sum(1 for r in rows if r["label"] == 1 and r["flagged"])
    TN = sum(1 for r in rows if r["label"] == 0 and not r["flagged"])
    FP = sum(1 for r in rows if r["label"] == 0 and r["flagged"])
    FN = sum(1 for r in rows if r["label"] == 1 and not r["flagged"])
    acc = (TP + TN) / len(rows) * 100 if rows else 0
    prec = TP / (TP + FP) * 100 if TP + FP else 0
    rec = TP / (TP + FN) * 100 if TP + FN else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0

    tamper_types = sorted({r["type"] for r in rows if r["label"] == 1})
    genuine_types = sorted({r["type"] for r in rows if r["label"] == 0})

    per_tamper = {}
    for t in tamper_types:
        sub = [r for r in rows if r["label"] == 1 and r["type"] == t]
        caught = sum(1 for r in sub if r["flagged"])
        per_tamper[t] = {
            "n": len(sub), "caught": caught, "missed": len(sub) - caught,
            "catch_rate_%": round(caught / len(sub) * 100, 1) if sub else 0,
            "authenticity": stats_block([r["authenticity"] for r in sub]),
            "input_classes": sorted({r["input_class"] for r in sub}),
        }
    per_genuine = {}
    for t in genuine_types:
        sub = [r for r in rows if r["label"] == 0 and r["type"] == t]
        fps = sum(1 for r in sub if r["flagged"])
        per_genuine[t] = {
            "n": len(sub), "false_positives": fps,
            "fp_rate_%": round(fps / len(sub) * 100, 1) if sub else 0,
            "authenticity": stats_block([r["authenticity"] for r in sub]),
            "input_classes": sorted({r["input_class"] for r in sub}),
        }

    gen_scores = [r["authenticity"] for r in rows if r["label"] == 0]
    tam_scores = [r["authenticity"] for r in rows if r["label"] == 1]
    margins = {
        "genuine_min": round(min(gen_scores), 1),
        "tampered_max": round(max(tam_scores), 1),
        "margin_genuine_min_minus_tampered_max": round(min(gen_scores) - max(tam_scores), 1),
        "genuine": stats_block(gen_scores),
        "tampered": stats_block(tam_scores),
    }

    # Real-world reference samples (same paths as evaluate.py; read-only).
    real_specs = [
        ("cbs_genuine", os.path.expanduser("~/workspace/user/files/Screenshot_20260529-222825_13_oz7j.jpg"), 0),
        ("cbs_ai_edited", os.path.expanduser("~/workspace/user/files/file_0000000067bc71f48c6cbd94defcab59_12_q5mf.png"), 1),
        ("coursera_pdf_genuine", os.path.expanduser("~/workspace/user/files/Coursera_4QIMWCD6WN7V_21_q5ff.pdf"), 0),
        ("coursera_canva_tampered", os.path.expanduser("~/workspace/user/files/1000197362_22_o2nr.jpg"), 1),
    ]
    real_world = {}
    print("\n--- real-world reference (scores only) ---")
    for name, path, label in real_specs:
        if not os.path.exists(path):
            real_world[name] = {"label": label, "present": False}
            print(f"REAL {name:26s} MISSING (skipped)")
            continue
        img, bts, info = load_path(path)
        r = analyze_document(img, image_bytes=bts, source_info=info)
        ok = flagged(r["authenticity_score"]) == label
        real_world[name] = {
            "label": label, "present": True,
            "authenticity": r["authenticity_score"], "verdict": r["verdict"],
            "input_class": r["input_class"], "correct": bool(ok),
            "ela": r["ela_score"], "copy_move": r["copy_move_score"],
            "noise": r["noise_score"], "edge": r["edge_score"], "ai": r["ai_score"],
        }
        print(f"REAL {name:26s} auth={r['authenticity_score']:5.1f}  {r['verdict']}  correct={ok}")

    results = {
        "suite": "CertiGuard hard2 (v2)",
        "flagged_below": FLAG_BELOW,
        "dataset": {
            "genuine": len(genuine_files), "tampered": len(tampered_files),
            "total": len(rows),
            "composition": {
                "tampered": {t: per_tamper[t]["n"] for t in tamper_types},
                "genuine": {t: per_genuine[t]["n"] for t in genuine_types},
            },
        },
        "confusion_matrix": {"TP": TP, "TN": TN, "FP": FP, "FN": FN},
        "accuracy_%": round(acc, 2), "precision_%": round(prec, 2),
        "recall_%": round(rec, 2), "f1_%": round(f1, 2),
        "per_tamper_type": per_tamper,
        "per_genuine_variant": per_genuine,
        "margins": margins,
        "real_world_reference": real_world,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    # ---- summary table ----
    print("\n================ HARD2 SUMMARY (flagged = authenticity < 70) ================")
    print(f"Overall: accuracy={acc:.1f}% precision={prec:.1f}% recall={rec:.1f}% F1={f1:.1f}%  "
          f"[TP={TP} TN={TN} FP={FP} FN={FN} / {len(rows)}]")
    print(f"Margins: genuine min={min(gen_scores):.1f}  tampered max={max(tam_scores):.1f}  "
          f"margin={min(gen_scores) - max(tam_scores):+.1f}")
    print("\nPer-tamper-type catch rate (caught = flagged):")
    print(f"  {'type':16s} {'n':>2s} {'caught':>6s} {'catch%':>7s}  authenticity min/max/avg  classes")
    for t in tamper_types:
        d = per_tamper[t]
        a = d["authenticity"]
        print(f"  {t:16s} {d['n']:2d} {d['caught']:6d} {d['catch_rate_%']:6.1f}%  "
              f"{a['min']:5.1f}/{a['max']:5.1f}/{a['avg']:5.1f}        {','.join(d['input_classes'])}")
    print("\nPer-genuine-variant false-positive rate (FP = wrongly flagged):")
    print(f"  {'variant':16s} {'n':>2s} {'FP':>3s} {'FP%':>6s}  authenticity min/max/avg  classes")
    for t in genuine_types:
        d = per_genuine[t]
        a = d["authenticity"]
        print(f"  {t:16s} {d['n']:2d} {d['false_positives']:3d} {d['fp_rate_%']:5.1f}%  "
              f"{a['min']:5.1f}/{a['max']:5.1f}/{a['avg']:5.1f}        {','.join(d['input_classes'])}")
    undetectable = [t for t in tamper_types if per_tamper[t]["catch_rate_%"] < 50]
    print(f"\nTamper types with catch rate <50% (effectively undetectable here): "
          f"{undetectable if undetectable else 'none'}")
    print(f"\nWrote {OUT_PATH}")
    print(f"Evaluation time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
