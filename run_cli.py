"""CLI: python run_cli.py certificate.jpg|pdf [output_dir] [--page N] [--compare other.jpg|pdf]"""
import cv2, sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from src.forensic import analyze_document, compare_certificates
from src.restore import restore_document
from src.ocr import extract_text
from src.pdfio import load_path

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    page = 0
    compare_path = None
    for a in sys.argv[1:]:
        if a.startswith("--page="):
            page = int(a.split("=", 1)[1])
        elif a.startswith("--compare="):
            compare_path = a.split("=", 1)[1]
    if len(args) < 1:
        print("Usage: python run_cli.py <certificate_image|pdf> [output_dir] [--page=N] [--compare=<second_file>]")
        sys.exit(1)
    outdir = args[1] if len(args) > 1 else "output"
    os.makedirs(outdir, exist_ok=True)
    try:
        img, file_bytes, info = load_path(args[0], page=page)
    except Exception as e:
        print(f"Could not read file: {e}"); sys.exit(1)
    r = analyze_document(img, image_bytes=file_bytes, source_info=info)
    for k in ["ela_heatmap", "copy_move_image", "noise_heatmap", "edge_heatmap", "combined_overlay", "ai_spectrum"]:
        cv2.imwrite(os.path.join(outdir, f"{k}.png"), r[k])
    stages, _ = restore_document(r["analyzed_image"])
    cv2.imwrite(os.path.join(outdir, "restored.png"), stages["final_binary"])
    text, engine = extract_text(stages["final_binary"])
    report = {k: v for k, v in r.items() if not hasattr(v, "shape")}
    report["ocr_text"] = text; report["ocr_engine"] = engine
    report["source_info"] = info
    with open(os.path.join(outdir, "certiguard_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"Authenticity: {r['authenticity_score']}/100 — {r['verdict']}  [class={r['input_class']}]")
    print(f"ELA={r['ela_score']} CopyMove={r['copy_move_score']} ({r['copy_move_matches']} pairs) "
          f"Noise={r['noise_score']} Edge={r['edge_score']} AI={r['ai_score']}")

    if compare_path:
        try:
            img_b, bytes_b, info_b = load_path(compare_path, page=page)
        except Exception as e:
            print(f"Could not read comparison file: {e}"); sys.exit(1)
        cmp = compare_certificates(img, img_b, bytes_a=file_bytes, bytes_b=bytes_b,
                                   info_a=info, info_b=info_b,
                                   label_a=os.path.basename(args[0]),
                                   label_b=os.path.basename(compare_path))
        cv2.imwrite(os.path.join(outdir, "diff_heatmap.png"), cmp["diff_heatmap"])
        cv2.imwrite(os.path.join(outdir, "ela_diff_heatmap.png"), cmp["ela_diff_heatmap"])
        creport = {
            "summary": cmp["summary"], "more_authentic": cmp["more_authentic"],
            "changed_pixel_fraction": cmp["changed_pixel_fraction"],
            "mean_pixel_diff": cmp["mean_pixel_diff"],
            "hottest_regions": cmp["hottest_regions"],
            "signal_table": cmp["signal_table"],
            "certificate_a": {k: v for k, v in cmp["result_a"].items() if not hasattr(v, "shape")},
            "certificate_b": {k: v for k, v in cmp["result_b"].items() if not hasattr(v, "shape")},
        }
        with open(os.path.join(outdir, "certiguard_comparison.json"), "w") as f:
            json.dump(creport, f, indent=2)
        print(f"\nComparison: {cmp['summary']}")
