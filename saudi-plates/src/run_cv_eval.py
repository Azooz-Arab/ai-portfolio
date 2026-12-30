"""Run Classical CV, Deep CV (YOLO + EasyOCR), and Deep CNN (YOLO + Custom CNN) across
clean + distorted verified test images and save team-format CSVs to results/.

Output CSV schema (matches README.md & src/analysis.py):
    image_id,model,distortion,severity,ground_truth,prediction,exact_match,cer,confidence
"""
import argparse
import os
import pathlib
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import pandas as pd
from tqdm import tqdm

import dataset_utils
import detection
import distortions
import metrics
import recognition

COLUMNS = [
    "image_id", "model", "distortion", "severity",
    "ground_truth", "prediction", "exact_match", "cer", "confidence",
]


def collect_test_items(distorted_dir="data/distorted", limit_plates=0):
    """Build list of (image_path, image_id, distortion, severity, ground_truth)."""
    gt = dataset_utils.load_ground_truth(split="test", verified_only=True)
    if limit_plates > 0:
        gt = gt.head(limit_plates)

    items = []
    # 1. Clean originals
    for _, row in gt.iterrows():
        if os.path.exists(row["image_path"]):
            items.append((row["image_path"], row["image_id"], "none", "original", row["plate_text"]))

    # 2. Distorted versions in data/distorted/<type>_<level>_<image_id>.png
    dist_root = pathlib.Path(distorted_dir)
    for _, row in gt.iterrows():
        image_id = row["image_id"]
        truth = row["plate_text"]
        for dname in distortions.DISTORTIONS:
            for sev in distortions.SEVERITIES:
                p = dist_root / f"{dname}_{sev}_{image_id}.png"
                if p.exists():
                    items.append((str(p), image_id, dname, sev, truth))
    return items


def run_pipeline(items, detect_fn, recognize_fn, model_name, out_csv):
    rows = []
    detected = 0
    t0 = time.perf_counter()

    for img_path, image_id, dist, sev, truth in tqdm(items, desc=f"Eval {model_name}"):
        img = cv2.imread(img_path)
        crop = detect_fn(img) if img is not None else None
        if crop is None or crop.size == 0:
            pred, conf = "", 0.0
        else:
            detected += 1
            pred, conf = recognize_fn(crop)
        rows.append({
            "image_id": image_id,
            "model": model_name,
            "distortion": dist,
            "severity": sev,
            "ground_truth": truth,
            "prediction": pred,
            "exact_match": int(metrics.exact_match(pred, truth)),
            "cer": round(metrics.cer(pred, truth), 4),
            "confidence": round(float(conf), 4),
        })

    df = pd.DataFrame(rows, columns=COLUMNS)
    out_p = pathlib.Path(out_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p, index=False)

    elapsed = time.perf_counter() - t0
    clean = df[df["severity"] == "original"]
    mild = df[df["severity"] == "mild"]
    severe = df[df["severity"] == "severe"]
    print(
        f"[{model_name}] {len(df)} imgs in {elapsed:.1f}s (det={detected/max(1,len(df))*100:.1f}%) -> {out_csv}\n"
        f"   Clean : EPA={clean['exact_match'].mean()*100:5.1f}%, CER={clean['cer'].mean():.4f}\n"
        f"   Mild  : EPA={mild['exact_match'].mean()*100:5.1f}%, CER={mild['cer'].mean():.4f}\n"
        f"   Severe: EPA={severe['exact_match'].mean()*100:5.1f}%, CER={severe['cer'].mean():.4f}"
    )
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["classical", "deep_cv", "deep_cnn"],
        choices=["classical", "classical_sift", "deep_cv", "deep_cnn"],
    )
    ap.add_argument("--distorted", default="data/distorted")
    ap.add_argument("--limit-plates", type=int, default=0)
    args = ap.parse_args()

    items = collect_test_items(distorted_dir=args.distorted, limit_plates=args.limit_plates)
    print(f"Collected {len(items)} evaluation images across {len(args.models)} model(s).")

    yolo = None
    if any(m in args.models for m in ("deep_cv", "deep_cnn")):
        yolo = detection.YoloPlateDetector()
        print(f"Loaded YoloPlateDetector({yolo.weights}) on device={yolo.device}")

    if "classical" in args.models:
        hog = recognition.HogSvmRecognizer.load("models/hog_svm.joblib")
        run_pipeline(
            items,
            detect_fn=lambda img: detection.detect_plate_classical(img, method="hybrid"),
            recognize_fn=hog,
            model_name="classical",
            out_csv="results/classical_results.csv",
        )

    if "classical_sift" in args.models:
        sift = recognition.SiftSvmRecognizer.load("models/sift_svm.joblib")
        run_pipeline(
            items,
            detect_fn=lambda img: detection.detect_plate_classical(img, method="hybrid"),
            recognize_fn=sift,
            model_name="classical_sift",
            out_csv="results/classical_sift_results.csv",
        )

    if "deep_cnn" in args.models:
        cnn = recognition.CustomCnnRecognizer.load("models/custom_cnn.pt")
        run_pipeline(
            items,
            detect_fn=yolo.detect,
            recognize_fn=cnn,
            model_name="deep_cnn",
            out_csv="results/deep_cnn_results.csv",
        )

    if "deep_cv" in args.models:
        easy = recognition.EasyOCRRecognizer()
        run_pipeline(
            items,
            detect_fn=yolo.detect,
            recognize_fn=easy,
            model_name="deep_cv",
            out_csv="results/deep_cv_results.csv",
        )


if __name__ == "__main__":
    main()
