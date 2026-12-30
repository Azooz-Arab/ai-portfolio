"""T17: run the LLM on the verified test plates (clean + every distortion) and write results/llm_results.csv.

It uses the same images as the CV runs, so the comparison is fair:
  - plates and ground truth: the verified 'test' rows of data/ground_truth.csv
  - clean images:            data/raw/test/<file>.jpg
  - distorted images:        data/distorted/<type>_<level>_<image_id>.png
                             (create them first with: python src/generate_distorted.py)

Usage:
    python src/run_llm_eval.py --provider gemini --pause 5
    python src/run_llm_eval.py --provider gemini --max-plates 20 --pause 5   # smaller run

The run can be stopped and restarted: rows already in the output file are skipped.
If the API fails several times in a row (quota, bad key) the run stops and keeps its progress.
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import pandas as pd

import metrics

COLUMNS = ["image_id", "model", "distortion", "severity", "ground_truth", "prediction",
           "exact_match", "cer", "confidence", "explanation"]
SEVERITIES = ("mild", "severe")
IMG_EXTS = (".png", ".jpg", ".jpeg")


def parse_distorted_name(path):
    """'motion_blur_severe_car_42.png' -> ('motion_blur', 'severe', 'car_42'). None if it doesn't match."""
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = stem.split("_")
    for i, p in enumerate(parts):
        if p in SEVERITIES and 0 < i < len(parts) - 1:
            return "_".join(parts[:i]), p, "_".join(parts[i + 1:])
    return None


def load_plates(csv_path="data/ground_truth.csv", split="test", raw_dir="data/raw"):
    """Return [(image_id, image_path, plate_text)] for the verified plates of one split.

    Understands Saeed's columns (Image, Split, Ground Truth, Review Status) and the simple
    README columns (image_id, plate_text).
    """
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    df.columns = [c.strip() for c in df.columns]
    if "Image" in df.columns and "Ground Truth" in df.columns:
        df["filename"] = df["Image"].str.strip()
        df["plate"] = df["Ground Truth"].str.strip().str.upper()
        df["split"] = df["Split"].str.strip().str.lower() if "Split" in df.columns else split
        if "Review Status" in df.columns:
            df = df[df["Review Status"].str.strip().str.lower() == "verified"]
    elif "image_id" in df.columns and "plate_text" in df.columns:
        df["filename"] = df["image_id"].str.strip().map(lambda s: s if os.path.splitext(s)[1] else s + ".jpg")
        df["plate"] = df["plate_text"].str.strip().str.upper()
        df["split"] = df["split"].str.strip().str.lower() if "split" in df.columns else split
    else:
        raise ValueError(f"Unrecognized ground truth columns in {csv_path}: {list(df.columns)}")

    df = df[(df["split"] == split) & (df["plate"] != "")]
    plates = []
    for _, r in df.iterrows():
        image_id = os.path.splitext(r["filename"])[0]
        plates.append((image_id, os.path.join(raw_dir, r["split"], r["filename"]), r["plate"]))
    return plates


def build_items(plates, distorted_dir="data/distorted", max_plates=0):
    """Return [(path, image_id, distortion, severity)], one plate at a time: clean image first,
    then all of its distorted versions. A partial run therefore covers every condition."""
    by_id = {}
    for p in glob.glob(os.path.join(distorted_dir, "*")):
        if p.lower().endswith(IMG_EXTS):
            parsed = parse_distorted_name(p)
            if parsed:
                by_id.setdefault(parsed[2], []).append((p, parsed[0], parsed[1]))

    items = []
    for image_id, path, _ in (plates[:max_plates] if max_plates else plates):
        if os.path.exists(path):
            items.append((path, image_id, "none", "original"))
        for p, dist, sev in sorted(by_id.get(image_id, []), key=lambda t: (t[1], t[2])):
            items.append((p, image_id, dist, sev))
    return items


def call_with_retry(fn, tries=4, base_delay=3.0):
    for k in range(tries):
        try:
            return fn()
        except Exception:  # network errors, rate limits
            if k == tries - 1:
                raise
            time.sleep(base_delay * (2 ** k))


def should_explain(mode, severity):
    return mode == "all" or (mode == "severe" and severity in ("severe", "original"))


def run(client, items, truth, out_path, model_name="llm", explain="severe", pause=0.0, max_fail=5):
    done = set()
    if os.path.exists(out_path):
        old = pd.read_csv(out_path, dtype=str)
        done = set(zip(old["image_id"], old["distortion"], old["severity"]))
    new_file = not os.path.exists(out_path)
    n_done = n_skip = n_err = streak = 0

    for path, image_id, dist, sev in items:
        if (image_id, dist, sev) in done or image_id not in truth:
            n_skip += 1
            continue
        img = cv2.imread(path)
        if img is None:
            n_err += 1
            continue
        try:
            plate, conf = call_with_retry(lambda: client.read_plate(img))
            why = call_with_retry(lambda: client.explain(img)) if should_explain(explain, sev) else ""
            streak = 0
        except Exception as e:
            print(f"FAILED {os.path.basename(path)}: {e}")
            n_err += 1
            streak += 1
            if streak >= max_fail:
                print(f"\nStopped after {max_fail} failures in a row (quota or key problem?). "
                      "Progress is saved. Fix the cause or wait, then run the same command again.")
                break
            continue
        gt = truth[image_id]
        row = {"image_id": image_id, "model": model_name, "distortion": dist, "severity": sev,
               "ground_truth": gt, "prediction": plate,
               "exact_match": int(metrics.exact_match(plate, gt)),
               "cer": round(metrics.cer(plate, gt), 4), "confidence": conf,
               "explanation": why.replace("\n", " ").strip()}
        pd.DataFrame([row], columns=COLUMNS).to_csv(out_path, mode="a", header=new_file, index=False)
        new_file = False
        n_done += 1
        if n_done % 10 == 0:
            print(f"{n_done} done...")
        if pause:
            time.sleep(pause)
    print(f"Finished: {n_done} new, {n_skip} skipped, {n_err} failed -> {out_path}")
    return n_done, n_skip, n_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openai", "gemini"], default="gemini")
    ap.add_argument("--truth", default="data/ground_truth.csv")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--distorted", default="data/distorted")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/llm_results.csv")
    ap.add_argument("--max-plates", type=int, default=0,
                    help="only the first N test plates, all conditions each (0 = all)")
    ap.add_argument("--explain", choices=["none", "severe", "all"], default="severe")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between plates' calls (raise it if you hit rate limits)")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env"))
    import llm_client
    client = llm_client.OpenAIClient() if args.provider == "openai" else llm_client.GeminiClient()

    plates = load_plates(args.truth, args.split, args.raw)
    truth = {i: t for i, _, t in plates}
    items = build_items(plates, args.distorted, args.max_plates)
    n_clean = sum(1 for it in items if it[3] == "original")
    print(f"{len(plates)} verified {args.split} plates; {len(items)} images to process "
          f"({n_clean} clean, {len(items) - n_clean} distorted)")
    if items and len(items) == n_clean:
        print("No distorted images found. Run: python src/generate_distorted.py")
    if not items:
        sys.exit("Nothing to run. Check data/raw/test and data/ground_truth.csv.")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    run(client, items, truth, args.out, "llm", args.explain, args.pause)


if __name__ == "__main__":
    main()
