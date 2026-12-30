"""Generate controlled synthetic distortions for all verified test images.

Saves files to data/distorted/<type>_<level>_<image_id>.png so both CV runners
and Ghassan's src/run_llm_eval.py can parse them directly.
"""
import argparse
import os
import pathlib
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from tqdm import tqdm

import dataset_utils
import distortions


def generate(split="test", out_dir="data/distorted", seed=42, limit=0):
    gt = dataset_utils.load_ground_truth(split=split, verified_only=True)
    if limit > 0:
        gt = gt.head(limit)

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Reset RNG for reproducible synthetic distortions
    distortions._rng = np.random.default_rng(seed)

    written = 0
    for _, row in tqdm(gt.iterrows(), total=len(gt), desc=f"Distorting {split}"):
        img = cv2.imread(row["image_path"])
        if img is None:
            continue
        image_id = row["image_id"]
        for dname in distortions.DISTORTIONS:
            for sev in distortions.SEVERITIES:
                dst = out_path / f"{dname}_{sev}_{image_id}.png"
                aug = distortions.apply(img, dname, sev)
                cv2.imwrite(str(dst), aug)
                written += 1

    print(
        f"Generated {written} distorted images ({len(gt)} plates x "
        f"{len(distortions.DISTORTIONS)} distortions x {len(distortions.SEVERITIES)} severities) -> {out_dir}"
    )
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--out", default="data/distorted")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    generate(split=args.split, out_dir=args.out, seed=args.seed, limit=args.limit)


if __name__ == "__main__":
    main()
