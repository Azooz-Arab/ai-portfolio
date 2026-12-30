"""Fine-tune YOLOv8n on the KSA license plate dataset and save models/yolo_plate.pt."""
import argparse
import os
import pathlib
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from ultralytics import YOLO

import dataset_utils
import detection


def train_yolo(epochs=45, imgsz=640, batch=16, out_weights="models/yolo_plate.pt"):
    yaml_path, counts = dataset_utils.export_yolo_dataset()
    print(f"Exported YOLO dataset -> {yaml_path} (counts={counts})")

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Training YOLOv8n on device={device} (CUDA available: {torch.cuda.is_available()})")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        project="runs/detect",
        name="ksa_plate_yolov8n",
        exist_ok=True,
        verbose=True,
        seed=42,
    )

    best_pt = pathlib.Path(results.save_dir) / "weights" / "best.pt"
    out_p = pathlib.Path(out_weights)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_pt, out_p)
    print(f"Saved best YOLO weights -> {out_p}")

    for split in ("train", "test"):
        r = detection.evaluate_yolo_xml(pathlib.Path("data/raw") / split, weights=str(out_p))
        print(
            f"YOLO {split:5s} | n={r['n']:3d} | "
            f"IoU>=0.5: {r['iou_50']*100:5.1f}% | "
            f"IoU>=0.3: {r['iou_30']*100:5.1f}% | "
            f"mean_IoU: {r['mean_iou']:.3f} | {r['ms_per_img']:.1f} ms/img"
        )
    return str(out_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default="models/yolo_plate.pt")
    args = ap.parse_args()
    train_yolo(epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, out_weights=args.out)


if __name__ == "__main__":
    main()
