"""Shared dataset helpers: load Saeed's verified ground truth, XML boxes, and export YOLO format."""
import os
import pathlib
import shutil
import xml.etree.ElementTree as ET

import pandas as pd


def load_ground_truth(csv_path="data/ground_truth.csv", split=None, verified_only=True):
    """Load ground truth into a normalized DataFrame with columns:
    image_id, filename, split, plate_text, image_path, xml_path.

    Supports both Saeed's schema (Image, Split, Ground Truth, Review Status)
    and the simplified README schema (image_id, plate_text).
    """
    df = pd.read_csv(csv_path, dtype=str)
    cols = {c.strip(): c for c in df.columns}

    if "Image" in cols and "Ground Truth" in cols:
        out = pd.DataFrame()
        out["filename"] = df[cols["Image"]].astype(str).str.strip()
        out["image_id"] = out["filename"].apply(lambda f: os.path.splitext(f)[0])
        out["split"] = df[cols["Split"]].astype(str).str.strip().str.lower() if "Split" in cols else "train"
        out["plate_text"] = df[cols["Ground Truth"]].fillna("").astype(str).str.strip().str.upper()
        out["review_status"] = (
            df[cols["Review Status"]].fillna("").astype(str).str.strip()
            if "Review Status" in cols
            else "Verified"
        )
        if verified_only:
            out = out[out["review_status"].str.lower() == "verified"]
    elif "image_id" in cols and "plate_text" in cols:
        out = pd.DataFrame()
        out["image_id"] = df[cols["image_id"]].astype(str).str.strip().apply(
            lambda f: os.path.splitext(f)[0]
        )
        out["filename"] = out["image_id"] + ".jpg"
        out["split"] = df[cols["split"]].astype(str).str.strip().str.lower() if "split" in cols else "test"
        out["plate_text"] = df[cols["plate_text"]].fillna("").astype(str).str.strip().str.upper()
        out["review_status"] = "Verified"
    else:
        raise ValueError(f"Unrecognized ground truth schema in {csv_path}: {list(df.columns)}")

    out = out[out["plate_text"] != ""].copy()
    if split is not None:
        out = out[out["split"] == split.lower()].copy()

    raw_root = pathlib.Path("data/raw")
    out["image_path"] = out.apply(
        lambda r: str(raw_root / r["split"] / r["filename"]), axis=1
    )
    out["xml_path"] = out.apply(
        lambda r: str(raw_root / r["split"] / (r["image_id"] + ".xml")), axis=1
    )
    return out.reset_index(drop=True)


def load_xml_boxes(xml_path):
    """Return list of (x, y, w, h) tuples from a Pascal VOC XML file."""
    p = pathlib.Path(xml_path)
    if not p.exists():
        return []
    root = ET.parse(p).getroot()
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        x1 = int(b.findtext("xmin"))
        y1 = int(b.findtext("ymin"))
        x2 = int(b.findtext("xmax"))
        y2 = int(b.findtext("ymax"))
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def export_yolo_dataset(raw_root="data/raw", out_root="data/yolo_dataset"):
    """Convert Pascal VOC train/test XMLs under data/raw into Ultralytics YOLO format.

    Returns path to the generated dataset.yaml.
    """
    raw = pathlib.Path(raw_root)
    out = pathlib.Path(out_root)
    counts = {}

    for src_split, dst_split in (("train", "train"), ("test", "val")):
        img_out = out / "images" / dst_split
        lbl_out = out / "labels" / dst_split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        n = 0
        for xp in sorted((raw / src_split).glob("*.xml")):
            ip = xp.with_suffix(".jpg")
            if not ip.exists():
                continue
            root = ET.parse(xp).getroot()
            sz = root.find("size")
            W = float(sz.findtext("width"))
            H = float(sz.findtext("height"))
            lines = []
            for obj in root.findall("object"):
                b = obj.find("bndbox")
                if b is None:
                    continue
                x1, y1, x2, y2 = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / W))
                yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / H))
                bw = max(0.0, min(1.0, (x2 - x1) / W))
                bh = max(0.0, min(1.0, (y2 - y1) / H))
                if bw > 0 and bh > 0:
                    lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            if not lines:
                continue
            shutil.copy2(ip, img_out / ip.name)
            (lbl_out / (ip.stem + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf-8")
            n += 1
        counts[dst_split] = n

    yaml_path = out / "dataset.yaml"
    yaml_content = (
        f"path: {out.resolve().as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: numberplate\n"
    )
    yaml_path.write_text(yaml_content, encoding="utf-8")
    return str(yaml_path), counts


if __name__ == "__main__":
    gt_tr = load_ground_truth(split="train")
    gt_te = load_ground_truth(split="test")
    print(f"Verified ground truth -> train: {len(gt_tr)}, test: {len(gt_te)}")
