"""Plate detection: classical (Canny, Sobel, Hybrid) and deep learning (YOLO).

Both return a cropped BGR plate image, or None if nothing is found.
"""
import pathlib
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np


def _extract_candidates(mask, method_tag):
    """Extract candidate (x, y, w, h, contour_area, tag) tuples from a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 0 and h > 0:
            out.append((x, y, w, h, cv2.contourArea(c), method_tag))
        # Also test a tight polygon approximation for slightly tilted/bordered plates
        peri = cv2.arcLength(c, True)
        if peri > 20:
            approx = cv2.approxPolyDP(c, 0.03 * peri, True)
            if len(approx) == 4:
                ax, ay, aw, ah = cv2.boundingRect(approx)
                if aw > 0 and ah > 0:
                    out.append((ax, ay, aw, ah, cv2.contourArea(approx), method_tag))
    return out


def _canny_candidates(gray):
    """Edge-based candidates using bilateral smoothing + multi-threshold Canny."""
    smooth = cv2.bilateralFilter(gray, 9, 50, 50)
    cands = []
    for t1, t2 in ((50, 150), (80, 200)):
        edges = cv2.Canny(smooth, t1, t2)
        for kw, kh in ((11, 5), (17, 7)):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            cands.extend(_extract_candidates(closed, "canny"))
    return cands


def _sobel_candidates(gray):
    """Gradient-based candidates using vertical Sobel-X + blackhat + Otsu thresholding."""
    grad_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    grad_u8 = cv2.normalize(grad_x, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    grad_u8 = cv2.GaussianBlur(grad_u8, (5, 3), 0)
    _, bw = cv2.threshold(grad_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Blackhat highlights dark characters on a bright plate background
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, bh_kernel)
    _, bh_bw = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cands = []
    for mask in (bw, bh_bw):
        for kw, kh in ((13, 3), (15, 7), (19, 5)):
            k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
            closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
            opened = cv2.morphologyEx(
                closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            )
            cands.extend(_extract_candidates(opened, "sobel"))
    return cands


def _deduplicate_boxes(cands):
    """Merge near-duplicate boxes to speed up ROI scoring."""
    kept = []
    seen = set()
    for x, y, w, h, carea, _ in cands:
        key = (x // 3, y // 3, w // 3, h // 3)
        if key in seen:
            continue
        seen.add(key)
        kept.append((x, y, w, h, carea))
    return kept


def _contains_frac(outer, inner):
    """Fraction of `inner` box area contained inside `outer` box."""
    ox, oy, ow, oh = outer
    ix, iy, iw, ih = inner
    x1, y1 = max(ox, ix), max(oy, iy)
    x2, y2 = min(ox + ow, ix + iw), min(oy + oh, iy + ih)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / float(iw * ih) if iw * ih > 0 else 0.0


def _score_candidate(box, gray, hsv, sobel_x, h_img, w_img):
    """Score a candidate plate box using classical photometric, edge, and shape cues."""
    x, y, w, h, carea = box
    if w < 26 or h < 13:
        return -1.0
    ratio = w / h
    area_frac = (w * h) / (h_img * w_img)
    if not (1.55 <= ratio <= 7.6 and 0.0012 <= area_frac <= 0.18):
        return -1.0

    roi_g = gray[y:y + h, x:x + w]
    roi_hsv = hsv[y:y + h, x:x + w]
    roi_sx = sobel_x[y:y + h, x:x + w]
    if roi_g.size == 0:
        return -1.0

    # 1. White/light background: high 75th-percentile brightness & low median saturation
    v_p75 = float(np.percentile(roi_g, 75)) / 255.0
    v_med = float(np.median(roi_hsv[:, :, 2])) / 255.0
    s_med = float(np.median(roi_hsv[:, :, 1])) / 255.0
    whiteness = 0.6 * v_p75 + 0.4 * v_med - 0.9 * s_med
    if v_p75 < 0.42:
        return -1.0

    # 2. Internal vertical edge density (characters have dense vertical strokes)
    sx_mean = float(np.mean(roi_sx))
    sx_score = min(sx_mean / 95.0, 1.35)
    if sx_mean < 22.0:
        return -1.0

    # 3. Bimodal dark-ink-on-light contrast inside ROI
    std_score = min(float(np.std(roi_g)) / 58.0, 1.2)
    p85 = np.percentile(roi_g, 85)
    dark_frac = float(np.mean(roi_g < p85 * 0.65))
    # Saudi plate ink typically occupies ~12% to ~42% of the plate ROI
    ink_score = max(0.0, 1.0 - abs(dark_frac - 0.25) / 0.25)

    # 4. Rectangularity + aspect ratio preference (standard ~2.1 or long ~4.8 Saudi plates)
    rect_fill = min(carea / float(w * h), 1.0)
    d_std = abs(ratio - 2.1) / 0.9
    d_long = abs(ratio - 4.8) / 1.4
    aspect_score = float(np.exp(-0.5 * min(d_std, d_long) ** 2))

    # 5. Mild margin downweight for extreme sky/curb edges (top <15% or bottom >88%)
    cy = (y + 0.5 * h) / h_img
    margin_mult = 0.65 if (cy < 0.15 or cy > 0.88) else 1.0

    score = (
        1.8 * sx_score
        + 1.5 * max(0.0, whiteness)
        + 0.9 * std_score
        + 0.8 * ink_score
        + 0.7 * aspect_score
        + 0.4 * rect_fill
    ) * margin_mult
    return score


def detect_plate_classical_box(img, method="hybrid"):
    """Detect the best license plate box (x, y, w, h) using classical CV, or None.

    method: 'canny', 'sobel', or 'hybrid' (Canny + Sobel + bright-plate regions).
    """
    if img is None or img.size == 0:
        return None
    if method not in {"canny", "sobel", "hybrid"}:
        raise ValueError(f"Unknown classical method: {method}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV) if img.ndim == 3 else cv2.cvtColor(
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cv2.COLOR_BGR2HSV
    )
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    h_img, w_img = gray.shape

    cands = []
    if method in {"canny", "hybrid"}:
        cands.extend(_canny_candidates(gray))
    if method in {"sobel", "hybrid"}:
        cands.extend(_sobel_candidates(gray))

    scored = []
    for box in _deduplicate_boxes(cands):
        sc = _score_candidate(box, gray, hsv, sobel_x, h_img, w_img)
        if sc > 0:
            scored.append((sc, box[:4]))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_box = scored[0]

    # Avoid picking a single inner quadrant (e.g. bottom row) when the full plate encloses it
    enclosing = [
        (sc, b)
        for sc, b in scored[1:]
        if b[2] * b[3] > 1.6 * best_box[2] * best_box[3]
        and sc >= 0.78 * best_score
        and _contains_frac(b, best_box) >= 0.75
    ]
    if enclosing:
        best_box = max(enclosing, key=lambda item: item[0])[1]
    return best_box


def detect_plate_classical(img, method="hybrid"):
    """Classical pipeline returning a cropped BGR plate image, or None if nothing is found."""
    box = detect_plate_classical_box(img, method=method)
    if box is None:
        return None
    x, y, w, h = box
    crop = img[y:y + h, x:x + w]
    return crop if crop.size else None


def _box_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def evaluate_detector_xml(data_dir, method="hybrid"):
    """Benchmark detect_plate_classical_box against Pascal VOC XML ground-truth boxes."""
    xmls = sorted(pathlib.Path(data_dir).glob("*.xml"))
    ious = []
    t0 = time.perf_counter()
    for xp in xmls:
        img = cv2.imread(str(xp.with_suffix(".jpg")))
        tree = ET.parse(xp).getroot()
        gt_boxes = []
        for obj in tree.findall("object"):
            b = obj.find("bndbox")
            x1, y1, x2, y2 = [int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            gt_boxes.append((x1, y1, x2 - x1, y2 - y1))
        pred = detect_plate_classical_box(img, method=method)
        if pred is None or not gt_boxes:
            ious.append(0.0)
        else:
            ious.append(max(_box_iou(pred, g) for g in gt_boxes))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(xmls))
    n = max(1, len(ious))
    return {
        "n": len(ious),
        "iou_50": sum(x >= 0.5 for x in ious) / n,
        "iou_30": sum(x >= 0.3 for x in ious) / n,
        "mean_iou": sum(ious) / n,
        "ms_per_img": dt_ms,
    }


class YoloPlateDetector:
    """Wrap an Ultralytics YOLO model fine-tuned for Saudi license plate detection."""

    DEFAULT_WEIGHTS = "models/yolo_plate.pt"

    def __init__(self, weights=None, conf=0.25, device=None):
        import torch
        from ultralytics import YOLO

        if weights is None:
            weights = self.DEFAULT_WEIGHTS if pathlib.Path(self.DEFAULT_WEIGHTS).exists() else "yolov8n.pt"
        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.conf = conf
        self.device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")

    def detect_box(self, img):
        if img is None or img.size == 0:
            return None
        res = self.model.predict(img, conf=self.conf, device=self.device, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return None
        i = int(np.argmax(res.boxes.conf.cpu().numpy()))
        x1, y1, x2, y2 = res.boxes.xyxy[i].cpu().numpy().astype(int)
        h_img, w_img = img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        return (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    def detect(self, img):
        box = self.detect_box(img)
        if box is None:
            return None
        x, y, w, h = box
        crop = img[y:y + h, x:x + w]
        return crop if crop.size else None


def evaluate_yolo_xml(data_dir, weights=None, conf=0.25):
    """Benchmark YoloPlateDetector against Pascal VOC XML ground-truth boxes."""
    detector = YoloPlateDetector(weights=weights, conf=conf)
    xmls = sorted(pathlib.Path(data_dir).glob("*.xml"))
    ious = []
    # Warm up one inference for accurate timing
    if xmls:
        first_img = cv2.imread(str(xmls[0].with_suffix(".jpg")))
        if first_img is not None:
            detector.detect_box(first_img)
    t0 = time.perf_counter()
    for xp in xmls:
        img = cv2.imread(str(xp.with_suffix(".jpg")))
        tree = ET.parse(xp).getroot()
        gt_boxes = []
        for obj in tree.findall("object"):
            b = obj.find("bndbox")
            x1, y1, x2, y2 = [int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            gt_boxes.append((x1, y1, x2 - x1, y2 - y1))
        pred = detector.detect_box(img)
        if pred is None or not gt_boxes:
            ious.append(0.0)
        else:
            ious.append(max(_box_iou(pred, g) for g in gt_boxes))
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(xmls))
    n = max(1, len(ious))
    return {
        "n": len(ious),
        "iou_50": sum(x >= 0.5 for x in ious) / n,
        "iou_30": sum(x >= 0.3 for x in ious) / n,
        "mean_iou": sum(ious) / n,
        "ms_per_img": dt_ms,
    }


if __name__ == "__main__":
    for split in ("train", "test"):
        d = pathlib.Path("data/raw") / split
        if not d.exists():
            continue
        for m in ("canny", "sobel", "hybrid"):
            r = evaluate_detector_xml(d, method=m)
            print(
                f"{split:5s} | {m:6s} | n={r['n']:3d} | "
                f"IoU>=0.5: {r['iou_50']*100:5.1f}% | "
                f"IoU>=0.3: {r['iou_30']*100:5.1f}% | "
                f"mean_IoU: {r['mean_iou']:.3f} | {r['ms_per_img']:.1f} ms/img"
            )
