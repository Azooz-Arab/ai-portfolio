"""Plate text recognition. Every recognizer returns (text, confidence in 0..1)."""
import re
import cv2
import numpy as np

# Saudi plates use Arabic letters with Latin equivalents, plus digits.
PLATE_DIGITS = "0123456789"
PLATE_LETTERS = "ABDEGHJKLNRSTUVXZ"
PLATE_CHARS = PLATE_DIGITS + PLATE_LETTERS


def _decode_saudi_probs(probs, classes):
    """Decode per-character class probabilities respecting Saudi plate layout (digits + 3 letters)."""
    n = len(probs)
    if n == 0:
        return "", 0.0
    classes = list(classes)
    if n < 4:
        idx = probs.argmax(axis=1)
        return "".join(classes[i] for i in idx), float(probs.max(axis=1).mean())

    digit_mask = np.array([c in PLATE_DIGITS for c in classes], dtype=bool)
    letter_mask = np.array([c in PLATE_LETTERS for c in classes], dtype=bool)
    out_chars, out_confs = [], []
    split_pos = n - 3
    for pos in range(n):
        row = probs[pos]
        mask = digit_mask if pos < split_pos else letter_mask
        if mask.any():
            masked = np.where(mask, row, -1.0)
            best = int(masked.argmax())
            total = float(row[mask].sum())
            conf = float(row[best] / total) if total > 0 else float(row[best])
        else:
            best = int(row.argmax())
            conf = float(row[best])
        out_chars.append(classes[best])
        out_confs.append(conf)
    return "".join(out_chars), float(np.mean(out_confs))


def clean_text(text, saudi_only=False):
    cleaned = re.sub(r"[^0-9A-Za-z؀-ۿ]", "", text or "").upper()
    if saudi_only:
        # Map common OCR confusions to valid Saudi Latin characters before filtering
        trans = str.maketrans({"O": "0", "I": "1", "Q": "0", "C": "G", "P": "R", "M": "N", "W": "V", "Y": "V", "F": "E"})
        cleaned = cleaned.translate(trans)
        cleaned = "".join(ch for ch in cleaned if ch in PLATE_CHARS)
    return cleaned


def extract_english_row(plate, bottom_row_only=True):
    """Crop the English row of a standard 2-row Saudi plate (w/h < 3.2), removing KSA strip."""
    if plate is None or plate.size == 0:
        return plate
    ph, pw = plate.shape[:2]
    if ph == 0 or pw == 0:
        return plate
    if bottom_row_only and (pw / ph) < 3.2:
        y1, y2 = int(0.45 * ph), int(0.97 * ph)
        x1, x2 = int(0.01 * pw), int(0.90 * pw)
    else:
        y1, y2 = int(0.05 * ph), int(0.95 * ph)
        x1, x2 = int(0.01 * pw), int(0.93 * pw)
    crop = plate[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]
    return crop if crop.size else plate


def preprocess(plate, scale=3.0, pad=10):
    """Upscale + CLAHE + light white border; helps EasyOCR and Tesseract read tiny crops."""
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    if pad > 0:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return gray


# ---------- Deep learning OCR ----------
class EasyOCRRecognizer:
    """Pre-trained EasyOCR tuned for Saudi 2-row digit/letter plate layout (auto-GPU)."""

    def __init__(self, langs=("en",), gpu=None, bottom_row_only=True):
        import easyocr
        import torch

        use_gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
        self.reader = easyocr.Reader(list(langs), gpu=use_gpu, verbose=False)
        self.bottom_row_only = bottom_row_only

    def _read_crop(self, crop, allowlist=PLATE_CHARS, scale=3.5, pad=14):
        if crop is None or crop.size == 0:
            return "", 0.0
        img = preprocess(crop, scale=scale, pad=pad)
        results = self.reader.readtext(img, allowlist=allowlist, paragraph=False)
        if not results:
            results = self.reader.recognize(img, allowlist=allowlist)
        if not results:
            return "", 0.0
        # Sort boxes left-to-right so digits always precede letters
        results.sort(key=lambda r: min(pt[0] for pt in r[0]))
        raw = "".join(r[1] for r in results).upper()
        text = "".join(ch for ch in raw if ch in allowlist)
        conf = float(np.mean([r[2] for r in results]))
        return text, conf

    def __call__(self, plate):
        if plate is None or plate.size == 0:
            return "", 0.0
        ph, pw = plate.shape[:2]
        if self.bottom_row_only and ph > 0 and (pw / ph) < 3.2:
            # Standard 2-row Saudi plate: left box = digits (1-4), right box = 3 Latin letters
            y1, y2 = int(0.47 * ph), int(0.95 * ph)
            left = plate[y1:max(y1 + 1, y2), int(0.03 * pw):max(int(0.03 * pw) + 1, int(0.49 * pw))]
            right = plate[y1:max(y1 + 1, y2), int(0.50 * pw):max(int(0.50 * pw) + 1, int(0.87 * pw))]
            d_txt, d_conf = self._read_crop(left, allowlist=PLATE_DIGITS, scale=4.0, pad=16)
            l_txt, l_conf = self._read_crop(right, allowlist=PLATE_LETTERS, scale=4.0, pad=16)
            d_txt = d_txt[:4]
            l_txt = l_txt[-3:]
            if d_txt or l_txt:
                confs = [c for c in (d_conf, l_conf) if c > 0]
                return d_txt + l_txt, float(np.mean(confs)) if confs else 0.0

        row = extract_english_row(plate, bottom_row_only=self.bottom_row_only)
        text, conf = self._read_crop(row, allowlist=PLATE_CHARS, scale=3.5, pad=14)
        if not text:
            text, conf = self._read_crop(plate, allowlist=PLATE_CHARS, scale=3.0, pad=12)
        return text, conf


class TesseractRecognizer:
    """Pre-trained Tesseract OCR tuned for Saudi English plate characters."""

    def __init__(self, lang="eng", bottom_row_only=True):
        self.lang = lang
        self.bottom_row_only = bottom_row_only

    def __call__(self, plate):
        import pytesseract
        if plate is None or plate.size == 0:
            return "", 0.0
        row = extract_english_row(plate, bottom_row_only=self.bottom_row_only)
        img = preprocess(row, scale=3.0, pad=10)
        cfg = f"--psm 7 -c tessedit_char_whitelist={PLATE_CHARS}"
        data = pytesseract.image_to_data(img, lang=self.lang, config=cfg, output_type=pytesseract.Output.DICT)
        words = [(w, float(c)) for w, c in zip(data["text"], data["conf"]) if w.strip() and float(c) >= 0]
        if not words:
            return "", 0.0
        return clean_text("".join(w for w, _ in words), saudi_only=True), float(np.mean([c for _, c in words])) / 100


# ---------- Handcrafted features + shallow classifier ----------
def _normalize_char_patch(char_img, size=(32, 32), pad=3):
    """Pad a binary/grayscale character crop into a centered square patch before resizing."""
    img = cv2.cvtColor(char_img, cv2.COLOR_BGR2GRAY) if char_img.ndim == 3 else char_img
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.zeros(size, dtype=np.uint8)
    side = max(h, w) + 2 * pad
    canvas = np.zeros((side, side), dtype=np.uint8)
    y0 = (side - h) // 2
    x0 = (side - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(canvas, size, interpolation=cv2.INTER_AREA if side > size[0] else cv2.INTER_CUBIC)


def _remove_nested_boxes(boxes):
    """Drop boxes mostly contained inside another box (e.g. inner hole of '0', '6', '8', 'B')."""
    kept = []
    for i, (x, y, w, h) in enumerate(boxes):
        area_i = w * h
        nested = False
        for j, (ox, oy, ow, oh) in enumerate(boxes):
            if i == j or ow * oh <= area_i:
                continue
            ix1, iy1 = max(x, ox), max(y, oy)
            ix2, iy2 = min(x + w, ox + ow), min(y + h, oy + oh)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter >= 0.75 * area_i:
                nested = True
                break
        if not nested:
            kept.append((x, y, w, h))
    return kept


def segment_characters(plate, min_h_frac=0.35, bottom_row_only=True):
    """Split a Saudi plate into character crops left-to-right.

    For standard 2-row Saudi plates (w/h < 3.2), isolates the English bottom row
    and strips the right-side KSA emblem band and central vertical divider line.
    """
    if plate is None or plate.size == 0:
        return []
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY) if plate.ndim == 3 else plate
    ph, pw = gray.shape[:2]
    if ph == 0 or pw == 0:
        return []

    if bottom_row_only and (pw / ph) < 3.2:
        y1, y2 = int(0.46 * ph), int(0.96 * ph)
        x1, x2 = int(0.02 * pw), int(0.89 * pw)
    else:
        y1, y2 = int(0.08 * ph), int(0.92 * ph)
        x1, x2 = int(0.02 * pw), int(0.92 * pw)
    roi = gray[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)]

    # Upscale to a fixed height for consistent stroke thickness and thresholding
    target_h = 80
    scale = target_h / max(1, roi.shape[0])
    roi = cv2.resize(roi, (max(1, int(roi.shape[1] * scale)), target_h), interpolation=cv2.INTER_CUBIC)
    roi = cv2.createCLAHE(2.0, (8, 8)).apply(roi)

    # Combine Otsu and adaptive thresholding to stay robust across lighting gradients
    _, bw_otsu = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw_adap = cv2.adaptiveThreshold(
        roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8
    )
    bw = cv2.bitwise_and(bw_otsu, bw_adap) if np.mean(bw_otsu > 0) > 0.45 else bw_otsu

    # Remove top/bottom border frame rows that span most of the crop width
    row_fill = np.mean(bw > 0, axis=1)
    bw[row_fill > 0.72, :] = 0

    # Clear thin outer border pixels
    bw[:2, :] = 0
    bw[-2:, :] = 0
    bw[:, :2] = 0
    bw[:, -2:] = 0

    # Remove thin full-height vertical divider lines (between digits and letters)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    cleaned = np.zeros_like(bw)
    rh, rw = bw.shape
    for lbl in range(1, num_labels):
        cx, cy, cw, ch, area = stats[lbl]
        # Skip thin full-height divider bars or tiny specks
        if ch > 0.88 * rh and cw <= max(4, int(0.06 * rh)):
            continue
        if area < 20:
            continue
        cleaned[labels == lbl] = 255

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    min_box_area = 0.04 * (rh * rh)
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        ar = w / max(1, h)
        # Drop thin edge slivers near left/right borders
        if (x <= 4 or x + w >= rw - 4) and w < 0.15 * rh:
            continue
        # Allow narrow '1'/'I' (~0.14) up to wide 'W'/'M' (~1.25), exclude plate frame bars
        if h >= min_h_frac * rh and 0.12 <= ar <= 1.25 and w < 0.35 * rw and (w * h) >= min_box_area:
            boxes.append((x, y, w, h))

    boxes = _remove_nested_boxes(boxes)
    boxes.sort(key=lambda b: b[0])
    return [cleaned[y:y + h, x:x + w] for x, y, w, h in boxes]


def hog_features(char_img, size=(32, 32)):
    img = _normalize_char_patch(char_img, size=size)
    if hasattr(cv2, "HOGDescriptor"):
        hog = cv2.HOGDescriptor(size, (16, 16), (8, 8), (8, 8), 9)
        return hog.compute(img).flatten()
    from skimage.feature import hog as skimage_hog
    return skimage_hog(
        img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True
    ).astype(np.float32)


def _make_calibrated_svc():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC
    return CalibratedClassifierCV(SVC(kernel="rbf", C=3.0), cv=3, ensemble=False)


class HogSvmRecognizer:
    """Handcrafted baseline: segment characters, HOG features, SVM classifier.

    Train with fit(char_images, labels) on labeled character crops.
    """

    def __init__(self):
        self.clf = _make_calibrated_svc()
        self.fitted = False

    def fit(self, char_images, labels):
        X = np.array([hog_features(c) for c in char_images])
        self.clf.fit(X, labels)
        self.fitted = True

    def __call__(self, plate):
        if not self.fitted:
            raise RuntimeError("Call fit() first")
        chars = segment_characters(plate)
        if not chars:
            return "", 0.0
        X = np.array([hog_features(c) for c in chars])
        probs = self.clf.predict_proba(X)
        return _decode_saudi_probs(probs, self.clf.classes_)

    def save(self, path):
        import joblib
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"clf": self.clf, "fitted": self.fitted}, p)

    @classmethod
    def load(cls, path):
        import joblib
        data = joblib.load(path)
        obj = cls()
        obj.clf = data["clf"]
        obj.fitted = data["fitted"]
        return obj


def _dense_sift_descriptors(char_img, size=(48, 48), step=8, kp_size=10):
    """Extract dense SIFT descriptors on a regular grid over a normalized character patch."""
    img = _normalize_char_patch(char_img, size=size, pad=4)
    sift = cv2.SIFT_create()
    kps = [
        cv2.KeyPoint(float(x), float(y), float(kp_size))
        for y in range(step, size[1] - step + 1, step)
        for x in range(step, size[0] - step + 1, step)
    ]
    _, des = sift.compute(img, kps)
    if des is None or len(des) == 0:
        return np.zeros((1, 128), dtype=np.float32)
    return des.astype(np.float32)


class SiftSvmRecognizer:
    """Handcrafted baseline: segment characters, Dense SIFT + BoVW histogram, SVM classifier."""

    def __init__(self, n_clusters=48):
        from sklearn.cluster import MiniBatchKMeans
        self.n_clusters = n_clusters
        self.kmeans = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
        self.clf = _make_calibrated_svc()
        self.fitted = False

    def _bovw_hist(self, des):
        words = self.kmeans.predict(des)
        hist = np.bincount(words, minlength=self.n_clusters).astype(np.float32)
        norm = np.linalg.norm(hist)
        return hist / norm if norm > 0 else hist

    def fit(self, char_images, labels):
        des_list = [_dense_sift_descriptors(c) for c in char_images]
        all_des = np.vstack(des_list)
        self.kmeans.fit(all_des)
        X = np.array([self._bovw_hist(d) for d in des_list])
        self.clf.fit(X, labels)
        self.fitted = True

    def __call__(self, plate):
        if not self.fitted:
            raise RuntimeError("Call fit() first")
        chars = segment_characters(plate)
        if not chars:
            return "", 0.0
        X = np.array([self._bovw_hist(_dense_sift_descriptors(c)) for c in chars])
        probs = self.clf.predict_proba(X)
        return _decode_saudi_probs(probs, self.clf.classes_)

    def save(self, path):
        import joblib
        import pathlib
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"kmeans": self.kmeans, "clf": self.clf, "n_clusters": self.n_clusters, "fitted": self.fitted}, p)

    @classmethod
    def load(cls, path):
        import joblib
        data = joblib.load(path)
        obj = cls(n_clusters=data["n_clusters"])
        obj.kmeans = data["kmeans"]
        obj.clf = data["clf"]
        obj.fitted = data["fitted"]
        return obj


# ---------- Custom CNN character classifier (Abdulaziz) ----------
class CustomCnnRecognizer:
    """Custom PyTorch CNN trained on 32x32 Saudi license plate character crops."""

    def __init__(self, chars=PLATE_CHARS, device=None):
        import torch
        import torch.nn as nn

        self.chars = list(chars)
        self.char_to_idx = {c: i for i, c in enumerate(self.chars)}
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, len(self.chars)),
        ).to(self.device)
        self.fitted = False

    def _to_tensor(self, char_images):
        import torch
        arr = np.stack([_normalize_char_patch(c, size=(32, 32)) for c in char_images], axis=0)
        arr = (arr.astype(np.float32) / 255.0)[:, None, :, :]
        return torch.from_numpy(arr)

    def fit(self, char_images, labels, epochs=35, batch_size=64, lr=1e-3, seed=42):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        valid = [(c, self.char_to_idx[y]) for c, y in zip(char_images, labels) if y in self.char_to_idx]
        X = self._to_tensor([c for c, _ in valid])
        y = torch.tensor([yi for _, yi in valid], dtype=torch.long)

        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss()

        self.model.train()
        for _ in range(epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                opt.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
        self.model.eval()
        self.fitted = True

    def predict_chars(self, char_images):
        import torch
        if not self.fitted:
            raise RuntimeError("Call fit() first")
        if not char_images:
            return [], np.array([], dtype=np.float32)
        X = self._to_tensor(char_images).to(self.device)
        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(X), dim=1).cpu().numpy()
        idx = probs.argmax(axis=1)
        preds = [self.chars[i] for i in idx]
        confs = probs.max(axis=1)
        return preds, confs

    def __call__(self, plate):
        import torch
        if not self.fitted:
            raise RuntimeError("Call fit() first")
        chars = segment_characters(plate)
        if not chars:
            return "", 0.0
        X = self._to_tensor(chars).to(self.device)
        self.model.eval()
        with torch.no_grad():
            probs = torch.softmax(self.model(X), dim=1).cpu().numpy()
        return _decode_saudi_probs(probs, self.chars)

    def save(self, path):
        import pathlib
        import torch
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.model.state_dict(), "chars": self.chars}, p)

    @classmethod
    def load(cls, path, device=None):
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        obj = cls(chars=ckpt["chars"], device=device)
        obj.model.load_state_dict(ckpt["state_dict"])
        obj.model.eval()
        obj.fitted = True
        return obj


def _augment_real_char(crop, rng):
    """Apply mild realistic augmentation to an extracted binary character crop."""
    h, w = crop.shape[:2]
    pad = max(6, max(h, w) // 4)
    canvas = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    ch, cw = canvas.shape[:2]
    angle = float(rng.uniform(-7, 7))
    scale = float(rng.uniform(0.92, 1.08))
    M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, scale)
    M[0, 2] += float(rng.uniform(-1.5, 1.5))
    M[1, 2] += float(rng.uniform(-1.5, 1.5))
    aug = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0)
    if rng.random() < 0.35:
        k = np.ones((2, 2), np.uint8)
        aug = cv2.dilate(aug, k, iterations=1) if rng.random() < 0.5 else cv2.erode(aug, k, iterations=1)
    _, bw = cv2.threshold(aug, 100, 255, cv2.THRESH_BINARY)
    ys, xs = np.where(bw > 0)
    if len(xs) == 0 or len(ys) == 0:
        return crop
    return bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def extract_real_char_dataset(
    split="train",
    csv_path="data/ground_truth.csv",
    augment_copies=4,
    min_per_char=40,
    seed=42,
):
    """Extract verified real Saudi character crops from `split` (train only!) via exact-length alignment.

    Supplements rare characters with synthetic glyphs so all 27 PLATE_CHARS are covered.
    Returns (images, labels, stats_dict).
    """
    import dataset_utils

    rng = np.random.default_rng(seed)
    gt = dataset_utils.load_ground_truth(csv_path=csv_path, split=split, verified_only=True)

    real_imgs, real_lbls = [], []
    matched_plates = 0
    for _, row in gt.iterrows():
        boxes = dataset_utils.load_xml_boxes(row["xml_path"])
        if not boxes:
            continue
        img = cv2.imread(row["image_path"])
        if img is None:
            continue
        x, y, w, h = boxes[0]
        plate = img[y:y + h, x:x + w]
        chars = segment_characters(plate)
        truth = row["plate_text"]
        if len(chars) == len(truth):
            matched_plates += 1
            for ch_img, ch_lbl in zip(chars, truth):
                if ch_lbl in PLATE_CHARS:
                    real_imgs.append(ch_img)
                    real_lbls.append(ch_lbl)

    # Augment real crops so classifiers learn real Saudi font variations
    all_imgs = list(real_imgs)
    all_lbls = list(real_lbls)
    for ch_img, ch_lbl in zip(real_imgs, real_lbls):
        for _ in range(augment_copies):
            all_imgs.append(_augment_real_char(ch_img, rng))
            all_lbls.append(ch_lbl)

    # Supplement any underrepresented class with synthetic glyphs
    counts = {c: 0 for c in PLATE_CHARS}
    for y in all_lbls:
        counts[y] = counts.get(y, 0) + 1
    synth_added = 0
    for ch in PLATE_CHARS:
        deficit = max(0, min_per_char - counts.get(ch, 0))
        if deficit > 0:
            s_imgs, s_lbls = generate_synthetic_char_dataset(chars=ch, samples_per_char=deficit, seed=seed + ord(ch))
            all_imgs.extend(s_imgs)
            all_lbls.extend(s_lbls)
            synth_added += len(s_imgs)

    stats = {
        "total_verified_plates": len(gt),
        "aligned_plates": matched_plates,
        "raw_real_chars": len(real_imgs),
        "augmented_real_chars": len(real_imgs) * augment_copies,
        "synth_supplement": synth_added,
        "total_chars": len(all_imgs),
    }
    return all_imgs, all_lbls, stats


def generate_synthetic_char_dataset(chars=PLATE_CHARS, samples_per_char=60, seed=42):
    """Render augmented binary character crops matching upscaled low-res Saudi plate glyphs."""
    rng = np.random.default_rng(seed)
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX)
    images, labels = [], []
    for ch in chars:
        for _ in range(samples_per_char):
            canvas = np.zeros((64, 64), dtype=np.uint8)
            font = fonts[int(rng.integers(0, len(fonts)))]
            scale = float(rng.uniform(1.1, 1.5))
            thickness = int(rng.integers(2, 5))
            (tw, th), _ = cv2.getTextSize(ch, font, scale, thickness)
            tx = max(2, (64 - tw) // 2 + int(rng.integers(-3, 4)))
            ty = min(60, (64 + th) // 2 + int(rng.integers(-3, 4)))
            cv2.putText(canvas, ch, (tx, ty), font, scale, 255, thickness, cv2.LINE_AA)

            angle = float(rng.uniform(-8, 8))
            M = cv2.getRotationMatrix2D((32, 32), angle, 1.0)
            canvas = cv2.warpAffine(canvas, M, (64, 64))

            if rng.random() < 0.4:
                k = np.ones((2, 2), np.uint8)
                canvas = cv2.dilate(canvas, k, iterations=1) if rng.random() < 0.5 else cv2.erode(canvas, k, iterations=1)
            if rng.random() < 0.65:
                # Simulate low-res plate crop upscaled with cubic interpolation
                low_s = int(rng.integers(14, 24))
                small = cv2.resize(canvas, (low_s, low_s), interpolation=cv2.INTER_AREA)
                canvas = cv2.resize(small, (64, 64), interpolation=cv2.INTER_CUBIC)
            elif rng.random() < 0.5:
                canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

            _, bw = cv2.threshold(canvas, 90, 255, cv2.THRESH_BINARY)
            ys, xs = np.where(bw > 0)
            if len(xs) > 0 and len(ys) > 0:
                crop = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                images.append(crop)
                labels.append(ch)
    return images, labels


if __name__ == "__main__":
    import pathlib
    import xml.etree.ElementTree as ET
    from sklearn.model_selection import train_test_split
    from metrics import cer

    imgs, lbls = generate_synthetic_char_dataset(samples_per_char=60, seed=42)
    X_tr, X_val, y_tr, y_val = train_test_split(
        imgs, lbls, test_size=0.2, stratify=lbls, random_state=42
    )

    hog_clf = HogSvmRecognizer()
    hog_clf.fit(X_tr, y_tr)
    X_val_hog = np.array([hog_features(c) for c in X_val])
    hog_acc = float(np.mean(hog_clf.clf.predict(X_val_hog) == np.array(y_val)))

    sift_clf = SiftSvmRecognizer(n_clusters=48)
    sift_clf.fit(X_tr, y_tr)
    X_val_sift = np.array([sift_clf._bovw_hist(_dense_sift_descriptors(c)) for c in X_val])
    sift_acc = float(np.mean(sift_clf.clf.predict(X_val_sift) == np.array(y_val)))

    print(f"Synthetic char val accuracy -> HOG+SVM: {hog_acc*100:.1f}%, SIFT+SVM: {sift_acc*100:.1f}%")

