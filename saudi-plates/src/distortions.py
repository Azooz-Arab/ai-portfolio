"""Synthetic distortions. Every function: fn(img, severity) -> img, severity in {"mild", "severe"}.

Images are BGR uint8 numpy arrays (OpenCV format).
"""
import cv2
import numpy as np

SEVERITIES = ("mild", "severe")
_rng = np.random.default_rng(42)


def _pick(severity, mild, severe):
    return mild if severity == "mild" else severe


def gaussian_blur(img, severity):
    k = _pick(severity, 5, 15)
    return cv2.GaussianBlur(img, (k, k), 0)


def motion_blur(img, severity):
    k = _pick(severity, 9, 25)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def brightness(img, severity):
    """Under-exposed (darker)."""
    return cv2.convertScaleAbs(img, alpha=1.0, beta=_pick(severity, -50, -120))


def overexposure(img, severity):
    return cv2.convertScaleAbs(img, alpha=1.0, beta=_pick(severity, 60, 140))


def contrast(img, severity):
    return cv2.convertScaleAbs(img, alpha=_pick(severity, 0.6, 0.25), beta=0)


def low_resolution(img, severity):
    h, w = img.shape[:2]
    f = _pick(severity, 0.5, 0.15)
    small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def occlusion(img, severity):
    """Dark occluding patch positioned over the central plate region."""
    out = img.copy()
    h, w = out.shape[:2]
    frac = _pick(severity, 0.08, 0.22)
    bw = max(4, int(w * frac))
    bh = max(4, int(h * _pick(severity, 0.14, 0.32)))
    cx = int(w * float(_rng.uniform(0.44, 0.56)))
    cy = int(h * float(_rng.uniform(0.46, 0.56)))
    x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
    x2, y2 = min(w, x1 + bw), min(h, y1 + bh)
    cv2.rectangle(out, (x1, y1), (x2, y2), (30, 30, 30), -1)
    return out


def dirt(img, severity):
    """Brown semi-transparent blotches scattered across the frame and plate area."""
    out = img.copy()
    h, w = out.shape[:2]
    n = _pick(severity, 18, 55)
    overlay = out.copy()
    for _ in range(n):
        c = (int(_rng.integers(0, w)), int(_rng.integers(0, h)))
        r = int(_rng.integers(max(2, h // 28), max(4, h // 10)))
        cv2.circle(overlay, c, r, (40, 70, 100), -1)
    return cv2.addWeighted(overlay, 0.55, out, 0.45, 0)


def scratches(img, severity):
    out = img.copy()
    h, w = out.shape[:2]
    n = _pick(severity, 18, 60)
    thick = _pick(severity, 1, 2)
    for _ in range(n):
        p1 = (int(_rng.integers(0, w)), int(_rng.integers(0, h)))
        p2 = (int(_rng.integers(0, w)), int(_rng.integers(0, h)))
        cv2.line(out, p1, p2, (215, 215, 215), thick)
    return out


def fog(img, severity):
    a = _pick(severity, 0.35, 0.7)
    white = np.full_like(img, 230)
    return cv2.addWeighted(img, 1 - a, white, a, 0)


def rain(img, severity):
    out = img.copy()
    h, w = out.shape[:2]
    n = _pick(severity, 80, 300)
    for _ in range(n):
        x, y = int(_rng.integers(0, w)), int(_rng.integers(0, h))
        cv2.line(out, (x, y), (x - 2, y + int(h * 0.15)), (210, 210, 210), 1)
    return cv2.GaussianBlur(out, (3, 3), 0)


def noise(img, severity):
    sigma = _pick(severity, 15, 50)
    n = _rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def rotation(img, severity):
    h, w = img.shape[:2]
    angle = _pick(severity, 8, 25)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def perspective_tilt(img, severity):
    """Simulates a horizontal oblique viewing angle (side tilt)."""
    h, w = img.shape[:2]
    d = _pick(severity, 0.08, 0.22)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[w * d, h * d], [w, 0], [w, h], [w * d, h * (1 - d)]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def different_angle(img, severity):
    """Simulates a combined elevated + off-axis camera viewpoint (3D foreshortening)."""
    h, w = img.shape[:2]
    dx = _pick(severity, 0.07, 0.18)
    dy = _pick(severity, 0.08, 0.20)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [w * dx, h * dy],
        [w * (1 - 0.5 * dx), 0],
        [w * (1 - dx), h * (1 - 0.4 * dy)],
        [0, h * (1 - dy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def reflection(img, severity):
    """Bright diagonal glare band passing through the center plate region."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    width = _pick(severity, w * 0.08, w * 0.22)
    pts = np.array([
        [w * 0.56 - width / 2, 0],
        [w * 0.56 + width / 2, 0],
        [w * 0.40 + width / 2, h],
        [w * 0.40 - width / 2, h],
    ], np.int32)
    cv2.fillPoly(mask, [pts], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), 7)[..., None]
    strength = _pick(severity, 0.55, 0.92)
    return np.clip(img * (1 - mask * strength) + 255 * mask * strength, 0, 255).astype(np.uint8)


def uniform_background(img, severity):
    """Flatten the background toward a single gray tone (reduces plate/background separation)."""
    a = _pick(severity, 0.4, 0.8)
    gray = np.full_like(img, 128)
    return cv2.addWeighted(img, 1 - a, gray, a, 0)


DISTORTIONS = {
    "blur": gaussian_blur,
    "motion_blur": motion_blur,
    "dark": brightness,
    "overexposed": overexposure,
    "low_contrast": contrast,
    "low_res": low_resolution,
    "occlusion": occlusion,
    "dirt": dirt,
    "scratches": scratches,
    "fog": fog,
    "rain": rain,
    "noise": noise,
    "rotation": rotation,
    "tilt": perspective_tilt,
    "different_angle": different_angle,
    "reflection": reflection,
    "uniform_bg": uniform_background,
}


def apply(img, name, severity):
    return DISTORTIONS[name](img, severity)


if __name__ == "__main__":
    test = np.full((100, 300, 3), 255, np.uint8)
    for n in DISTORTIONS:
        for s in SEVERITIES:
            out = apply(test, n, s)
            assert out.shape == test.shape and out.dtype == np.uint8, n
    print(f"{len(DISTORTIONS)} distortions OK")
