"""Make a pasted subject match the target photo: color/light, sharpness, grain.

All numbers are measured, not guessed, so Claude can check them in reports.
"""
from __future__ import annotations

import cv2
import numpy as np


def skin_box(face: dict, shape) -> tuple[int, int, int, int]:
    """Inner face area (cheeks, nose, forehead) with little hair or background."""
    x, y, w, h = face["box"]
    x0 = int(x + 0.22 * w); x1 = int(x + 0.78 * w)
    y0 = int(y + 0.25 * h); y1 = int(y + 0.85 * h)
    H, W = shape[:2]
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def lab_stats(img_rgb: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = box
    patch = img_rgb[y0:y1, x0:x1]
    if patch.size == 0:
        raise ValueError("empty region for color stats")
    lab = cv2.cvtColor(patch, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    # Ignore specular highlights and deep shadows (top/bottom 5% of L).
    lo, hi = np.percentile(lab[:, 0], [5, 95])
    sel = lab[(lab[:, 0] >= lo) & (lab[:, 0] <= hi)]
    return sel.mean(0), sel.std(0) + 1e-3


def _lin(x):
    x = x / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255.0


def skin_linear_mean(img_rgb: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    px = img_rgb[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    lum = px.mean(1)
    lo, hi = np.percentile(lum, [10, 90])
    px = px[(lum >= lo) & (lum <= hi)]
    return _lin(px).mean(0)


def light_gains(src_lin: np.ndarray, ref_lin: np.ndarray, exposure: float = 1.0,
                color: float = 0.6) -> np.ndarray:
    """Per-channel linear-RGB gains (von Kries) that move the subject skin toward
    the reference skin. exposure = strength of the brightness change, color =
    strength of the white-balance change (keep < 1: people have different skin)."""
    g = ref_lin / np.maximum(src_lin, 1e-4)
    lum = float(np.exp(np.log(g).mean()))
    chroma = g / lum
    gains = (lum ** exposure) * (chroma ** color)
    return np.clip(gains, 0.25, 4.0)


def apply_gains(rgb: np.ndarray, gains: np.ndarray, contrast: float = 1.0) -> np.ndarray:
    lin = _lin(rgb.astype(np.float32)) * gains
    out = _srgb(lin)
    if contrast != 1.0:
        m = out.mean()
        out = (out - m) * contrast + m
    return np.clip(out, 0, 255).astype(np.uint8)


def face_box_pad(face: dict, shape, pad: float = 0.15):
    x, y, w, h = face["box"]
    H_, W_ = shape[:2]
    return (max(0, int(x - pad * w)), max(0, int(y - pad * h)),
            min(W_, int(x + w * (1 + pad))), min(H_, int(y + h * (1 + pad))))


def sharpness(img_rgb: np.ndarray, box, norm_w: int = 48) -> float:
    """Contrast-independent detail ratio: fine detail energy / medium detail energy,
    measured after normalizing the region width. Larger = sharper."""
    x0, y0, x1, y1 = box
    g = cv2.cvtColor(img_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    if g.size < 16:
        return 0.0
    s = norm_w / g.shape[1]
    g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    b1 = cv2.GaussianBlur(g, (0, 0), 1.0)
    b3 = cv2.GaussianBlur(g, (0, 0), 2.5)
    return float((g - b1).var() / ((b1 - b3).var() + 1e-6))


def noise_sigma(img_rgb: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Immerkaer noise estimate on gray, optionally inside a mask."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(g, -1, k))
    # Skip strong edges: they are signal, not noise.
    edges = cv2.Canny(g.astype(np.uint8), 40, 120) > 0
    edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sel = ~edges
    if mask is not None:
        sel &= mask
    vals = r[sel]
    if vals.size < 100:
        return 0.0
    return float(np.sqrt(np.pi / 2) * vals.mean() / 6.0)


def match_blur(rgb: np.ndarray, face_box, target_sharp: float) -> tuple[np.ndarray, float]:
    """Blur (or unsharp-mask) the subject until its face detail ratio matches the
    target faces. Returns (img, sigma); a negative sigma means sharpening amount."""
    cur = sharpness(rgb, face_box)
    if target_sharp <= 0 or cur <= 0:
        return rgb, 0.0
    best, best_s = rgb, 0.0
    best_err = abs(np.log(cur / target_sharp))
    if cur > target_sharp:
        cands = [(float(s), cv2.GaussianBlur(rgb, (0, 0), float(s))) for s in np.arange(0.2, 3.01, 0.05)]
    else:
        f = rgb.astype(np.float32)
        soft = cv2.GaussianBlur(f, (0, 0), 0.8)
        cands = [(-float(k), np.clip(f + k * (f - soft), 0, 255).astype(np.uint8))
                 for k in np.arange(0.1, 2.01, 0.1)]
    for sig, b in cands:
        err = abs(np.log(max(sharpness(b, face_box), 1e-6) / target_sharp))
        if err < best_err:
            best, best_s, best_err = b, sig, err
    return best, round(best_s, 2)


def add_grain(rgb: np.ndarray, sigma: float, seed: int = 7) -> np.ndarray:
    if sigma <= 0.05:
        return rgb
    rng = np.random.default_rng(seed)
    n = rng.normal(0, sigma, rgb.shape[:2]).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), 0.6) * 1.6  # slightly clumped like real sensor/JPEG noise
    return np.clip(rgb.astype(np.float32) + n[..., None], 0, 255).astype(np.uint8)


def light_gradient(rgb: np.ndarray, alpha: np.ndarray, angle_deg: float, strength: float) -> np.ndarray:
    """Brighten the side the light comes from, darken the other side.

    angle_deg: direction the light comes FROM, 0 = from the right, 90 = from above,
    180 = from the left. strength 0.2 means +-20% across the subject.
    """
    if strength == 0:
        return rgb
    ys, xs = np.nonzero(alpha > 0.1)
    if len(xs) == 0:
        return rgb
    cx, cy = xs.mean(), ys.mean()
    half = max(np.ptp(xs), np.ptp(ys)) / 2 + 1
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]].astype(np.float32)
    t = np.deg2rad(angle_deg)
    d = ((xx - cx) * np.cos(t) - (yy - cy) * np.sin(t)) / half
    gain = 1 + strength * np.clip(d, -1, 1)
    return np.clip(rgb.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def dark_point(img_rgb: np.ndarray, mask: np.ndarray, pct: float = 1.5) -> np.ndarray:
    """Mean color of the darkest pct% pixels in mask (the photo's black level / haze)."""
    px = img_rgb[mask].reshape(-1, 3).astype(np.float32)
    if len(px) < 50:
        return np.zeros(3, np.float32)
    lum = px.mean(1)
    return px[lum <= np.percentile(lum, pct)].mean(0)


def lift_blacks(rgb: np.ndarray, src_black: np.ndarray, dst_black: np.ndarray) -> np.ndarray:
    """Map the subject's black level to the target's (adds the same haze/flare veil)."""
    sb = np.clip(src_black, 0, 200)
    db = np.clip(dst_black, 0, 200)
    x = rgb.astype(np.float32)
    out = db + (x - sb) * (255.0 - db) / np.maximum(255.0 - sb, 1)
    return np.clip(out, 0, 255).astype(np.uint8)
