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


# ---------------------------------------------------------------- light realism

def face_core(face: dict, shape) -> tuple[int, int, int, int]:
    """Face area used for tone and light-direction measurements (no hair, no background)."""
    x, y, w, h = face["box"]
    H_, W_ = shape[:2]
    return (max(0, int(x + 0.15 * w)), max(0, int(y + 0.15 * h)),
            min(W_, int(x + 0.85 * w)), min(H_, int(y + 0.95 * h)))


TONE_Q = (5, 25, 50, 75, 95)


def face_tone(img_rgb: np.ndarray, box) -> np.ndarray:
    """L (0..255) quantiles of a face: describes exposure AND contrast of its light."""
    x0, y0, x1, y1 = box
    L = cv2.cvtColor(img_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    return np.percentile(L, TONE_Q)


def light_dir(img_rgb: np.ndarray, box) -> tuple[float, float]:
    """(left/right, top/bottom) log brightness ratios of a face. 0 = even light.
    Positive left/right = image-left side brighter; positive top/bottom = top brighter."""
    x0, y0, x1, y1 = box
    L = cv2.cvtColor(img_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) + 1
    hw, hh = max(1, L.shape[1] // 2), max(1, L.shape[0] // 2)
    return (float(np.log(L[:, :hw].mean() / L[:, -hw:].mean())),
            float(np.log(L[:hh].mean() / L[-hh:].mean())))


def head_mask(shape, face_box, grow: float = 1.35) -> np.ndarray:
    """Soft ellipse over the head (face + some hair/neck)."""
    x0, y0, x1, y1 = face_box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    rx, ry = (x1 - x0) / 2 * grow, (y1 - y0) / 2 * grow
    m = np.zeros(shape[:2], np.float32)
    cv2.ellipse(m, (int(cx), int(cy)), (max(1, int(rx)), max(1, int(ry))), 0, 0, 360, 1.0, -1)
    return cv2.GaussianBlur(m, (0, 0), max(1.0, rx * 0.25))


def head_box(face: dict, shape) -> tuple[int, int, int, int]:
    """Whole head (forehead to chin, ear to ear) from a YuNet face box, which is
    tighter than the head (brows to mouth)."""
    x, y, w, h = face["box"]
    H_, W_ = shape[:2]
    return (max(0, int(x - 0.12 * w)), max(0, int(y - 0.42 * h)),
            min(W_, int(x + 1.12 * w)), min(H_, int(y + 1.18 * h)))


def _gain_field(shape, hbox, sx: float, sy: float) -> np.ndarray:
    """Directional gain on the whole HEAD: exp(sx*u + sy*v), u/v in [-0.5, 0.5] across
    the head (+u image-left, +v up), faded out off the head. Face shading is local
    3D shading: it must not spread over the body, and must cover the full head."""
    x0, y0, x1, y1 = hbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hw, hh = max(1, x1 - x0), max(1, y1 - y0)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    u = np.clip((cx - xx) / hw, -0.6, 0.6)
    v = np.clip((cy - yy) / hh, -0.6, 0.6)
    g = np.exp(sx * u + sy * v)
    return 1 + (g - 1) * head_mask(shape, hbox, 1.0)


def match_light_dir(rgb: np.ndarray, core_box, hbox, ref_dir, strength: float = 1.0):
    """Remove the source photo's directional light on the head and apply the
    target's (measured on the face core). Returns (img, (sx, sy))."""
    cur = light_dir(rgb, core_box)
    goal = (cur[0] + (ref_dir[0] - cur[0]) * strength, cur[1] + (ref_dir[1] - cur[1]) * strength)
    lin = _lin(rgb.astype(np.float32))
    sx = sy = 0.0
    for _ in range(5):
        test = _srgb(lin * _gain_field(rgb.shape, hbox, sx, sy)[..., None]).astype(np.uint8)
        d = light_dir(test, core_box)
        sx = float(np.clip(sx + (goal[0] - d[0]) * 1.5, -1.0, 1.0))
        sy = float(np.clip(sy + (goal[1] - d[1]) * 1.5, -1.0, 1.0))
    out = _srgb(lin * _gain_field(rgb.shape, hbox, sx, sy)[..., None])
    return np.clip(out, 0, 255).astype(np.uint8), (round(sx, 3), round(sy, 3))


def skin_mask(rgb: np.ndarray, core_box, hbox, sigma_ab: float = 7.0) -> np.ndarray:
    """Soft mask of skin (face, neck, arms, hands) by similarity to the face's skin
    color, plus the face oval (eyes, brows, lips belong to the face too) but not hair."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    x0, y0, x1, y1 = core_box
    core = lab[y0:y1, x0:x1].reshape(-1, 3)
    Lm = np.median(core[:, 0])
    ab = np.median(core[(core[:, 0] > Lm * 0.8)][:, 1:], 0)
    d2 = ((lab[..., 1:] - ab) ** 2).sum(-1)
    m = np.exp(-d2 / (2 * sigma_ab ** 2))
    m *= np.clip((lab[..., 0] - (Lm * 0.45)) / (Lm * 0.2), 0, 1)  # not dark clothes or hair
    hx0, hy0, hx1, hy1 = hbox
    oval = (hx0 + 0.1 * (hx1 - hx0), hy0 + 0.32 * (hy1 - hy0), hx1 - 0.1 * (hx1 - hx0), hy1)
    m = np.maximum(m, head_mask(rgb.shape, tuple(int(v) for v in oval), 0.95))
    return cv2.GaussianBlur(m, (0, 0), 1.0)


def tone_match(rgb: np.ndarray, src_q, ref_q, strength: float = 1.0) -> np.ndarray:
    """Monotone curve on L mapping the subject's face tones to the reference faces'
    tones (exposure + contrast + highlight roll-off). The ends continue with the
    slope of the nearest segment so there are no jumps. Color (a, b) is kept.
    Apply it through skin_mask(): it describes skin under this light, not clothes."""
    src_q, ref_q = np.asarray(src_q, float), np.asarray(ref_q, float)
    lo = np.clip((ref_q[1] - ref_q[0]) / max(src_q[1] - src_q[0], 1), 0.25, 2.0)
    hi = np.clip((ref_q[-1] - ref_q[-2]) / max(src_q[-1] - src_q[-2], 1), 0.25, 2.0)
    xs = np.concatenate([[0.0], src_q, [255.0]])
    ys = np.concatenate([[ref_q[0] - src_q[0] * lo], ref_q, [ref_q[-1] + (255 - src_q[-1]) * hi]])
    ys = xs + (ys - xs) * strength
    keep = np.concatenate([[True], np.diff(xs) > 0.5])
    xs, ys = xs[keep], np.clip(np.maximum.accumulate(ys[keep]), 0, 255)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = np.interp(lab[..., 0], xs, ys)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def light_wrap(rgb: np.ndarray, a: np.ndarray, background: np.ndarray, width: float,
               strength: float) -> np.ndarray:
    """Let the light of the background spill a little onto the subject's edges,
    as real light does. width in px; strength 0..1."""
    if strength <= 0:
        return rgb
    inv = 1.0 - a
    bg = background.astype(np.float32) * inv[..., None]
    num = cv2.GaussianBlur(bg, (0, 0), width)
    den = cv2.GaussianBlur(inv, (0, 0), width)[..., None]
    bg_near = num / np.maximum(den, 1e-3)
    w = np.clip(den[..., 0] * 2.0, 0, 1) * a * strength
    lin = _lin(rgb.astype(np.float32))
    out = lin + (_lin(bg_near) - lin) * w[..., None] * 0.5 + _lin(bg_near) * w[..., None] * 0.15
    return np.clip(_srgb(out), 0, 255).astype(np.uint8)


def deshade(rgb: np.ndarray, hbox, amount: float = 0.6) -> np.ndarray:
    """Remove large-scale shading on the head (hot forehead from top sun, dark jaw)
    while keeping the fine detail. Works on log-luminance inside the head."""
    if amount <= 0:
        return rgb
    m = head_mask(rgb.shape, hbox, 0.95)
    x0, y0, x1, y1 = hbox
    sig = max(1.0, (x1 - x0) * 0.22)
    lin = _lin(rgb.astype(np.float32))
    Y = np.maximum(lin @ np.array([0.2126, 0.7152, 0.0722], np.float32), 1e-4)
    logY = np.log(Y)
    low = cv2.GaussianBlur(logY * m, (0, 0), sig) / np.maximum(cv2.GaussianBlur(m, (0, 0), sig), 1e-3)
    ref = float((low * m).sum() / max(m.sum(), 1e-3))
    corr = np.exp(-amount * (low - ref) * m)
    return np.clip(_srgb(lin * corr[..., None]), 0, 255).astype(np.uint8)


def _chroma_fit(lab_px: np.ndarray):
    L, a, b = lab_px[:, 0], lab_px[:, 1], lab_px[:, 2]
    med = np.median(L)
    iqr = max(np.subtract(*np.percentile(L, [75, 25])), 2.0)
    t = (L - med) / iqr
    A = np.stack([np.ones_like(t), t], 1)
    ca = np.linalg.lstsq(A, a, rcond=None)[0]
    cb = np.linalg.lstsq(A, b, rcond=None)[0]
    return med, iqr, np.clip(ca, [-60, -8], [255, 8]), np.clip(cb, [-60, -8], [255, 8])


def chroma_by_light(rgb: np.ndarray, core_box, ref_pixels: np.ndarray, mask: np.ndarray,
                    strength: float = 0.8) -> np.ndarray:
    """Match how skin color changes from shadow to highlight (for example green
    shadows under trees vs blue shadows under open sky). a and b are fitted as a
    line over normalized brightness on the subject face and on the reference faces;
    each subject pixel gets the difference for its own brightness."""
    if strength <= 0:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    x0, y0, x1, y1 = core_box
    sm, si, sa, sb = _chroma_fit(lab[y0:y1, x0:x1].reshape(-1, 3))
    _, _, ra, rb = _chroma_fit(ref_pixels)
    t = np.clip((lab[..., 0] - sm) / si, -2.5, 2.5)
    da = (ra[0] + ra[1] * t) - (sa[0] + sa[1] * t)
    db = (rb[0] + rb[1] * t) - (sb[0] + sb[1] * t)
    w = mask * strength
    lab[..., 1] += da * w
    lab[..., 2] += db * w
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
