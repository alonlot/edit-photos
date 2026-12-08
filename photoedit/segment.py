"""Person segmentation with rembg (local ONNX models) and matting cleanup."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .io import MODELS  # noqa: F401  (sets U2NET_HOME)

# Fast default. "birefnet-portrait" gives better hair edges but is ~30x slower on CPU.
DEFAULT_MODEL = "u2net_human_seg"


@lru_cache(maxsize=4)
def _session(model: str):
    from rembg import new_session

    return new_session(model)


def alpha(img_rgb: np.ndarray, model: str = DEFAULT_MODEL, max_side: int = 2048) -> np.ndarray:
    """Return a float32 alpha matte in [0, 1] at full image size."""
    from rembg import remove

    h, w = img_rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
    out = remove(Image.fromarray(small), session=_session(model), only_mask=True)
    if "birefnet" in model:  # ~1 GB models: free them so two never sit in RAM together
        import gc
        _session.cache_clear()
        gc.collect()
    a = np.asarray(out).astype(np.float32) / 255.0
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(a, 0, 1)


def keep_largest(a: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Remove small detached blobs (other people, background bits) from a matte."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((a > thresh).astype(np.uint8), 8)
    if n <= 2:
        return a
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    keep = (lab == big).astype(np.uint8)
    keep = cv2.dilate(keep, np.ones((15, 15), np.uint8))
    return a * keep


def decontaminate(img_rgb: np.ndarray, a: np.ndarray, max_side: int = 1600) -> np.ndarray:
    """Estimate true foreground colors so old-background color spill (e.g. green
    forest fringe) does not show at the edges after placement."""
    from pymatting import estimate_foreground_ml

    h, w = a.shape
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        im_s = cv2.resize(img_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        a_s = cv2.resize(a, (im_s.shape[1], im_s.shape[0]), interpolation=cv2.INTER_AREA)
    else:
        im_s, a_s = img_rgb, a
    fg = estimate_foreground_ml(im_s.astype(np.float64) / 255.0, a_s.astype(np.float64))
    fg = (np.clip(fg, 0, 1) * 255).astype(np.uint8)
    if s < 1:
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_CUBIC)
    # Only replace colors on the soft edge band; keep the full-res interior untouched.
    band = ((a > 0.01) & (a < 0.98)).astype(np.float32)
    band = cv2.dilate(band, np.ones((5, 5), np.uint8))
    band = cv2.GaussianBlur(band, (0, 0), 2)[..., None]
    return (img_rgb * (1 - band) + fg * band).astype(np.uint8)


def cutout(img_rgb: np.ndarray, model: str = DEFAULT_MODEL, largest_only: bool = True,
           decon: bool = True) -> np.ndarray:
    """Return an RGBA uint8 cutout of the main person."""
    a = alpha(img_rgb, model)
    if largest_only:
        a = keep_largest(a)
    rgb = decontaminate(img_rgb, a) if decon else img_rgb
    return np.dstack([rgb, (a * 255).astype(np.uint8)])


def crop_to_alpha(rgba: np.ndarray, pad: int = 4) -> tuple[np.ndarray, tuple[int, int]]:
    ys, xs = np.nonzero(rgba[..., 3] > 3)
    if len(xs) == 0:
        return rgba, (0, 0)
    x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
    x1, y1 = min(rgba.shape[1], xs.max() + pad + 1), min(rgba.shape[0], ys.max() + pad + 1)
    return rgba[y0:y1, x0:x1].copy(), (int(x0), int(y0))


def guided_filter(guide_rgb: np.ndarray, p: np.ndarray, r: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Edge-aware refinement of a matte so its edges follow the photo (He et al. 2010)."""
    I = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = p.astype(np.float32)
    k = (2 * r + 1, 2 * r + 1)
    mI, mp = cv2.boxFilter(I, -1, k), cv2.boxFilter(p, -1, k)
    cov = cv2.boxFilter(I * p, -1, k) - mI * mp
    var = cv2.boxFilter(I * I, -1, k) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    q = cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)
    return np.clip(q, 0, 1)


def fill_holes(a: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Fill fully enclosed holes (white clothes, bright items that a matte model missed)."""
    from scipy.ndimage import binary_fill_holes

    filled = binary_fill_holes(a > thresh).astype(np.float32)
    return np.maximum(a, filled)
