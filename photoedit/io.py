"""Image loading and saving with EXIF orientation handled."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MODELS = Path(os.environ.get("PHOTOEDIT_MODELS", ROOT / "models"))
os.environ.setdefault("U2NET_HOME", str(MODELS))


def load_rgb(path: str | Path) -> np.ndarray:
    """Load as uint8 RGB with EXIF rotation applied."""
    im = ImageOps.exif_transpose(Image.open(path))
    return np.asarray(im.convert("RGB")).copy()


def load_rgba(path: str | Path) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path))
    return np.asarray(im.convert("RGBA")).copy()


def save(img: np.ndarray, path: str | Path, quality: int = 95) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(img)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        im.convert("RGB").save(path, quality=quality, subsampling=0)
    else:
        im.save(path)
    return path


def save_json(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    return path


def fit(img: np.ndarray, max_side: int) -> np.ndarray:
    """Downscale so the longest side is at most max_side."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return np.asarray(Image.fromarray(img).resize((round(w * s), round(h * s)), Image.LANCZOS))
