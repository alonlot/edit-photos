"""Visual aids so Claude can see coordinates and judge results with its own eyes."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import faces as F
from . import harmonize as H


def _font(size: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


def annotate(img: np.ndarray, faces: list[dict], grid: int = 100) -> np.ndarray:
    """Grid with pixel labels + numbered face boxes. Read it to choose placement."""
    im = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    W, Hh = im.size
    fs = max(12, W // 110)
    font = _font(fs)
    for x in range(0, W, grid):
        d.line([(x, 0), (x, Hh)], fill=(255, 255, 0, 70 if x % (grid * 5) else 140), width=1)
        d.text((x + 2, 2), str(x), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for y in range(0, Hh, grid):
        d.line([(0, y), (W, y)], fill=(255, 255, 0, 70 if y % (grid * 5) else 140), width=1)
        d.text((2, y + 2), str(y), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for f in faces:
        x, y, w, h = f["box"]
        d.rectangle([x, y, x + w, y + h], outline=(0, 255, 0, 255), width=2)
        d.text((x, y - fs - 2), str(f["id"]), fill=(0, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(im)


def face_table(img: np.ndarray, faces: list[dict]) -> list[dict]:
    rows = []
    for f in faces:
        b = H.skin_box(f, img.shape)
        m, _ = H.lab_stats(img, b)
        rows.append({"id": f["id"], "center": f["center"], "box": f["box"], "eye_dist": f["eye_dist"],
                     "score": f["score"], "skin_L": round(float(m[0]), 1),
                     "skin_a": round(float(m[1]), 1), "skin_b": round(float(m[2]), 1),
                     "sharp": round(H.sharpness(img, H.face_box_pad(f, img.shape)), 3)})
    return rows


def crop(img: np.ndarray, box, zoom: float = 2.0) -> np.ndarray:
    x0, y0, x1, y1 = (int(v) for v in box)
    c = img[max(0, y0):y1, max(0, x0):x1]
    return cv2.resize(c, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_LANCZOS4 if zoom > 1 else cv2.INTER_AREA)


def side_by_side(imgs: list[np.ndarray], labels: list[str], height: int = 700) -> np.ndarray:
    tiles = []
    for im, lab in zip(imgs, labels):
        s = height / im.shape[0]
        t = Image.fromarray(cv2.resize(im, (round(im.shape[1] * s), height), interpolation=cv2.INTER_AREA))
        ImageDraw.Draw(t).text((8, 8), lab, fill=(255, 255, 0), font=_font(22), stroke_width=3, stroke_fill=(0, 0, 0))
        tiles.append(np.asarray(t))
    gap = np.full((height, 8, 3), 255, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.hstack([out, gap, t])
    return out


def identity(ref_img: np.ndarray, result_img: np.ndarray, at=None) -> dict:
    rf = F.largest(F.detect(ref_img))
    faces = F.detect(result_img)
    if rf is None or not faces:
        return {"error": "face not found"}
    tf = F.nearest(faces, at) if at else None
    if tf is None:
        sims = [(F.similarity(ref_img, rf, result_img, f), f) for f in faces]
        sim, tf = max(sims, key=lambda t: t[0])
    else:
        sim = F.similarity(ref_img, rf, result_img, tf)
    return {"similarity": round(sim, 3), "same_person_threshold": 0.363, "face": tf["center"],
            "verdict": "match" if sim >= 0.363 else "NO MATCH"}
