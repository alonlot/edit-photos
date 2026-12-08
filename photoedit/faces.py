"""Face detection (YuNet) and face identity embedding (SFace), both from OpenCV Zoo."""
from __future__ import annotations

import cv2
import numpy as np

from .io import MODELS

YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"


def detect(img_rgb: np.ndarray, score: float = 0.6, max_side: int = 2400) -> list[dict]:
    """Return faces sorted left to right.

    Each face: box [x, y, w, h], center [x, y], eyes [[x, y], [x, y]],
    eye_dist, score, raw (the YuNet row in full image coords, for SFace).
    """
    h, w = img_rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    small = cv2.resize(img_rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img_rgb
    bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (bgr.shape[1], bgr.shape[0]), score, 0.3, 5000)
    _, rows = det.detect(bgr)
    faces = []
    if rows is None:
        return faces
    for r in rows:
        r = r.copy()
        r[:14] /= s
        x, y, fw, fh = (float(v) for v in r[:4])
        le, re_ = r[4:6], r[6:8]
        faces.append(
            {
                "box": [round(x), round(y), round(fw), round(fh)],
                "center": [round(x + fw / 2), round(y + fh / 2)],
                "eyes": [[round(float(le[0])), round(float(le[1]))], [round(float(re_[0])), round(float(re_[1])) ]],
                "eye_dist": round(float(np.hypot(*(le - re_))), 1),
                "score": round(float(r[14]), 3),
                "raw": [float(v) for v in r],
            }
        )
    faces.sort(key=lambda f: f["center"][0])
    for i, f in enumerate(faces):
        f["id"] = i
    return faces


def embed(img_rgb: np.ndarray, face: dict) -> np.ndarray:
    rec = cv2.FaceRecognizerSF.create(str(SFACE), "")
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    aligned = rec.alignCrop(bgr, np.array(face["raw"], dtype=np.float32))
    return rec.feature(aligned)


def similarity(img_a: np.ndarray, face_a: dict, img_b: np.ndarray, face_b: dict) -> float:
    """SFace cosine similarity. Same person is usually > 0.36 (OpenCV threshold)."""
    rec = cv2.FaceRecognizerSF.create(str(SFACE), "")
    fa, fb = embed(img_a, face_a), embed(img_b, face_b)
    return float(rec.match(fa, fb, cv2.FaceRecognizerSF_FR_COSINE))


def nearest(faces: list[dict], xy) -> dict | None:
    if not faces:
        return None
    return min(faces, key=lambda f: np.hypot(f["center"][0] - xy[0], f["center"][1] - xy[1]))


def largest(faces: list[dict]) -> dict | None:
    return max(faces, key=lambda f: f["box"][2] * f["box"][3]) if faces else None
