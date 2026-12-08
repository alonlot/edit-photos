"""Place a person (cutout) into a target photo with correct scale, depth and look."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import faces as F
from . import harmonize as H
from . import segment as S
from .io import ROOT, load_rgb, load_rgba, save, save_json

CACHE = ROOT / "work" / "cache"


@dataclass
class Spec:
    target: str
    subject: str                      # a photo of the person, or an RGBA cutout PNG
    out: str = "work/out/result.jpg"
    at: list[float] | None = None     # where the subject's FACE CENTER goes, [x, y] in target px
    match: list[int] = field(default_factory=list)  # target face ids used for size + color reference
    scale: float = 1.0                # extra size factor (0.95 = a little further back)
    flip: bool = False                # mirror the subject (avoid if clothes have text/logos)
    behind: str | list[int] = "all"   # "all", "none", or target face ids that stand IN FRONT
    occluders: list[list[list[float]]] = field(default_factory=list)  # polygons in front of subject
    fade_bottom: list[float] | None = None  # [y_start, y_end]: subject fades out (hidden edge)
    exposure: float = 1.0             # 0..1 strength of brightness match to the reference faces
    color: float = 0.6                # 0..1 strength of white-balance match (people differ in skin tone)
    contrast: float = 1.0             # >1 more contrast on the subject, <1 less (haze, backlight)
    saturation: float = 1.0           # <1 for hazy/overcast targets, >1 for vivid ones
    tone: float = 0.8                 # 0..1 match face tone curve (exposure+contrast) to neighbors
    relight: float = 0.8              # 0..1 replace source side/top light with the neighbors' light
    deshade: float = 0.75             # 0..1 remove the source's large-scale face shading
    skin_chroma: float = 0.8          # 0..1 match skin color in shadows vs highlights
    wrap: float = 0.15                # 0..1 background light spilling onto the subject's edges
    occ_shade: float = 0.2            # 0..1 darkening of the subject close to people in front
    light: list[float] | None = None  # [angle_from_deg, strength], 180 = light from left
    blacks: str | float = "auto"      # "auto" matches black level/haze near the subject; 0 = off
    blur: str | float = "auto"
    grain: str | float = "auto"
    erode: float = 1.0                # px to shrink the subject matte (removes halos)
    feather: float = 0.8              # px gaussian on the subject matte edge
    shadow: list[float] | None = None  # [dx, dy, blur, opacity] drop shadow on what is behind
    ao: float = 0.0                   # 0..1 contact darkening around subject edges
    seg_model: str = "birefnet-portrait"   # subject cutout (cached, ~60 s once on CPU)
    occ_model: str = "birefnet-general"    # people already in the target (cached, ~50 s once)
    jpeg_quality: int = 92


def _hash(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(Path(p).read_bytes() if Path(str(p)).is_file() else str(p).encode())
    return h.hexdigest()[:16]


def subject_cutout(path: str, model: str) -> np.ndarray:
    rgba = load_rgba(path)
    if rgba[..., 3].min() < 250:  # already a cutout
        return rgba
    cache = CACHE / f"cut_{_hash(path, model)}.png"
    if cache.exists():
        return load_rgba(cache)
    cut = S.cutout(rgba[..., :3], model)
    save(cut, cache)
    return cut


def _resize_rgba(rgba: np.ndarray, s: float) -> np.ndarray:
    """Resize with premultiplied alpha so edges do not pick up dark/bright fringes."""
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    pm = rgba[..., :3].astype(np.float32) * a
    size = (max(1, round(rgba.shape[1] * s)), max(1, round(rgba.shape[0] * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
    pm2 = cv2.resize(pm, size, interpolation=interp)
    a2 = np.clip(cv2.resize(a, size, interpolation=interp), 0, 1)
    rgb = np.where(a2[..., None] > 1e-3, pm2 / np.maximum(a2[..., None], 1e-3), 0)
    return np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), (a2 * 255).astype(np.uint8)])


def _border_touch(alpha: np.ndarray, thresh: int = 128) -> dict:
    """Which sides of the source cutout were cut by the source photo frame."""
    return {
        "bottom": alpha[-1] > thresh, "top": alpha[0] > thresh,
        "left": alpha[:, 0] > thresh, "right": alpha[:, -1] > thresh,
    }


def people_matte(target: np.ndarray, target_path: str, model: str) -> np.ndarray:
    """Matte of everyone already in the target (full image, cached per image+model)."""
    cache = CACHE / f"people2_{_hash(target_path, model)}.npy"
    if cache.exists():
        return np.load(cache)
    m = S.alpha(target, model)
    m = S.guided_filter(target, S.fill_holes(m), r=2, eps=1e-4)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, m.astype(np.float32))
    return m


def _paste(canvas: np.ndarray, src: np.ndarray, off) -> None:
    H_, W_ = canvas.shape[:2]
    x0, y0 = int(off[0]), int(off[1])
    sx0, sy0 = max(0, -x0), max(0, -y0)
    tx0, ty0 = max(0, x0), max(0, y0)
    tx1, ty1 = min(W_, x0 + src.shape[1]), min(H_, y0 + src.shape[0])
    if tx1 > tx0 and ty1 > ty0:
        canvas[ty0:ty1, tx0:tx1] = src[sy0:sy0 + ty1 - ty0, sx0:sx0 + tx1 - tx0]


def run(spec: Spec) -> dict:
    target = load_rgb(spec.target)
    Ht, Wt = target.shape[:2]
    tfaces = F.detect(target)
    if spec.at is None:
        raise ValueError("spec.at (target face center x,y) is required; run `analyze` first")
    at = np.array(spec.at, np.float32)

    refs = [f for f in tfaces if f["id"] in spec.match] if spec.match else \
        sorted(tfaces, key=lambda f: np.hypot(*(np.array(f["center"]) - at)))[:3]
    if not refs:
        raise ValueError("no reference faces found in target")

    # --- subject
    cut = subject_cutout(spec.subject, spec.seg_model)
    if spec.flip:
        cut = cut[:, ::-1].copy()
    cut, _ = S.crop_to_alpha(cut)
    touch = _border_touch(cut[..., 3])
    flat = (cut[..., :3].astype(np.float32) * (cut[..., 3:4] / 255.0) + 128 * (1 - cut[..., 3:4] / 255.0)).astype(np.uint8)
    sface = F.largest(F.detect(flat))
    if sface is None:
        raise ValueError("no face found in subject")

    target_ed = float(np.median([f["eye_dist"] for f in refs])) * spec.scale
    target_fw = float(np.median([f["box"][2] for f in refs])) * spec.scale
    # two independent size cues; their geometric mean is less noisy than either one
    s = float(np.sqrt((target_ed / sface["eye_dist"]) * (target_fw / sface["box"][2])))
    sub = _resize_rgba(cut, s)
    sc = lambda v: [x * s for x in v]  # noqa: E731
    sface_s = dict(sface, box=[round(v) for v in sc(sface["box"])], center=sc(sface["center"]))
    rgb, a = sub[..., :3].copy(), sub[..., 3].astype(np.float32) / 255.0
    fbox = H.skin_box(sface_s, rgb.shape)

    # --- harmonize (measured against the reference faces)
    report: dict = {"scale": round(s, 4), "target_eye_dist": round(target_ed, 1),
                    "ref_faces": [f["id"] for f in refs]}
    # where the subject will land (needed to measure the local black level first)
    off = np.round(at - np.array(sface_s["center"])).astype(int)
    probe = np.zeros((Ht, Wt), np.float32)
    _paste(probe, a, off)
    near = cv2.dilate((probe > 0.5).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    t_black = H.dark_point(target, near & (probe < 0.05))
    blk = 0.0 if spec.blacks in (0, "0") else (1.0 if spec.blacks == "auto" else float(spec.blacks))
    inside = a > 0.95

    src_lin = H.skin_linear_mean(rgb, fbox)
    ref_lin = np.median([H.skin_linear_mean(target, H.skin_box(f, target.shape)) for f in refs], 0)
    gains = H.light_gains(src_lin, ref_lin, spec.exposure, spec.color)
    rgb = H.apply_gains(rgb, gains, spec.contrast)
    report["light_gains_rgb"] = [round(float(v), 3) for v in gains]

    core = H.face_core(sface_s, rgb.shape)
    hbox = H.head_box(sface_s, rgb.shape)
    ref_cores = [H.face_core(f, target.shape) for f in refs]
    # 0) remove the source light's shading and its shadow/highlight colors on the skin
    rgb = H.deshade(rgb, hbox, spec.deshade)
    if spec.skin_chroma > 0:
        ref_px = np.concatenate([cv2.cvtColor(target[y0_:y1_, x0_:x1_], cv2.COLOR_RGB2LAB).reshape(-1, 3)
                                 for (x0_, y0_, x1_, y1_) in ref_cores]).astype(np.float32)
        smask = H.skin_mask(rgb, core, hbox) * (a > 0)
        rgb = H.chroma_by_light(rgb, core, ref_px, smask, spec.skin_chroma)
    # 1) light direction: remove the source's side/top light, use the neighbors' light
    ref_dir = tuple(np.median([H.light_dir(target, c) for c in ref_cores], 0))
    src_dir = H.light_dir(rgb, core)
    if spec.relight > 0:
        rgb, field = H.match_light_dir(rgb, core, hbox, ref_dir, spec.relight)
        report["relight_field"] = field
    # 2) haze: same black level and black color as the target near the subject
    if blk > 0:
        s_black = H.dark_point(rgb, inside)
        if t_black.mean() > s_black.mean():
            rgb = H.lift_blacks(rgb, s_black, s_black + (t_black - s_black) * blk)
    # 3) tone curve: face tones (exposure, contrast, highlight roll-off) like the neighbors
    ref_q = np.median([H.face_tone(target, c) for c in ref_cores], 0)
    src_q = H.face_tone(rgb, core)
    if spec.tone > 0:
        m = H.skin_mask(rgb, core, hbox)[..., None] * (a[..., None] > 0)
        toned = H.tone_match(rgb, src_q, ref_q, spec.tone)
        rgb = (rgb * (1 - m) + toned * m).astype(np.uint8)
    report["face_tone_q5_95"] = {"source": [round(float(v)) for v in src_q],
                                 "ref": [round(float(v)) for v in ref_q]}
    report["light_dir_lr_tb"] = {"source": [round(v, 3) for v in src_dir],
                                 "ref": [round(float(v), 3) for v in ref_dir]}
    report["black_level"] = {"target": [round(float(v), 1) for v in t_black],
                             "subject_now": [round(float(v), 1) for v in H.dark_point(rgb, inside)]}
    if spec.saturation != 1.0:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * spec.saturation, 0, 255)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if spec.light:
        rgb = H.light_gradient(rgb, a, spec.light[0], spec.light[1])
    # Focus/softness is a property of the whole photo: use every face of similar size.
    peers = [f for f in tfaces if 0.6 < f["eye_dist"] / target_ed < 1.6] or refs
    ref_sharp = float(np.median([H.sharpness(target, H.face_box_pad(f, target.shape)) for f in peers]))
    sbox = H.face_box_pad(sface_s, rgb.shape)
    if spec.blur == "auto":
        rgb, sigma = H.match_blur(rgb, sbox, ref_sharp)
    else:
        sigma = float(spec.blur)
        rgb = cv2.GaussianBlur(rgb, (0, 0), sigma) if sigma > 0 else rgb
    report["blur_sigma"] = sigma

    # --- place on a full-size canvas
    canvas_rgb = np.zeros_like(target)
    canvas_a = np.zeros((Ht, Wt), np.float32)
    x0, y0 = off
    sx0, sy0 = max(0, -x0), max(0, -y0)
    tx0, ty0 = max(0, x0), max(0, y0)
    tx1, ty1 = min(Wt, x0 + rgb.shape[1]), min(Ht, y0 + rgb.shape[0])
    if tx1 <= tx0 or ty1 <= ty0:
        raise ValueError("subject lands outside the target image")
    canvas_rgb[ty0:ty1, tx0:tx1] = rgb[sy0:sy0 + ty1 - ty0, sx0:sx0 + tx1 - tx0]
    canvas_a[ty0:ty1, tx0:tx1] = a[sy0:sy0 + ty1 - ty0, sx0:sx0 + tx1 - tx0]
    box = (tx0, ty0, tx1, ty1)
    report["subject_box"] = [int(v) for v in box]

    # light wrap: the background's light spills onto the subject's edges
    if spec.wrap > 0:
        width = max(1.0, target_fw * 0.07)
        canvas_rgb = H.light_wrap(canvas_rgb, canvas_a, target, width, spec.wrap)
    report["wrap"] = spec.wrap

    # grain after placement so we measure noise near the subject
    if spec.grain == "auto":
        ring = cv2.dilate((canvas_a > 0.5).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        t_noise = H.noise_sigma(target, ring & (canvas_a < 0.05))
        s_noise = H.noise_sigma(canvas_rgb, canvas_a > 0.95)
        g = float(np.sqrt(max(0.0, t_noise ** 2 - s_noise ** 2)))
        report["noise"] = {"target": round(t_noise, 2), "subject": round(s_noise, 2), "added": round(g, 2)}
    else:
        g = float(spec.grain)
    canvas_rgb = H.add_grain(canvas_rgb, g)

    # --- matte edge treatment
    if spec.erode > 0:
        k = int(np.ceil(spec.erode)) * 2 + 1
        canvas_a = cv2.erode(canvas_a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    if spec.feather > 0:
        canvas_a = cv2.GaussianBlur(canvas_a, (0, 0), spec.feather)
    if spec.fade_bottom:
        ys = np.arange(Ht, dtype=np.float32)[:, None]
        y_a, y_b = spec.fade_bottom
        canvas_a *= np.clip((y_b - ys) / max(1.0, y_b - y_a), 0, 1)
    body_a = canvas_a.copy()  # before occlusion (used for shadows)

    # --- occlusion: what stands in front of the subject
    occ = np.zeros((Ht, Wt), np.float32)
    if spec.behind != "none":
        pm = people_matte(target, spec.target, spec.occ_model)
        if spec.behind == "all":
            occ = pm
        else:
            gate = np.zeros_like(pm)
            for f in tfaces:
                if f["id"] in spec.behind:
                    fx, fy, fw, fh = f["box"]
                    cx = fx + fw / 2
                    gate[max(0, int(fy - 0.6 * fh)):, max(0, int(cx - 1.9 * fw)):int(cx + 1.9 * fw)] = 1
            occ = pm * cv2.GaussianBlur(gate, (0, 0), 3)
    for poly in spec.occluders:
        m = np.zeros((Ht, Wt), np.uint8)
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        occ = np.maximum(occ, cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.8))
    # people in front block light: shade the subject where it is close to them
    if spec.occ_shade > 0 and occ.any():
        near_occ = cv2.GaussianBlur(occ, (0, 0), max(1.0, target_fw * 0.15))
        shade = np.clip(near_occ, 0, 1) * spec.occ_shade
        canvas_rgb = (canvas_rgb.astype(np.float32) * (1 - shade[..., None])).astype(np.uint8)
    final_a = canvas_a * (1 - occ)

    # --- shadows on what is behind the subject (never on people in front)
    out = target.astype(np.float32)
    if spec.ao > 0:
        ring = cv2.GaussianBlur(body_a, (0, 0), max(2.0, target_ed * 0.25))
        dark = np.clip(ring - body_a, 0, 1) * spec.ao * (1 - occ)
        out *= (1 - 0.5 * dark[..., None])
    if spec.shadow:
        dx, dy, bl, op = spec.shadow
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(body_a, M, (Wt, Ht))
        sh = cv2.GaussianBlur(sh, (0, 0), max(0.5, bl)) * op * (1 - occ) * (1 - body_a)
        out *= (1 - sh[..., None])
    out = out * (1 - final_a[..., None]) + canvas_rgb.astype(np.float32) * final_a[..., None]
    out = np.clip(out, 0, 255).astype(np.uint8)

    # --- checks Claude should read
    warnings = []
    vis = final_a > 0.5
    bx0, by0, bx1, by1 = box
    for side, row in touch.items():
        if not row.any():
            continue
        if side == "bottom":
            yy = min(Ht - 1, int(by1) - 1)
            seg = vis[max(0, yy - 2):yy + 1, bx0:bx1].any(0)
        elif side == "top":
            seg = vis[by0:by0 + 3, bx0:bx1].any(0)
        elif side == "left":
            seg = vis[by0:by1, bx0:bx0 + 3].any(1)
        else:
            seg = vis[by0:by1, max(bx0, bx1 - 3):bx1].any(1)
        at_frame = (side == "bottom" and by1 >= Ht) or (side == "top" and by0 <= 0) or \
                   (side == "left" and bx0 <= 0) or (side == "right" and bx1 >= Wt)
        if seg.sum() > 3 and not at_frame:
            warnings.append(f"subject's cut {side} edge is VISIBLE ({int(seg.sum())} px). "
                            "Hide it with behind/occluders/fade_bottom, or move the subject.")
    rf = F.nearest(F.detect(out), at)
    if rf is None or np.hypot(*(np.array(rf["center"]) - at)) > target_ed * 1.5:
        warnings.append("no face detected at the placement point after compositing (face hidden?)")
    else:
        report["result_face"] = {"center": rf["center"], "eye_dist": rf["eye_dist"]}
        lab_res = H.lab_stats(out, H.skin_box(rf, out.shape))[0]
        lab_ref = np.median([H.lab_stats(target, H.skin_box(f, target.shape))[0] for f in refs], 0)
        report["skin_lab"] = {"result": [round(float(v), 1) for v in lab_res],
                              "ref_median": [round(float(v), 1) for v in lab_ref]}
        rc = H.face_core(rf, out.shape)
        report["face_tone_q5_95"]["result"] = [round(float(v)) for v in H.face_tone(out, rc)]
        report["light_dir_lr_tb"]["result"] = [round(v, 3) for v in H.light_dir(out, rc)]
        report["sharpness"] = {"ref_median": round(ref_sharp, 3),
                               "result": round(H.sharpness(out, H.face_box_pad(rf, out.shape)), 3)}
    report["warnings"] = warnings

    save(out, spec.out, spec.jpeg_quality)
    dbg = out.copy()
    dbg[occ > 0.5] = (0.5 * dbg[occ > 0.5] + [0, 0, 120]).clip(0, 255)
    dbg[(final_a > 0.5)] = (0.6 * dbg[(final_a > 0.5)] + [100, 0, 0]).clip(0, 255)
    p = Path(spec.out)
    save(dbg, p.with_name(p.stem + "_layers.jpg"))
    report["spec"] = asdict(spec)
    save_json(report, p.with_suffix(".json"))
    return report
