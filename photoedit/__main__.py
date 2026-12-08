"""CLI: python -m photoedit <command> ...   (see CLAUDE.md for the workflow)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def _floats(s: str) -> list[float]:
    return [float(v) for v in s.replace(" ", ",").split(",") if v]


def _ints(s: str) -> list[int]:
    return [int(v) for v in s.split(",") if v]


def cmd_analyze(a):
    from . import faces as F, review as R
    from .io import load_rgb, save, save_json
    img = load_rgb(a.image)
    faces = F.detect(img, score=a.min_score)
    out = Path(a.out or f"work/analyze/{Path(a.image).stem}")
    rows = R.face_table(img, faces)
    save(R.annotate(img, faces, a.grid), out.with_suffix(".grid.jpg"), 90)
    save_json({"image": a.image, "size": [img.shape[1], img.shape[0]], "faces": rows}, out.with_suffix(".faces.json"))
    print(json.dumps({"size": [img.shape[1], img.shape[0]], "n_faces": len(faces),
                      "grid_image": str(out.with_suffix(".grid.jpg")),
                      "faces_json": str(out.with_suffix(".faces.json"))}, indent=1))
    for r in rows:
        print(f"face {r['id']:>2} center={r['center']} eye_dist={r['eye_dist']:>5} "
              f"L={r['skin_L']} a={r['skin_a']} b={r['skin_b']} sharp={r['sharp']}")


def cmd_cutout(a):
    from . import segment as S
    from .io import load_rgb, save
    img = load_rgb(a.image)
    cut = S.cutout(img, a.model, largest_only=not a.all_people)
    if a.crop:
        cut, _ = S.crop_to_alpha(cut)
    save(cut, a.out)
    # preview on a flat color so edges and spill are easy to see
    bg = np.zeros_like(cut[..., :3]); bg[:] = (255, 0, 255)
    al = cut[..., 3:4] / 255.0
    save((cut[..., :3] * al + bg * (1 - al)).astype(np.uint8), Path(a.out).with_suffix(".preview.jpg"), 88)
    print(a.out)


def cmd_composite(a):
    from .composite import Spec, run
    d = json.loads(Path(a.spec).read_text()) if a.spec else {}
    for k in ("target", "subject", "out", "flip", "exposure", "color", "contrast", "saturation", "tone", "relight", "deshade", "skin_chroma", "wrap", "occ_shade", "erode", "feather", "ao",
              "seg_model", "occ_model", "scale"):
        v = getattr(a, k, None)
        if v is not None and v is not False:
            d[k] = v
    if a.at: d["at"] = _floats(a.at)
    if a.match: d["match"] = _ints(a.match)
    if a.behind: d["behind"] = a.behind if a.behind in ("all", "none") else _ints(a.behind)
    if a.fade_bottom: d["fade_bottom"] = _floats(a.fade_bottom)
    if a.light: d["light"] = _floats(a.light)
    if a.shadow: d["shadow"] = _floats(a.shadow)
    if a.blur: d["blur"] = a.blur if a.blur == "auto" else float(a.blur)
    if a.blacks: d["blacks"] = a.blacks if a.blacks == "auto" else float(a.blacks)
    if a.grain: d["grain"] = a.grain if a.grain == "auto" else float(a.grain)
    if a.occluder:
        d["occluders"] = [[_floats(p) for p in poly.split(";")] for poly in a.occluder]
    rep = run(Spec(**d))
    rep.pop("spec", None)
    print(json.dumps(rep, indent=1))


def cmd_crop(a):
    from . import review as R
    from .io import load_rgb, save
    save(R.crop(load_rgb(a.image), _floats(a.box), a.zoom), a.out, 92)
    print(a.out)


def cmd_compare(a):
    from . import review as R
    from .io import load_rgb, save
    imgs = [load_rgb(p) for p in a.images]
    if a.box:
        b = _floats(a.box)
        imgs = [R.crop(i, b, 1.0) for i in imgs]
    labels = a.labels.split(",") if a.labels else [Path(p).stem for p in a.images]
    save(R.side_by_side(imgs, labels, a.height), a.out, 90)
    print(a.out)


def cmd_identity(a):
    from . import review as R
    from .io import load_rgb
    print(json.dumps(R.identity(load_rgb(a.reference), load_rgb(a.result), _floats(a.at) if a.at else None), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="photoedit", description=__doc__)
    sp = p.add_subparsers(dest="cmd", required=True)

    q = sp.add_parser("analyze", help="detect faces, write grid overlay + face table")
    q.add_argument("image"); q.add_argument("--out"); q.add_argument("--grid", type=int, default=100)
    q.add_argument("--min-score", type=float, default=0.6)
    q.set_defaults(fn=cmd_analyze)

    q = sp.add_parser("cutout", help="cut the person out (RGBA png)")
    q.add_argument("image"); q.add_argument("out")
    q.add_argument("--model", default="u2net_human_seg",
                   help="u2net_human_seg (fast) | birefnet-portrait (best hair, slow) | birefnet-general | isnet-general-use")
    q.add_argument("--all-people", action="store_true"); q.add_argument("--crop", action="store_true")
    q.set_defaults(fn=cmd_cutout)

    q = sp.add_parser("composite", help="place subject into target")
    q.add_argument("--spec", help="JSON file with Spec fields; flags override it")
    q.add_argument("--target"); q.add_argument("--subject"); q.add_argument("--out")
    q.add_argument("--at", help="x,y of the new FACE CENTER in target")
    q.add_argument("--match", help="target face ids for size/color reference, e.g. 0,1")
    q.add_argument("--scale", type=float)
    q.add_argument("--flip", action="store_true")
    q.add_argument("--behind", help="all | none | face ids in front of subject, e.g. 0,1")
    q.add_argument("--occluder", action="append", help="polygon 'x,y;x,y;x,y' in front of subject (repeatable)")
    q.add_argument("--fade-bottom", help="y_start,y_end")
    q.add_argument("--exposure", type=float, help="0..1 brightness match strength (default 1)")
    q.add_argument("--color", type=float, help="0..1 white-balance match strength (default 0.6)")
    q.add_argument("--contrast", type=float, help="subject contrast factor (default 1)")
    q.add_argument("--saturation", type=float, help="subject saturation factor (default 1)")
    q.add_argument("--tone", type=float, help="0..1 face tone-curve match to neighbors (default 0.8)")
    q.add_argument("--relight", type=float, help="0..1 light-direction match to neighbors (default 0.8)")
    q.add_argument("--deshade", type=float, help="0..1 remove source face shading (default 0.75)")
    q.add_argument("--skin-chroma", dest="skin_chroma", type=float, help="0..1 shadow/highlight skin color match (default 0.8)")
    q.add_argument("--wrap", type=float, help="0..1 light wrap from background onto edges (default 0.15)")
    q.add_argument("--occ-shade", dest="occ_shade", type=float, help="0..1 shade near people in front (default 0.2)")
    q.add_argument("--light", help="angle_from_deg,strength (180 = from left)")
    q.add_argument("--blacks", help="auto | 0..1 black-level (haze) match strength, 0 = off")
    q.add_argument("--blur", help="auto | sigma"); q.add_argument("--grain", help="auto | sigma")
    q.add_argument("--erode", type=float); q.add_argument("--feather", type=float)
    q.add_argument("--shadow", help="dx,dy,blur,opacity"); q.add_argument("--ao", type=float)
    q.add_argument("--seg-model", dest="seg_model"); q.add_argument("--occ-model", dest="occ_model")
    q.set_defaults(fn=cmd_composite)

    q = sp.add_parser("crop", help="zoomed crop for close inspection")
    q.add_argument("image"); q.add_argument("box", help="x0,y0,x1,y1"); q.add_argument("out")
    q.add_argument("--zoom", type=float, default=2.0)
    q.set_defaults(fn=cmd_crop)

    q = sp.add_parser("compare", help="side-by-side of several images (optionally same crop)")
    q.add_argument("images", nargs="+"); q.add_argument("--out", required=True)
    q.add_argument("--box"); q.add_argument("--labels"); q.add_argument("--height", type=int, default=700)
    q.set_defaults(fn=cmd_compare)

    q = sp.add_parser("identity", help="face similarity: reference person vs result")
    q.add_argument("reference"); q.add_argument("result"); q.add_argument("--at")
    q.set_defaults(fn=cmd_identity)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
