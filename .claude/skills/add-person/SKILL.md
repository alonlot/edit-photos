---
name: add-person
description: Add a person from one photo into a group photo locally (no APIs). Use when the user gives a group photo and a photo of someone to add, or asks to insert, put or add a person into a photo.
---

Follow the workflow in CLAUDE.md ("Workflow to add a person") exactly:

1. Run `bash scripts/setup.sh` if `models/` is missing.
2. Copy inputs to `work/in/`. Run `python -m photoedit analyze` on both photos and read the grid image.
3. Decide the placement from the source body extent (a cut body must be hidden), row depth and gaps. Zoom with `crop` first.
4. Run `composite`. Fix every warning in the JSON report.
5. Look at `compare`, a 3x `crop`, and `_layers.jpg`. Check scale, occlusion, cut edges, light, edges, sharpness.
6. Iterate with small flag changes. Make 2 placements if more than one spot is plausible.
7. Run `identity`. Deliver the best file with an honest note on what is weak.
