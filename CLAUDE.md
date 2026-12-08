# edit-photos: local photo compositing for Claude

Goal: add a person into a group photo so that nobody can tell. Everything runs
locally on CPU. There are no API calls and no API keys.

Claude cannot paint pixels. This repo gives Claude measuring tools (faces,
scale, light, black level, sharpness, grain), a compositor, and review tools.
Claude makes the creative decisions (where, how big, what is in front) and
checks every result with its own eyes.

## Setup (once per machine)

```bash
bash scripts/setup.sh          # pip deps + YuNet/SFace + BiRefNet models into models/
```

Keep user photos and all outputs in `work/` (git-ignored). Never commit photos of people.

## Workflow to add a person

1. **Copy the inputs** to `work/in/` (for example `group.jpg`, `person.jpg`).

2. **Analyze both photos.**
   `python -m photoedit analyze work/in/group.jpg` and the same for the person photo.
   Read `work/analyze/group.grid.jpg`: it has a pixel grid and numbered face boxes.
   The face table gives `center`, `eye_dist` (size), skin L/a/b (light) and `sharp`.

3. **Choose the placement. This is the most important decision.**
   Look at the person photo first: where does the body stop?
   - A cutout from a photo that stops at the waist or thigh can NOT stand in the
     front row. Its cut edge must be hidden: behind other people, behind an
     object (table, car, bench), or out of the frame.
   - Good spots: a gap in the back row (only head and shoulders show), the end of
     a row behind a person or object, behind a seated row.
   - Match depth: the new face size should follow the faces at the same row.
     Faces get smaller toward the back. Use `--match` with the 2 or 3 face ids
     of the people at the same depth, and `--scale` 0.9 to 0.97 if the new
     person stands a little behind them.
   - Head height: a standing adult's eyes are about level with the neighbors'
     eyes (taller or shorter by 0 to 1 face height). A head that floats with
     no body behind anything is the most common fake look.
   - Zoom on the candidate area before you decide:
     `python -m photoedit crop work/in/group.jpg x0,y0,x1,y1 work/plan/area.jpg --zoom 2`

4. **Composite.**
   ```bash
   python -m photoedit composite --target work/in/group.jpg --subject work/in/person.jpg \
     --out work/out/v1.jpg --at X,Y --match 9,11 --behind all
   ```
   - `--at X,Y` is where the new FACE CENTER goes.
   - `--behind all` puts every person already in the photo in front of the new
     person (correct for back-row placement). `--behind none` puts the new
     person in front. `--behind 3,4` puts only those people in front.
   - `--occluder "x,y;x,y;x,y;..."` adds a polygon (table, pole) in front. Repeat for more.
   - `--fade-bottom y0,y1` hides the body below a line (for example a table top).
   - The first run computes the cutout and the people matte (about 60 s each on
     CPU). They are cached in `work/cache/`, so later runs take about 15 s.

5. **Read the JSON report.** It prints:
   - `warnings`: fix every warning. "cut edge is VISIBLE" means the hidden side
     of the cutout shows in the photo.
   - `skin_lab` result vs ref_median: L within about 15, b within about 15.
   - `black_level`: subject black should equal the target black (haze match).
   - `face_tone_q5_95`: face brightness quantiles (5..95%). `result` should be
     close to `ref` (within about 10 each). A wide source range means harsh
     source light; a narrow ref range means soft light at the target spot.
   - `light_dir_lr_tb`: left/right and top/bottom light balance of the face.
     `result` should be close to `ref` (within about 0.05).
   - `sharpness`: result near ref_median (0.5x to 1.5x is fine).

6. **Look at the result. Never skip this.**
   ```bash
   python -m photoedit compare work/in/group.jpg work/out/v1.jpg --box x0,y0,x1,y1 --out work/out/cmp.jpg
   python -m photoedit crop work/out/v1.jpg x0,y0,x1,y1 work/out/zoom.jpg --zoom 3
   ```
   Also open `work/out/v1_layers.jpg`: red = new person, blue = things in front.
   Check, in this order:
   1. Scale and depth: is the head size right for the row?
   2. Occlusion: are the correct people in front? Any holes (light clothes
      missed by the matte)? Any of the new person showing through a neighbor?
   3. Cut edges: no straight cut line of the body is visible.
   4. Light: brightness, color cast and black level like the neighbors.
      Dark clothes must look as grey/hazy as the neighbors' dark clothes.
      Compare the new face with the nearest real faces at 4x zoom: same
      softness of light, same contrast, no hot forehead or dark jaw from the
      source light, no green or orange shadows, hair not lighter than theirs.
      Numbers that match do NOT prove the look is right: always look.
   5. Edges: no halo or old-background color around hair and arms.
   6. Sharpness and grain: not crisper or softer than the faces nearby.
   Then look at the full frame at normal size: does anyone stand out?

7. **Iterate** with small changes, one or two flags at a time. Typical fixes:
   | Problem seen | Flag |
   |---|---|
   | too big / small | `--scale 0.95` |
   | too bright / dark | `--exposure` (strength) or move `--match` to faces in the same light |
   | wrong color cast | `--color 0.3..1.0` |
   | too vivid for a hazy photo | `--saturation 0.8` |
   | face contrast too high / too flat | `--tone 0.6..1.0` (default 0.8) |
   | hot forehead, dark jaw (source top light) | `--deshade 0.9` (default 0.75) |
   | face lit from the wrong side | `--relight 1.0` (default 0.8) |
   | green/orange shadows on skin | `--skin-chroma 1.0` (default 0.8) |
   | glow on hair or edges | `--wrap 0` (default 0.15) |
   | too dark next to people in front | `--occ-shade 0.1` (default 0.2) |
   | body side-lit differently (manual) | `--light 180,0.15` (light from left), `0,0.15` from right |
   | halo at edges | `--erode 2 --feather 1` |
   | too sharp / soft | `--blur 0.6` or `--blur -0.5` (negative = sharpen) |
   | no contact with ground (full body) | `--shadow dx,dy,blur,opacity` and `--ao 0.3` |
   | faces the wrong way | `--flip` (not if clothes have text or logos) |

8. **Verify identity** (catches a wrong face pick or a damaged face):
   `python -m photoedit identity work/in/person.jpg work/out/v1.jpg --at X,Y`
   Similarity must be above 0.363 (OpenCV SFace threshold).

9. **Deliver** the best version (and one alternative placement if useful).
   Tell the user honestly what is weak (for example: clothes differ from the
   group, or only the head could be shown because the source photo has no legs).

## How the light matching works (in order)

1. Linear-RGB gains from skin to skin (exposure and white balance).
2. De-shade: remove the source's large-scale face shading on the head only.
3. Skin chroma by brightness: shadow and highlight skin colors like the neighbors.
4. Relight: left/right and top/bottom balance of the head like the neighbors.
5. Black level: lift blacks to the target's haze color.
6. Tone curve on skin only: face quantiles to the neighbors' face quantiles.
7. After placement: light wrap from the background, shade near people in front, grain.

Lessons from testing: a face-only correction must never spread over the body
(it made a black shirt grey), and a curve measured on skin must only touch
skin (mask). Very small heads (eye distance under 12 px) are the hardest; check
them at 4x or more.

## Limits (be honest with the user)

- This is compositing, not generation. It cannot invent missing body parts,
  change clothes, or turn a head. If the source photo has no legs, the person
  must stand behind something.
- Big differences in light direction (hard sun from the side vs. flat shade)
  are only partly fixable with `--light`. Prefer a source photo with similar
  light, or a spot in the target with similar light (shade vs. sun).
- Very small faces (eye distance under 8 px) give noisy measurements. Set
  `--scale`, `--blur` and `--exposure` by eye there.
- A better source photo always beats more tuning: ask the user for a photo
  where the person is in similar light, similar angle, and with the full body.

## Code map

- `photoedit/faces.py`: YuNet detection, SFace identity.
- `photoedit/segment.py`: rembg mattes (BiRefNet/u2net), color decontamination, guided filter, hole fill.
- `photoedit/harmonize.py`: light gains, de-shade, skin chroma, relight, tone curve, light wrap, black level, sharpness, grain.
- `photoedit/composite.py`: `Spec` (all options) and `run()` (place, occlude, shadow, checks, report).
- `photoedit/review.py`: grid overlay, face table, crops, side-by-side, identity.
- A JSON spec works too: `python -m photoedit composite --spec work/plan/spec.json` (fields = `Spec`).
