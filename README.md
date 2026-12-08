# edit-photos

A local, API-free toolkit that lets Claude (Claude Code) add a person to a group photo.

- No API keys. Everything runs on CPU with open models (BiRefNet, U2-Net, YuNet, SFace).
- Claude decides placement and checks results visually. The tools measure and report
  scale, light, black level, sharpness, grain and identity, and warn about visible cut edges.

## Quick start

```bash
bash scripts/setup.sh
python -m photoedit analyze work/in/group.jpg
python -m photoedit composite --target work/in/group.jpg --subject work/in/person.jpg \
  --out work/out/v1.jpg --at 757,590 --match 9,11,13 --behind all
```

In Claude Code: give the two photos and say "add this person to the group photo",
or run `/add-person`. The full workflow is in [CLAUDE.md](CLAUDE.md).

## How it works

1. Cut out the person (BiRefNet portrait matte + foreground color estimation to remove old-background spill).
2. Matte everyone already in the group (BiRefNet general + hole fill + guided filter) so they can stand in front.
3. Scale from face geometry of the neighbors at the same depth (eye distance and face width).
4. Match light: skin-to-skin gains in linear RGB, remove the source face shading, match skin color in shadows
   vs highlights, light direction, black level (haze) and the face tone curve of the neighbors.
5. Match sharpness with a contrast-independent detail ratio, then match sensor grain.
6. Composite with occlusion, optional fade line, shadow and contact darkening.
7. Report numbers and warnings, write a layers debug image, and check identity with SFace.

## Limits

It does not generate new pixels. Missing body parts must be hidden behind people or objects.
See "Limits" in CLAUDE.md.
