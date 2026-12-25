# hunger-games-wolf-mutt-3d-model

Original wolf-like creature models, built in Blender from Python scripts.
The creatures here are original designs, not copies of the film's.

## Thornmaw (work in progress)

An early test creature: a sloped, thorn-backed wolf-beast with modeled teeth,
tongue, eyes and claws, and about 560,000 fur strands.

**Not finished.** It has no rig, animation, UVs, baked textures, low-poly
versions or FBX export. Known faults: the coat is too pale, short fur on the
face and paws is hidden under the skin, and the studio floor renders black.

| File in `thornmaw/scripts` | What it does |
| --- | --- |
| `anatomy.py` | Sculpts the body and head as an all-quad mesh |
| `parts.py` | Teeth, claws, thorns and eyes |
| `groom.py` | Color pattern and fur |
| `build.py` | Builds the Blender scene, materials, lights and cameras |
| `render.py` | Renders the named cameras |
| `clay.py` | Quick gray previews of the bare shape |

Test renders are in `thornmaw/previews`.

## Build

Needs Python 3.13.

```
pip install -r requirements.txt
python thornmaw/scripts/build.py
python thornmaw/scripts/render.py thornmaw/Thornmaw.blend thornmaw/renders 100 128 Side,Front,Face
```

The build writes `thornmaw/Thornmaw.blend` (about 80 MB), which is not
committed because the scripts recreate it.
