# The Brook Cabin: ORB game pack demo

A small top-down level that runs entirely on sounds rendered by ORB and played by
`runtime/orb-audio.js`. Walk over snow, gravel, a metal footbridge and the cabin's
wooden floor (each surface has its own footstep set). Walk into the cabin door to
open it, and pick up the six coins. The ambience crossfades from the brook
outside to the hearth inside. Bumping a wall or the hearth gives a thud. The
sliders set the sfx, ui and ambience bus volumes. This is local only and is
never deployed.

## Render the pack

From the repository root:

```sh
PYTHONPATH=src python -m orb.export examples/game-demo/pack.json examples/game-demo/pack
```

This writes `examples/game-demo/pack/` with `manifest.json`, the WAV files and,
when `ffmpeg` with libvorbis is on the PATH, an OGG beside each WAV. Add
`--no-ogg` to skip OGG. The pack takes about 35 s to render on a 4-core CPU and
comes to about 18 MB. It is git-ignored, so do not commit it.

The sounds are defined in `pack.json`: footstep sets per surface, the door, the
coin, the bump, two UI sounds, and two 16 s ambience loops. Each one-shot is a
variation set whose takes differ by more than a reseed (max pairwise
correlation below 0.9). Each loop is seamless (see `scripts/eval_pack.py`).

## How to open it

Browsers block `fetch` from `file://` pages, so serve the folder over HTTP rather
than double-clicking `index.html`. The page loads `../../runtime/orb-audio.js`,
so serve from the repository root: run `python3 -m http.server 8000` there, open
<http://localhost:8000/examples/game-demo/> in a browser, and click Start (the
click also unlocks audio). Use WASD or the arrow keys to walk. If the page says
it could not load `pack/manifest.json`, render the pack first (above).

## Tests

```sh
node --test runtime/test/ examples/game-demo/test/
ORB_PACK_DIR=examples/game-demo/pack node --test runtime/test/ examples/game-demo/test/
```

The second line also validates the rendered manifest and plays the level against
it. Both use a mocked AudioContext and no npm packages.
