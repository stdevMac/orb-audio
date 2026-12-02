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

## Browser check

`scripts/check_game_browser.py` serves the demo, plays it in headless browsers through
Playwright and checks what was really played. It walks the level (every surface, the door,
six coins, brook to hearth and back), records the master and every voice inside the page,
and also renders the loops, the crossfades, every take and the bus volumes offline in the
same browser. It needs the Python Playwright package and its browsers, which are not
project dependencies:

```sh
pip install playwright && python -m playwright install chromium firefox
PYTHONPATH=src python scripts/check_game_browser.py --pack examples/game-demo/pack --out /tmp/orb-browser
```

It prints one line per check and ends with `browser checks: OK` or `browser checks: FAIL`.
The recordings, `results.json` and `summary.txt` go in `--out`, which should be outside the
tree. `--browsers chromium`, `--modes offline` and `--soak 2` make a shorter run. The pytest
wrapper runs a short Chromium pass and skips when Playwright or Chromium is missing:

```sh
ORB_PACK_DIR=examples/game-demo/pack PYTHONPATH=src python -m pytest tests/test_game_browser.py
```

## Using the runtime in your own game

The smallest use: one file, one click handler.

```html
<script src="orb-audio.js"></script>
<script>
  const audio = new OrbAudio();
  document.querySelector("#play").onclick = async () => { audio.resume(); await audio.load("sounds/manifest.json"); audio.play("coin_pickup"); };
</script>
```

**A pack in another place.** `load(url)` fetches the manifest and resolves every file
relative to the manifest's URL, so `audio.load("/static/sfx/manifest.json")` reads
`/static/sfx/*.ogg`. To keep the manifest and the files apart, pass the parsed manifest
and a base URL ending in `/`: `audio.load(manifestObject, { baseUrl: "https://cdn.example.com/sfx/" })`.
Files on another origin need CORS headers (`Access-Control-Allow-Origin`), because they are
fetched, not played by an `<audio>` element. `new OrbAudio({ codec: "wav" })` skips the OGG
files; the default tries OGG first and falls back to the WAV when the browser cannot decode
it (older Safari cannot decode Ogg Vorbis).

**Autoplay and mobile.** Every browser starts an AudioContext suspended until the user
interacts with the page. Call `audio.resume()` inside a click, tap or key handler, and do
not `await` it before loading: some browsers keep the context suspended (no audio device,
a muted tab) and the promise does not settle. The demo checks `audio.context.state` after
loading and, if it is not `"running"`, asks for a tap and resumes on the next
`pointerdown` or `keydown`. On iPhone and iPad, Web Audio follows the ring/silent switch:
with the switch on silent the game is silent, though the context says `"running"`. iOS also
moves the context to `"interrupted"` after a phone call or when the page goes to the
background; resume it again on `visibilitychange` or on the next touch.

**Memory.** `load()` decodes every file up front. A decoded file takes
`frames x channels x 4` bytes at the AudioContext's rate (32-bit floats), whatever its size
on disk: one second of stereo at 48 kHz is 384 KB, the demo's two 16 s loops are 6.1 MB
each, and the whole demo pack decodes to 32 MB at 48 kHz (29.6 MB at 44.1 kHz), though its
WAV files take 16 MB on disk and its OGG files 1.6 MB. For a large pack, split it into several packs (one per level or
area) and load each with its own `OrbAudio` sharing one context: `new OrbAudio({ context })`.

**Stopping and cleaning up.** `play()` returns a handle with `stop()`. `audio.stopAmbience(bus, fade)`
fades out the loop on a bus (default `"ambience"`), and `audio.setBusVolume("master", 0)` mutes
everything. There is no unload: to release a pack, stop its sounds, drop every reference to
the `OrbAudio` object so its buffers can be collected, and call `audio.context.close()` if
nothing else uses that context.

**Headroom.** Each file peaks near the pack's true-peak ceiling (-3 dBTP), and the runtime
sums voices without a limiter, so two or three loud sounds at once can pass full scale. The
demo sets the master bus to 0.7 (-3 dB); do the same, or lower the busiest bus, if many
sounds can coincide.
