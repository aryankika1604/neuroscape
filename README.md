# NeuroScape

**Look inside AI models, in 3D, in the browser.** CS460 Computer Graphics final project, UMass Boston, Fall 2026.

> Live site: _add the GitHub Pages link here_
> Team: _add names here_

## What it is

NeuroScape has two parts.

1. **LLM Lab (the tower).** A small language model reads a sentence. The model has 28 layers, so we draw it as a tower with 29 floors. Floor 0 is the sentence as typed. The top floor is the model's answer. You ride up the tower and see what the model does to each word on each floor.
2. **Concept map.** 2,226 words and 612 photos, placed in 3D by an image-and-text model (CLIP). Things the model finds similar sit close together.

Every number on screen comes from running the real model. Nothing is made up or tuned to look good.

## Run it

It is a plain website with no build step. It must be served over http. Run **one** of the two commands below, not both.

```sh
python3 tools/serve.py
# then open http://127.0.0.1:8000
```

That is enough for everything that is recorded: six example sentences and a few "remove a head" runs for each.

To type **your own sentence**, or to remove **any** attention head, run the small Python server instead. It serves the same site and runs the model on your machine. It needs [uv](https://docs.astral.sh/uv/). The first run downloads the model (1.2 GB).

```sh
cd pipeline && uv run python llm_server.py
# then open http://127.0.0.1:8000
```

If the page looks half broken after the files changed, the browser is probably still using old files: reload with **Cmd + Shift + R** (Ctrl + Shift + R on Windows). Both commands above tell the browser to check for new files, which a plain `python3 -m http.server` does not.

Tested in Chrome only. It needs WebGL 2.

## The tower

### What you see

| You see | It means |
|---|---|
| Where a ball sits | Only three plain things. Left to right: the order of the words. Up: the floor (layer). Depth: which sentence. No measurement is hidden in the position. |
| Glow of a ball, and thickness of the line below it | How much that word changed since the floor below. It is the angle between its two states, from 0° (no change) to about 90°. The legend prints the scale. |
| Arcs on the current floor | Which earlier words the selected word looks at (attention). A thicker arc is a bigger share. A pulse runs from the word looked at to the word looking. It is the average of the 16 attention heads unless you pick one head. |
| Label next to the last word | The model's best guess for the next word on that floor, with its probability. Faint means unsure. The boxed label on the top floor is the model's real answer. |
| Bridges between towers (Compare) | The same word in two sentences. Thick and bright means the model treats the two alike on that floor. |
| A faint tower behind the tower | Only after you remove a head: the model before the change. |
| White ring | The word you selected. We use a ring, not extra brightness, because brightness already means "how much it changed". |

Pieces of one word sit together. For example the model splits "fisherman" into "fish" and "erman".

### How to move

- **Scroll**, or **↑ ↓**: one floor up or down. The camera glides.
- **← →**: the next or previous word.
- **Click a ball**: details in a small drawer (top 5 guesses, what it looks at, how alike it is to the same word in other sentences).
- **Drag** to turn the view. **Pinch** or **Ctrl + scroll** to zoom.
- **Space**: play. A ride up the tower with a few short captions. **O**: the whole tower.
- When you open the page it plays the first example by itself, up to the floor where the answer appears. Any click, key or scroll stops the ride and gives you control.
- **C**: compare. Each sentence of the example gets its own tower, side by side.
- **[ ]**: step through the attention heads.
- **P**: hide all controls and go full screen. **Esc** or **P** brings them back.
- The ruler on the left lists the floors. Click a number to go there.
- **?** explains everything on one page. Hover over any control for a short explanation.

### Examples and what they show

Each caption in a story is checked by code against the model (`pipeline/build_llm.py`).

- **One word, three contexts.** "bank" ends three sentences. At floor 0 the three are identical. By floor 9 the river bank is least like the two money banks (similarity 0.53). At the top it has partly come back (about 0.8). The two money banks stay close on every floor (never below 0.87).
- **Watching an answer form.** "The capital of Japan is". From floor 17 the model expects a blank. "Tokyo" becomes the top guess at floor 24 and stays. The real answer is Tokyo, 47%.
- **The model cannot see ahead.** Two sentences that differ only in the last word. Every earlier word is exactly the same in both, on every floor.
- **Copying a pattern.** "red blue green yellow red blue green yellow red blue". On floor 4, head 11 puts 71% of its attention on the earlier "green". The answer is "green", 75%.
- **Three senses of one word.** "spring" as a season, a coil and a water source. The three are furthest apart around floor 7.
- **Singular or plural?** "The dog near the trees". On floor 18 the model wrongly guesses "are". From floor 25 it settles on "is".

### Remove a head

A model has many small parts called attention heads: 16 on each floor. You can switch one off and run the model again.

- Click an arc, then press **Delete**. An arc is the average of 16 heads, so the program picks the head that carries most of it and tells you which.
- Or choose one from the **Remove a head…** menu. Those runs are recorded, so they work without the server. They are for the first sentence of each example.
- The bright tower is the new run. Behind it, from that floor up, is a faint copy of the old run. Short bridges show how much each word changed.
- One line gives the answer before and after. **Reset** brings the untouched model back.

We did not pick the recorded ones by hand. The program tried all 448 heads for each example and kept the one that hurts the answer most and the one that helps it most. Some results are messy, and we show them as they are:

- Removing floor 1 head 4 from "The capital of Japan is" makes "Tokyo" vanish (47% to 0%).
- Removing floor 4 head 11, the head that looks like it copies the pattern, hardly matters ("green" 75% to 72%). The model has other ways to get there.

### Things to keep in mind

- Guesses on low floors are rough. The model was only trained to be read at the top.
- Attention shows where a word looks, not why the model answers as it does.
- Gliding between floors is animation. The model has no "floor 7.4".
- The first word of a sentence behaves oddly in this model: it changes a lot on floors 1 to 3 and then almost freezes. We draw it as it is, but it is not used to set the glow scale.
- From floor 4 up, most of the averaged attention goes to the first word. That is what this model does.
- The model is small (0.6 billion parameters). A bigger one may behave differently.

## Concept map

The second tab. No new work was done on it for the tower, but it still works.

- **Explore**: click a star to light up its true neighbours. Double-click to fly there.
- **Search**: type any word or phrase. Press Enter to let the model place a new phrase.
- **Add image**: drop a picture on the page. It is placed next to the concepts it resembles. It never leaves your browser.
- **Layers**: the same words after each of CLIP's 12 layers.
- **Honesty** (H): colours each star by how well the 3D map kept its true neighbours.
- **More** menu: **Fusion** (blend two concepts and ride the path), **Lens** (sort everything along an axis you choose), **Tour**, and **Space view** (the Lab's earlier view, where words are placed by a 3D projection of their states).

Search and adding things download the CLIP model once (about 127 MB for text, 176 MB more for images). Add `?lite` to the address for smaller, less exact weights.

## Links that open a certain view

- `?trace=bank&floor=9&compare=1` : an example, a floor, compare on
- `?trace=capital&story=1` : play the ride with captions
- `?trace=repeat&cut=2-5` : floor 2, head 5 removed
- `?trace=repeat&floor=4&head=11` : one attention head instead of the average
- `?mode=explore` : the concept map. Also `?select=dog`, `?fusion=doctor,robot&alpha=0.5`, `?lens=nature,technology`, `?q=volcano`, `?layout=pca&honesty=1`, `?tour=1`
- `?view=space&trace=capital&layer=24` : the earlier Space view. Old links with `table=1` or `paths=all` also open it.
- `?nointro=1` skips the map's opening animation. `?debug=1` shows a frame-rate meter.

## How it is built

```
OFFLINE (Python, run once)                      BROWSER (plain website)
Qwen3-0.6B-Base, real forward passes            index.html + JavaScript modules, no build step
  -> state of every word on every floor         src/lab/       the tower, its controls, the trace reader
  -> change between floors, attention,          src/shaders/   GLSL written by hand
     next-word guesses, similarities            src/scene/     tubes, labels, the concept map
  -> data/llm/*.nst (6 examples, 13 removals)   src/interact/  picking, camera
CLIP, 2,226 words and 612 photos                src/ui/        tabs, menus, help
  -> data/*.f32, *.u16, *.webp                  src/ai/        CLIP running in the browser
```

- `pipeline/llm_trace.py` runs the model and records everything the tower needs.
- `pipeline/build_llm.py` writes the example files. It stops with an error if any story caption is not true.
- `pipeline/check_llm.py` checks the recorded numbers against the model (list below).
- `pipeline/llm_server.py` is the optional local server: `POST /api/trace` for your own sentence, `POST /api/intervene` to remove a head.
- `src/lab/tower.js` draws the tower. `src/lab/towerView.js` handles the camera, input and the on-screen controls. `src/lab/trace.js` reads the files.
- The example files are small: all 19 together are 2.5 MB, the largest is 286 kB.

## Where the computer graphics is

| CS460 topic | In the tower | File |
|---|---|---|
| 3D transformations | One instance matrix per ball and per floor plate (translate and scale). The layout itself is a mapping from (word, floor, sentence) to x, y, z. | `src/lab/tower.js` |
| Camera and projection | The camera is fitted by projecting the 8 corners of a box by hand with the camera's own basis and field of view, then moving until they fit the free screen area. Floor travel moves the camera and its orbit centre together, so your viewing angle is kept. A 28° lens keeps the columns nearly parallel. | `src/lab/towerView.js`, `src/interact/cameraRig.js` |
| Lighting and materials | Balls are lit by hand: ambient + Lambert + Blinn-Phong + Fresnel rim, plus emitted light that is linear in the data value. | `src/shaders/tower.glsl.js` |
| Custom shaders (GLSL) | Floor plates (anti-aliased grid from screen-space derivatives, bright edge, current floor highlighted, far floors faded), balls, columns, rings, and a height cut that hides floors instead of dimming them. | `src/shaders/tower.glsl.js` |
| Geometry manipulation | Columns, attention arcs and bridges are tubes built vertex by vertex (rings swept along a curve with parallel-transport frames). Radius is set per tube from the data. Arcs are quadratic Bezier curves. | `src/scene/tube.js`, `src/lab/tower.js` |
| Raycasting and picking | Balls: a ray from the camera and a hand-written ray-to-point distance test, returning (word, floor). Arcs: their sample points are projected to the screen and the click is tested against the polyline. Hidden balls cannot be picked. | `src/interact/picker.js`, `src/lab/towerView.js` |
| Animation and interpolation | Eased floor travel, quaternion slerp for camera flights, eased field of view, pulses that travel along arcs in the shader. | `src/lab/towerView.js`, `src/interact/cameraRig.js`, `src/shaders/flow.glsl.js` |
| Instancing and performance | All balls are one instanced draw call, all floors another. Geometry is rebuilt only when something changes. 60 fps with three towers. | `src/lab/tower.js` |
| Text in 3D | Labels are placed by projecting world positions to the screen and are sized in world units, so they grow and shrink like objects in the scene. | `src/scene/labels.js` |
| Post-processing | Bloom through `EffectComposer`. | `src/core/renderer.js` |

The concept map adds: a point cloud with hand-written size attenuation, one "morph" mechanism for all layout changes, lit planets, a texture atlas on camera-facing quads, a procedural skybox, and fly mode. See `src/scene/` and `src/shaders/`.

## What we checked

`pipeline/check_llm.py` stops with an error if any of these is false:

- State 0 is exactly the embedding lookup. There are 29 states per word.
- Every attention row sums to 1 and never looks at a later word. The average over heads is still a distribution.
- The guess read at the top floor equals the model's real output (largest difference 4e-5).
- The same word is identical at floor 0 in any sentence. Identical beginnings give identical states on every floor.
- "Change" equals 1 − cosine of the two states, recomputed a second way. The scale is the largest angle among non-first words. No such word is clipped. The first word turns less than 1° per floor on floors 4 to 26.
- The model has 16 heads of width 128, so 2,048 numbers before they are mapped back to 1,024, with no bias. These sizes are read from the loaded model, not assumed.
- The attention output is exactly the sum of the 16 heads' parts. Removing a head removes exactly its part and nothing else. Floors below it are identical bit for bit.

Browser tests in `tools/tests/` drive a real Chrome with real mouse, wheel and keyboard events: **140 checks** pass (86 for the tower, 28 for the Space view, 26 for the concept map), at 60 frames per second on an Apple M4 Max. The tower tests also pass against a plain static server with no model running (81 checks; the ones that need the model are replaced by checks that the page says so): `BASE=http://127.0.0.1:8765 node e2e_tower.mjs` after `python3 tools/serve.py --port 8765`.

Earlier measurements for the concept map are in [`pipeline/SPIKE.md`](pipeline/SPIKE.md).

## Rebuild the data

Needs [uv](https://docs.astral.sh/uv/).

```sh
cd pipeline
uv sync
uv run python check_llm.py      # the checks above (downloads the model, 1.2 GB)
uv run python build_llm.py      # the six examples and their recorded removals -> ../data/llm
uv run python llm_server.py     # the site plus the live model, on http://127.0.0.1:8000

uv run python fetch_images.py   # concept map: CC0 photos from Wikimedia Commons (slow)
uv run python build.py          # concept map: embeddings, layouts, neighbours, atlas -> ../data
uv run python validate.py       # concept map: checks ../data
```

Run the browser tests (start `llm_server.py` first):

```sh
cd tools/tests && npm install && npm test
```

Retake a report figure: `node shot.mjs "?trace=capital" ../../report/figures/tower.png 4800`

## Limits

- The tower shows one small model on short sentences (at most 24 word pieces each, at most 4 sentences).
- Without the local server you can only see what was recorded.
- Tested in Chrome on a laptop. Phones are not a target.
- In the concept map, a 3D picture of 512 dimensions is only an approximation. The Honesty view shows where it is wrong.
- The report (`report/report.tex`) has not been compiled on this machine.

## Team and AI use

- **Who did what:** _to be written by the team._
- **Use of AI tools:** _to be written by the team._ Which files were written with AI assistance is listed in [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Credits

Libraries, models, every image, references and the use of AI tools: [`ATTRIBUTION.md`](ATTRIBUTION.md). Code licence: MIT ([`LICENSE`](LICENSE)). Presenter notes in plain language: [`docs/NOTES.md`](docs/NOTES.md). The original proposal page is kept in [`proposal/`](proposal/).
