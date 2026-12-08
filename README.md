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

That is enough for everything that is recorded: six examples and a few "remove a head" runs for each.

To type **your own sentence**, or to remove **any** attention head, run the small Python server instead. It serves the same site and runs the model on your machine. It needs [uv](https://docs.astral.sh/uv/). The first run downloads the model (1.2 GB).

```sh
cd pipeline && uv run python llm_server.py
# then open http://127.0.0.1:8000
```

If the page looks half broken after the files changed, the browser is probably still using old files: reload with **Cmd + Shift + R** (Ctrl + Shift + R on Windows). Both commands above tell the browser to check for new files, which a plain `python3 -m http.server` does not.

Tested in Chrome only. It needs WebGL 2.

## The tower

### What you see

When the page opens it asks one question, "What word comes next?", and shows the sentence "The capital of Japan is". It then rides up the tower by itself and stops on the floor where the model's answer, "Tokyo", first becomes its top guess. That takes about 7 seconds. Any click, key or scroll stops the ride and gives you control.

Close up, you look at one floor at a time:

| You see | It means |
|---|---|
| Word tiles in a row | The sentence. Each tile is one piece of text the model reads (a "token"). Pieces of one word sit together: the model splits "fisherman" into "fish" and "erman". |
| A brighter, higher tile | How much that word changed since the floor below. One scale is used for the whole tower. |
| Amber tiles with a percentage in front | The earlier words that the selected word looks at on this floor (attention). The number is the exact share. A thin line joins each of them to the selected word. It is the average of the 16 attention heads unless you pick one head. |
| "78% resting on the first word" | On most floors most of the attention goes to the first word of the sentence. That says little, so the first word is not lit. Click the note to light it too. |
| The card at the end of the sentence | The model's best guess for the next word on this floor, with up to two runner-ups. Only the card on the top floor is the model's real answer. |
| White frame around a tile | The word you selected. |
| Thin outlines above and below | The other floors. |
| A dot beside a floor number | The top guess changes on that floor. |

Where a tile stands means only three things. Left to right: the order of the words. Up: the floor (layer). Front or back: which sentence. No other measurement is hidden in the position. The one exception is small: a tile that changed more stands a little higher.

**Two sentences.** "Same word, two meanings" puts a second sentence behind the first, as a second row. Where both rows have the same word, a meter between the two tiles says how alike the model's two versions of that word are on this floor, from 0% to 100%.

**The whole tower** (in the More menu, or press O) shows all 29 floors at once. There each word on each floor is a ball. A brighter ball and a thicker line below it mean the word changed more on that floor. With two sentences, a bridge joins the same word on every floor; a thicker bridge means more alike.

Short labels on the screen say these things where they apply. The **?** button explains everything on one page.

### Controls

On the strip at the bottom:

- **Guess the next word** and **Same word, two meanings**: the two main examples.
- **▼ ▲**: one floor down or up. The mouse wheel and the **↑ ↓** keys do the same.
- **Play** (or Space): a ride up the tower with a few short captions.

Also:

- **← →**: the next or previous word.
- **Click a tile**: details in a small drawer (how much it changed, the top 5 guesses, what it looks at, how alike it is to the same word in the other row).
- **Drag** to turn the view. **Pinch** or **Ctrl + scroll** to zoom.
- The ruler on the left lists the floors. Click a number to go there.
- **P**: hide all controls and go full screen. **Esc** or **P** brings them back.

In the **More** menu:

- Four more examples.
- **Whole tower** (O).
- **Compare two sentences** (C): put a second sentence of the example behind the first.
- **Attention head**: show one of the 16 heads, not their average. The **[ ]** keys step through them.
- **Remove a head**: see below.
- Other views: Space view (the Lab's earlier view), Your text, and the concept map's Fusion, Lens and Tour.

### Examples and what they show

Each caption in a ride is checked by code against the model (`pipeline/build_llm.py`).

- **Guess the next word.** "The capital of Japan is". From floor 17 the model expects a blank. "Tokyo" becomes the top guess at floor 24 and stays. The real answer on the top floor is Tokyo, 47%.
- **Same word, two meanings.** "The fisherman sat on the river bank" and "She deposited the money in the bank". At floor 0 the two "bank" are 100% alike, because the word has no context yet. By floor 9 they are least alike, 53%. At the top they are closer again, 80%.

In the More menu:

- **Same start, different last word.** Two sentences that differ only in the last word. Every earlier word is exactly the same in both, on every floor, so every meter reads 100%.
- **Continuing a pattern.** "red blue green yellow red blue green yellow red blue". On floor 4, head 11 puts 71% of its attention on the earlier "green". The answer is "green", 75%.
- **Spring: a season or a coil?** "spring" in two sentences. The two are least alike on floor 7, 56%, and drift back together higher up.
- **"is" or "are"?** "The dog near the trees". On floor 18 the model wrongly guesses "are". From floor 25 it settles on "is".

The bank and spring files each hold a third sentence. The tower shows two rows at most. For spring, clicking the third sentence in the drawer makes it the second row. For bank, the tower shows only the first two.

### Remove a head

A model has many small parts called attention heads: 16 on each floor. You can switch one off and run the model again.

- Choose one under **More → Remove a head**. Those runs are recorded, so they work without the server. They are for the first sentence of each example.
- Or, with the local server running: click an amber line, then press **Delete**. A line is the average of 16 heads, so the program picks the head that carries most of it and tells you which.
- The front row, "after", is the new run. The row behind it, "before", is the untouched run. A meter for every word says how alike the two are.
- One line under the strip gives the answer before and after. The card names the old guess where it differs. **Reset** brings the untouched model back.

We did not pick the recorded ones by hand. The program tried all 448 heads for each example and kept the one that hurts the answer most and the one that helps it most. Some results are messy, and we show them as they are:

- Removing floor 1 head 4 from "The capital of Japan is" makes "Tokyo" vanish (47% to 0%).
- Removing floor 4 head 11, the head that looks like it copies the pattern, hardly matters ("green" 75% to 72%). The model has other ways to get there.

### Things to keep in mind

- Guesses on low floors are rough. The model was only trained to be read at the top.
- Some guesses are not words: a blank, a space or a new line. The card says so in words, for example "(a blank)".
- Attention shows where a word looks, not why the model answers as it does.
- Gliding between floors is animation. The model has no "floor 7.4".
- Floor 1 changes every word much more than any later floor. So the brightness scale is set by floors 2 to 28, and floor 1 is drawn at full.
- The first word of a sentence behaves oddly in this model: it changes a lot on floors 1 to 3 and then almost freezes. We draw it as it is, but it is not used to set the brightness scale.
- How amber a tile is, is relative to the strongest word other than the first on that floor. The printed percentages are exact. Shares under 2% are not shown.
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

- `?trace=bank&floor=9` : an example and a floor. The examples are `capital`, `bank`, `lookahead`, `repeat`, `spring` and `agreement`.
- `?trace=lookahead&floor=14&compare=1` : compare on
- `?trace=capital&story=1` : play the ride with captions
- `?trace=repeat&cut=2-5` : floor 2, head 5 removed
- `?trace=repeat&floor=4&head=11` : one attention head instead of the average
- `?mode=explore` : the concept map. Also `?select=dog`, `?fusion=doctor,robot&alpha=0.5`, `?lens=nature,technology`, `?q=volcano`, `?layout=pca&honesty=1`, `?tour=1`
- `?view=space&trace=capital&layer=24` : the earlier Space view. Old links with `table=1` or `paths=all` also open it.
- `?nointro=1` skips the map's opening animation. `?debug=1` shows a frame-rate meter.

A link that names a view does not start the ride by itself. Only the plain address does.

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
- `pipeline/build_llm.py` writes the example files. It stops with an error if any caption of a ride is not true. It also says which examples get a button.
- `pipeline/check_llm.py` checks the recorded numbers against the model (list below).
- `pipeline/llm_server.py` is the optional local server: `POST /api/trace` for your own sentence, `POST /api/intervene` to remove a head.
- `src/lab/tower.js` draws the tower: floors, balls, columns, attention lines and bridges.
- `src/lab/tiles.js` draws the word tiles. `src/lab/card.js` is the answer card. `src/lab/meters.js` is the "how alike" meters.
- `src/lab/towerView.js` handles the camera, input, the ride and the on-screen controls. `src/lab/trace.js` reads the files.
- The example files are small: all 19 together are 2.5 MB, the largest is 286 kB.
- A guide to the code, file by file, is in [`docs/CODE_TOUR.md`](docs/CODE_TOUR.md).

## Where the computer graphics is

| CS460 topic | In the tower | File |
|---|---|---|
| 3D transformations | One instance matrix per word tile, per ball and per floor plate (translate and scale). The layout itself is a mapping from (word, floor, sentence) to x, y, z. | `src/lab/tower.js`, `src/lab/tiles.js` |
| Camera and projection | The camera is fitted by projecting the 8 corners of a box by hand with the camera's own basis and field of view, then moving until they fit the free screen area. Floor travel moves the camera and its orbit centre together, so your viewing angle is kept. A 28° lens keeps the columns nearly parallel. | `src/lab/towerView.js`, `src/interact/cameraRig.js` |
| Texture mapping | The words on the tiles come from one texture. Every word is drawn once into a canvas (an atlas), and each tile carries the rectangle of its word as a per-instance attribute. | `src/lab/tiles.js`, `src/shaders/tower.glsl.js` |
| Lighting and materials | Balls are lit by hand: ambient + Lambert + Blinn-Phong + Fresnel rim, plus emitted light that is linear in the data value. Tiles get their brightness from the data value in the same way. | `src/shaders/tower.glsl.js` |
| Custom shaders (GLSL) | Floor plates (anti-aliased grid and an outline that stays at least 1.5 pixels wide, both from screen-space derivatives; the current floor in full, the others as outlines), word tiles (text, amber mix, white frame), balls and columns. | `src/shaders/tower.glsl.js` |
| Geometry manipulation | Columns, attention lines and bridges are tubes built vertex by vertex (rings swept along a curve with parallel-transport frames). The radius of columns and bridges is set from the data. Attention lines are quadratic Bezier curves. | `src/scene/tube.js`, `src/lab/tower.js` |
| Raycasting and picking | Tiles: a ray from the camera is intersected with the front rectangle of every tile, by hand. Balls: a hand-written ray-to-point distance test, returning (word, floor). Attention lines: their sample points are projected to the screen and the click is tested against the polyline. | `src/lab/tiles.js`, `src/interact/picker.js`, `src/lab/towerView.js` |
| Animation and interpolation | Eased floor travel, quaternion slerp for camera flights, eased field of view. The ride is a small timeline of floors and captions. | `src/lab/towerView.js`, `src/interact/cameraRig.js` |
| Instancing and performance | All tiles are one instanced draw call, all balls another, all floors another. Geometry is rebuilt only when something changes. 60 fps with two rows. | `src/lab/tower.js`, `src/lab/tiles.js` |
| Text and overlays in 3D | Labels, the answer card and the meters are placed by projecting a 3D point to the screen every frame. Labels are sized in world units, so they grow and shrink like objects in the scene. | `src/scene/labels.js`, `src/lab/card.js`, `src/lab/meters.js` |
| Post-processing | Bloom through `EffectComposer`. | `src/core/renderer.js` |

The concept map adds: a point cloud with hand-written size attenuation, one "morph" mechanism for all layout changes, lit planets, a texture atlas on camera-facing quads, a procedural skybox, pulses that travel along tubes in a shader, and fly mode. See `src/scene/` and `src/shaders/`.

## What we checked

`pipeline/check_llm.py` stops with an error if any of these is false:

- State 0 is exactly the embedding lookup. There are 29 states per word.
- Every attention row sums to 1 and never looks at a later word. The average over heads is still a distribution.
- The guess read at the top floor equals the model's real output (largest difference 4e-5).
- The same word is identical at floor 0 in any sentence. Identical beginnings give identical states on every floor.
- "Change" equals 1 − cosine of the two states, recomputed a second way. The brightness scale is the largest change on floors 2 to 28 among words other than the first. On floor 1 every word changes more than that, which is why floor 1 is drawn at full. The first word hardly changes on floors 4 to 26.
- The floor where the answer appears is where the guesses say it is ("Tokyo" from floor 24).
- What the answer card shows: guesses in falling order, never more than 100% together, and on the top floor exactly the model's own top three.
- For every word after the first, on every floor, some word other than the first gets attention (the smallest such share is 1.5%). So there is always something for the amber scale to be relative to.
- The "how alike" number stored in the file equals the one worked out again from two fresh runs, on every floor (largest gap 1.5e-5). For "bank": 100% at floor 0, 53% at floor 9, 80% at the top.
- The example list: two examples have a button, all six still have their file, and the two-row example is the river sentence and one money sentence.
- The model has 16 heads of width 128, so 2,048 numbers before they are mapped back to 1,024, with no bias. These sizes are read from the loaded model, not assumed.
- The attention output is exactly the sum of the 16 heads' parts. Removing a head removes exactly its part and nothing else. Floors below it are identical bit for bit.

Browser tests in `tools/tests/` drive a real Chrome with real mouse, wheel and keyboard events: **208 checks** pass (116 for the tower, 32 for the first look and the links, 6 for the first ten seconds, 28 for the Space view, 26 for the concept map), at 60 frames per second on an Apple M4 Max.

- `e2e_ten_seconds.mjs` opens the page and touches nothing. Within 10 seconds the page must show the question, the sentence and the model's final guess. On this machine it takes about 6.6 seconds.
- The tower tests also pass against a plain static server with no model running (111 checks; the ones that need the model are replaced by checks that the page says so): `BASE=http://127.0.0.1:8765 node e2e_tower.mjs` after `python3 tools/serve.py --port 8765`.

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

Retake a report figure: `node shot.mjs "?trace=capital" ../../report/figures/tower.png 4800`. The four tower figures were taken from `?trace=capital`, `?trace=capital&floor=24`, `?trace=bank&floor=9` and `?trace=capital&cut=1-4&floor=28`.

## Limits

- The tower shows one small model on short sentences (at most 24 word pieces each, at most 4 sentences), and two sentences at a time.
- Without the local server you can only see what was recorded.
- Tested in Chrome on a laptop. Phones are not a target.
- In the concept map, a 3D picture of 512 dimensions is only an approximation. The Honesty view shows where it is wrong.
- The report (`report/report.tex`) has not been compiled on this machine.

## Team and AI use

- **Who did what:** _to be written by the team._
- **Use of AI tools:** _to be written by the team._ Which files were written with AI assistance is listed in [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Credits

Libraries, models, every image, references and the use of AI tools: [`ATTRIBUTION.md`](ATTRIBUTION.md). Code licence: MIT ([`LICENSE`](LICENSE)). Presenter notes in plain language: [`docs/NOTES.md`](docs/NOTES.md). The original proposal page is kept in [`proposal/`](proposal/).
