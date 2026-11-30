# NeuroScape

**An explorable universe inside an AI.** CS460 Computer Graphics final project, UMass Boston, Fall 2026.

NeuroScape turns the embedding space of a pretrained AI model (OpenAI CLIP) into a 3D universe in the browser: 2,226 concepts and 612 photographs. Every star is a word or phrase, every picture is a photograph, and things the model considers related sit close together. You can fly through it, select a concept to light up its true neighbours, blend two concepts and ride the path between them, watch meaning form across the model's layers, and add your own words and images, which the model places live in your browser.

The **LLM Lab** goes inside a second model, a small Qwen causal language model: step through its 28 layers and watch real token states move in one fixed projection, follow a token's trajectory, compare the same word in different sentences, inspect any attention head, and read the logit lens to see when a prediction forms.

> Live site: _add the GitHub Pages link here once the repository is published_
> Team: _add names here_

## Run it

It is a static site with no build step. Modules, `fetch` and workers need http, so serve the folder:

```sh
python3 -m http.server 8000
# then open http://localhost:8000
```

To also trace **your own sentences** through the language model, use the small Python server instead. It serves the same site and adds live tracing (needs [uv](https://docs.astral.sh/uv/); the first run downloads the 1.2 GB model):

```sh
cd pipeline && uv run python llm_server.py
# then open http://127.0.0.1:8000 and choose LLM Lab
```

Without that server the LLM Lab still works, with six recorded runs of the model.

It needs WebGL 2 and module workers. It has been tested in Chrome only; other current browsers should work but have not been checked. Semantic search, adding concepts and adding images download the CLIP model once (about 127 MB for text, 176 MB more for images) and then run offline from the browser cache. Add `?lite` to the address for smaller, less exact weights. Everything else works without the model.

## What you can do

| | |
|---|---|
| **Explore** | Drag to orbit, scroll to zoom, click a star to select it, double-click to travel. The selection becomes a sun; its nearest concepts become lit planets joined by pulsing arcs whose thickness follows cosine similarity. |
| **Fly** | Press `F`, then `W A S D`, `Q`/`E`, drag to look, `Shift` to boost. Concepts near the camera are promoted from points to lit spheres. |
| **Search** | Type any label, or press Enter on any phrase to embed it with CLIP in the browser and see where it belongs. |
| **Grow** | "Add to the universe" on a searched phrase, or drop an image anywhere on the page. New items are placed among their nearest neighbours and remembered in this browser. |
| **Fusion** | Choose two concepts, drag the slider to blend them (`slerp` in 512 dimensions) and press "Ride the path". |
| **Layers** | Scrub through the 12 layers of CLIP's text encoder and watch clusters form. |
| **Lens** | Type two ideas (for example *nature* and *technology*) and the universe re-sorts along that direction. |
| **LLM Lab** | Real activations of Qwen3-0.6B-Base. Drag the layer slider (or `←` `→`), click a token to see its trajectory, its twins in other sentences, its nearest tokens and the logit lens; turn on attention and pick a head (`↑` `↓`); open the logit-lens table. Double-click a token to zoom to its sentence. |
| **Honesty** | Press `H`. Stars are coloured by how many of their true neighbours the 3D map kept. Switch UMAP to PCA and watch it turn red. |
| **Tour** | A one-minute guided flight through all of the above. |

Keyboard: `F` fly, `R` reset camera, `H` honesty, `B` bloom, `/` search, `?` help, `Esc` clear.

A URL can open the app in a given state: `?select=dog`, `?fusion=doctor,robot&alpha=0.5`, `?fusion=dog,wolf&ride`, `?mode=layers&layer=4`, `?layout=pca&honesty=1`, `?lens=nature,technology`, `?q=underwater research laboratory`, `?cat=animals`, `?tour=1`, `?nointro=1`, `?debug=1` (frame-rate meter), and for the lab `?mode=llm&trace=capital&layer=24&table=1` or `?mode=llm&trace=repeat&layer=4&attn=1&head=11` (also `token=`, `view=raw`, `paths=all`, `play=1`).

## How it works

```
OFFLINE (Python, run once)                    BROWSER (static site)
concept lists + CC0 images                    index.html + ES modules + import map
  -> CLIP ViT-B/32 embeddings (512-d)           src/data/     loads typed arrays
  -> per-modality centring                      src/scene/    Three.js scene + GLSL shaders
  -> PCA / UMAP / per-layer layouts             src/interact/ picking, camera, tour
  -> true neighbours, trust scores, atlas       src/ai/       CLIP in a Web Worker
  -> data/*.json, *.f32, *.u16, *.webp          src/ui/       panels and controls
Qwen3-0.6B-Base forward passes (PyTorch)        src/lab/      LLM Lab: token scene, panels
  -> data/llm/*.nst (recorded traces)
  -> llm_server.py (optional, live traces)
```

The site needs no server; the optional local one only adds live tracing in the LLM Lab. Similarity is always computed in the full 512 dimensions in JavaScript (a brute-force pass over about 3,000 vectors takes a millisecond or two); 3D positions are only ever used for drawing.

Two mechanisms carry most of the app:

1. **Morph.** Every item has two position attributes, `a` and `b`, and the vertex shaders draw `mix(a, b, uMix)`. The big-bang intro, the UMAP/PCA switch, the layer slider and the lens are all the same thing with different targets (`src/scene/universe.js`).
2. **Placement of unseen vectors.** A vector that was never part of a layout is placed from where its nearest text concepts sit: a similarity-weighted average, anchored beside the best match for new stars (`place()` in `src/data/embeddings.js`). New concepts, uploaded images, search probes and every sample along a fusion path use this idea.

### LLM Lab

**Model.** [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) (Apache-2.0): 28 layers, 16 heads, hidden size 1,024, run with PyTorch and Hugging Face Transformers in float32. The model id is a parameter (`--model`) of every script.

> **Why not the Qwen 3.8 27B already on this machine?** Ollama stores it as 4-bit quantised MLX tensors (`nvfp4`), which PyTorch and Transformers cannot load; at full precision its weights are about 54 GB, more than this machine's 48 GB of memory; and 48 of its 64 layers use a linear state-space mixer that has no attention weights to show. A small standard transformer from the same family shows every requested feature in every layer.

**What is recorded** (`pipeline/llm_trace.py`), for a handful of sentences:

- the input embeddings and the residual-stream state after every layer (29 states per token). Transformers reports the last state *after* the final norm; a hook captures it before, so all 29 are comparable;
- attention weights for all 28 x 16 heads;
- the logit lens: the model's own read-out (final norm, then unembedding) applied to every layer, keeping the top five next tokens and the probability of the token that really follows;
- cosine similarity between all tokens at every layer, computed in the 1,024-dimensional space.

**One projection for everything.** A single 3 x 1,024 matrix (the top principal directions of all layers stacked, each layer first centred and scaled so that no layer dominates) places every token at every layer and in every sentence. The axes never rotate between layers. Two views use that same matrix: *layer-normalised* (each layer centred and scaled as a whole) and *raw* (no per-layer adjustment, so the drift and growth of the residual stream is visible). The share of variance the three axes explain is printed in the lab (24 to 54% for the six examples). Positions between whole layers are linear interpolation for animation only, and the lab says so.

**Checked, not assumed** (`pipeline/check_llm.py` and the browser test): state 0 equals the embedding lookup; attention rows sum to 1 and never look ahead; the lens at the last layer reproduces the model's logits (max difference 4e-5); the same token id is identical at layer 0 in any sentence; identical prefixes give identical states at every layer.

**What it shows.** In "river bank" versus two money "bank"s, the money senses never fall below cosine 0.87 at any layer, while the river sense falls to 0.53 at layer 9 and recovers to about 0.8 by the last layer. "The capital of Japan is" only becomes "Tokyo" at layer 24 of 28. In a repeated colour list, layer 4 head 11 puts 71% of its attention on the token that followed the previous occurrence. From layer 3 to layer 27 the first token of every sentence has a norm of about 6,500 to 7,000 (other tokens: about 15 at layer 3 rising to 590 at layer 27; at the last layer the first token is ordinary again), so it is left out of the axis fit and drawn at the edge while off-scale. These figures are asserted over all layers in `build_llm.py`, so the example notes cannot drift from the data.

Trace files (`data/llm/*.nst`) are a small container: a JSON header followed by typed arrays (positions, cosines as int16, attention as uint8, lens probabilities).

### Data files (`data/`, written by `pipeline/build.py`)

| File | Contents |
|---|---|
| `universe.json` | model ids, prompt templates, categories, labels, per-item category, atlas layout, layer purity, measured stats |
| `embeddings.f32` | N x 512 float32, unit length, per-modality mean removed |
| `means.f32` | text mean and image mean (2 x 512), applied to live queries in the browser |
| `layout_umap.f32`, `layout_pca.f32` | N x 3 positions, same scale, UMAP Procrustes-aligned to PCA |
| `layers.f32` | 13 x N_text x 3: one layout per text-encoder layer, each aligned to the next |
| `knn.u16` | N x 16 true nearest neighbours in 512-d |
| `trust_umap.f32`, `trust_pca.f32` | per item: share of its 16 true neighbours that are also its 16 nearest in the layout |
| `atlas_0.webp`, `images/*.webp` | texture atlas of 128 px tiles, and 384 px previews |
| `credits.json` | title, author, licence and source page of every image |

## Where the computer graphics is

| CS460 topic | In NeuroScape | File |
|---|---|---|
| 3D transformations | instance matrices composed from translation, quaternion rotation and scale; Procrustes-aligned layouts | `src/scene/planets.js`, `pipeline/build.py` |
| Camera and projection | orbit / fly / animated travel rig; perspective size attenuation written by hand in the point shader; labels placed by projecting to NDC | `src/interact/cameraRig.js`, `src/shaders/point.glsl.js`, `src/scene/labels.js` |
| Lighting and materials | hand-written ambient + Lambert + Blinn-Phong + Fresnel rim, lit by a point light at the selection; emissive sun with limb darkening | `src/shaders/planet.glsl.js` |
| Texture mapping | image atlas with per-instance UV rectangles on camera-facing quads; canvas-backed atlas for uploads; procedural skybox | `src/scene/imageCloud.js`, `src/shaders/image.glsl.js`, `src/shaders/env.glsl.js` |
| Custom shaders (GLSL) | points, billboards, planets, sun, energy flow along tubes, nebulae, skybox, shockwave | `src/shaders/` |
| Geometry manipulation | tubes built vertex by vertex with parallel-transport frames, rewritten every frame while the layout morphs; growing buffers for new items | `src/scene/tube.js`, `src/scene/connections.js`, `src/scene/fusionPath.js` |
| Raycasting and picking | ray from the camera, hand-written ray-to-point distance test with a pixel tolerance converted to world units | `src/interact/picker.js` |
| Animation and interpolation | attribute morphing, quaternion slerp for the camera, vector slerp for fusion, Bezier and Catmull-Rom paths, eased uniforms | `src/scene/universe.js`, `src/interact/cameraRig.js`, `src/scene/fusionPath.js` |
| Level of detail | points far away, lit spheres near the camera or the selection | `src/scene/planets.js` |
| Animated data-driven geometry | token trajectories as tubes with straight segments between real layer positions and a marker at the current layer; attention as arcs whose thickness is the attention weight; spheres sized to stay constant on screen | `src/lab/tokenScene.js` |
| Post-processing | bloom through `EffectComposer` | `src/core/renderer.js` |

## What we measured

Full details and the decisions they led to are in [`pipeline/SPIKE.md`](pipeline/SPIKE.md).

- With a three-template prompt ensemble and mean-centring, CLIP's text clusters are as clean as a dedicated sentence model (10-NN category purity 0.61 against 0.60 for MiniLM).
- Raw CLIP keeps text and images on two separate islands (no image had a text neighbour). Centring each modality lets them be compared: an image's own label is its nearest concept for 78% of the 612 images and within the top five for 96% (74% and 96% before centring).
- UMAP keeps 29% of each item's 16 true neighbours; PCA keeps 7%. The Honesty view shows this directly.
- Half-precision weights in the browser reproduce the offline text vectors exactly (cosine 1.000; 0.99 for images, where resizing differs). The 8-bit weights reach only 0.93 in the browser, so they are opt-in.
- The end-of-text token goes from knowing only phrase length at layer 0 (purity 0.08) to structured by layer 9 (0.65).
- LLM Lab: all extraction invariants hold, and 24 browser checks pass (slider blending, picking, trajectories, attention sums and causality, logit lens, live tracing through the server), again at 60 fps.
- Automated test in headless Chrome (drivers in `tools/tests/`): 25 interaction checks pass (real mouse and keyboard events), the JavaScript similarity code reproduces the pipeline's stored neighbours, picking returns the intended item for 391 of 406 probes (the other 15 hit an item in front of it, none miss), and the scene holds 60 fps at device pixel ratio 2 on an Apple M4 Max.

## Rebuilding the data

Requires [uv](https://docs.astral.sh/uv/). The first run downloads the CLIP weights (about 600 MB).

```sh
cd pipeline
uv sync
uv run python spike.py          # optional: the day-1 measurements
uv run python fetch_images.py   # CC0 images from Wikimedia Commons, filtered by CLIP (slow, polite)
uv run python build.py          # embeddings, layouts, layers, neighbours, atlas -> ../data
uv run python validate.py       # checks ../data against the contract

uv run python check_llm.py      # LLM Lab: invariants and measurements (downloads Qwen3-0.6B-Base, 1.2 GB)
uv run python build_llm.py      # LLM Lab: recorded example traces -> ../data/llm
uv run python llm_server.py     # the site plus live tracing, on http://127.0.0.1:8000
```

Then open `tools/parity.html` through the local server to confirm the browser model agrees with the pipeline.

Browser tests (they drive an installed Chrome with real mouse and keyboard events; start `llm_server.py` first):

```sh
cd tools/tests && npm install && npm test
```

To change the vocabulary, edit `pipeline/concepts/*.txt` (one concept per line) and rebuild.

## Limits, stated plainly

- A 3D layout of 512 dimensions is an approximation. Distances on screen are suggestive, not exact; the panel and the Honesty view show the real neighbours.
- The vocabulary is a curated list, not a sample of the model's knowledge. Categories and colours are ours, not CLIP's.
- Fusion retrieves the nearest existing concepts to a blended vector. It does not generate new concepts, and for some pairs the result follows spelling more than meaning.
- Pictures exist for about 200 concrete concepts. A concept with no close picture shows none.
- The first semantic search needs a large download. Phones are not a target.
- LLM Lab: the three axes carry between a quarter and a half of the variance, so the picture is a partial view; similarities in the panel are the reliable numbers. Each trace gets its own axes, so positions are comparable within a trace, not between traces. The logit lens reads layers the model was never trained to be read at, so early rows are rough. The model is small (0.6B); a larger one may behave differently.
- The older CLIP "Layers" mode fits a separate UMAP for each layer (aligned afterwards), so its axes are not fixed across layers the way the LLM Lab's are.
- Not built: WebXR (no headset to test with) and analogy arithmetic. Both were stretch goals.

## Credits

Libraries, the model, every image, references and how AI tools were used: [`ATTRIBUTION.md`](ATTRIBUTION.md). Code licence: MIT ([`LICENSE`](LICENSE)). The original proposal page is kept in [`proposal/`](proposal/).
