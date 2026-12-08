# Attribution

Everything in NeuroScape that we did not make ourselves, and how AI tools were used.

## Libraries

| Library | Version | Licence | Used for |
|---|---|---|---|
| [three.js](https://threejs.org) | 0.180.0 | MIT | WebGL rendering, maths types, `OrbitControls`, `EffectComposer`, `RenderPass`, `UnrealBloomPass`, `OutputPass` |
| [transformers.js](https://github.com/huggingface/transformers.js) (`@huggingface/transformers`) | 4.3.2 | Apache-2.0 | Running the CLIP text model in the browser for typed phrases (ONNX Runtime Web) |
| [stats.js](https://github.com/mrdoob/stats.js) | 0.17.0 | MIT | Frame-rate meter, only with `?debug` |
| [puppeteer-core](https://pptr.dev) | 25.x | Apache-2.0 | Browser tests in `tools/tests/` only |
| [PyTorch](https://pytorch.org) | 2.x | BSD-3-Clause | Offline inference; LLM Lab forward passes |
| [FastAPI](https://fastapi.tiangolo.com) and [Uvicorn](https://www.uvicorn.org) | 0.1xx / 0.5x | MIT / BSD-3-Clause | Optional local server for live LLM traces |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | 4.x | Apache-2.0 | Loading CLIP offline |
| [sentence-transformers](https://www.sbert.net) | 5.x | Apache-2.0 | MiniLM baseline in `pipeline/spike.py` only |
| [scikit-learn](https://scikit-learn.org) | 1.x | BSD-3-Clause | PCA, nearest neighbours (offline) |
| [umap-learn](https://umap-learn.readthedocs.io) | 0.6 | BSD-3-Clause | The UMAP layout of the map behind the board |
| [SciPy](https://scipy.org) | 1.x | BSD-3-Clause | Orthogonal Procrustes alignment |
| [NumPy](https://numpy.org), [Pillow](https://python-pillow.org), [Requests](https://requests.readthedocs.io) | | BSD / HPND / Apache-2.0 | Arrays, image handling, HTTP |

Browser libraries are loaded from the jsDelivr CDN at pinned versions; nothing is vendored into this repository.

## Model

- **CLIP ViT-B/32** by OpenAI ([paper](https://arxiv.org/abs/2103.00020), [code and weights](https://github.com/openai/CLIP), MIT). Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021.
- Offline pipeline: `openai/clip-vit-base-patch32` from the Hugging Face Hub.
- In the browser (only for a phrase that a visitor types): the text half of the ONNX export [`Xenova/clip-vit-base-patch32`](https://huggingface.co/Xenova/clip-vit-base-patch32) of the same weights.
- `all-MiniLM-L6-v2` (Apache-2.0) is used only as a comparison baseline in the spike script. It is not shipped.

- **Qwen3-0.6B-Base** by Alibaba Cloud's Qwen team ([model card](https://huggingface.co/Qwen/Qwen3-0.6B-Base), Apache-2.0) is the language model in the LLM Lab. It is run unmodified with PyTorch; the recorded traces in `data/llm/` are its activations on our example sentences.

No model was trained or fine-tuned for this project.

## Images

All photographs in `data/atlas_0.webp` and `data/images/` are **CC0 1.0** works from [Wikimedia Commons](https://commons.wikimedia.org), found through its search API restricted to files whose structured data declares the CC0 licence (`pipeline/fetch_images.py`). CC0 does not require attribution; we record it anyway. The title, author and source page of every image are in [`data/credits.json`](data/credits.json), and the app shows them when you point at a photo in the row under the board.

A phrase that a visitor types is turned into a vector in their own browser. It is never uploaded and never stored.

## Concept lists

The roughly 2,200 words and phrases in `pipeline/concepts/*.txt` were written by an AI assistant (Claude). They are a curated vocabulary, not a sample of any existing dataset.

## Techniques and references

- UMAP: McInnes, Healy and Melville, *UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction*, 2018.
- Per-modality mean centring to reduce the gap between image and text embeddings follows the observation in Liang et al., *Mind the Gap: Understanding the Modality Gap in Multi-modal Contrastive Representation Learning*, NeurIPS 2022.
- The GLSL hash functions in `src/shaders/noise.glsl.js` follow Dave Hoskins' "hash without sine" (MIT).
- Blinn-Phong shading, parallel-transport frames for tube geometry and quaternion slerp are standard techniques covered in CS460 and in Gortler, *Foundations of 3D Computer Graphics*.
- The logit lens is due to nostalgebraist, *Interpreting GPT: the logit lens* (2020). Attention heads that copy from an earlier occurrence of a pattern ("induction heads") are described in Elhage et al., *A Mathematical Framework for Transformer Circuits* (2021) and Olsson et al., *In-context Learning and Induction Heads* (2022).
- The idea of a "trust" score for a projection is related to the trustworthiness measure of Venna and Kaski (2001); ours is the simpler neighbourhood-overlap form. The pipeline still measures it (it is why the 3D map is only a backdrop); the page no longer draws it.

## Use of AI tools

- The original project proposal (`proposal/index.html`) and the first feature outline were drafted with ChatGPT.
- The implementation plan and the code in this repository, the concept lists, and the first drafts of the README, this file and the report were written by Claude Code (Anthropic) at the team's direction. The automated checks described in the README were run by Claude Code in headless Chrome.
- This covers every code file. The files do not carry a separate notice each; this section is the one place where it is stated:
  - `index.html` and `css/style.css`
  - everything in `src/` (JavaScript and the GLSL shaders in `src/shaders/`)
  - everything in `pipeline/` (Python)
  - everything in `tools/` (the local server, the browser tests, the parity page)
- A later pass that simplified the code so that it is easier to read, without changing what it does, was also done with Claude Code.
- The CLIP model itself is the subject of the visualisation; it is used as published.

> **For the team, before submitting:** this section is an academic statement and must describe what actually happened. Add what each of you did (design decisions, review, testing on your own machines, changes you made by hand), and delete this note.

## Course

Built for CS460 Computer Graphics at UMass Boston (Prof. Daniel Haehn), Fall 2026. Course material: <https://cs460.org>.
