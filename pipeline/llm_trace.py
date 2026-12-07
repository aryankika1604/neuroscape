"""Activation extraction for the NeuroScape LLM Lab.

Runs a small causal language model (default: Qwen3-0.6B-Base) with PyTorch and
Hugging Face Transformers and records, for one or more sentences:

  * the input embeddings and the hidden state after every transformer layer
  * the attention weights of every layer and head
  * a logit-lens reading (final norm + unembedding applied to every layer)
  * cosine similarities between tokens in the original hidden dimension
  * how much every token's state changed from one layer to the next ("change")
  * 3D positions from ONE projection matrix shared by all layers and sentences

It can also repeat a forward pass with ONE attention head switched off at one layer
(an "intervention"), and pack the changed run next to the original one.

Nothing here is simulated: every number written comes from a forward pass.

Used by build_llm.py (static example traces) and llm_server.py (live prompts).
Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np
import torch

from common import device

DEFAULT_MODEL = "Qwen/Qwen3-0.6B-Base"
MAX_SENTENCES = 4
MAX_TOKENS = 24          # per sentence
TOPK = 5                 # logit-lens candidates kept per layer and position
RADIUS = 60.0            # display radius (90th percentile over all layers), world units


@dataclass
class LLM:
    model_id: str
    tok: object
    model: object
    n_layers: int
    n_heads: int
    dim: int


def load_llm(model_id: str = DEFAULT_MODEL) -> LLM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    # "eager" attention is required to get attention weights back; float32 keeps the
    # recorded activations free of half-precision rounding.
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, attn_implementation="eager"
    ).eval().to(device())
    cfg = model.config
    return LLM(model_id, tok, model, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size)


def final_norm(llm: LLM):
    """The normalisation applied before the unembedding (model-specific attribute name)."""
    base = llm.model.model if hasattr(llm.model, "model") else llm.model.transformer
    return base.norm if hasattr(base, "norm") else base.ln_f


def decoder_layers(llm: LLM):
    """The model's transformer blocks, in order."""
    base = llm.model.model if hasattr(llm.model, "model") else llm.model.transformer
    return base.layers if hasattr(base, "layers") else base.h


def head_slice(llm: LLM, layer: int, head: int):
    """Where one attention head writes: (the block's output projection, the slice of its input
    that belongs to the head).

    The sizes are read from the loaded model, not assumed: in Qwen3-0.6B a head is 128 wide
    and the 16 heads together are 2,048 wide, twice the hidden size, before `o_proj` maps them
    back to 1,024. The projection has no bias, so the attention output is exactly the sum of
    the 16 heads' contributions and removing one head removes exactly its share.
    """
    if not 1 <= layer <= llm.n_layers:
        raise ValueError(f"layer must be 1..{llm.n_layers}")
    attn = decoder_layers(llm)[layer - 1].self_attn
    head_dim = int(attn.head_dim)
    n_heads = attn.o_proj.in_features // head_dim
    if attn.o_proj.in_features != n_heads * head_dim:
        raise RuntimeError("the attention output is not a whole number of heads wide")
    if not 0 <= head < n_heads:
        raise ValueError(f"head must be 0..{n_heads - 1}")
    return attn.o_proj, slice(head * head_dim, (head + 1) * head_dim)


@torch.no_grad()
def next_token_probs(llm: LLM, ids: torch.Tensor, ablate: tuple[int, int] | None = None) -> torch.Tensor:
    """Only the model's final next-token distribution (used to scan many interventions quickly)."""
    handle = None
    if ablate is not None:
        proj, cols = head_slice(llm, *ablate)
        handle = proj.register_forward_pre_hook(lambda _m, inp: (_without(inp[0], cols),))
    try:
        return torch.softmax(llm.model(input_ids=ids).logits[0, -1].float(), -1)
    finally:
        if handle:
            handle.remove()


def _without(x: torch.Tensor, cols: slice) -> torch.Tensor:
    x = x.clone()
    x[..., cols] = 0
    return x


@torch.no_grad()
def run_sentence(llm: LLM, text: str, ablate: tuple[int, int] | None = None) -> dict:
    """One forward pass. Returns numpy arrays for a single sentence of T tokens.

    ablate = (layer, head): switch that attention head off at that layer (layer 1..L, head
    0-based). Its attention pattern is still computed and returned, but what it writes into
    the residual stream is set to zero; every later layer then runs on the changed state.

    hidden   [L+1, T, D]  hidden[0] is the input embedding, hidden[l] the state after layer l
    attn     [L, H, T, T] attn[l, h, i, j] = how much position i attends to position j
    lens_p   [L+1, T, K]  logit-lens probabilities of the top-K next tokens
    lens_id  [L+1, T, K]  their token ids
    next_p   [L+1, T]     logit-lens probability of the token that actually follows (0 for the last)
    """
    enc = llm.tok(text, return_tensors="pt", add_special_tokens=False)
    truncated = enc["input_ids"].shape[1] > MAX_TOKENS
    ids = enc["input_ids"][:, :MAX_TOKENS].to(device())
    if ids.shape[1] == 0:
        raise ValueError("empty sentence")
    # Transformers returns hidden_states[-1] AFTER the final norm for this model family, which
    # is not comparable with the other layers and would be normalised twice by the logit lens.
    # A hook on the final norm captures its input, i.e. the true output of the last block.
    norm = final_norm(llm)
    captured = {}
    handles = [norm.register_forward_hook(lambda _m, inp, _out: captured.__setitem__("pre", inp[0].detach()))]
    if ablate is not None:
        proj, cols = head_slice(llm, *ablate)
        handles.append(proj.register_forward_pre_hook(lambda _m, inp: (_without(inp[0], cols),)))
    try:
        out = llm.model(input_ids=ids, output_hidden_states=True, output_attentions=True)
    finally:
        for h in handles:
            h.remove()

    hs = torch.stack(out.hidden_states)[:, 0].clone()      # [L+1, T, D]
    hs[-1] = captured["pre"][0]                            # residual stream after the last block
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("the model returned no attention weights (needs attn_implementation='eager')")
    attn = torch.stack(out.attentions)[:, 0]              # [L, H, T, T]

    # Logit lens: the model's own read-out (final norm, then unembedding) applied to every
    # layer. At the last layer this reproduces the model's real output (asserted in check_llm.py).
    logits = llm.model.lm_head(norm(hs))                   # [L+1, T, V]
    probs = torch.softmax(logits.float(), dim=-1)
    top_p, top_i = probs.topk(TOPK, dim=-1)
    nxt = torch.zeros(hs.shape[0], ids.shape[1], device=hs.device)
    if ids.shape[1] > 1:
        nxt[:, :-1] = probs[:, :-1].gather(-1, ids[0, 1:].expand(hs.shape[0], -1).unsqueeze(-1)).squeeze(-1)

    return {
        "ids": ids[0].cpu().numpy(),
        "truncated": truncated,
        "kept_text": llm.tok.decode(ids[0].tolist()),
        "tokens": [llm.tok.decode([i]) for i in ids[0].tolist()],
        "hidden": hs.float().cpu().numpy(),
        "attn": attn.float().cpu().numpy(),
        "lens_p": top_p.cpu().numpy(),
        "lens_id": top_i.cpu().numpy(),
        "next_p": nxt.cpu().numpy(),
        "model_logits": out.logits[0].float().cpu().numpy(),
        "reported_last": out.hidden_states[-1][0].float().cpu().numpy(),   # as returned (post-norm)
        "lens_last_logits": logits[-1].float().cpu().numpy(),
    }


def shared_projection(hidden: np.ndarray, fit_mask: np.ndarray):
    """Positions for every layer from ONE 3-D basis.

    hidden   [L+1, N, D] states of all N tokens (all sentences) at every layer
    fit_mask [N] bool    tokens used to fit the basis (first-position tokens are left out:
                         their norm is an extreme outlier and would otherwise define the axes)

    The basis W (3 x D) is the top principal directions of the *layer-normalised* states of
    all layers stacked together: each layer has its own mean removed and is divided by its
    own RMS norm before the fit, so that every layer contributes equally and the axes are
    not simply "which layer is this". The same W is then applied to every layer in two ways:

      centred  W (h - mean_l) / rms_l    a rigid shift and uniform scale per layer; the axes
                                         never rotate between layers
      raw      W (h - mean_all)          no per-layer adjustment at all: shows the real drift
                                         and growth of the residual stream

    Both are returned so the viewer can switch; all layers of a mode share one display scale.
    """
    Lp, N, D = hidden.shape
    mean_l = hidden[:, fit_mask].mean(1, keepdims=True)                       # [L+1, 1, D]
    centred = hidden - mean_l
    rms_l = np.sqrt((centred[:, fit_mask] ** 2).sum(-1).mean(1))[:, None, None] + 1e-8
    normed = centred / rms_l

    X = normed[:, fit_mask].reshape(-1, D).astype(np.float64)
    # PCA through the Gram matrix would also work; SVD on (L+1)*N x D is small enough.
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    W = vt[:3]                                                                # [3, D]
    explained = (s[:3] ** 2) / (s ** 2).sum()

    # float64, and Apple's Accelerate BLAS raises spurious floating-point warnings on matmul
    with np.errstate(all="ignore"):
        pos_c = normed.astype(np.float64) @ W.T
        pos_r = (hidden - hidden[:, fit_mask].mean((0, 1), keepdims=True)).astype(np.float64) @ W.T
    assert np.isfinite(pos_c).all() and np.isfinite(pos_r).all()

    def scale(p):
        r = np.percentile(np.linalg.norm(p[:, fit_mask], axis=-1), 90)
        return (p * (RADIUS / max(r, 1e-8))).astype(np.float32)

    return scale(pos_c), scale(pos_r), explained.astype(np.float32)


def cosine_matrices(hidden: np.ndarray, fit_mask: np.ndarray):
    """Token-to-token cosine similarity at every layer, in the full hidden dimension.

    raw      cosine of the hidden states as they are
    centred  cosine after removing the layer's mean state (hidden states share a large common
             component, so raw cosines are all high; the centred version shows the differences)
    """
    def cos(x):
        x = x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)
        return np.einsum("lid,ljd->lij", x, x)

    mean_l = hidden[:, fit_mask].mean(1, keepdims=True)
    return cos(hidden), cos(hidden - mean_l)


def change_matrix(hidden: np.ndarray) -> np.ndarray:
    """How much every token's state changed from the layer below, in the full hidden dimension.

    hidden [L+1, N, D]  ->  change [L, N], change[l - 1, i] = 1 - cosine(state[l, i], state[l - 1, i])

    0 means the direction did not move at all, 1 means the new state is at right angles to the
    old one. It measures the change of direction only; growth in length is in `norms`.
    """
    h = hidden.astype(np.float64)
    unit = h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-12)
    with np.errstate(all="ignore"):
        cos = (unit[1:] * unit[:-1]).sum(-1)
    return (1.0 - cos).astype(np.float32)


def change_degrees(change: np.ndarray) -> np.ndarray:
    """The same quantity as an angle: arccos(1 - change), in degrees."""
    return np.degrees(np.arccos(np.clip(1.0 - change.astype(np.float64), -1.0, 1.0)))


FROZEN_DEG = 1.0         # a state that turns less than this in a layer is called "still"


def change_summary(change: np.ndarray, first: np.ndarray) -> dict:
    """The one scale the viewer uses for `change`, and what the first token does.

    Measured on the recorded examples (see check_llm.py): from layer 0 to layer 1 every token
    turns by roughly 80 to 90 degrees; after that a typical step is about 20 degrees and the
    largest about 50. Shown as an angle, both ranges are readable on ONE linear scale with no
    clipping, so the scale is simply 0 to the largest angle in the trace (rounded up).

    The first token of a sentence is a known outlier: its length explodes after a few layers
    and it then stops turning almost completely. It is recorded as it is, but it is left out
    when the scale is chosen, and the layers where it is still are reported so the viewer can
    say so.
    """
    deg = change_degrees(change)                                              # [L, N]
    rest = deg[:, ~first] if (~first).any() else deg
    still = (deg[:, first].max(1) < FROZEN_DEG) if first.any() else np.zeros(len(deg), bool)
    best, run = None, None
    for k, flag in enumerate(list(still) + [False]):                          # longest run of still layers
        if flag and run is None:
            run = k
        if not flag and run is not None:
            if best is None or k - run > best[1] - best[0] + 1:
                best = (run, k - 1)
            run = None
    return {
        "scaleDeg": float(np.ceil(rest.max())),
        "medianDeg": round(float(np.median(rest)), 1),
        "floor1Deg": [round(float(rest[0].min()), 1), round(float(rest[0].max()), 1)],
        "laterMaxDeg": round(float(rest[1:].max()), 1) if len(rest) > 1 else 0.0,
        "scaleExcludesFirst": bool(first.any() and (~first).any()),
        # layers (1-based, inclusive) where every first token turns by less than FROZEN_DEG
        "firstStill": [int(best[0]) + 1, int(best[1]) + 1] if best else None,
        "stillDeg": FROZEN_DEG,
    }


def answer_floor(top_ids: np.ndarray) -> int:
    """The floor where the answer appears: the first layer from which the top next-word guess
    is the model's final one on every layer up to the top. `top_ids` is that guess per layer,
    [L+1]. The top layer always qualifies, so there is always such a floor."""
    top_ids = np.asarray(top_ids)
    return next(layer for layer in range(len(top_ids)) if (top_ids[layer:] == top_ids[-1]).all())


def intervene(llm: LLM, sentence: str, layer: int, head: int, title: str = "") -> bytes:
    """Switch one attention head off and pack the result next to the untouched run.

    The trace holds the SAME sentence twice: first the run with the head removed, then the
    original. The viewer draws the first as the tower and the second as its faint ghost, and
    because both are in one trace the stored cosines compare them token by token, layer by layer.
    """
    sentence = sentence.strip()
    if not sentence:
        raise ValueError("give a sentence")
    head_slice(llm, layer, head)                                             # validates layer and head
    base = run_sentence(llm, sentence)
    cut = run_sentence(llm, sentence, ablate=(layer, head))
    top = int(base["lens_id"][-1, -1, 0])
    after = torch.softmax(torch.tensor(cut["model_logits"][-1]), -1)
    info = {
        "kind": "zero-head", "layer": int(layer), "head": int(head),
        "before": {"text": llm.tok.decode([top]), "p": float(base["lens_p"][-1, -1, 0])},
        "after": {"text": llm.tok.decode([int(cut["lens_id"][-1, -1, 0])]), "p": float(cut["lens_p"][-1, -1, 0])},
        # what became of the original answer: its probability once the head is gone
        "beforeNow": float(after[top]),
    }
    return trace(llm, [sentence, sentence], title=title, runs=[cut, base], intervention=info)


def trace(llm: LLM, sentences: list[str], title: str = "", note: str = "", focus: str | None = None,
          story: list[dict] | None = None, compare: bool = False,
          runs: list[dict] | None = None, intervention: dict | None = None, question: str = "") -> bytes:
    """Run the sentences and pack everything the viewer needs into one binary container.
    `runs` may hold forward passes that were already made (one per sentence)."""
    sentences = [s.strip() for s in sentences if s.strip()][:MAX_SENTENCES]
    if not sentences:
        raise ValueError("give at least one sentence")
    if runs is None:
        runs = [run_sentence(llm, s) for s in sentences]

    hidden = np.concatenate([r["hidden"] for r in runs], axis=1)             # [L+1, N, D]
    n = hidden.shape[1]
    starts = np.cumsum([0] + [len(r["ids"]) for r in runs])
    first = np.zeros(n, bool)
    first[starts[:-1]] = True
    fit_mask = ~first if (~first).sum() >= 4 else np.ones(n, bool)

    pos_c, pos_r, explained = shared_projection(hidden, fit_mask)
    cos_raw, cos_c = cosine_matrices(hidden, fit_mask)
    norms = np.linalg.norm(hidden, axis=-1).astype(np.float32)               # [L+1, N]
    change = change_matrix(hidden)                                           # [L, N]

    # vocabulary strings needed by the logit lens, sent once
    lens_ids = np.concatenate([r["lens_id"] for r in runs], axis=1)          # [L+1, N, K]
    vocab_ids = np.unique(lens_ids)
    vocab = {int(i): llm.tok.decode([int(i)]) for i in vocab_ids}
    remap = {int(i): k for k, i in enumerate(vocab_ids)}
    lens_local = np.vectorize(remap.get)(lens_ids).astype(np.uint16)

    arrays = {
        "posCentred": pos_c, "posRaw": pos_r, "norms": norms, "change": change,
        "cosRaw": np.round(cos_raw * 32767).astype(np.int16),
        "cosCentred": np.round(cos_c * 32767).astype(np.int16),
        "lensP": np.concatenate([r["lens_p"] for r in runs], axis=1).astype(np.float32),
        "lensId": lens_local,
        "nextP": np.concatenate([r["next_p"] for r in runs], axis=1).astype(np.float32),
    }
    for k, r in enumerate(runs):
        arrays[f"attn{k}"] = np.round(r["attn"] * 255).astype(np.uint8)      # [L, H, T, T]

    meta = {
        "format": 2, "model": llm.model_id, "nLayers": llm.n_layers, "nHeads": llm.n_heads,
        "dim": llm.dim, "topK": TOPK, "radius": RADIUS, "count": int(n),
        "title": title, "note": note, "focus": focus,
        # one line shown above the tower, e.g. "What word comes next?" ("" = none)
        "question": question,
        "change": change_summary(change, first),
        # a short guided reading of the example: [{layer, sentence, pos, text, head?}]
        "story": story or [], "storyCompare": bool(compare),
        # set when sentence 0 is sentence 1 re-run with one attention head switched off
        "intervention": intervention,
        "explained": [round(float(x), 4) for x in explained],
        "fitExcludesFirst": bool(first.any() and (fit_mask != True).any()),  # noqa: E712
        "sentences": [{
            # the text the model actually saw (long sentences are cut to MAX_TOKENS tokens)
            "text": r["kept_text"], "truncated": bool(r["truncated"]),
            "start": int(starts[k]), "tokens": r["tokens"], "ids": [int(i) for i in r["ids"]],
            # the model's real next word (top layer), and the floor from which the guess read
            # off the last token is that word and stays that word
            "answer": {
                "floor": int(answer_floor(r["lens_id"][:, -1, 0])),
                "text": llm.tok.decode([int(r["lens_id"][-1, -1, 0])]), "p": float(r["lens_p"][-1, -1, 0]),
            },
        } for k, (s, r) in enumerate(zip(sentences, runs))],
        "vocab": [vocab[int(i)] for i in vocab_ids],
    }
    return pack(meta, arrays)


def pack(meta: dict, arrays: dict[str, np.ndarray]) -> bytes:
    """Container: uint32 json length, json (utf-8), zero padding to 8 bytes, then raw arrays.
    meta['arrays'][name] = {dtype, shape, offset} with offsets relative to the start of the data
    section and aligned to 8 bytes, so the browser can view them as typed arrays in place."""
    blobs, table, offset = [], {}, 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        raw = a.tobytes()
        pad = (-len(raw)) % 8
        table[name] = {"dtype": a.dtype.name, "shape": list(a.shape), "offset": offset}
        blobs.append(raw + b"\0" * pad)
        offset += len(raw) + pad
    meta = {**meta, "arrays": table}
    js = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    head = struct.pack("<I", len(js)) + js
    head += b"\0" * ((-len(head)) % 8)
    return head + b"".join(blobs)


def unpack(blob: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    """Read a container written by pack(). Used by the checks to test what the viewer will load."""
    (n,) = struct.unpack_from("<I", blob, 0)
    meta = json.loads(blob[4:4 + n].decode("utf-8"))
    start = 4 + n
    start += (-start) % 8
    arrays = {}
    for name, a in meta["arrays"].items():
        count = int(np.prod(a["shape"])) if a["shape"] else 1
        arrays[name] = np.frombuffer(blob, dtype=a["dtype"], count=count, offset=start + a["offset"]).reshape(a["shape"])
    return meta, arrays
