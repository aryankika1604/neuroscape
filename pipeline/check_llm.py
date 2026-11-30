"""Invariants the LLM Lab relies on, asserted against real forward passes, plus the
measurements that decided the viewer's defaults. Exits non-zero if an invariant fails.

Run:  uv run python check_llm.py [--model Qwen/Qwen3-0.6B-Base]

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import torch

from llm_trace import DEFAULT_MODEL, cosine_matrices, final_norm, load_llm, run_sentence, shared_projection

errors: list[str] = []


def check(cond: bool, msg: str):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        errors.append(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    llm = load_llm(args.model)
    L, H, D = llm.n_layers, llm.n_heads, llm.dim
    print(f"{llm.model_id}: {L} layers, {H} heads, hidden size {D}\n")

    a = run_sentence(llm, "The fisherman sat on the river bank")
    b = run_sentence(llm, "She deposited the money in the bank")
    T = len(a["ids"])

    print("hidden states")
    check(a["hidden"].shape == (L + 1, T, D), f"L+1 = {L + 1} states of shape [T, D]")
    with torch.no_grad():
        emb = llm.model.get_input_embeddings()(torch.tensor(a["ids"], device=llm.model.device)).float().cpu().numpy()
    check(np.allclose(a["hidden"][0], emb, atol=1e-5), "state 0 is exactly the input embedding lookup")
    with torch.no_grad():
        renorm = final_norm(llm)(torch.tensor(a["hidden"][-1], device=llm.model.device)).float().cpu().numpy()
    post = np.allclose(a["reported_last"], renorm, atol=1e-3)
    same = np.allclose(a["reported_last"], a["hidden"][-1], atol=1e-3)
    print(f"        Transformers' hidden_states[-1] is {'post-norm' if post and not same else 'pre-norm' if same else 'neither?'}"
          " (the trace stores the pre-norm state for every layer)")
    check(post or same, "the stored last state is the input of the final norm")

    print("attention")
    at = a["attn"]
    check(at.shape == (L, H, T, T), f"[L, H, T, T] = {at.shape}")
    check(np.allclose(at.sum(-1), 1, atol=1e-4), "every attention row sums to 1")
    check(np.abs(np.triu(at, 1)).max() < 1e-6, "causal: nothing attends to a later position")

    print("logit lens")
    check(np.allclose(a["lens_last_logits"], a["model_logits"], atol=2e-2),
          f"lens at the last layer equals the model's logits (max diff {np.abs(a['lens_last_logits'] - a['model_logits']).max():.2e})")
    check((a["lens_id"][-1, :, 0] == a["model_logits"].argmax(-1)).all(), "last-layer top-1 equals the model's argmax at every position")
    check(np.allclose(a["lens_p"].sum(-1).max(), a["lens_p"].sum(-1).max()) and (a["lens_p"] >= 0).all() and (a["lens_p"].sum(-1) <= 1 + 1e-4).all(),
          "top-k probabilities are valid")

    print("causality")
    ia, ib = list(a["ids"]).index(a["ids"][-1]), list(b["ids"]).index(b["ids"][-1])
    same_tok = a["ids"][-1] == b["ids"][-1]
    check(bool(same_tok), f"'{a['tokens'][-1]}' is the same token id in both sentences")
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))  # noqa: E731
    check(cos(a["hidden"][0, ia], b["hidden"][0, ib]) > 0.999999, "same token id: identical state at layer 0 (no context yet)")
    check(cos(a["hidden"][L, ia], b["hidden"][L, ib]) < 0.99, "... and a different state by the last layer")
    p1 = run_sentence(llm, "The trophy did not fit in the suitcase because it was too big")
    p2 = run_sentence(llm, "The trophy did not fit in the suitcase because it was too small")
    k = len(p1["ids"]) - 1
    check((p1["ids"][:k] == p2["ids"][:k]).all() and np.allclose(p1["hidden"][:, :k], p2["hidden"][:, :k], atol=1e-4),
          "identical prefixes give identical states at every layer (the model cannot see ahead)")

    # ------------------------------------------------------------ measurements
    print("\nmeasurements (these chose the viewer's defaults)")
    hidden = np.concatenate([a["hidden"], b["hidden"]], axis=1)
    n = hidden.shape[1]
    first = np.zeros(n, bool)
    first[[0, T]] = True
    norms = np.linalg.norm(hidden, axis=-1)
    print("  hidden-state norm by layer:  first position | other positions (mean)")
    for layer in (0, 1, 2, 4, 8, 16, 24, L):
        print(f"    layer {layer:2d}:  {norms[layer, first].mean():9.1f} | {norms[layer, ~first].mean():8.1f}")
    cr, cc = cosine_matrices(hidden, ~first)
    off = ~np.eye(n, dtype=bool) & (~first)[:, None] & (~first)[None, :]
    print("  mean off-diagonal cosine (non-first tokens):  raw | layer mean removed")
    for layer in (0, 4, 8, 16, 24, L):
        print(f"    layer {layer:2d}:  {cr[layer][off].mean():.3f} | {cc[layer][off].mean():.3f}")
    _, _, ex = shared_projection(hidden, ~first)
    print(f"  shared 3-D basis explains {ex.sum() * 100:.1f}% of the layer-normalised variance ({', '.join(f'{x * 100:.1f}%' for x in ex)})")
    print(f"  'bank' in the two sentences, cosine by layer (raw): "
          + ", ".join(f"{layer}:{cos(a['hidden'][layer, ia], b['hidden'][layer, ib]):.2f}" for layer in (0, 2, 4, 8, 12, 16, 20, 24, L)))

    for text in ("The capital of Japan is", "The Eiffel Tower is located in the city of", "Two plus two equals"):
        r = run_sentence(llm, text)
        ids = r["lens_id"][:, -1, 0]
        emerged = next((layer for layer in range(L + 1) if (ids[layer:] == ids[-1]).all()), L)
        print(f"  \"{text}\" -> {llm.tok.decode([int(ids[-1])])!r} (p={r['lens_p'][-1, -1, 0]:.2f}); top-1 from layer {emerged} on")

    if errors:
        print(f"\n{len(errors)} invariant(s) failed")
        sys.exit(1)
    print("\nall invariants hold")


if __name__ == "__main__":
    main()
