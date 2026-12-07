"""Invariants the LLM Lab relies on, asserted against real forward passes, plus the
measurements that decided the viewer's defaults. Exits non-zero if an invariant fails.

Run:  uv run python check_llm.py [--model Qwen/Qwen3-0.6B-Base]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

from llm_trace import (DEFAULT_MODEL, FROZEN_DEG, answer_floor, change_degrees, change_matrix, change_summary, cosine_matrices,
                       final_norm, head_slice, intervene, load_llm, run_sentence, shared_projection, trace, unpack)

LLM_DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "llm"

errors: list[str] = []


def check(cond: bool, msg: str):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        errors.append(msg)


def check_example_list(river_run: dict, money_run: dict):
    """The list of recorded examples the page reads (data/llm/index.json): which two get a
    button, and that the "two rows" example is the river sentence and one money sentence.
    `river_run` and `money_run` are the fresh runs of those two sentences."""
    print("the recorded examples (tower: two buttons, the rest under More)")
    examples = json.loads((LLM_DATA / "index.json").read_text())["examples"]
    with_button = []
    files_missing = []
    for example in examples:
        if example["button"]:
            with_button.append(example["id"])
        if not (LLM_DATA / f"{example['id']}.nst").exists():
            files_missing.append(example["id"])
    check(with_button == ["capital", "bank"] and examples[0]["id"] == "capital",
          f"two examples have a button, and the page opens on the first: {with_button}")
    check(len(examples) == 6 and not files_missing, f"all {len(examples)} examples still have their trace file")

    two_row_examples = []
    for example in examples:
        if example["twoRows"]:
            two_row_examples.append(example)
    check(len(two_row_examples) == 1 and two_row_examples[0]["id"] == "bank", "only the bank example is shown as two rows")
    bank = two_row_examples[0]
    meta, _ = unpack((LLM_DATA / "bank.nst").read_bytes())
    stored_texts = [sentence["text"] for sentence in meta["sentences"][:2]]
    check(stored_texts == [bank["sentences"][0], bank["sentences"][1]] and "river" in stored_texts[0] and "money" in stored_texts[1],
          f"its two rows are the river sentence and one money sentence: {stored_texts}")
    check(len(meta["sentences"]) == 3, "the trace file itself still holds all three sentences (old links and the Space view use them)")
    # both rows end in the same token, so there is a pair of words for the meter
    check(int(river_run["ids"][-1]) == int(money_run["ids"][-1]),
          f"both rows end in the same token ({river_run['tokens'][-1]!r}), so the meter has a pair to compare")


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

    print("change between layers (tower: glow and column thickness)")
    ch = change_matrix(a["hidden"])
    check(ch.shape == (L, T), f"one value per layer 1..{L} and token: {ch.shape}")
    with torch.no_grad():                                   # the same quantity computed independently in torch, in float64
        h = torch.tensor(a["hidden"], dtype=torch.float64)
        ref = 1 - torch.nn.functional.cosine_similarity(h[1:], h[:-1], dim=-1)
    check(np.allclose(ch, ref.numpy(), atol=1e-5), "change = 1 - cosine(state[l], state[l-1]) in the full hidden dimension")
    check(bool((ch > -1e-6).all() and (ch < 2 + 1e-6).all()), "every value lies in [0, 2]")
    deg = change_degrees(ch)
    first_mask = np.zeros(T, bool)
    first_mask[0] = True
    summary = change_summary(ch, first_mask)
    check(summary["scaleDeg"] == float(np.ceil(deg[:, 1:].max())) and summary["scaleExcludesFirst"],
          f"the scale is the largest angle among non-first tokens, rounded up: {summary['scaleDeg']:.0f} degrees")
    check(bool((deg[:, 1:] <= summary["scaleDeg"]).all()), "no non-first token is clipped by the scale")
    check(deg[0, 1:].min() > deg[1:, 1:].max(),
          f"layer 1 is the largest step for every non-first token ({deg[0, 1:].min():.0f}-{deg[0, 1:].max():.0f} degrees; later at most {deg[1:, 1:].max():.0f})")
    later_max = float(deg[1:, 1:].max())
    check(summary["laterMaxDeg"] == round(later_max, 1),
          f"the scale the viewer draws with is the largest angle on layers 2..{L} among non-first tokens: {later_max:.1f} degrees")
    check(bool((deg[0] > summary["laterMaxDeg"]).all()),
          "on layer 1 every token turns more than that, so floor 1 is drawn at full")
    still = summary["firstStill"]
    check(still is not None and still[0] <= 4 and still[1] >= 26 and bool((deg[still[0] - 1:still[1], 0] < FROZEN_DEG).all()),
          f"the first token turns less than {FROZEN_DEG:g} degree per layer on layers {still[0]}..{still[1]}" if still else "the first token has a still range")

    print("attention averaged over heads (tower: arcs)")
    mean = at.mean(1)                                       # [L, T, T]
    check(np.allclose(mean.sum(-1), 1, atol=1e-4), "the mean over heads is still a distribution: every row sums to 1")
    stored = np.round(at * 255).astype(np.uint8).astype(np.float64) / 255          # what the trace file keeps
    check(np.abs(stored.mean(1) - mean).max() < 0.5 / 255 + 1e-9, "8-bit storage moves a head-average by less than 0.002")
    sink = mean[3:, -1, 0]
    print(f"        share of the last token's averaged attention that goes to the FIRST token, layers 4..{L}: "
          f"{sink.min():.2f} to {sink.max():.2f} (median {np.median(sink):.2f})")

    # The tower lights a tile by its share divided by the strongest share among the words
    # other than the first. That division needs a strongest share above zero.
    weakest_scale = 1.0
    for layer in range(L):
        for position in range(1, T):
            strongest = float(mean[layer, position, 1:position + 1].max())
            weakest_scale = min(weakest_scale, strongest)
    check(weakest_scale > 0, f"for every word after the first, on every layer, some word other than the first gets attention (smallest such share {weakest_scale:.3f})")
    first_leads = int((mean[:, -1, 0] > mean[:, -1, 1:].max(-1)).sum())
    print(f"        the first word gets the largest share of the last word's attention on {first_leads} of {L} layers: "
          "that is why it gets a note and is not lit")

    print("trace file")
    blob = trace(llm, ["The fisherman sat on the river bank", "She deposited the money in the bank"])
    meta, arrays = unpack(blob)
    check(meta["format"] == 2 and arrays["change"].shape == (L, meta["count"]), "format 2 with a [L, N] change array")
    check(np.allclose(arrays["change"][:, :T], ch, atol=1e-6), "the stored change equals the one checked above")
    check(len(blob) < 2_000_000, f"the file is {len(blob) / 1e3:.0f} kB (limit 2 MB)")

    print("how alike the same word is in two sentences (tower: the meter between two rows)")
    # The meter prints the cosine similarity that is stored in the trace file. Here the same
    # number is worked out again from the two fresh runs, for "bank" on every layer.
    stored_cos = arrays["cosRaw"].reshape(L + 1, meta["count"], meta["count"]) / 32767
    worst_gap = 0.0
    bank_alike = []
    for layer in range(L + 1):
        fresh = cos(a["hidden"][layer, ia], b["hidden"][layer, ib])
        kept = float(stored_cos[layer, ia, T + ib])
        worst_gap = max(worst_gap, abs(kept - fresh))
        bank_alike.append(kept)
    check(worst_gap < 1e-4, f"the stored value equals the cosine of the two 1,024-number states on every layer (largest gap {worst_gap:.1e})")
    lowest_layer = int(np.argmin(bank_alike))
    check(round(bank_alike[0] * 100) == 100 and lowest_layer == 9 and round(bank_alike[9] * 100) == 53 and round(bank_alike[L] * 100) == 80,
          f"river bank and money bank: 100% alike at layer 0, least alike at layer {lowest_layer} ({bank_alike[lowest_layer]:.0%}), {bank_alike[L]:.0%} at the top")

    print("the floor where the answer appears (tower: first look)")
    # the two sentences above only settle on the top floor; the third one settles lower down
    c = run_sentence(llm, "The capital of Japan is")
    meta_c, arrays_c = unpack(trace(llm, ["The capital of Japan is"], runs=[c]))
    for name, r, m, arr, k in (("river bank", a, meta, arrays, 0), ("money bank", b, meta, arrays, 1), ("capital", c, meta_c, arrays_c, 0)):
        ans, tops = m["sentences"][k]["answer"], r["lens_id"][:, -1, 0]
        final = int(r["model_logits"][-1].argmax())
        f = ans["floor"]
        check(ans["text"] == llm.tok.decode([final]) and abs(ans["p"] - float(r["lens_p"][-1, -1, 0])) < 1e-6,
              f"{name}: the stored answer {ans['text']!r} ({ans['p']:.2f}) is the model's own top next word")
        check(f == answer_floor(tops) and (tops[f:] == final).all() and (f == 0 or tops[f - 1] != final),
              f"{name}: from floor {f} up the top guess is that word on every floor, and on floor {f - 1} it is not")
        # the same floor, read back from the arrays the browser gets
        last = m["sentences"][k]["start"] + len(r["ids"]) - 1
        stored = np.array(m["vocab"])[arr["lensId"][:, last, 0]]
        check((stored[f:] == ans["text"]).all() and (f == 0 or stored[f - 1] != ans["text"]), f"{name}: the trace file gives the same floor")
    check(0 < meta_c["sentences"][0]["answer"]["floor"] < L, "capital: the answer appears part of the way up, not only at the top")
    check(answer_floor(np.array([3, 5, 5, 2, 5, 5])) == 4 and answer_floor(np.array([7])) == 0 and answer_floor(np.array([1, 2, 3])) == 2,
          "a guess that appears, goes and comes back counts from where it stays")

    print("what the answer card shows (tower: top guess, runner-ups, where the top guess changes)")
    last_c = len(c["ids"]) - 1
    card_p = arrays_c["lensP"][:, last_c, :3]                # the three probabilities the card can show, on every floor
    falling = bool((card_p[:, 0] >= card_p[:, 1]).all() and (card_p[:, 1] >= card_p[:, 2]).all())
    check(falling and bool((card_p.sum(axis=1) <= 1 + 1e-5).all()),
          "on every floor the card's three probabilities are in falling order and add up to at most 100%")
    # the top floor of the card against the model's own output, computed here without the lens
    own_p = torch.softmax(torch.tensor(c["model_logits"][-1]).float(), dim=-1).numpy()
    own_top = np.argsort(-own_p)[:3]
    stored_top = [meta_c["vocab"][k] for k in arrays_c["lensId"][L, last_c, :3]]
    check(stored_top == [llm.tok.decode([int(i)]) for i in own_top] and np.allclose(card_p[L], own_p[own_top], atol=2e-3),
          f"on the top floor they are the model's own three most likely next words: {stored_top}")
    # floors where the top guess is a different token than on the floor below (marked on the ruler)
    run_tops = c["lens_id"][:, -1, 0]
    file_tops = arrays_c["lensId"][:, last_c, 0]
    from_run = [layer for layer in range(2, L + 1) if run_tops[layer] != run_tops[layer - 1]]
    from_file = [layer for layer in range(2, L + 1) if file_tops[layer] != file_tops[layer - 1]]
    check(from_run == from_file and meta_c["sentences"][0]["answer"]["floor"] == from_file[-1],
          f"the top guess changes on floors {from_file}; the last change is the floor where the answer appears")
    spaces = [layer for layer in range(1, L + 1) if meta_c["vocab"][file_tops[layer]].strip() == ""]
    blanks = [layer for layer in range(1, L + 1) if set(meta_c["vocab"][file_tops[layer]].strip()) == {"_"}]
    print(f"        top guess is only white space on floors {spaces} and only underscores on floors {blanks}: the card spells these out")

    print("switching one attention head off (tower: remove a head)")
    layer, head = 4, 10                                     # layer 4, head 11 as the viewer counts them
    text = "red blue green yellow red blue green yellow red blue"
    proj, cols = head_slice(llm, layer, head)
    width = cols.stop - cols.start
    check(proj.in_features == H * width and proj.bias is None and proj.out_features == D,
          f"read from the model: {H} heads of width {width} = {proj.in_features} wide before the output projection, no bias")
    grab = {}
    hook = proj.register_forward_hook(lambda _m, inp, out: grab.update(x=inp[0].detach().clone(), y=out.detach().clone()))
    whole = run_sentence(llm, text)
    hook.remove()
    with torch.no_grad():                                   # each head's own write, computed from the projection's weights
        parts = torch.stack([grab["x"][..., k * width:(k + 1) * width] @ proj.weight[:, k * width:(k + 1) * width].T for k in range(H)])
    check(torch.allclose(parts.sum(0), grab["y"], atol=1e-4), f"the attention output is exactly the sum of the {H} heads' writes")
    hook = proj.register_forward_hook(lambda _m, _inp, out: grab.update(y2=out.detach().clone()))
    cut = run_sentence(llm, text, ablate=(layer, head))
    hook.remove()
    check(torch.allclose(grab["y2"], grab["y"] - parts[head], atol=1e-4), "switching a head off removes exactly that head's write, nothing else")
    check(np.array_equal(cut["hidden"][:layer], whole["hidden"][:layer]), f"states below layer {layer} are untouched (bit for bit)")
    check(np.abs(cut["hidden"][layer:] - whole["hidden"][layer:]).max() > 1e-3, "... and the state changes from that layer up")
    check(np.allclose(cut["attn"][:layer], whole["attn"][:layer], atol=1e-6), "the head's own attention pattern is still computed and reported")
    again = run_sentence(llm, text)
    check(np.array_equal(again["hidden"], whole["hidden"]), "the hook is removed afterwards: the next ordinary run is identical to the first")
    meta, arrays = unpack(intervene(llm, text, layer, head))
    iv, n_tok = meta["intervention"], len(whole["ids"])
    pair = arrays["cosRaw"].reshape(L + 1, 2 * n_tok, 2 * n_tok)[:, np.arange(n_tok), n_tok + np.arange(n_tok)] / 32767
    check(len(meta["sentences"]) == 2 and meta["sentences"][0]["ids"] == meta["sentences"][1]["ids"] and iv["layer"] == layer and iv["head"] == head,
          "an intervention trace holds the same sentence twice: with the head removed, then untouched")
    check(bool((pair[:layer] > 0.9999).all()) and pair[layer:].min() < 0.9999,
          f"its stored cosines compare the two runs token by token: 1 below layer {layer}, lower above (min {pair[layer:].min():.3f})")
    print(f"        answer before: {iv['before']['text']!r} {iv['before']['p']:.2f};  with layer {layer} head {head + 1} off: "
          f"{iv['after']['text']!r} {iv['after']['p']:.2f} (the original answer is now at {iv['beforeNow']:.2f})")

    check_example_list(a, b)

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
