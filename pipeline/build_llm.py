"""Export the LLM Lab's example traces as static files, so the lab works on a plain
static host (GitHub Pages) without the Python server.

  ../data/llm/index.json      list of examples
  ../data/llm/<id>.nst        one trace each (container format: see llm_trace.pack)

Every trace is a real forward pass of the model; the notes describe what to look for and
were written after inspecting the summary this script prints.

Run:  uv run python build_llm.py [--model Qwen/Qwen3-0.6B-Base]

Written with AI assistance (Claude Code); see ATTRIBUTION.md.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import DATA
from llm_trace import DEFAULT_MODEL, load_llm, run_sentence, trace

EXAMPLES = [
    {
        "id": "bank", "title": "One word, three contexts", "focus": " bank",
        "sentences": [
            "The fisherman sat on the river bank",
            "She deposited the money in the bank",
            "They opened an account at the bank",
        ],
        "note": "All three sentences end in the same token. At layer 0 the three are one point, because an "
                "embedding knows nothing about context. Scrub the layers: the two money banks stay close "
                "(cosine never below 0.87) while the river bank drifts away (0.53 at layer 9, about 0.8 at the end).",
    },
    {
        "id": "capital", "title": "Watching an answer form", "focus": " is",
        "sentences": [
            "The capital of Japan is",
            "The capital of France is",
            "The Eiffel Tower is located in the city of",
        ],
        "note": "Select the last token of a sentence and scrub the layers: the logit lens shows what the model "
                "would predict next if it stopped at that layer. Tokyo and Paris only become the top guess "
                "around layers 21 to 24 of 28.",
    },
    {
        "id": "lookahead", "title": "The model cannot see ahead", "focus": " it",
        "sentences": [
            "The trophy did not fit in the suitcase because it was too big",
            "The trophy did not fit in the suitcase because it was too small",
        ],
        "note": "The sentences differ only in their last word. A causal model reads left to right, so every "
                "earlier token, including \"it\", has exactly the same state in both at every layer.",
    },
    {
        "id": "repeat", "title": "Copying a pattern with attention", "focus": " blue",
        "sentences": [
            "red blue green yellow red blue green yellow red blue",
            "Monday Tuesday Wednesday Thursday Friday Saturday",
        ],
        "note": "The model continues both patterns correctly (green, Sunday). Turn on attention, select a "
                "token in the repeated part, and step through layers and heads to find the ones that look "
                "back at the earlier copy of the pattern. Try layer 4, head 11 with the last \"blue\" selected: "
                "it looks straight at the \"green\" that followed the previous \"blue\".",
    },
    {
        "id": "spring", "title": "Three senses of one word", "focus": " spring",
        "sentences": [
            "The flowers bloom every spring",
            "The mattress has a broken spring",
            "Deer drank from the mountain spring",
        ],
        "note": "Season, coil and water source share one token. Compare their similarity layer by layer in "
                "the panel: it is measured in the full 1,024 dimensions, not in this 3D view.",
    },
    {
        "id": "agreement", "title": "Singular or plural?", "focus": None,
        "sentences": [
            "The dog near the trees",
            "The dogs near the tree",
        ],
        "note": "The next verb must agree with dog or dogs, not with the nearer noun. Select the last token of "
                "each sentence and read the logit lens: the model's top guess is \"is\" after the first and "
                "\"are\" after the second, and you can see at which layer that preference appears.",
    },
]


def verify(example_id: str, runs: list[dict], llm) -> None:
    """Every figure quoted in a note (and in the README and report) is asserted here over ALL
    layers, so the text cannot drift away from what the model does."""
    L = llm.n_layers
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))  # noqa: E731
    last = lambda k, layer: runs[k]["hidden"][layer, -1]                        # noqa: E731
    top = lambda k: llm.tok.decode([int(runs[k]["lens_id"][-1, -1, 0])])        # noqa: E731

    def stable_from(k):
        ids = runs[k]["lens_id"][:, -1, 0]
        return next(layer for layer in range(L + 1) if (ids[layer:] == ids[-1]).all())

    if example_id == "bank":
        money = [cos(last(1, layer), last(2, layer)) for layer in range(L + 1)]
        river = [min(cos(last(0, layer), last(1, layer)), cos(last(0, layer), last(2, layer))) for layer in range(L + 1)]
        assert min(money) >= 0.87, min(money)
        assert int(np.argmin(river)) == 9 and 0.52 <= min(river) <= 0.54, (np.argmin(river), min(river))
        assert 0.78 <= river[L] <= 0.84, river[L]
    elif example_id == "capital":
        assert [top(k) for k in range(3)] == [" Tokyo", " Paris", " Paris"]
        assert all(21 <= stable_from(k) <= 24 for k in range(3)), [stable_from(k) for k in range(3)]
    elif example_id == "lookahead":
        pos = list(runs[0]["tokens"]).index(" it")
        assert min(cos(runs[0]["hidden"][layer, pos], runs[1]["hidden"][layer, pos]) for layer in range(L + 1)) > 0.99999
    elif example_id == "repeat":
        assert [top(0), top(1)] == [" green", " Sunday"]
        assert runs[0]["tokens"][6] == " green" and runs[0]["attn"][3, 10, 9, 6] > 0.65     # layer 4, head 11
    elif example_id == "agreement":
        assert [top(0), top(1)] == [" is", " are"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    llm = load_llm(args.model)
    out = DATA / "llm"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.nst"):
        old.unlink()

    index = []
    for ex in EXAMPLES:
        blob = trace(llm, ex["sentences"], ex["title"], ex["note"], ex["focus"])
        (out / f"{ex['id']}.nst").write_bytes(blob)
        index.append({"id": ex["id"], "title": ex["title"], "sentences": ex["sentences"], "bytes": len(blob)})
        verify(ex["id"], [run_sentence(llm, s) for s in ex["sentences"]], llm)

        # Summary for a human to read before trusting the notes above.
        print(f"\n== {ex['id']}: {ex['title']}  ({len(blob) / 1e3:.0f} kB)")
        runs = [run_sentence(llm, s) for s in ex["sentences"]]
        L = llm.n_layers
        for s, r in zip(ex["sentences"], runs):
            top = ", ".join(f"{llm.tok.decode([int(i)])!r} {p:.2f}" for i, p in zip(r["lens_id"][-1, -1, :3], r["lens_p"][-1, -1, :3]))
            ids = r["lens_id"][:, -1, 0]
            first = next((layer for layer in range(L + 1) if (ids[layer:] == ids[-1]).all()), L)
            print(f"   \"{s}\" [{len(r['ids'])} tokens] -> {top}   (top-1 stable from layer {first})")
        focus_id = llm.tok.encode(ex["focus"], add_special_tokens=False) if ex["focus"] else []
        if len(focus_id) == 1:
            where = [(k, int(np.where(r["ids"] == focus_id[0])[0][-1])) for k, r in enumerate(runs) if focus_id[0] in r["ids"]]
            cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))  # noqa: E731
            for a in range(len(where)):
                for b in range(a + 1, len(where)):
                    (ka, pa), (kb, pb) = where[a], where[b]
                    row = " ".join(f"{layer}:{cos(runs[ka]['hidden'][layer, pa], runs[kb]['hidden'][layer, pb]):.2f}" for layer in (0, 4, 8, 12, 16, 20, 24, L))
                    print(f"   cos {ex['focus']!r} s{ka + 1} vs s{kb + 1}: {row}")
        elif ex["focus"]:
            print(f"   note: focus {ex['focus']!r} is {len(focus_id)} tokens")

    (out / "index.json").write_text(json.dumps({
        "model": llm.model_id, "nLayers": llm.n_layers, "nHeads": llm.n_heads, "dim": llm.dim, "examples": index,
    }, indent=1))
    print(f"\nwrote {len(index)} traces to {out}")


if __name__ == "__main__":
    main()
