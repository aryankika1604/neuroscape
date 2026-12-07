"""Export the LLM Lab's example traces as static files, so the lab works on a plain
static host (GitHub Pages) without the Python server.

  ../data/llm/index.json             list of examples and their recorded interventions
  ../data/llm/<id>.nst               one trace each (container format: see llm_trace.pack)
  ../data/llm/<id>.x<layer>-<head>.nst   the first sentence re-run with one attention head switched off

Every trace is a real forward pass of the model. Each example also carries a "story": at
most four short captions, each tied to one floor (layer) and one token. Every claim made in
a note or a story step is asserted in verify() against the forward pass, over all layers,
so the text cannot drift away from what the model does.

Run:  uv run python build_llm.py [--model Qwen/Qwen3-0.6B-Base]
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from common import DATA
import torch

from common import device
from llm_trace import DEFAULT_MODEL, answer_floor, intervene, load_llm, next_token_probs, run_sentence, trace, unpack

STORY_MAX_STEPS = 4
STORY_MAX_WORDS = 12

# The first example is the one the Lab opens on. Its "question" is the one line shown above
# the tower, and on a first visit its story plays by itself up to the floor where the answer
# appears (see verify: that floor must be a story step).
# "button": True gives the example its own button in the control strip; the others are listed
# in the More menu. "two_rows": True means the tower shows only the first two sentences of the
# example, as two rows, from the start (the trace file still holds every sentence).
# A story step is {layer, sentence, pos, text} plus an optional 0-based attention "head" and
# an optional "whole": True for a step about every floor, which is shown on the whole tower.
# `pos` may be negative (counted from the end of the sentence) or a token string; it is
# resolved to a plain position before it is written to the trace.
EXAMPLES = [
    {
        "id": "capital", "title": "Guess the next word", "focus": " is", "compare": False, "button": True,
        "sentences": [
            "The capital of Japan is",
            "The capital of France is",
            "The Eiffel Tower is located in the city of",
        ],
        "note": "The guess read off each layer only becomes Tokyo or Paris around layers 21 to 24 of 28.",
        "question": "What word comes next?",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "The sentence climbs through 28 layers of the model."},
            {"layer": 17, "sentence": 0, "pos": -1, "text": "From floor 17 it expects a blank, not a city."},
            {"layer": 24, "sentence": 0, "pos": -1, "text": "Tokyo becomes the top guess at floor 24 and stays."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "The top floor is the real answer: Tokyo, 47%."},
        ],
    },
    {
        "id": "bank", "title": "Same word, two meanings", "focus": " bank", "compare": True, "button": True, "two_rows": True,
        "question": "How alike is “bank” in these two sentences?",
        "sentences": [
            "The fisherman sat on the river bank",
            "She deposited the money in the bank",
            "They opened an account at the bank",
        ],
        "note": "All three sentences end in the same token; the two money banks stay close "
                "(cosine never below 0.87) while the river bank drifts to 0.53 at layer 9 and back to about 0.8.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Both end in “bank”. At floor 0 they are 100% alike."},
            {"layer": 9, "sentence": 0, "pos": -1, "text": "By floor 9 they are least alike: 53%."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "At the top they are closer again: 80%."},
        ],
    },
    {
        "id": "lookahead", "title": "Same start, different last word", "focus": " it", "compare": True,
        "sentences": [
            "The trophy did not fit in the suitcase because it was too big",
            "The trophy did not fit in the suitcase because it was too small",
        ],
        "note": "The sentences differ only in their last word, so every earlier token has exactly the same state in both at every layer.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Two sentences, the same until the last word."},
            {"layer": 14, "sentence": 0, "pos": -1, "whole": True, "text": "Every earlier word matches exactly, on every floor."},
            {"layer": 14, "sentence": 0, "pos": -1, "text": "Only “big” and “small” differ, so they get no meter."},
            {"layer": 28, "sentence": 1, "pos": -1, "text": "Both end with the same guess: a full stop."},
        ],
    },
    {
        "id": "repeat", "title": "Continuing a pattern", "focus": " blue", "compare": False,
        "sentences": [
            "red blue green yellow red blue green yellow red blue",
            "Monday Tuesday Wednesday Thursday Friday Saturday",
        ],
        "note": "The model continues both patterns correctly (green, Sunday); at layer 4, head 11 looks from the last "
                "\"blue\" straight at the \"green\" that followed the previous one.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "A repeating pattern: what follows the last “blue”?"},
            {"layer": 4, "sentence": 0, "pos": -1, "head": 10, "text": "Floor 4, head 11: “blue” looks back at the earlier “green”."},
            {"layer": 22, "sentence": 0, "pos": -1, "text": "Green becomes the top guess at floor 22."},
            {"layer": 28, "sentence": 0, "pos": -1, "text": "Top floor, the real answer: green, 75%."},
        ],
    },
    {
        "id": "spring", "title": "Spring: a season or a coil?", "focus": " spring", "compare": True,
        "sentences": [
            "The flowers bloom every spring",
            "The mattress has a broken spring",
            "Deer drank from the mountain spring",
        ],
        "note": "Season, coil and water source share one token; the three are furthest apart around layer 7 and closer again near the top.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "One word, two meanings here: a season and a coil."},
            {"layer": 7, "sentence": 0, "pos": -1, "text": "Floor 7: season and coil are least alike, 56%."},
            {"layer": 27, "sentence": 0, "pos": -1, "whole": True, "text": "Higher up the two drift back together."},
        ],
    },
    {
        "id": "agreement", "title": "“is” or “are”?", "focus": None, "compare": True,
        "sentences": [
            "The dog near the trees",
            "The dogs near the tree",
        ],
        "note": "The next verb must agree with dog or dogs, not with the nearer noun: the model ends on \"is\" after the first sentence and \"are\" after the second.",
        "story": [
            {"layer": 0, "sentence": 0, "pos": -1, "text": "Which verb comes next: “is” or “are”?"},
            {"layer": 18, "sentence": 0, "pos": -1, "text": "Floor 18 gets it wrong: “are” after dog … trees."},
            {"layer": 25, "sentence": 0, "pos": -1, "text": "From floor 25 it settles on “is”, matching dog."},
            {"layer": 28, "sentence": 1, "pos": -1, "text": "After “dogs … tree” it answers “are”."},
        ],
    },
]


def resolve_story(example: dict, runs: list[dict], n_layers: int, n_heads: int) -> list[dict]:
    """Check the format of a story and turn every `pos` into a plain token position."""
    story = example.get("story", [])
    assert len(story) <= STORY_MAX_STEPS, f"{example['id']}: a story has at most {STORY_MAX_STEPS} steps"
    out = []
    for step in story:
        assert set(step) <= {"layer", "sentence", "pos", "text", "head", "whole"}, step
        words = step["text"].split()
        assert 0 < len(words) <= STORY_MAX_WORDS, f"{example['id']}: {len(words)} words in {step['text']!r}"
        assert 0 <= step["layer"] <= n_layers, step
        assert 0 <= step["sentence"] < len(runs), step
        tokens = runs[step["sentence"]]["tokens"]
        pos = step["pos"]
        if isinstance(pos, str):
            assert tokens.count(pos) == 1, f"{example['id']}: token {pos!r} is not unique in sentence {step['sentence']}"
            pos = tokens.index(pos)
        elif pos < 0:
            pos += len(tokens)
        assert 0 <= pos < len(tokens), step
        resolved = {"layer": int(step["layer"]), "sentence": int(step["sentence"]), "pos": int(pos), "text": step["text"]}
        if "head" in step:
            assert 0 <= step["head"] < n_heads and step["layer"] >= 1, step
            resolved["head"] = int(step["head"])
        if step.get("whole"):
            resolved["whole"] = True
        out.append(resolved)
    return out


def pick_interventions(llm, sentence: str, extra: list[tuple[int, int]]) -> list[dict]:
    """Which heads to record being switched off, for the site to work without the server.

    Every head of every layer is switched off in turn (one forward pass each) and the
    probability of the model's original answer is read. Recorded are the head whose removal
    lowers that probability most, the head whose removal raises it most, and any head an
    example's story points at. They are chosen by this measurement, not by how they look.
    """
    ids = llm.tok(sentence, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device())
    base = next_token_probs(llm, ids)
    top = int(base.argmax())
    effect = []
    for layer in range(1, llm.n_layers + 1):
        for head in range(llm.n_heads):
            effect.append((float(next_token_probs(llm, ids, (layer, head))[top] - base[top]), layer, head))
    effect.sort()
    chosen = [(effect[0][1], effect[0][2], "lowers the answer most"), (effect[-1][1], effect[-1][2], "raises the answer most")]
    chosen += [(layer, head, "the head in the story") for layer, head in extra]
    out, seen = [], set()
    for layer, head, why in chosen:
        if (layer, head) not in seen:
            seen.add((layer, head))
            out.append({"layer": layer, "head": head, "why": why})
    return out


def verify(example_id: str, runs: list[dict], llm, story: list[dict]) -> None:
    """Every figure quoted in a note or a story step (and in the README and report) is asserted
    here over ALL layers, so the text cannot drift away from what the model does."""
    L = llm.n_layers
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))  # noqa: E731
    last = lambda k, layer: runs[k]["hidden"][layer, -1]                        # noqa: E731
    guess = lambda k, layer: llm.tok.decode([int(runs[k]["lens_id"][layer, -1, 0])])   # noqa: E731
    top = lambda k: guess(k, L)                                                 # noqa: E731
    top_p = lambda k: float(runs[k]["lens_p"][L, -1, 0])                        # noqa: E731
    pair = lambda a, b: [cos(last(a, layer), last(b, layer)) for layer in range(L + 1)]   # noqa: E731

    stable_from = lambda k: answer_floor(runs[k]["lens_id"][:, -1, 0])          # noqa: E731
    blank = lambda text: "_" in text and text.strip("_ ") == ""                 # noqa: E731

    if example_id == "bank":
        money = pair(1, 2)
        river = [min(a, b) for a, b in zip(pair(0, 1), pair(0, 2))]
        assert runs[0]["ids"][-1] == runs[1]["ids"][-1] == runs[2]["ids"][-1]                   # the same token ends all three
        assert min(pair(0, 1)[0], pair(0, 2)[0], money[0]) > 0.9999
        assert min(money) >= 0.87, min(money)                                                   # the note
        assert int(np.argmin(river)) == 9 and 0.52 <= min(river) <= 0.54, (np.argmin(river), min(river))   # the note
        assert 0.78 <= river[L] <= 0.84 and river[L] > min(river) + 0.2, river[L]               # the note
        # The story is about the two sentences that are shown as two rows: the river bank
        # and the first money bank. Its percentages are what the "how alike" meter shows.
        two_rows = pair(0, 1)
        assert round(two_rows[0] * 100) == 100, two_rows[0]                                     # step 1
        assert int(np.argmin(two_rows)) == 9 and round(two_rows[9] * 100) == 53, (np.argmin(two_rows), two_rows[9])   # step 2
        assert round(two_rows[L] * 100) == 80 and two_rows[L] > two_rows[9] + 0.2, two_rows[L]  # step 3
    elif example_id == "capital":
        assert [top(k) for k in range(3)] == [" Tokyo", " Paris", " Paris"]
        assert all(21 <= stable_from(k) <= 24 for k in range(3)), [stable_from(k) for k in range(3)]
        assert L == 28                                                                          # step 1
        assert all(blank(guess(0, layer)) for layer in range(17, 24)), [guess(0, layer) for layer in range(17, 24)]   # step 2: a blank
        assert not blank(guess(0, 16)) and not any(blank(guess(0, layer)) for layer in range(24, L + 1))  # ... from floor 17, until Tokyo
        assert stable_from(0) == 24 and guess(0, 23) != " Tokyo"                                # step 3
        # the first look rides the story up to the floor where the answer appears: it must be a step
        assert any(s["layer"] == stable_from(0) and s["sentence"] == 0 for s in story), "no story step at the answer floor"
        assert abs(top_p(0) - 0.47) < 0.01, top_p(0)                                            # step 4
    elif example_id == "lookahead":
        k = len(runs[0]["ids"]) - 1
        assert (runs[0]["ids"][:k] == runs[1]["ids"][:k]).all() and runs[0]["ids"][k] != runs[1]["ids"][k]   # step 1
        worst = min(cos(runs[0]["hidden"][layer, p], runs[1]["hidden"][layer, p]) for layer in range(L + 1) for p in range(k))
        assert worst > 0.99999, worst                                                           # step 2
        assert [runs[0]["tokens"][-1], runs[1]["tokens"][-1]] == [" big", " small"]              # step 3: different tokens,
        assert runs[0]["ids"][-1] != runs[1]["ids"][-1]                                         # so the viewer draws no bridge
        assert top(0) == top(1) == "."                                                          # step 4
    elif example_id == "repeat":
        assert [top(0), top(1)] == [" green", " Sunday"]
        assert runs[0]["tokens"][6] == " green" and runs[0]["tokens"][5] == runs[0]["tokens"][-1] == " blue"
        assert runs[0]["attn"][3, 10, 9, 6] > 0.65                                              # step 2: layer 4, head 11
        assert stable_from(0) == 22                                                             # step 3
        assert abs(top_p(0) - 0.75) < 0.01, top_p(0)                                            # step 4
    elif example_id == "spring":
        assert runs[0]["ids"][-1] == runs[1]["ids"][-1] == runs[2]["ids"][-1]                   # step 1: one token
        season_coil, season_water, coil_water = pair(0, 1), pair(0, 2), pair(1, 2)
        assert min(season_coil[0], season_water[0], coil_water[0]) > 0.9999
        assert int(np.argmin(season_coil)) == 7 and round(season_coil[7] * 100) == 56, (np.argmin(season_coil), season_coil[7])   # step 2
        assert all(p[27] > p[7] + 0.2 for p in (season_coil, season_water, coil_water))         # step 3 (true for all three pairs)
        assert int(np.argmin([min(a, b, c) for a, b, c in zip(season_coil, season_water, coil_water)])) == 7   # the note
    elif example_id == "agreement":
        assert [top(0), top(1)] == [" is", " are"]                                              # steps 3 and 4
        assert guess(0, 18) == " are"                                                           # step 2: wrong at floor 18
        assert stable_from(0) == 25                                                             # step 3
    else:
        raise AssertionError(f"no checks written for example {example_id!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()
    llm = load_llm(args.model)
    out = DATA / "llm"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.nst"):
        old.unlink()
    torch.manual_seed(0)

    index = []
    for ex in EXAMPLES:
        runs = [run_sentence(llm, s) for s in ex["sentences"]]
        story = resolve_story(ex, runs, llm.n_layers, llm.n_heads)
        verify(ex["id"], runs, llm, story)
        blob = trace(llm, ex["sentences"], ex["title"], ex["note"], ex["focus"], story=story, compare=ex["compare"],
                     runs=runs, question=ex.get("question", ""))
        assert len(blob) < 2_000_000, f"{ex['id']}: {len(blob)} bytes"
        (out / f"{ex['id']}.nst").write_bytes(blob)
        # recorded interventions on the first sentence
        recorded = []
        heads_in_story = [(s["layer"], s["head"]) for s in story if "head" in s and s["sentence"] == 0]
        for pick in pick_interventions(llm, ex["sentences"][0], heads_in_story):
            cut = intervene(llm, ex["sentences"][0], pick["layer"], pick["head"], title=ex["title"])
            assert len(cut) < 2_000_000
            meta, arrays = unpack(cut)
            T = len(runs[0]["ids"])
            same = arrays["cosRaw"].reshape(llm.n_layers + 1, 2 * T, 2 * T)[:pick["layer"], np.arange(T), T + np.arange(T)]
            assert (same >= 32766).all(), "an intervention must leave the layers below it untouched"
            name = f"{ex['id']}.x{pick['layer']}-{pick['head'] + 1}.nst"
            (out / name).write_bytes(cut)
            iv = meta["intervention"]
            recorded.append({"file": name, **pick, "before": iv["before"], "after": iv["after"], "beforeNow": iv["beforeNow"]})
        two_rows = ex.get("two_rows", False)
        if two_rows:
            # the tower shows sentences 1 and 2 only, so the story must not need a third one
            assert len(ex["sentences"]) >= 2 and all(step["sentence"] < 2 for step in story), ex["id"]
        index.append({"id": ex["id"], "title": ex["title"], "question": ex.get("question", ""), "sentences": ex["sentences"],
                      "button": ex.get("button", False), "twoRows": two_rows,
                      "bytes": len(blob), "interventions": recorded})

        # Summary for a human to read before trusting the notes above.
        print(f"\n== {ex['id']}: {ex['title']}  ({len(blob) / 1e3:.0f} kB)")
        L = llm.n_layers
        for s, r in zip(ex["sentences"], runs):
            top = ", ".join(f"{llm.tok.decode([int(i)])!r} {p:.2f}" for i, p in zip(r["lens_id"][-1, -1, :3], r["lens_p"][-1, -1, :3]))
            ids = r["lens_id"][:, -1, 0]
            first = next((layer for layer in range(L + 1) if (ids[layer:] == ids[-1]).all()), L)
            print(f"   \"{s}\" [{len(r['ids'])} tokens] -> {top}   (top-1 stable from layer {first})")
        for step in story:
            tok = runs[step["sentence"]]["tokens"][step["pos"]]
            print(f"   story  floor {step['layer']:2d}, sentence {step['sentence'] + 1}, {tok!r}: {step['text']}")
        for r in recorded:
            print(f"   remove floor {r['layer']:2d} head {r['head'] + 1:2d} ({r['why']}): {r['before']['text']!r} {r['before']['p']:.2f} -> "
                  f"{r['after']['text']!r} {r['after']['p']:.2f}; original answer now {r['beforeNow']:.2f}")

    (out / "index.json").write_text(json.dumps({
        "model": llm.model_id, "nLayers": llm.n_layers, "nHeads": llm.n_heads, "dim": llm.dim, "examples": index,
    }, indent=1))
    print(f"\nwrote {len(index)} traces to {out}")


if __name__ == "__main__":
    main()
