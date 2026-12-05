"""Day-1 gates: decide whether CLIP is good enough before building on it.

Gate 1  text cluster quality (CLIP template variants vs MiniLM)
Gate 4  is concept fusion interesting?
Gate 5  which pooling makes the layer view show a progression?

Gates 2 (modality gap) and 3 (browser parity) need images / a browser and are
run later by build.py --images and tools/parity.html.

Run:  uv run python spike.py
"""
from __future__ import annotations

import numpy as np

from common import (
    MINILM_ID, TEMPLATE_SETS, centre, clip_text, clip_text_layers, device, l2,
    load_clip, load_concepts, purity,
)

FUSION_PAIRS = [
    ("human", "robot"), ("forest", "city"), ("music", "mathematics"), ("ocean", "galaxy"),
    ("dog", "wolf"), ("king", "dragon"), ("doctor", "robot"), ("painting", "computer"),
    ("fear", "joy"), ("bird", "airplane"), ("horse", "car"), ("fire", "ice"),
    ("brain", "computer"), ("guitar", "violin"), ("pizza", "sushi"), ("soccer", "chess"),
    ("castle", "skyscraper"), ("wizard", "scientist"), ("love", "war"), ("tree", "lung"),
]


def slerp(a, b, t):
    omega = np.arccos(np.clip(a @ b, -1, 1))
    if omega < 1e-6:
        return a
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)


def main():
    labels, cats, meta = load_concepts()
    lower = {l.lower(): i for i, l in enumerate(labels)}
    print(f"{len(labels)} concepts, {len(meta)} categories, device={device()}\n")
    model, proc = load_clip()

    # ---- Gate 1 -------------------------------------------------------------
    print("GATE 1  10-NN category purity (chance = %.3f)" % float(np.mean(np.bincount(cats) / len(cats))))
    variants = {}
    for name, tpl in TEMPLATE_SETS.items():
        e = clip_text(model, proc, labels, tpl)
        variants[name] = e
        ec, _ = centre(e)
        print(f"  CLIP {name:9s} raw={purity(e, cats):.3f}  centred={purity(ec, cats):.3f}")

    from sentence_transformers import SentenceTransformer

    st = SentenceTransformer(MINILM_ID, device=device())
    mini = l2(st.encode(labels, batch_size=256, convert_to_numpy=True, normalize_embeddings=True))
    print(f"  MiniLM          raw={purity(mini, cats):.3f}  centred={purity(centre(mini)[0], cats):.3f}")

    best = max(variants, key=lambda n: purity(centre(variants[n])[0], cats))
    emb, _ = centre(variants[best])
    print(f"  -> best CLIP template set: {best}\n")

    per_cat = []
    from common import knn
    nn = knn(emb, 10)
    for c in meta:
        m = cats == c["id"]
        per_cat.append((float((cats[nn[m]] == c["id"]).mean()), c["name"]))
    print("  per-category purity:", ", ".join(f"{n} {p:.2f}" for p, n in sorted(per_cat)))

    # ---- Gate 4 -------------------------------------------------------------
    print("\nGATE 4  fusion: nearest concepts to slerp(A, B, t), A and B excluded")
    for a, b in FUSION_PAIRS:
        if a not in lower or b not in lower:
            print(f"  (skipping {a}/{b}: not in vocabulary)")
            continue
        ia, ib = lower[a], lower[b]
        row = []
        for t in (0.25, 0.5, 0.75):
            v = l2(slerp(emb[ia], emb[ib], t))
            sim = emb @ v
            sim[[ia, ib]] = -1
            top = np.argsort(-sim)[:5]
            row.append(f"t={t}: " + ", ".join(labels[j] for j in top))
        print(f"  {a} + {b}  (cos {emb[ia] @ emb[ib]:.2f})\n     " + "\n     ".join(row))

    # ---- Gate 5 -------------------------------------------------------------
    print("\nGATE 5  per-layer purity by pooling (layer 0 = token embeddings)")
    eos, mean = clip_text_layers(model, proc, labels)
    print("  layer   eos    mean")
    for layer in range(eos.shape[0]):
        pe = purity(centre(l2(eos[layer]))[0], cats)
        pm = purity(centre(l2(mean[layer]))[0], cats)
        print(f"  {layer:5d}  {pe:.3f}  {pm:.3f}")


if __name__ == "__main__":
    main()
