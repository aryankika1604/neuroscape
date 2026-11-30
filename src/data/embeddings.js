// Vector maths on the full 512-d embeddings. All similarity in the app is
// computed here, never from 3D positions. Written with AI assistance (Claude Code).

export function normalize(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  for (let i = 0; i < v.length; i++) v[i] /= s;
  return v;
}

export function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Spherical interpolation between two unit vectors. */
export function slerp(a, b, t, out = new Float32Array(a.length)) {
  const c = Math.min(1, Math.max(-1, dot(a, b)));
  const omega = Math.acos(c);
  if (omega < 1e-5) { out.set(a); return out; }
  const so = Math.sin(omega);
  const wa = Math.sin((1 - t) * omega) / so;
  const wb = Math.sin(t * omega) / so;
  for (let i = 0; i < a.length; i++) out[i] = wa * a[i] + wb * b[i];
  return out;
}

/** Bring a raw model output into the stored space: subtract the modality mean, renormalise. */
export function centre(raw, mean) {
  const v = new Float32Array(raw.length);
  for (let i = 0; i < v.length; i++) v[i] = raw[i] - mean[i];
  return normalize(v);
}

export class Space {
  constructor(dim, capacity, initial) {
    this.dim = dim;
    this.capacity = capacity;
    this.vecs = new Float32Array(capacity * dim);
    this.vecs.set(initial);
    this.count = initial.length / dim;
    this._sims = new Float32Array(capacity);
  }

  vec(i) { return this.vecs.subarray(i * this.dim, (i + 1) * this.dim); }

  add(v) {
    if (this.count >= this.capacity) throw new Error('universe is full');
    this.vecs.set(v, this.count * this.dim);
    return this.count++;
  }

  /** Cosine similarity of q against every stored vector (all are unit length). */
  sims(q, out = this._sims) {
    const { vecs, dim, count } = this;
    for (let i = 0, o = 0; i < count; i++, o += dim) {
      let s = 0;
      for (let j = 0; j < dim; j++) s += vecs[o + j] * q[j];
      out[i] = s;
    }
    return out;
  }

  /** k most similar items. `skip` is an optional predicate or Set of indices to leave out. */
  topK(q, k, skip) {
    const sims = this.sims(q);
    const isSkipped = !skip ? null : (typeof skip === 'function' ? skip : (i) => skip.has(i));
    const best = [];
    for (let i = 0; i < this.count; i++) {
      const s = sims[i];
      if (best.length === k && s <= best[k - 1].s) continue;
      if (isSkipped && isSkipped(i)) continue;
      let p = best.length;
      while (p > 0 && best[p - 1].s < s) p--;
      best.splice(p, 0, { i, s });
      if (best.length > k) best.pop();
    }
    return best;
  }
}

/**
 * Position for a vector that was never part of the layout: a similarity-weighted
 * average of where its nearest neighbours sit. Works in any layout, so it is used
 * for new concepts, uploads, search probes and every sample of a fusion path.
 */
export function place(space, q, positions, { k = 8, sharpness = 4, anchor = 1, skip } = {}) {
  const nb = space.topK(q, k, skip);
  const out = [0, 0, 0];
  if (!nb.length) return { pos: out, neighbours: nb };
  // Weights fall off with rank relative to the spread of the top k, so the rule behaves
  // the same for text queries (similarities around 0.3 to 0.7) and for images matched
  // against text (around 0.15 to 0.3). A clear winner dominates; a near tie is averaged.
  const top = nb[0].s;
  const span = Math.max(top - nb[nb.length - 1].s, 1e-6);
  let wsum = 0;
  for (const { i, s } of nb) {
    const w = Math.exp((-sharpness * (top - s)) / span);
    out[0] += w * positions[i * 3];
    out[1] += w * positions[i * 3 + 1];
    out[2] += w * positions[i * 3 + 2];
    wsum += w;
  }
  out[0] /= wsum; out[1] /= wsum; out[2] /= wsum;
  // `anchor` < 1 keeps the result close to the single best match and lets the others only
  // nudge it. New stars use this so that they always appear beside their closest concept,
  // even when the remaining matches are scattered across the universe.
  if (anchor < 1) {
    const b = nb[0].i * 3;
    for (let a = 0; a < 3; a++) out[a] = positions[b + a] + anchor * (out[a] - positions[b + a]);
  }
  return { pos: out, neighbours: nb };
}
