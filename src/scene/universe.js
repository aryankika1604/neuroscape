// The Universe owns every per-item array (embeddings, layouts, colours, state) and
// the morph mechanism shared by all renderables:
//
//     position on screen = mix(a, b, mix)
//
// `a` and `b` are uploaded to the GPU as two vertex attributes; `cur` is the same
// blend kept on the CPU for picking, labels and generated geometry.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { Space, place } from '../data/embeddings.js';
import { easeInOut } from '../core/state.js';

export const KIND = { TEXT: 0, IMAGE: 1, USER_TEXT: 2, USER_IMAGE: 3 };
export const isImageKind = (k) => k === KIND.IMAGE || k === KIND.USER_IMAGE;
export const STATE = { NORMAL: 0, NEIGHBOUR: 1, SELECTED: 2, HIT: 3 };

export const USER_ATLAS = { size: 1024, tile: 128, cols: 8 };

export class Universe {
  constructor(data, extra = 192) {
    const m = data.meta;
    this.meta = m;
    this.nText = m.nText;
    this.baseCount = m.count;
    this.count = m.count;
    this.capacity = m.count + extra;
    const C = this.capacity;

    this.categories = m.categories.map((c) => ({ ...c, rgb: new THREE.Color(c.color) }));
    this.labels = m.labels.slice();
    this.cats = new Uint8Array(C);
    this.cats.set(m.cats);
    this.credits = data.credits;
    this.space = new Space(m.dim, C, data.emb);
    this.means = { text: data.means.subarray(0, m.dim), image: data.means.subarray(m.dim, 2 * m.dim) };

    const pad = (src, size = 1) => { const a = new Float32Array(C * size); a.set(src); return a; };
    this.trustBy = { umap: pad(data.trustUmap), pca: pad(data.trustPca) };
    this.layouts = { umap: pad(data.umap, 3), pca: pad(data.pca, 3) };
    // One layout per text-encoder layer. Items that are not text keep their UMAP position.
    this.layerLayouts = [];
    for (let l = 0; l < m.nLayers; l++) {
      const a = new Float32Array(this.layouts.umap);
      a.set(data.layers.subarray(l * m.nText * 3, (l + 1) * m.nText * 3));
      this.layerLayouts.push(a);
    }

    // ---- per-item arrays shared with the GPU ----
    this._arrays = {
      a: [new Float32Array(C * 3), 3], b: [new Float32Array(C * 3), 3],
      color: [new Float32Array(C * 3), 3], kind: [new Float32Array(C), 1],
      state: [new Float32Array(C), 1], seed: [new Float32Array(C), 1],
      birth: [new Float32Array(C).fill(-100), 1], id: [new Float32Array(C), 1],
      cat: [new Float32Array(C), 1], trust: [new Float32Array(C), 1],
      tile: [new Float32Array(C * 4), 4],
    };
    this._attrs = Object.fromEntries(Object.keys(this._arrays).map((k) => [k, []]));
    for (const k of Object.keys(this._arrays)) this[k === 'state' ? 'stateArr' : k] = this._arrays[k][0];
    this.cur = new Float32Array(C * 3);

    const at = m.atlas;
    for (let i = 0; i < this.count; i++) {
      const c = this.categories[this.cats[i]].rgb;
      this.color.set([c.r, c.g, c.b], i * 3);
      this.kind[i] = i < this.nText ? KIND.TEXT : KIND.IMAGE;
      this.seed[i] = fract(Math.sin(i * 12.9898) * 43758.5453);
      this.id[i] = i;
      this.cat[i] = this.cats[i];
      if (i >= this.nText && at) {
        const j = i - this.nText;
        const col = j % at.cols, row = Math.floor(j / at.cols);
        this.tile.set([col / at.cols, 1 - (row + 1) / at.rows, 1 / at.cols, 1 / at.rows], i * 4);
      }
    }
    this.trustLayout = 'umap';
    this._arrays.trust[0].set(this.trustBy.umap);

    // ---- morph state ----
    this.mix = 1;
    this.moved = true;       // true on frames where `cur` changed
    this.stamp = 0;          // increments whenever `cur` changes
    this._anim = null;
    this.target = this.layouts.umap;
    this.a.set(this.target);
    this.b.set(this.target);
    this.cur.set(this.target);
    this._centroids = null;
    this._centroidStamp = -1;
    this.userSlots = 0;
  }

  /** Create a GPU attribute over one of the shared arrays. */
  attribute(name, instanced = false) {
    const [arr, size] = this._arrays[name];
    const attr = instanced ? new THREE.InstancedBufferAttribute(arr, size) : new THREE.BufferAttribute(arr, size);
    attr.setUsage(THREE.DynamicDrawUsage);
    this._attrs[name].push(attr);
    return attr;
  }

  touch(...names) {
    for (const n of names) for (const attr of this._attrs[n]) attr.needsUpdate = true;
  }

  // ------------------------------------------------------------- morphing

  /** Animate every item from where it is now to `target` (a Float32Array of xyz). */
  morphTo(target, duration = 1.8, ease = easeInOut) {
    this.a.set(this.cur);
    this.b.set(target);
    this.target = target;
    this.mix = 0;
    this._anim = { t: 0, duration, ease };
    this.touch('a', 'b');
  }

  /** Show an exact blend of two layouts (used by the layer slider while scrubbing). */
  setBlend(A, B, f) {
    if (this._blendA !== A || this._blendB !== B || this._anim) {
      this.a.set(A);
      this.b.set(B);
      this._blendA = A;
      this._blendB = B;
      this._anim = null;
      this.touch('a', 'b');
    }
    this.target = f < 0.5 ? A : B;
    this.mix = f;
    this._recompute();
  }

  get animating() { return this._anim !== null; }

  update(dt) {
    if (!this._anim) return;
    this._blendA = this._blendB = null;
    const an = this._anim;
    an.t = Math.min(1, an.t + dt / an.duration);
    this.mix = an.ease(an.t);
    if (an.t >= 1) this._anim = null;
    this._recompute();
  }

  _recompute() {
    const { a, b, cur, mix } = this;
    const n = this.count * 3;
    for (let i = 0; i < n; i++) cur[i] = a[i] + (b[i] - a[i]) * mix;
    this.moved = true;
    this.stamp++;
  }

  position(i, out = new THREE.Vector3()) {
    return out.fromArray(this.cur, i * 3);
  }

  /** Mean position and spread of each category (text items of the original set). */
  centroids() {
    if (this._centroidStamp === this.stamp) return this._centroids;
    const nc = this.categories.length;
    const sum = new Float32Array(nc * 3), cnt = new Float32Array(nc), spread = new Float32Array(nc);
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      sum[c * 3] += this.cur[i * 3]; sum[c * 3 + 1] += this.cur[i * 3 + 1]; sum[c * 3 + 2] += this.cur[i * 3 + 2];
      cnt[c]++;
    }
    for (let c = 0; c < nc; c++) { sum[c * 3] /= cnt[c]; sum[c * 3 + 1] /= cnt[c]; sum[c * 3 + 2] /= cnt[c]; }
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      spread[c] += Math.hypot(this.cur[i * 3] - sum[c * 3], this.cur[i * 3 + 1] - sum[c * 3 + 1], this.cur[i * 3 + 2] - sum[c * 3 + 2]);
    }
    for (let c = 0; c < nc; c++) spread[c] /= cnt[c];
    this._centroids = { pos: sum, spread };
    this._centroidStamp = this.stamp;
    return this._centroids;
  }

  // ---------------------------------------------------------- similarity

  /**
   * Nearest items to a vector in the full embedding space (never from 3D distance).
   * Text and images are ranked separately: within one modality similarities are
   * directly comparable, across modalities they sit on a lower scale, so a single
   * ranking would bury one kind under the other. `rel` is the similarity rescaled
   * to 0..1 within its own group, for drawing.
   */
  nearest(vec, { kText = 9, kImage = 3, minImage = 0.2, skip = () => false } = {}) {
    const rank = (k, wantImage) => {
      if (!k) return [];
      let list = this.space.topK(vec, k, (j) => skip(j) || isImageKind(this.kind[j]) !== wantImage);
      // there is not a picture of everything: drop images that are not actually close
      if (wantImage) list = list.filter((n) => n.s >= minImage);
      if (!list.length) return list;
      const lo = Math.min(...list.map((n) => n.s)), hi = Math.max(...list.map((n) => n.s));
      for (const n of list) { n.rel = hi > lo ? (n.s - lo) / (hi - lo) : 1; n.image = wantImage; }
      return list;
    };
    return [...rank(kText, false), ...rank(kImage, true)];
  }

  neighbours(i, opts = {}) {
    return this.nearest(this.space.vec(i), { ...opts, skip: (j) => j === i });
  }

  setTrustLayout(name) {
    if (!this.trustBy[name] || this.trustLayout === name) return;
    this.trustLayout = name;
    this._arrays.trust[0].set(this.trustBy[name]);
    this.touch('trust');
  }

  // ------------------------------------------------------------ states

  clearStates() { this.stateArr.fill(0, 0, this.count); this.touch('state'); }

  setStates(pairs) {
    this.stateArr.fill(0, 0, this.count);
    for (const [i, s] of pairs) this.stateArr[i] = s;
    this.touch('state');
  }

  // ------------------------------------------------------------- growth

  /** Add a new item whose vector is already centred + normalised. Returns its index. */
  add({ label, vec, kind, tile, now, extraLayouts = [] }) {
    const i = this.space.add(vec);
    // Layouts are built from text concepts and images are projected into them (pipeline/build.py),
    // so a new item of either kind is placed among its nearest *text* concepts.
    const older = (j) => j >= i || isImageKind(this.kind[j]);
    const jitter = () => (Math.random() - 0.5) * 3.5;

    let nearest = null;
    for (const name of ['umap', 'pca']) {
      const L = this.layouts[name];
      const { pos, neighbours } = place(this.space, vec, L, { skip: older, anchor: 0.25 });
      nearest = nearest ?? neighbours;
      L.set([pos[0] + jitter(), pos[1] + jitter(), pos[2] + jitter()], i * 3);
      this.trustBy[name][i] = this._trustOf(i, L, neighbours);
    }
    const u = this.layouts.umap.subarray(i * 3, i * 3 + 3);
    for (const L of [...this.layerLayouts, ...extraLayouts]) L.set(u, i * 3);

    // Inherit the category of the most similar existing concepts (majority of the top 5).
    const votes = new Map();
    for (const nb of nearest.slice(0, 5)) votes.set(this.cats[nb.i], (votes.get(this.cats[nb.i]) ?? 0) + nb.s);
    const cat = [...votes.entries()].sort((x, y) => y[1] - x[1])[0][0];

    this.count = this.space.count;
    this.labels[i] = label;
    this.cats[i] = cat;
    this.cat[i] = cat;
    this.kind[i] = kind;
    this.id[i] = i;
    this.seed[i] = Math.random();
    this.birth[i] = now;
    const c = this.categories[cat].rgb;
    this.color.set([c.r, c.g, c.b], i * 3);
    if (tile) this.tile.set(tile, i * 4);
    this._arrays.trust[0][i] = this.trustBy[this.trustLayout][i];

    const p = this.target.subarray(i * 3, i * 3 + 3);
    this.a.set(p, i * 3); this.b.set(p, i * 3); this.cur.set(p, i * 3);
    this.stamp++;
    this.moved = true;
    this.touch('a', 'b', 'color', 'kind', 'state', 'seed', 'birth', 'id', 'cat', 'trust', 'tile');
    return i;
  }

  _trustOf(i, L, trueNb) {
    // Share of the true neighbours that are also among the k nearest in this 3D layout.
    const k = trueNb.length;
    const x = L[i * 3], y = L[i * 3 + 1], z = L[i * 3 + 2];
    const d = [];
    for (let j = 0; j < i; j++) d.push([Math.hypot(L[j * 3] - x, L[j * 3 + 1] - y, L[j * 3 + 2] - z), j]);
    d.sort((p, q) => p[0] - q[0]);
    const near = new Set(d.slice(0, k).map((e) => e[1]));
    return trueNb.filter((nb) => near.has(nb.i)).length / k;
  }

  /** How well the current 3D layout keeps item i's true neighbours close (0..1). */
  trustOf(i) { return this.trustBy[this.trustLayout][i]; }

  find(label) {
    const q = label.trim().toLowerCase();
    for (let i = 0; i < this.count; i++) if (this.labels[i].toLowerCase() === q && !isImageKind(this.kind[i])) return i;
    return -1;
  }
}

function fract(x) { return x - Math.floor(x); }
