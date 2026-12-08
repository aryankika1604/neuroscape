// The Universe owns every per-item array (embeddings, layouts, colours, state) and
// the morph mechanism shared by all renderables:
//
//     position on screen = mix(a, b, mix)
//
// `a` and `b` are uploaded to the GPU as two vertex attributes; `cur` is the same
// blend kept on the CPU for picking, labels and generated geometry.

import * as THREE from 'three';
import { Space, place } from '../data/embeddings.js';
import { easeInOut } from '../core/state.js';

export const KIND = { TEXT: 0, IMAGE: 1, USER_TEXT: 2, USER_IMAGE: 3 };
export const STATE = { NORMAL: 0, NEIGHBOUR: 1, SELECTED: 2, HIT: 3 };

export const USER_ATLAS = { size: 1024, tile: 128, cols: 8 };

const EXTRA_ITEMS = 192;             // room for this many concepts and images added by the user
const NOT_BORN = -100;               // "birth time" of items that were there from the start
const MIN_IMAGE_SIMILARITY = 0.2;    // images less similar than this are not listed as neighbours
const NEW_ITEM_ANCHOR = 0.25;        // how far a new item may move away from its best match (see place())
const NEW_ITEM_JITTER = 3.5;         // a new item is shifted by up to half of this, so it never sits exactly on another
const CATEGORY_VOTERS = 5;           // a new item takes the category of its 5 most similar concepts

/** True for photographs: the curated ones and the ones the user dropped in. */
export function isImageKind(kind) {
  return kind === KIND.IMAGE || kind === KIND.USER_IMAGE;
}

export class Universe {
  /** `data` is what loadUniverse() returns: the settings (meta) and the arrays of numbers. */
  constructor(data) {
    const meta = data.meta;
    this.meta = meta;
    this.nText = meta.nText;
    this.baseCount = meta.count;
    this.count = meta.count;
    this.capacity = meta.count + EXTRA_ITEMS;

    this.categories = [];
    for (const category of meta.categories) {
      this.categories.push({ ...category, rgb: new THREE.Color(category.color) });
    }
    this.labels = meta.labels.slice();
    this.cats = new Uint8Array(this.capacity);          // category index of every item
    this.cats.set(meta.cats);
    this.credits = data.credits;
    this.space = new Space(meta.dim, this.capacity, data.emb);
    // The average vector of all texts and of all images (a new vector has its average subtracted).
    this.means = { text: data.means.subarray(0, meta.dim), image: data.means.subarray(meta.dim, 2 * meta.dim) };

    this._loadLayouts(data);
    this._createItemArrays();
    this._fillItemArrays();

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
  }

  /** Copy the layouts and trust scores into arrays that also have room for added items. */
  _loadLayouts(data) {
    const meta = this.meta;
    const capacity = this.capacity;
    this.trustBy = { umap: padded(data.trustUmap, capacity, 1), pca: padded(data.trustPca, capacity, 1) };
    this.layouts = { umap: padded(data.umap, capacity, 3), pca: padded(data.pca, capacity, 3) };
    // One layout per text-encoder layer. Items that are not text keep their UMAP position.
    this.layerLayouts = [];
    const numbersPerLayer = meta.nText * 3;
    for (let layer = 0; layer < meta.nLayers; layer++) {
      const layout = new Float32Array(this.layouts.umap);
      layout.set(data.layers.subarray(layer * numbersPerLayer, (layer + 1) * numbersPerLayer));
      this.layerLayouts.push(layout);
    }
  }

  /** Make the per-item arrays that are shared with the GPU. */
  _createItemArrays() {
    const capacity = this.capacity;
    // name -> [the array, how many numbers each item has in it]
    this._arrays = {
      a: [new Float32Array(capacity * 3), 3],             // position the morph starts from
      b: [new Float32Array(capacity * 3), 3],             // position the morph goes to
      color: [new Float32Array(capacity * 3), 3],
      kind: [new Float32Array(capacity), 1],              // one of KIND
      state: [new Float32Array(capacity), 1],             // one of STATE
      seed: [new Float32Array(capacity), 1],              // a random number per item, for twinkle and drift
      birth: [new Float32Array(capacity).fill(NOT_BORN), 1],   // time the item was added
      id: [new Float32Array(capacity), 1],                // the item's own index
      cat: [new Float32Array(capacity), 1],               // category index
      trust: [new Float32Array(capacity), 1],             // how well the 3D map keeps its true neighbours
      tile: [new Float32Array(capacity * 4), 4],          // where an image's picture is in the atlas
    };
    // name -> the GPU attributes made from that array (see attribute())
    this._attrs = {};
    for (const name of Object.keys(this._arrays)) this._attrs[name] = [];

    this.a = this._arrays.a[0];
    this.b = this._arrays.b[0];
    this.color = this._arrays.color[0];
    this.kind = this._arrays.kind[0];
    this.stateArr = this._arrays.state[0];
    this.seed = this._arrays.seed[0];
    this.birth = this._arrays.birth[0];
    this.id = this._arrays.id[0];
    this.cat = this._arrays.cat[0];
    this.trust = this._arrays.trust[0];
    this.tile = this._arrays.tile[0];
    this.cur = new Float32Array(capacity * 3);            // where every item is right now (CPU only)
  }

  /** Fill in colour, kind, seed and atlas tile for the items that come from the data files. */
  _fillItemArrays() {
    const atlas = this.meta.atlas;
    for (let i = 0; i < this.count; i++) {
      const rgb = this.categories[this.cats[i]].rgb;
      this.color.set([rgb.r, rgb.g, rgb.b], i * 3);
      this.kind[i] = i < this.nText ? KIND.TEXT : KIND.IMAGE;
      // a repeatable "random" number between 0 and 1 for each item
      this.seed[i] = fract(Math.sin(i * 12.9898) * 43758.5453);
      this.id[i] = i;
      this.cat[i] = this.cats[i];
      if (i >= this.nText && atlas) {
        // images come after the texts; picture number j is in column `column`, row `row` of the atlas grid
        const j = i - this.nText;
        const column = j % atlas.cols;
        const row = Math.floor(j / atlas.cols);
        // [left, bottom, width, height] in texture coordinates (0..1, with 0 at the bottom)
        this.tile.set([column / atlas.cols, 1 - (row + 1) / atlas.rows, 1 / atlas.cols, 1 / atlas.rows], i * 4);
      }
    }
    this.trustLayout = 'umap';
    this.trust.set(this.trustBy.umap);
  }

  /** Create a GPU attribute over one of the shared arrays. */
  attribute(name, instanced = false) {
    const [array, itemSize] = this._arrays[name];
    let attribute;
    if (instanced) attribute = new THREE.InstancedBufferAttribute(array, itemSize);
    else attribute = new THREE.BufferAttribute(array, itemSize);
    attribute.setUsage(THREE.DynamicDrawUsage);
    this._attrs[name].push(attribute);
    return attribute;
  }

  /** Mark the named arrays as changed, so they are sent to the GPU again. */
  touch(...names) {
    for (const name of names) {
      for (const attribute of this._attrs[name]) attribute.needsUpdate = true;
    }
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
  setBlend(layoutA, layoutB, fraction) {
    // the two layouts are only uploaded again when they are not the ones already there
    if (this._blendA !== layoutA || this._blendB !== layoutB || this._anim) {
      this.a.set(layoutA);
      this.b.set(layoutB);
      this._blendA = layoutA;
      this._blendB = layoutB;
      this._anim = null;
      this.touch('a', 'b');
    }
    this.target = fraction < 0.5 ? layoutA : layoutB;
    this.mix = fraction;
    this._recompute();
  }

  get animating() { return this._anim !== null; }

  /** Called every frame: move a running morph forward by `dt` seconds. */
  update(dt) {
    if (!this._anim) return;
    this._blendA = null;
    this._blendB = null;
    const anim = this._anim;
    anim.t = Math.min(1, anim.t + dt / anim.duration);
    this.mix = anim.ease(anim.t);
    if (anim.t >= 1) this._anim = null;
    this._recompute();
  }

  /** cur = a + (b - a) * mix: the same linear blend the shaders do, kept on the CPU. */
  _recompute() {
    const { a, b, cur, mix } = this;
    const numbers = this.count * 3;
    for (let n = 0; n < numbers; n++) cur[n] = a[n] + (b[n] - a[n]) * mix;
    this.moved = true;
    this.stamp++;
  }

  /** Where item i is right now. */
  position(i, out = new THREE.Vector3()) {
    return out.fromArray(this.cur, i * 3);
  }

  /**
   * Mean position and spread of each category (text items of the original set).
   * Returns { pos: flat xyz per category, spread: average distance from that middle per category }.
   * The result is kept until the items move again.
   */
  centroids() {
    if (this._centroidStamp === this.stamp) return this._centroids;
    const categoryCount = this.categories.length;
    const cur = this.cur;
    const middle = new Float32Array(categoryCount * 3);
    const members = new Float32Array(categoryCount);
    const spread = new Float32Array(categoryCount);
    // middle of a category = the sum of its items' positions divided by how many there are
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      middle[c * 3] += cur[i * 3];
      middle[c * 3 + 1] += cur[i * 3 + 1];
      middle[c * 3 + 2] += cur[i * 3 + 2];
      members[c]++;
    }
    for (let c = 0; c < categoryCount; c++) {
      middle[c * 3] /= members[c];
      middle[c * 3 + 1] /= members[c];
      middle[c * 3 + 2] /= members[c];
    }
    // spread = the average distance of its items from that middle
    for (let i = 0; i < this.nText; i++) {
      const c = this.cats[i];
      spread[c] += Math.hypot(cur[i * 3] - middle[c * 3], cur[i * 3 + 1] - middle[c * 3 + 1], cur[i * 3 + 2] - middle[c * 3 + 2]);
    }
    for (let c = 0; c < categoryCount; c++) spread[c] /= members[c];
    this._centroids = { pos: middle, spread };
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
   * Returns [{ i, s, rel, image }]: first the texts, then the images.
   */
  nearest(vec, { kText = 9, kImage = 3, skip } = {}) {
    const texts = this._rank(vec, kText, false, skip);
    const images = this._rank(vec, kImage, true, skip);
    return [...texts, ...images];
  }

  /** The k most similar items of one kind (images or texts), without the ones `skip` names. */
  _rank(vec, k, wantImage, skip) {
    if (!k) return [];
    const kind = this.kind;
    // true for the items that must not be in the list
    function leaveOut(j) {
      if (skip && skip(j)) return true;
      return isImageKind(kind[j]) !== wantImage;
    }
    let list = this.space.topK(vec, k, leaveOut);
    // there is not a picture of everything: drop images that are not actually close
    if (wantImage) list = list.filter((item) => item.s >= MIN_IMAGE_SIMILARITY);
    if (!list.length) return list;

    let lowest = Infinity;
    let highest = -Infinity;
    for (const item of list) {
      lowest = Math.min(lowest, item.s);
      highest = Math.max(highest, item.s);
    }
    for (const item of list) {
      if (highest > lowest) item.rel = (item.s - lowest) / (highest - lowest);
      else item.rel = 1;
      item.image = wantImage;
    }
    return list;
  }

  /** The true neighbours of item i (the item itself is left out). */
  /**
   * The `count` stored words most similar to `vec`, most similar first, as { i, s }
   * (item index and cosine similarity). Only the words from the data files are looked at:
   * photos and phrases typed by the viewer are left out. `leaveOut` is one item that must
   * not be in the list (the word itself), or -1.
   */
  nearestWords(vec, count, leaveOut = -1) {
    const storedCount = this.baseCount;
    function skip(j) {
      return j === leaveOut || j >= storedCount;
    }
    return this._rank(vec, count, false, skip);
  }

  /**
   * Up to `count` stored photos most similar to `vec`, best match first, as { i, s }.
   * Only photos at or above the cut-off (MIN_IMAGE_SIMILARITY) are returned, so the list
   * can be shorter than `count`, or empty: there is not a photo of everything.
   */
  nearestPhotos(vec, count) {
    const storedCount = this.baseCount;
    function skip(j) {
      return j >= storedCount;
    }
    return this._rank(vec, count, true, skip);
  }

  neighbours(i, options = {}) {
    return this.nearest(this.space.vec(i), { ...options, skip: (j) => j === i });
  }

  /** Show the trust scores of another layout ('umap' or 'pca') in the honesty view. */
  setTrustLayout(name) {
    if (!this.trustBy[name] || this.trustLayout === name) return;
    this.trustLayout = name;
    this.trust.set(this.trustBy[name]);
    this.touch('trust');
  }

  // ------------------------------------------------------------ states

  /** Give the listed items a state (one of STATE) and every other item the normal state. `pairs` is [[index, state]]. */
  setStates(pairs) {
    this.stateArr.fill(0, 0, this.count);
    for (const [index, itemState] of pairs) this.stateArr[index] = itemState;
    this.touch('state');
  }

  // ------------------------------------------------------------- growth

  /** Add a new item whose vector is already centred + normalised. Returns its index. */
  add({ label, vec, kind, tile, now, extraLayouts = [] }) {
    const i = this.space.add(vec);
    const nearest = this._placeInLayouts(i, vec, extraLayouts);
    const category = this._voteCategory(nearest);

    this.count = this.space.count;
    this.labels[i] = label;
    this.cats[i] = category;
    this.cat[i] = category;
    this.kind[i] = kind;
    this.id[i] = i;
    this.seed[i] = Math.random();
    this.birth[i] = now;
    const rgb = this.categories[category].rgb;
    this.color.set([rgb.r, rgb.g, rgb.b], i * 3);
    if (tile) this.tile.set(tile, i * 4);
    this.trust[i] = this.trustBy[this.trustLayout][i];

    // the new item appears where the layout on screen puts it, without an animation
    const position = this.target.subarray(i * 3, i * 3 + 3);
    this.a.set(position, i * 3);
    this.b.set(position, i * 3);
    this.cur.set(position, i * 3);
    this.stamp++;
    this.moved = true;
    this.touch('a', 'b', 'color', 'kind', 'state', 'seed', 'birth', 'id', 'cat', 'trust', 'tile');
    return i;
  }

  /**
   * Give new item i a position in every layout and a trust score in the two main ones.
   * Returns its nearest concepts (the ones that placed it).
   */
  _placeInLayouts(i, vec, extraLayouts) {
    // Layouts are built from text concepts and images are projected into them (pipeline/build.py),
    // so a new item of either kind is placed among its nearest *text* concepts that were there before it.
    const kind = this.kind;
    // true for the items that must not place the new one: images, the new item itself and anything newer
    function notAnOlderConcept(j) {
      return j >= i || isImageKind(kind[j]);
    }

    let nearest = null;
    for (const name of ['umap', 'pca']) {
      const layout = this.layouts[name];
      const { pos, neighbours } = place(this.space, vec, layout, { skip: notAnOlderConcept, anchor: NEW_ITEM_ANCHOR });
      if (nearest === null) nearest = neighbours;
      layout.set([pos[0] + jitter(), pos[1] + jitter(), pos[2] + jitter()], i * 3);
      this.trustBy[name][i] = this._trustOf(i, layout, neighbours);
    }
    // in the per-layer layouts and the lens layout it simply sits at its UMAP position
    const umapPosition = this.layouts.umap.subarray(i * 3, i * 3 + 3);
    for (const layout of [...this.layerLayouts, ...extraLayouts]) layout.set(umapPosition, i * 3);
    return nearest;
  }

  /** Inherit the category of the most similar existing concepts (weighted majority of the top 5). */
  _voteCategory(nearest) {
    const votes = new Map();                     // category -> sum of the similarities of its voters
    for (const voter of nearest.slice(0, CATEGORY_VOTERS)) {
      const category = this.cats[voter.i];
      votes.set(category, (votes.get(category) ?? 0) + voter.s);
    }
    let winner;
    let mostVotes = -Infinity;
    for (const [category, total] of votes) {
      if (total > mostVotes) {
        winner = category;
        mostVotes = total;
      }
    }
    return winner;
  }

  /** Share of the true neighbours that are also among the k nearest in this 3D layout. */
  _trustOf(i, layout, trueNeighbours) {
    const k = trueNeighbours.length;
    const x = layout[i * 3];
    const y = layout[i * 3 + 1];
    const z = layout[i * 3 + 2];
    // distance in 3D from item i to every older item, nearest first
    const distances = [];
    for (let j = 0; j < i; j++) {
      const distance = Math.hypot(layout[j * 3] - x, layout[j * 3 + 1] - y, layout[j * 3 + 2] - z);
      distances.push({ distance, index: j });
    }
    distances.sort((first, second) => first.distance - second.distance);
    const nearIn3d = new Set();
    for (const entry of distances.slice(0, k)) nearIn3d.add(entry.index);

    let kept = 0;
    for (const neighbour of trueNeighbours) {
      if (nearIn3d.has(neighbour.i)) kept += 1;
    }
    return kept / k;
  }

  /** How well the current 3D layout keeps item i's true neighbours close (0..1). */
  trustOf(i) {
    return this.trustBy[this.trustLayout][i];
  }

  /** Index of the text item with this label (upper and lower case count as the same), or -1. */
  find(label) {
    const wanted = label.trim().toLowerCase();
    for (let i = 0; i < this.count; i++) {
      if (this.labels[i].toLowerCase() === wanted && !isImageKind(this.kind[i])) return i;
    }
    return -1;
  }
}

/** A copy of `source` in a new array with room for `capacity` items of `itemSize` numbers each. */
function padded(source, capacity, itemSize) {
  const array = new Float32Array(capacity * itemSize);
  array.set(source);
  return array;
}

/** A small random shift, so that a new item never sits exactly on top of another. */
function jitter() {
  return (Math.random() - 0.5) * NEW_ITEM_JITTER;
}

/** The part of a number after the decimal point. */
function fract(x) {
  return x - Math.floor(x);
}
