// A "trace" is everything recorded from one run of the language model over a few
// sentences (see pipeline/llm_trace.py): how much every token changed from layer to layer,
// cosine similarities computed in the full hidden dimension, attention weights, the
// logit-lens read-out, and 3D positions in one shared projection (used by the Space view).
// This module only decodes and indexes that file; it never invents or adjusts values.

const TYPES = { float32: Float32Array, int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array };

export function parseTrace(buffer) {
  const view = new DataView(buffer);
  const jsonLength = view.getUint32(0, true);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, jsonLength)));
  if (meta.format !== 2) throw new Error('This trace file is from an older version: rebuild it with pipeline/build_llm.py');
  let dataStart = 4 + jsonLength;
  dataStart += (8 - (dataStart % 8)) % 8;
  const arrays = {};
  for (const [name, a] of Object.entries(meta.arrays)) {
    const Type = TYPES[a.dtype];
    if (!Type) throw new Error(`Unsupported array type ${a.dtype}`);
    arrays[name] = new Type(buffer, dataStart + a.offset, a.shape.reduce((x, y) => x * y, 1));
  }
  return new Trace(meta, arrays);
}

export class Trace {
  constructor(meta, arrays) {
    this.meta = meta;
    this.arrays = arrays;
    this.L = meta.nLayers;            // transformer layers; states are indexed 0..L (0 = embeddings)
    this.H = meta.nHeads;
    this.N = meta.count;
    this.K = meta.topK;
    this.radius = meta.radius;

    // flat token list across sentences
    this.tokens = [];
    meta.sentences.forEach((s, k) => s.tokens.forEach((text, pos) => {
      this.tokens.push({ index: s.start + pos, text, id: s.ids[pos], sentence: k, pos, last: pos === s.tokens.length - 1 });
    }));
  }

  sentence(k) { return this.meta.sentences[k]; }

  /** xyz of token i at integer layer l. mode: 'centred' (each layer centred and scaled) or 'raw'. */
  positions(mode) { return mode === 'raw' ? this.arrays.posRaw : this.arrays.posCentred; }

  norm(layer, i) { return this.arrays.norms[layer * this.N + i]; }

  /**
   * How much token i changed between layer - 1 and layer: 1 - cosine of the two states in the
   * full hidden dimension. Layer 0 is the input and has nothing below it, so it returns 0.
   */
  change(layer, i) { return layer < 1 ? 0 : this.arrays.change[(layer - 1) * this.N + i]; }

  /** The same change as an angle in degrees: how far the state's direction turned. */
  turn(layer, i) { return Math.acos(Math.min(1, Math.max(-1, 1 - this.change(layer, i)))) * 180 / Math.PI; }

  /**
   * Top of the one linear scale used to draw `turn` (degrees): the largest turn on floors
   * 2 and up, first tokens of sentences left out. Floor 1 turns more than that for every
   * token (checked in pipeline/check_llm.py), so floor 1 is drawn at full.
   */
  get turnScale() { return this.meta.change.laterMaxDeg; }

  /**
   * How much token i changed on its way up to `layer`, as a share of that scale:
   * 0 = not at all, 1 = the full scale or more. Floor 0 is the input: nothing is below it.
   */
  changeShare(layer, i) {
    if (layer < 1) return 0;
    return Math.min(1, this.turn(layer, i) / this.turnScale);
  }

  /** Set when sentence 0 is sentence 1 re-run with one attention head switched off: { layer, head, before, after, beforeNow }. */
  get intervention() { return this.meta.intervention ?? null; }

  /** Guided reading of the example: [{ layer, sentence, pos, text, head? }] (may be empty). */
  get story() { return this.meta.story ?? []; }

  /** One line shown above the tower, e.g. "What word comes next?" ('' if the trace has none). */
  get question() { return this.meta.question ?? ''; }

  /**
   * The model's real next word after sentence k and the floor where it appears:
   * { floor, text, p }. From `floor` up, the top guess read off the last token is `text`
   * on every floor. Computed by the pipeline (llm_trace.answer_floor) and checked there.
   */
  answer(k) { return this.meta.sentences[k]?.answer ?? null; }

  /** Index of the token at position `pos` of sentence k. */
  at(k, pos) { return this.meta.sentences[k].start + pos; }

  /** The last token of sentence k: the one whose next word the model is about to predict. */
  lastOf(k) { const s = this.meta.sentences[k]; return s.start + s.tokens.length - 1; }

  meanNorm(layer) {
    // mean over tokens that are not first in their sentence (the first position is an outlier)
    let s = 0, n = 0;
    for (const t of this.tokens) if (t.pos > 0) { s += this.norm(layer, t.index); n++; }
    return n ? s / n : this.norm(layer, 0);
  }

  /** Cosine similarity of tokens i and j at a layer, from the full hidden dimension. */
  cos(layer, i, j, centred = false) {
    const a = centred ? this.arrays.cosCentred : this.arrays.cosRaw;
    return a[(layer * this.N + i) * this.N + j] / 32767;
  }

  /** Other tokens most similar to i at this layer: [{ i, s }], best first. */
  nearest(layer, i, k = 6, centred = false) {
    const out = [];
    for (let j = 0; j < this.N; j++) if (j !== i) out.push({ i: j, s: this.cos(layer, i, j, centred) });
    return out.sort((x, y) => y.s - x.s).slice(0, k);
  }

  /** Other occurrences of the same token id (in any sentence). */
  twins(i) {
    const id = this.tokens[i].id;
    return this.tokens.filter((t) => t.id === id && t.index !== i).map((t) => t.index);
  }

  /** Logit lens at a layer for token i: the top next-token candidates [{ text, p }]. */
  lens(layer, i) {
    const base = (layer * this.N + i) * this.K;
    const out = [];
    for (let k = 0; k < this.K; k++) out.push({ text: this.meta.vocab[this.arrays.lensId[base + k]], p: this.arrays.lensP[base + k] });
    return out;
  }

  /**
   * A number that identifies the top guess at a layer for token i. Two floors have the same
   * top guess exactly when these numbers are equal (comparing the text could be fooled by
   * two different tokens that are written the same).
   */
  topGuessId(layer, i) {
    return this.arrays.lensId[(layer * this.N + i) * this.K];
  }

  /** Floors (2 and up) on which the top guess for token i differs from the floor below. */
  guessChanges(i) {
    const floors = [];
    for (let layer = 2; layer <= this.L; layer++) {
      if (this.topGuessId(layer, i) !== this.topGuessId(layer - 1, i)) floors.push(layer);
    }
    return floors;
  }

  /** Logit-lens probability, at this layer, of the token that really comes next (null for a last token). */
  nextProb(layer, i) {
    return this.tokens[i].last ? null : this.arrays.nextP[layer * this.N + i];
  }

  /**
   * Attention of one sentence at transformer layer `layer` (1..L) as a T x T matrix,
   * row = the token doing the looking, column = the token looked at.
   * head = -1 averages over all heads. Returns null for layer 0 (embeddings have no attention).
   */
  attention(sentence, layer, head = -1) {
    if (layer < 1 || layer > this.L) return null;
    const a = this.arrays[`attn${sentence}`];
    const T = this.sentence(sentence).tokens.length;
    const out = new Float32Array(T * T);
    const block = T * T, layerBase = (layer - 1) * this.H * block;
    if (head >= 0) {
      for (let x = 0; x < block; x++) out[x] = a[layerBase + head * block + x] / 255;
    } else {
      for (let h = 0; h < this.H; h++) for (let x = 0; x < block; x++) out[x] += a[layerBase + h * block + x];
      for (let x = 0; x < block; x++) out[x] /= 255 * this.H;
    }
    return { T, data: out };
  }

  /**
   * Where token i looks at transformer layer `layer`: [{ i, w }] over the tokens of its own
   * sentence up to and including itself (a token cannot look ahead). head = -1 is the mean
   * of all heads. Returns null for layer 0.
   */
  attentionRow(i, layer, head = -1) {
    const tok = this.tokens[i];
    const A = this.attention(tok.sentence, layer, head);
    if (!A) return null;
    const start = this.sentence(tok.sentence).start, row = [];
    for (let j = 0; j <= tok.pos; j++) row.push({ i: start + j, w: A.data[tok.pos * A.T + j] });
    return row;
  }

  /** Attention head (0-based) that puts the most weight on `from` when token i looks at layer `layer`. */
  strongestHead(i, from, layer) {
    const tok = this.tokens[i], src = this.tokens[from];
    if (layer < 1 || layer > this.L || src.sentence !== tok.sentence) return -1;
    const a = this.arrays[`attn${tok.sentence}`], T = this.sentence(tok.sentence).tokens.length;
    let best = -1, bestW = -1;
    for (let h = 0; h < this.H; h++) {
      const w = a[((layer - 1) * this.H + h) * T * T + tok.pos * T + src.pos];
      if (w > bestW) { bestW = w; best = h; }
    }
    return best;
  }
}

/** True when a token continues the word before it (no leading space, not the first token). */
export function continuesWord(text, pos) {
  return pos > 0 && !/^[\s]/.test(text) && /^[\p{L}\p{N}]/u.test(text);
}

/** A token as plain reading text: the leading space is layout, not content. */
export function plainToken(text) {
  const t = text.replace(/\n/g, '↵').trim();
  return t === '' ? '␣' : t;
}

/** Visible form of a token: leading spaces and newlines made explicit. */
export function showToken(text) {
  return text.replace(/\n/g, '↵').replace(/^ /, '·').replace(/ /g, '␣') || '∅';
}
