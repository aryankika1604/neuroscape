// Vector maths on the full 512-d embeddings. All similarity in the app is
// computed here, never from 3D positions.

const PLACE_NEIGHBOURS = 8;      // how many nearest neighbours decide where a new vector goes
const PLACE_SHARPNESS = 4;       // higher = the best match counts for more of the position
const TINY_ANGLE = 1e-5;         // two vectors closer than this (in radians) count as the same

/** Scale a vector to length 1, in place. */
export function normalize(vector) {
  let sumOfSquares = 0;
  for (let i = 0; i < vector.length; i++) sumOfSquares += vector[i] * vector[i];
  const length = Math.sqrt(sumOfSquares) || 1;      // a vector of zeros is left as it is
  for (let i = 0; i < vector.length; i++) vector[i] /= length;
  return vector;
}

/**
 * Dot product: multiply two vectors number by number and add up.
 * For two vectors of length 1 this is their cosine similarity (1 = same direction, 0 = unrelated).
 */
export function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

/**
 * Spherical interpolation between two unit vectors: the point a share `t` of the way from
 * `a` to `b` along the arc between them (t = 0 gives a, t = 1 gives b).
 * A straight-line mix would cut through the inside of the sphere and come out shorter than 1;
 * walking along the arc keeps the length at 1, like every stored vector.
 * With angle = the angle between a and b:
 *     result = sin((1 - t) * angle) / sin(angle) * a  +  sin(t * angle) / sin(angle) * b
 */
export function slerp(a, b, t, out = new Float32Array(a.length)) {
  const cosine = Math.min(1, Math.max(-1, dot(a, b)));
  const angle = Math.acos(cosine);
  if (angle < TINY_ANGLE) {
    out.set(a);
    return out;
  }
  const sinAngle = Math.sin(angle);
  const weightA = Math.sin((1 - t) * angle) / sinAngle;
  const weightB = Math.sin(t * angle) / sinAngle;
  for (let i = 0; i < a.length; i++) out[i] = weightA * a[i] + weightB * b[i];
  return out;
}

/** Bring a raw model output into the stored space: subtract the modality mean, renormalise. */
export function centre(raw, mean) {
  const centred = new Float32Array(raw.length);
  for (let i = 0; i < centred.length; i++) centred[i] = raw[i] - mean[i];
  return normalize(centred);
}

/** All the embedding vectors, stored one after another in a single long array. */
export class Space {
  /** `initial` holds the vectors known at the start; the rest of the room is for vectors added later. */
  constructor(dim, capacity, initial) {
    this.dim = dim;                  // numbers per vector (512)
    this.capacity = capacity;        // how many vectors fit
    this.vecs = new Float32Array(capacity * dim);
    this.vecs.set(initial);
    this.count = initial.length / dim;
    this._sims = new Float32Array(capacity);      // reused result of sims()
  }

  /** The vector of item i (a view into the long array, not a copy). */
  vec(i) {
    return this.vecs.subarray(i * this.dim, (i + 1) * this.dim);
  }

  /** Store one more vector. Returns its index. */
  add(vector) {
    if (this.count >= this.capacity) throw new Error('universe is full');
    this.vecs.set(vector, this.count * this.dim);
    const index = this.count;
    this.count += 1;
    return index;
  }

  /**
   * Cosine similarity of `query` against every stored vector. All vectors have length 1,
   * so the cosine of the angle between two of them is simply their dot product.
   * The result is a shared array that the next call overwrites.
   */
  sims(query) {
    const { vecs, dim, count } = this;
    const similarities = this._sims;
    for (let i = 0; i < count; i++) {
      const start = i * dim;
      let sum = 0;
      for (let j = 0; j < dim; j++) sum += vecs[start + j] * query[j];
      similarities[i] = sum;
    }
    return similarities;
  }

  /**
   * The k most similar items, best first, as [{ i: index, s: similarity }].
   * `skip` is an optional function: items for which skip(index) is true are left out.
   */
  topK(query, k, skip) {
    const similarities = this.sims(query);
    const best = [];                                // kept sorted, most similar first
    for (let i = 0; i < this.count; i++) {
      const similarity = similarities[i];
      const listIsFull = best.length === k;
      if (listIsFull && similarity <= best[k - 1].s) continue;      // not better than the worst one kept
      if (skip && skip(i)) continue;
      // walk up the list to the place where this item belongs
      let place = best.length;
      while (place > 0 && best[place - 1].s < similarity) place--;
      best.splice(place, 0, { i, s: similarity });
      if (best.length > k) best.pop();
    }
    return best;
  }
}

/**
 * Position for a vector that was never part of the layout: a similarity-weighted
 * average of where its nearest neighbours sit. Works in any layout, so it is used
 * for new concepts, uploads and search probes.
 *
 * `positions` is a flat x, y, z array (one of the layouts). Returns { pos: [x, y, z], neighbours }.
 */
export function place(space, query, positions, { anchor = 1, skip } = {}) {
  const neighbours = space.topK(query, PLACE_NEIGHBOURS, skip);
  const position = [0, 0, 0];
  if (!neighbours.length) return { pos: position, neighbours };

  // Weighted average: position = sum(weight * neighbour position) / sum(weight).
  // Weights fall off with rank relative to the spread of the top k, so the rule behaves
  // the same for text queries (similarities around 0.3 to 0.7) and for images matched
  // against text (around 0.15 to 0.3). A clear winner dominates; a near tie is averaged.
  const bestSimilarity = neighbours[0].s;
  const worstSimilarity = neighbours[neighbours.length - 1].s;
  const spread = Math.max(bestSimilarity - worstSimilarity, 1e-6);
  let weightSum = 0;
  for (const { i, s } of neighbours) {
    const weight = Math.exp((-PLACE_SHARPNESS * (bestSimilarity - s)) / spread);
    position[0] += weight * positions[i * 3];
    position[1] += weight * positions[i * 3 + 1];
    position[2] += weight * positions[i * 3 + 2];
    weightSum += weight;
  }
  position[0] /= weightSum;
  position[1] /= weightSum;
  position[2] /= weightSum;

  // `anchor` < 1 keeps the result close to the single best match and lets the others only
  // nudge it. New stars use this so that they always appear beside their closest concept,
  // even when the remaining matches are scattered across the universe.
  if (anchor < 1) {
    const bestStart = neighbours[0].i * 3;
    for (let axis = 0; axis < 3; axis++) {
      const bestCoordinate = positions[bestStart + axis];
      position[axis] = bestCoordinate + anchor * (position[axis] - bestCoordinate);
    }
  }
  return { pos: position, neighbours };
}
