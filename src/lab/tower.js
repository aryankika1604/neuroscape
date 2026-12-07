// The tower: the language model's own structure as a 3D scene.
//
// Position is structural only and carries no measured quantity:
//   x  where the token is written in the sentence (pieces of one word sit together)
//   y  the layer ("floor"): 0 at the bottom is the input, L at the top is the output
//   z  which sentence the token belongs to (one tower per sentence)
//
// Everything measured is drawn on top of that frame, one visual channel per quantity:
//   glow of a sphere, and thickness + brightness of the column below it
//        how far the token's state turned since the floor below (0 .. trace.turnScale degrees)
//   close up, the floor in focus shows word tiles instead (tiles.js): the same value is
//        the brightness of a tile and how far it is lifted off the floor. This lift is the
//        one place where height inside a floor is data; it is much smaller than a floor.
//   attention on the current floor (close up): the word tiles the selected token looks at
//        turn amber, and a thin line joins each of them to the selected token. How amber =
//        its share of that token's attention (one head, or the mean of all heads), relative
//        to the strongest word other than the first. The exact shares are printed by the view.
//   bridges between towers, joining the same token in two sentences on every floor
//        thickness and brightness = cosine similarity of the two states in the full
//        hidden dimension (0 = unrelated, 1 = identical)
// Selection and hover are rings, so that brightness never means anything but data.
//
// An intervention trace holds the same sentence twice: re-run with one attention head
// switched off, and untouched. The changed run is the tower; the untouched one is drawn
// behind it as a faint "ghost" from the changed floor up, joined to it by bridges.
//
// Reuses TubeBatch for all generated tubes and the Picker for ray casting; the floor,
// sphere, column and ring shaders are in shaders/tower.glsl.js.

import * as THREE from 'three';
import { TubeBatch, sampleBezier } from '../scene/tube.js';
import {
  floorVertex, floorFragment, tokenVertex, tokenFragment, columnVertex, columnFragment, ringVertex, ringFragment,
} from '../shaders/tower.glsl.js';
import { continuesWord, plainToken } from './trace.js';
import { WordTiles } from './tiles.js';
import { SENTENCE_COLORS } from './tokenScene.js';

export const DY = 7;                  // world units between two floors
export const DEPTH = 9;               // front-to-back size of a floor
const RADIUS = 1.0;            // every token sphere has the same size
export const TEXT = 2.3;              // height of the sentence text, world units
const CHAR = 1.5;                     // width given to one character of a token
const MIN_CHARS = 2;                  // a one-letter token still gets room for its sphere
const WORD_GAP = 2.4;                 // space between two words; pieces of one word get none
const MARGIN = 4;                     // floor overhang beyond the first and last token
const COLUMN = 0.06;                  // radius of a column whose token did not change at all
const COLUMN_GAIN = 0.3;              // extra radius of a column whose token turned by the full scale
const LINE_SEGMENTS = 24;
const LINE_RADIUS = 0.001;            // radius of an attention line, as a share of the floor's width: every
                                      // line is equally thin, and a long sentence (seen from further away) gets
                                      // lines that are still wide enough to draw
const LINE_BOW = 1.2;                 // how far a line rises above the two tiles it joins ...
const LINE_BOW_PER_UNIT = 0.12;       // ... plus this much per world unit between them
export const ATTENTION_MIN = 0.02;    // attention shares below this are not shown

const BRIDGE_SEG = 8;
const GHOST_GAP = 13;                 // how far behind the tower its ghost stands
const GHOST_DIM = 0.3;                // the ghost is the same colour, this much darker
const BRIDGE_GAIN = 0.5;       // bridge radius when the two states are identical (cosine 1)

const AMBER = new THREE.Color(1.0, 0.7, 0.24);          // attention lines (the tiles have the same colour)
const PALE = new THREE.Color(0.86, 0.92, 1.0);

const m4 = new THREE.Matrix4(), q0 = new THREE.Quaternion(), s3 = new THREE.Vector3();
const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
const col = new THREE.Color();

export class TowerScene {
  constructor(camera) {
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.visible = false;

    this.trace = null;
    this.towers = [];               // sentence indices that are shown, front to back
    this.floor = 0;                 // the floor the viewer is on; fractional while travelling
    this.focus = 0;                 // 0 = overview, 1 = parked at a floor (fades far floors)
    this.selected = -1;             // token index
    this.hovered = null;            // { token, layer } under the pointer
    this.ghost = null;              // { sentence, from } when the trace is an intervention
    this.head = -1;                 // attention head that is shown; -1 = mean of all heads
    this.showFirst = false;         // the viewer has asked to light the first word too
    this.attention = { list: [], first: null, strongest: 0 };     // see attentionOn()
    this.attentionVersion = 0;      // goes up every time `attention` is worked out again
    this.lineList = [];             // the thin lines that are drawn: [{ from, to, share, points }]
    this._attentionKey = '';
    this.bridges = null;            // TubeBatch, sized for the pairs that are shown
    this.bridgeList = [];           // [{ a, b, layer, cos }]
    this._bridgeKey = '';

    // The same shape the universe exposes, so the existing Picker can be reused unchanged:
    // one entry per visible sphere, mapped back to (token, layer) by the two arrays below.
    this.space = { count: 0, cur: new Float32Array(0), kind: new Float32Array(0) };
    this.pickToken = new Int32Array(0);
    this.pickLayer = new Int32Array(0);

    this.lightDir = new THREE.Vector3(0.3, 0.7, 0.6);
    // (height, half-range) outside which nothing is drawn; shared by every tower material
    this.cut = { value: new THREE.Vector2(0, 1e6) };
    this.slab = Infinity;           // floors whose bridges are drawn either side of the current one (Infinity = all)
    this.floorMaterial = new THREE.ShaderMaterial({
      vertexShader: floorVertex, fragmentShader: floorFragment,
      uniforms: { uCurrent: { value: 0 }, uFocus: { value: 0 }, uCell: { value: 2 }, uOpacity: { value: 1 } },
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
    });
    this.tokenMaterial = new THREE.ShaderMaterial({
      vertexShader: tokenVertex, fragmentShader: tokenFragment,
      uniforms: { uLightDir: { value: this.lightDir }, uAmbient: { value: 0.55 }, uGlowGain: { value: 0.8 }, uDim: { value: 1 }, uCut: this.cut },
    });
    this.columnMaterial = new THREE.ShaderMaterial({
      vertexShader: columnVertex, fragmentShader: columnFragment,
      uniforms: { uBase: { value: 0.1 }, uGain: { value: 0.62 }, uDim: { value: 1 }, uCut: this.cut },
      blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
    });

    this.bridgeMaterial = new THREE.ShaderMaterial({
      vertexShader: columnVertex, fragmentShader: columnFragment,
      uniforms: { uBase: { value: 0 }, uGain: { value: 0.26 }, uDim: { value: 1 }, uCut: this.cut },
      blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
    });

    const ring = (inner, outer, opacity) => {
      const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({
        vertexShader: ringVertex, fragmentShader: ringFragment,
        uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uInner: { value: inner }, uOuter: { value: outer }, uOpacity: { value: opacity } },
        transparent: true, depthTest: false, depthWrite: false,
      }));
      mesh.scale.setScalar(RADIUS * 4.2);
      mesh.renderOrder = 6;
      mesh.visible = false;
      return mesh;
    };
    this.selRing = ring(0.72, 0.86, 0.95);       // selection is a ring, never extra brightness:
    this.hoverRing = ring(0.74, 0.8, 0.6);       // brightness is reserved for data
    this.group.add(this.selRing, this.hoverRing);

    // attention lines: thin generated tubes with the flow shader, drawn steady (no pulse)
    this.lines = new TubeBatch(32, LINE_SEGMENTS, 6);
    this.lines.material.uniforms.uPulses.value = 0;
    this.lines.material.uniforms.uSpeed.value = 0;
    this.lines.material.uniforms.uOpacity.value = 1.6;
    this.lines.mesh.renderOrder = 4;
    this.group.add(this.lines.mesh);

    // close up, the floor in focus shows word tiles and the spheres are not drawn
    this.tiles = new WordTiles(this.lightDir);
    this.group.add(this.tiles.group);
    this.tilesOn = false;           // set by the view: true while the camera is parked at a floor
    this._tileKey = '';

    this.floors = null;
    this.spheres = null;
    this.columns = null;
  }

  // ------------------------------------------------------------------ set-up

  setTrace(trace) {
    this._dispose();
    this.trace = trace;
    const L = trace.L, N = trace.N, S = trace.meta.sentences.length;

    // where each token is written along its sentence
    this.tokX = new Float32Array(N);
    this.tokW = new Float32Array(N);
    this.width = [];
    trace.meta.sentences.forEach((s, k) => {
      let x = 0;
      s.tokens.forEach((text, p) => {
        const w = Math.max(MIN_CHARS, [...plainToken(text)].length) * CHAR;
        if (p > 0 && !continuesWord(text, p)) x += WORD_GAP;
        this.tokX[s.start + p] = x + w / 2;
        this.tokW[s.start + p] = w;
        x += w;
      });
      this.width[k] = x;
    });

    const plane = new THREE.PlaneGeometry(1, 1);
    plane.rotateX(-Math.PI / 2);                              // lie flat, uv kept
    this.floorInfo = new Float32Array(S * (L + 1) * 3);
    this.floorColor = new Float32Array(S * (L + 1) * 3);
    plane.setAttribute('aInfo', new THREE.InstancedBufferAttribute(this.floorInfo, 3));
    plane.setAttribute('aColor', new THREE.InstancedBufferAttribute(this.floorColor, 3));
    this.floors = new THREE.InstancedMesh(plane, this.floorMaterial, S * (L + 1));
    this.floors.frustumCulled = false;
    this.floors.renderOrder = 1;

    const ball = new THREE.IcosahedronGeometry(1, 2);
    this.sphereColor = new Float32Array(N * (L + 1) * 3);
    this.sphereGlow = new Float32Array(N * (L + 1));
    ball.setAttribute('aColor', new THREE.InstancedBufferAttribute(this.sphereColor, 3));
    ball.setAttribute('aGlow', new THREE.InstancedBufferAttribute(this.sphereGlow, 1));
    this.spheres = new THREE.InstancedMesh(ball, this.tokenMaterial, N * (L + 1));
    this.spheres.frustumCulled = false;

    this.columns = new TubeBatch(N * L, 1, 6);
    this.columns.mesh.material = this.columnMaterial;
    this.columns.material.dispose();
    this.columns.mesh.renderOrder = 2;

    this.group.add(this.floors, this.spheres, this.columns.mesh);

    this.space.cur = new Float32Array(N * (L + 1) * 3);
    this.space.kind = new Float32Array(N * (L + 1));
    this.pickToken = new Int32Array(N * (L + 1));
    this.pickLayer = new Int32Array(N * (L + 1));

    this.selected = -1;
    this.hovered = null;
    this.head = -1;
    this.showFirst = false;
    const iv = trace.meta.intervention;
    this.ghost = iv ? { sentence: 1, from: iv.layer } : null;
    this.setTowers(iv ? [0, 1] : [0]);
  }

  _dispose() {
    for (const o of [this.floors, this.spheres, this.columns?.mesh, this.bridges?.mesh]) {
      if (!o) continue;
      this.group.remove(o);
      o.geometry.dispose();
    }
    this.floors = this.spheres = this.columns = this.bridges = null;
    this.bridgeList = [];
    this.tiles.dispose();
  }

  /** Choose which sentences are drawn. Each gets its own tower; they never share space. */
  setTowers(list) {
    this.towers = list.slice();
    this._rebuild();
  }

  // ------------------------------------------------------------------ layout

  /** True when several different sentences stand side by side (a ghost is not another sentence). */
  get several() { return this.towers.length > 1 && !this.ghost; }

  /** Is this token part of a tower that is currently drawn? */
  shown(i) { return this.towerZ[this.trace.tokens[i].sentence] !== undefined; }

  /** Centre of token i's sphere on a floor. Purely structural: no data goes into it. */
  position(i, layer, out = new THREE.Vector3()) {
    return out.set(this.tokX[i] + this.x0, layer * DY, this.towerZ[this.trace.tokens[i].sentence] ?? 0);
  }

  /** Box around everything drawn: { min, max, size, centre }. */
  bounds() {
    const zs = this.towers.map((k) => this.towerZ[k]);
    const min = new THREE.Vector3(this.x0 - MARGIN, 0, Math.min(...zs) - DEPTH / 2);
    const max = new THREE.Vector3(this.x0 + this.span + MARGIN, this.trace.L * DY, Math.max(...zs) + DEPTH / 2);
    return { min, max, size: max.clone().sub(min), centre: min.clone().add(max).multiplyScalar(0.5) };
  }

  _rebuild() {
    const tr = this.trace, L = tr.L;
    this.span = Math.max(...this.towers.map((k) => this.width[k]));
    this.x0 = -this.span / 2;                                  // towers share their left edge
    this.gap = this.span * 0.6 + 12;                           // distance between two towers
    this.towerZ = [];
    this.towers.forEach((k, j) => { this.towerZ[k] = ((this.towers.length - 1) / 2 - j) * this.gap; });
    if (this.ghost) { this.towerZ[0] = 0; this.towerZ[this.ghost.sentence] = -GHOST_GAP; }

    let nf = 0, ns = 0, nc = 0, np = 0;
    for (const k of this.towers) {
      const ghost = this.ghost?.sentence === k, from = ghost ? this.ghost.from : 0;
      const s = tr.sentence(k), z = this.towerZ[k], w = this.width[k] + 2 * MARGIN;
      // a ghost is the same sentence as the tower in front of it: same colour, darker
      col.set(SENTENCE_COLORS[(ghost ? 0 : k) % SENTENCE_COLORS.length]).multiplyScalar(ghost ? GHOST_DIM : 1);
      for (let l = 0; l <= L && !ghost; l++) {
        m4.compose(a.set(this.x0 + this.width[k] / 2, l * DY, z), q0, s3.set(w, 1, DEPTH));
        this.floors.setMatrixAt(nf, m4);
        this.floorInfo.set([l, w, DEPTH], nf * 3);
        this.floorColor.set([col.r, col.g, col.b], nf * 3);
        nf++;
      }
      for (let p = 0; p < s.tokens.length; p++) {
        const i = s.start + p;
        for (let l = from; l <= L; l++) {
          this.position(i, l, a);
          m4.compose(a, q0, s3.setScalar(RADIUS));
          this.spheres.setMatrixAt(ns, m4);
          this.sphereColor.set([col.r, col.g, col.b], ns * 3);
          this.sphereGlow[ns] = this._glow(i, l);
          ns++;
          if (!ghost) {                                        // only the real tower can be picked
            a.toArray(this.space.cur, np * 3);
            this.pickToken[np] = i;
            this.pickLayer[np] = l;
            np++;
          }
          if (l > from) {
            // one straight column from the sphere below to this one
            const c = this._column(i, l);
            this.position(i, l - 1, b);
            this.columns.write(nc++, [b.x, b.y, b.z, a.x, a.y, a.z], c.radius, col, col, c.strength, 0);
          }
        }
      }
    }
    this.floors.count = nf;
    this.floors.instanceMatrix.needsUpdate = true;
    this.floors.geometry.attributes.aInfo.needsUpdate = true;
    this.floors.geometry.attributes.aColor.needsUpdate = true;
    this.spheres.count = ns;
    this.spheres.instanceMatrix.needsUpdate = true;
    this.spheres.geometry.attributes.aColor.needsUpdate = true;
    this.spheres.geometry.attributes.aGlow.needsUpdate = true;
    this.columns.commit(nc);
    this.space.count = np;
    this.tiles.setWords(this._tileWords());
    this._attentionKey = '';
    this._bridgeKey = '';
    this._pickKey = '';
    this._tileKey = '';
  }

  /** One entry per token that is shown: what the word tiles need to know about it. */
  _tileWords() {
    const trace = this.trace;
    const words = [];
    for (const k of this.towers) {
      const isGhost = this.ghost?.sentence === k;
      const color = new THREE.Color(SENTENCE_COLORS[(isGhost ? 0 : k) % SENTENCE_COLORS.length]);
      if (isGhost) color.multiplyScalar(GHOST_DIM);
      const sentence = trace.sentence(k);
      for (let p = 0; p < sentence.tokens.length; p++) {
        const token = sentence.start + p;
        words.push({
          token,
          text: plainToken(sentence.tokens[p]),
          x: this.tokX[token] + this.x0,
          z: this.towerZ[k],
          width: this.tokW[token],
          color,
        });
      }
    }
    return words;
  }

  /** Give every tile the change value of its token on a floor. */
  _updateTiles(layer) {
    const shares = [];
    for (const word of this.tiles.words) {
      shares.push(this.trace.changeShare(layer, word.token));
    }
    this.tiles.setShares(shares);
  }

  /**
   * Where a line to token i on a floor should end: the top of its tile if that floor is
   * showing tiles, otherwise the centre of its sphere.
   */
  anchor(i, layer, out = new THREE.Vector3()) {
    const onTileFloor = this.tilesOn && layer === Math.round(this.floor);
    if (onTileFloor && this.tiles.topOf(i, out)) return out;
    return this.position(i, layer, out);
  }

  /** How much token i changed on its way up to `layer`, 0..1 (see Trace.changeShare). */
  changeShare(i, layer) { return this.trace.changeShare(layer, i); }

  /** Emitted light of token i's sphere on a floor, 0..1. */
  _glow(i, layer) { return this.changeShare(i, layer); }

  /** Radius and brightness (0..1) of the column that reaches token i on floor `layer`. */
  _column(i, layer) {
    const g = this.changeShare(i, layer);
    return { radius: COLUMN + COLUMN_GAIN * g, strength: g };
  }

  // ---------------------------------------------------------------- bridges

  /**
   * Pairs of tokens to join: the same token id in two different towers that are both shown.
   * If the selected token has such a twin, only its word is joined (so one comparison can be
   * read clearly); otherwise every shared word is.
   */
  bridgePairs() {
    const tr = this.trace, shown = tr.tokens.filter((t) => this.shown(t.index));
    if (this.ghost) {                                          // tower and ghost: the same position in both runs
      const s = tr.sentence(0);
      return s.tokens.map((_, p) => [tr.at(0, p), tr.at(this.ghost.sentence, p)]);
    }
    const all = [];
    for (let x = 0; x < shown.length; x++) for (let y = x + 1; y < shown.length; y++) {
      if (shown[x].id === shown[y].id && shown[x].sentence !== shown[y].sentence) all.push([shown[x].index, shown[y].index]);
    }
    const id = this.selected >= 0 ? tr.tokens[this.selected].id : -1;
    const mine = all.filter(([i]) => tr.tokens[i].id === id);
    return mine.length ? mine : all;
  }

  _rebuildBridges() {
    const tr = this.trace, L = tr.L;
    if (this.bridges) { this.group.remove(this.bridges.mesh); this.bridges.geometry.dispose(); this.bridges = null; }
    this.bridgeList = [];
    const pairs = this.towers.length > 1 ? this.bridgePairs() : [];
    if (!pairs.length) return;
    this.bridges = new TubeBatch(pairs.length * (L + 1), BRIDGE_SEG, 6);
    this.bridges.material.dispose();
    this.bridges.mesh.material = this.bridgeMaterial;
    this.bridges.mesh.renderOrder = 3;
    this.group.add(this.bridges.mesh);
    const pts = new Float32Array((BRIDGE_SEG + 1) * 3);
    const order = (i) => this.towers.indexOf(tr.tokens[i].sentence);
    let n = 0;
    for (const [i, j] of pairs) {
      const direct = Math.abs(order(i) - order(j)) === 1;      // neighbours: a straight bridge
      for (let l = this.ghost ? this.ghost.from : 0; l <= L; l++) {
        const cos = tr.cos(l, i, j);
        if (cos <= 0) continue;                                // nothing in common: no bridge at all
        this.position(i, l, a);
        this.position(j, l, b);
        c.addVectors(a, b).multiplyScalar(0.5);
        if (!direct) c.y += 3.4;                               // bow over the tower standing in between
        sampleBezier(a, c, b, BRIDGE_SEG, pts);
        this.bridges.write(n++, pts, BRIDGE_GAIN * cos, PALE, PALE, cos, 0);
        this.bridgeList.push({ a: i, b: j, layer: l, cos });
      }
    }
    this.bridges.commit(n);
  }

  // -------------------------------------------------------------- attention

  /**
   * What the selected token looks at on a floor. Returns { list, first, strongest }:
   *   list       [{ token, share, strength }]: every word of its sentence, itself included,
   *              that gets at least ATTENTION_MIN of its attention. The first word of the
   *              sentence is never in this list.
   *   first      { token, share, strength } for the first word of the sentence
   *   strongest  the largest share in `list`
   * `share` is the attention weight exactly as the model computed it. `strength` is
   * share / strongest (at most 1) and is only used for how amber a tile is drawn.
   * On floor 0 there is no attention: the list is empty and `first` is null.
   */
  attentionOn(layer) {
    const result = { list: [], first: null, strongest: 0 };
    const selected = this.selected;
    if (selected < 0 || !this.shown(selected)) return result;
    const row = this.trace.attentionRow(selected, layer, this.head);
    if (!row) return result;

    const firstToken = row[0].i;
    for (const entry of row) {
      if (entry.i === firstToken) continue;
      if (entry.w > result.strongest) result.strongest = entry.w;
    }
    for (const entry of row) {
      let strength = 1;
      if (result.strongest > 0) strength = Math.min(1, entry.w / result.strongest);
      const item = { token: entry.i, share: entry.w, strength };
      if (entry.i === firstToken) result.first = item;
      else if (entry.w >= ATTENTION_MIN) result.list.push(item);
    }
    return result;
  }

  /** The entries of `attention` whose tiles are lit: the list, and the first word if the viewer asked for it. */
  litWords() {
    const lit = this.attention.list.slice();
    if (this.showFirst && this.attention.first) lit.push(this.attention.first);
    return lit;
  }

  /** Work out the attention on a floor again, colour the tiles and draw the thin lines. */
  _rebuildAttention(layer) {
    this.attention = this.attentionOn(layer);
    this.attentionVersion++;
    this._linesBuiltAt = this.floor;
    const lit = this.litWords();

    const amber = new Array(this.tiles.words.length).fill(0);
    for (const item of lit) {
      const n = this.tiles.indexOf(item.token);
      if (n >= 0) amber[n] = item.strength;
    }
    this.tiles.setAmber(amber);

    // One thin line from every lit tile to the selected tile. Lines join tiles, so there
    // are none on the whole tower, where the words are spheres.
    let count = 0;
    this.lineList = [];
    if (this.tilesOn) {
      const points = new Float32Array((LINE_SEGMENTS + 1) * 3);
      const radius = LINE_RADIUS * (this.span + 2 * MARGIN);
      this.anchor(this.selected, layer, b);
      for (const item of lit) {
        if (item.token === this.selected) continue;            // a word needs no line to itself
        if (count >= this.lines.maxTubes) break;
        this.anchor(item.token, layer, a);
        c.addVectors(a, b).multiplyScalar(0.5);
        c.y += LINE_BOW + LINE_BOW_PER_UNIT * a.distanceTo(b);
        sampleBezier(a, c, b, LINE_SEGMENTS, points);
        this.lines.write(count, points, radius, AMBER, AMBER, 1, 0);
        this.lineList.push({ from: item.token, to: this.selected, share: item.share, points: points.slice() });
        count++;
      }
    }
    this.lines.commit(count);
  }

  // ------------------------------------------------------------------- frame

  update(dt, time) {
    const tr = this.trace;
    if (!tr) return;
    this.floorMaterial.uniforms.uCurrent.value = this.floor;
    this.floorMaterial.uniforms.uFocus.value = this.focus;
    // the range of floors that is drawn opens and closes smoothly around the current floor
    const want = Number.isFinite(this.slab) ? (this.slab + 0.35) * DY : tr.L * DY + 20;
    this.cut.value.set(this.floor * DY, this.cut.value.y > 1e5 ? want : this.cut.value.y + (want - this.cut.value.y) * Math.min(1, dt * 4));

    // a head light a little above and to the left of the viewer, so shading never hides a sphere
    this.lightDir.set(-0.35, 0.55, 1).applyQuaternion(this.camera.quaternion).normalize();

    const whole = Math.round(this.floor);

    // Close up, the floor in focus shows word tiles; the spheres and columns are for the whole tower.
    this.tiles.group.visible = this.tilesOn;
    this.spheres.visible = !this.tilesOn;
    this.columns.mesh.visible = !this.tilesOn;
    this.tiles.group.position.y = this.floor * DY;             // the tiles travel with the viewer
    const tileKey = `${whole}|${this.towers.join()}`;
    if (tileKey !== this._tileKey) {
      this._tileKey = tileKey;
      this._updateTiles(whole);                                // values of whole floors only: nothing is blended
    }
    const hoveredToken = this.hovered && this.hovered.layer === whole ? this.hovered.token : -1;
    this.tiles.setMarks(this.selected, hoveredToken);

    // Spheres that are not drawn must not be picked either. The Picker skips entries
    // of kind 1 when told to (it uses that for hidden images); the same flag is used here.
    const pickKey = `${whole}|${this.slab}|${this.space.count}|${this.tilesOn}`;
    if (pickKey !== this._pickKey) {
      this._pickKey = pickKey;
      for (let n = 0; n < this.space.count; n++) {
        const outsideSlab = Math.abs(this.pickLayer[n] - whole) > this.slab;
        this.space.kind[n] = this.tilesOn || outsideSlab ? 1 : 0;
      }
    }
    const attentionKey = `${whole}|${this.selected}|${this.head}|${this.tilesOn}|${this.showFirst}|${this.towers.join()}`;
    if (attentionKey !== this._attentionKey) {
      this._attentionKey = attentionKey;
      this._rebuildAttention(whole);
    }
    this.lines.mesh.position.y = (this.floor - this._linesBuiltAt) * DY;      // the lines travel with the tiles
    const bridgeKey = `${this.towers.join()}|${this.selected >= 0 ? tr.tokens[this.selected].id : -1}`;
    if (bridgeKey !== this._bridgeKey) { this._bridgeKey = bridgeKey; this._rebuildBridges(); }
    // On spheres, selection and hover are rings. On tiles they are frames (see setMarks above).
    const rings = !this.tilesOn;
    this._ring(this.selRing, rings && this.selected >= 0 && this.shown(this.selected) ? { token: this.selected, layer: whole } : null);
    const h = this.hovered;
    this._ring(this.hoverRing, rings && h && !(h.token === this.selected && h.layer === whole) ? h : null);
  }

  _ring(mesh, at) {
    mesh.visible = !!at;
    if (!at) return;
    this.position(at.token, at.layer, mesh.position);
    mesh.quaternion.copy(this.camera.quaternion);              // always face the viewer
  }

  /** (token, layer) of pick-space entry n, as returned by the Picker. */
  hit(n) { return n < 0 ? null : { token: this.pickToken[n], layer: this.pickLayer[n] }; }
}
