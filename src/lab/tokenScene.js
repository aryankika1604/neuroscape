// The 3D scene of the LLM Lab. Tokens are lit spheres whose positions come straight
// from a trace: for a slider value between two layers the position is a linear blend of
// the two real layer positions (animation only; the model has no "layer 7.4").
//
// Reuses the universe's building blocks: the hand-written planet/sun shaders, and the
// tube geometry + flow shader for trajectories, reading order and attention.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { planetVertex, planetFragment, sunVertex, sunFragment } from '../shaders/planet.glsl.js';
import { TubeBatch, sampleBezier } from '../scene/tube.js';

export const SENTENCE_COLORS = ['#78e5d7', '#ffb879', '#b4a2ff', '#ff8fa3'];
const MAX = 96;                 // tokens
const CLAMP = 1.75;             // tokens further out than this many display radii are drawn at the edge
const SEQ_SEG = 48, ARC_SEG = 20;

const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), s3 = new THREE.Vector3();
const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3();
const up = new THREE.Vector3(), chord = new THREE.Vector3();
const WHITE = new THREE.Color(1, 1, 1), GOLD = new THREE.Color(1.0, 0.72, 0.25);

export class TokenScene {
  constructor(camera) {
    this.camera = camera;
    this.group = new THREE.Group();
    this.group.visible = false;

    // ---- tokens: instanced lit spheres
    const geo = new THREE.IcosahedronGeometry(1, 3);
    this.colors = new Float32Array(MAX * 3);
    this.seeds = new Float32Array(MAX);
    this.attrColor = new THREE.InstancedBufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aColor', this.attrColor);
    geo.setAttribute('aSeed', new THREE.InstancedBufferAttribute(this.seeds, 1));
    this.lightPos = new THREE.Vector3();
    this.material = new THREE.ShaderMaterial({
      vertexShader: planetVertex, fragmentShader: planetFragment,
      uniforms: {
        uLightPos: { value: this.lightPos }, uLightColor: { value: new THREE.Color(1, 1, 1) },
        uLightPower: { value: 4.0 }, uAmbient: { value: 0.3 },
      },
    });
    this.spheres = new THREE.InstancedMesh(geo, this.material, MAX);
    this.spheres.count = 0;
    this.spheres.frustumCulled = false;
    this.spheres.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    this.sunMaterial = new THREE.ShaderMaterial({
      vertexShader: sunVertex, fragmentShader: sunFragment,
      uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uTime: { value: 0 } },
    });
    this.sun = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 4), this.sunMaterial);
    this.sun.visible = false;

    // ---- generated tubes
    this.seq = new TubeBatch(4, SEQ_SEG, 5);                 // reading order of each sentence
    this.seq.material.uniforms.uPulses.value = 5;
    this.seq.material.uniforms.uSpeed.value = 0.2;
    this.seq.material.uniforms.uOpacity.value = 0.5;
    this.arcs = new TubeBatch(32, ARC_SEG, 5);               // attention from the selected token
    this.arcs.material.uniforms.uPulses.value = 2;
    this.arcs.material.uniforms.uSpeed.value = 0.9;
    this.traj = null;                                        // built per trace (depends on layer count)

    // ---- axes of the shared projection
    const A = 80;
    const axes = new THREE.BufferGeometry();
    axes.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-A, 0, 0, A, 0, 0, 0, -A, 0, 0, A, 0, 0, 0, -A, 0, 0, A]), 3));
    this.axes = new THREE.LineSegments(axes, new THREE.LineBasicMaterial({ color: 0x3d4f6e, transparent: true, opacity: 0.7 }));
    this.axisLength = A;

    this.group.add(this.axes, this.spheres, this.sun, this.seq.mesh, this.arcs.mesh);

    // ---- state
    this.trace = null;
    this.mode = 'centred';
    this.layer = 0;                 // may be fractional while animating
    this.selected = -1;
    this.hovered = -1;
    this.attention = { on: false, head: -1 };
    this.trajMode = 'selected';
    this.cur = new Float32Array(MAX * 3);
    this.offScale = new Uint8Array(MAX);
    this.radius = new Float32Array(MAX);
    // the same shape the universe exposes, so the existing Picker can be reused unchanged
    this.space = { count: 0, cur: this.cur, kind: new Float32Array(MAX) };
    this._trajKey = '';
  }

  setTrace(trace) {
    this.trace = trace;
    this.space.count = trace.N;
    const col = new THREE.Color();
    trace.tokens.forEach((t, i) => {
      col.set(SENTENCE_COLORS[t.sentence % SENTENCE_COLORS.length]);
      this.colors.set([col.r, col.g, col.b], i * 3);
      this.seeds[i] = (i * 0.6180339887) % 1;
    });
    this.attrColor.needsUpdate = true;
    this.spheres.geometry.attributes.aSeed.needsUpdate = true;

    if (this.traj) { this.group.remove(this.traj.mesh); this.traj.geometry.dispose(); this.traj.material.dispose(); }
    this.traj = new TubeBatch(trace.N, trace.L * 2, 5);
    this.traj.material.uniforms.uPulses.value = 6;
    this.traj.material.uniforms.uSpeed.value = 0.22;
    this.group.add(this.traj.mesh);
    this.selected = -1;
    this.hovered = -1;
    this._trajKey = '';
  }

  /** Display position of token i at an integer layer (clamped to the edge if far off-scale). */
  layerPosition(i, layer, out) {
    const P = this.trace.positions(this.mode), N = this.trace.N;
    out.fromArray(P, (layer * N + i) * 3);
    const limit = CLAMP * this.trace.radius, len = out.length();
    if (len > limit) out.multiplyScalar(limit / len);
    return len > limit;
  }

  _computeCurrent() {
    const tr = this.trace, lo = Math.floor(this.layer), hi = Math.min(tr.L, lo + 1), f = this.layer - lo;
    for (let i = 0; i < tr.N; i++) {
      const offA = this.layerPosition(i, lo, a);
      const offB = this.layerPosition(i, hi, b);
      a.lerp(b, f).toArray(this.cur, i * 3);
      this.offScale[i] = (f < 0.5 ? offA : offB) ? 1 : 0;
    }
  }

  position(i, out = new THREE.Vector3()) { return out.fromArray(this.cur, i * 3); }

  // ------------------------------------------------------------ trajectories

  _rebuildTrajectories() {
    const tr = this.trace, segs = tr.L * 2;
    const want = new Map();                       // token -> emphasis
    if (this.trajMode === 'all') {
      for (const t of tr.tokens) {
        let off = 0;
        for (let l = 0; l <= tr.L; l++) if (this.layerPosition(t.index, l, a)) off++;
        if (off <= tr.L / 2) want.set(t.index, 0.35);
      }
    }
    if (this.selected >= 0) {
      for (const j of tr.twins(this.selected)) want.set(j, 0.8);
      want.set(this.selected, 1);
    }
    const pts = new Float32Array((segs + 1) * 3);
    const colA = new THREE.Color(), colB = new THREE.Color();
    let n = 0;
    for (const [i, emphasis] of want) {
      // straight segments between the real layer positions: nothing is smoothed
      for (let k = 0; k <= segs; k++) {
        const lf = (k / segs) * tr.L, lo = Math.floor(lf), hi = Math.min(tr.L, lo + 1);
        this.layerPosition(i, lo, a);
        this.layerPosition(i, hi, b);
        a.lerp(b, lf - lo).toArray(pts, k * 3);
      }
      colB.fromArray(this.colors, i * 3);
      colA.copy(colB).multiplyScalar(0.25);
      this.traj.write(n++, pts, 0.08 + 0.24 * emphasis, colA, colB, emphasis, i * 0.13);
    }
    this.traj.commit(n);
  }

  // --------------------------------------------------------------- attention

  /** Attention row of the selected token at the nearest whole layer: [{ i, w }] or null. */
  attentionRow() {
    const tr = this.trace;
    if (this.selected < 0) return null;
    const layer = Math.round(this.layer);
    const tok = tr.tokens[this.selected];
    const A = tr.attention(tok.sentence, layer, this.attention.head);
    if (!A) return null;
    const start = tr.sentence(tok.sentence).start;
    const row = [];
    for (let j = 0; j < A.T; j++) row.push({ i: start + j, w: A.data[tok.pos * A.T + j] });
    return row;
  }

  _rebuildArcs() {
    const row = this.attention.on ? this.attentionRow() : null;
    if (!row) { this.arcs.commit(0); return; }
    const pts = new Float32Array((ARC_SEG + 1) * 3);
    this.position(this.selected, a);
    const unit = Math.max(0.15, a.distanceTo(this.camera.position) * 0.0115);
    let n = 0;
    const links = row.filter((r) => r.i !== this.selected && r.w >= 0.03).sort((x, y) => y.w - x.w).slice(0, this.arcs.maxTubes);
    for (const { i, w } of links) {
      this.position(i, b);
      const len = a.distanceTo(b);
      c.addVectors(a, b).multiplyScalar(0.5);
      chord.subVectors(b, a).normalize();
      up.set(0, 1, 0).addScaledVector(chord, -chord.y);
      if (up.lengthSq() < 1e-6) up.set(1, 0, 0);
      c.addScaledVector(up.normalize(), len * 0.28);
      sampleBezier(a, c, b, ARC_SEG, pts);
      // thickness follows the attention weight, in screen-constant units like the spheres
      this.arcs.write(n++, pts, unit * (0.07 + 0.5 * w), WHITE, GOLD, Math.min(1, 0.25 + w * 2), n * 0.21);
    }
    this.arcs.commit(n);
  }

  // ------------------------------------------------------------------ frame

  update(dt, time) {
    const tr = this.trace;
    if (!tr) return;
    this._computeCurrent();

    const twins = this.selected >= 0 ? new Set(tr.twins(this.selected)) : new Set();
    for (let i = 0; i < tr.N; i++) {
      a.fromArray(this.cur, i * 3);
      // Spheres keep a constant size on screen (radius proportional to distance from the
      // camera), so zooming in pulls a tight group of tokens apart instead of merging it.
      const unit = Math.max(0.15, a.distanceTo(this.camera.position) * 0.0115);
      let r = unit;
      if (this.offScale[i]) r = unit * 0.5;
      if (twins.has(i)) r = unit * (1.3 + 0.1 * Math.sin(time * 3));
      if (i === this.hovered) r *= 1.3;
      if (i === this.selected) r = 0.001;                      // drawn as the sun instead
      this.radius[i] = i === this.selected ? unit * 1.45 : r;
      q.setFromAxisAngle(up.set(0.3, 1, 0.2).normalize(), time * 0.3 + i);
      this.spheres.setMatrixAt(i, m4.compose(a, q, s3.setScalar(r)));
    }
    this.spheres.count = tr.N;
    this.spheres.instanceMatrix.needsUpdate = true;

    if (this.selected >= 0) {
      this.position(this.selected, this.sun.position);
      this.sun.visible = true;
      this.sun.scale.setScalar(this.radius[this.selected]);
      this.sunMaterial.uniforms.uColor.value.fromArray(this.colors, this.selected * 3);
      this.sunMaterial.uniforms.uTime.value = time;
      this.lightPos.copy(this.sun.position);
    } else {
      this.sun.visible = false;
      this.lightPos.copy(this.camera.position).add(a.set(20, 30, 0).applyQuaternion(this.camera.quaternion));
    }

    // reading order: one thin tube per sentence through its tokens, skipping off-scale ones
    const pts = new Float32Array((SEQ_SEG + 1) * 3);
    const col = new THREE.Color(), dark = new THREE.Color();
    let tubes = 0;
    tr.meta.sentences.forEach((s, k) => {
      const idx = [];
      for (let p = 0; p < s.tokens.length; p++) if (!this.offScale[s.start + p]) idx.push(s.start + p);
      if (idx.length < 2 || tubes >= this.seq.maxTubes) return;
      for (let j = 0; j <= SEQ_SEG; j++) {
        const t = (j / SEQ_SEG) * (idx.length - 1), lo = Math.min(idx.length - 2, Math.floor(t));
        a.fromArray(this.cur, idx[lo] * 3).lerp(b.fromArray(this.cur, idx[lo + 1] * 3), t - lo).toArray(pts, j * 3);
      }
      col.set(SENTENCE_COLORS[k % SENTENCE_COLORS.length]);
      this.seq.write(tubes++, pts, 0.1, dark.copy(col).multiplyScalar(0.5), col, 0.6, k * 0.3);
    });
    this.seq.commit(tubes);
    this.seq.material.uniforms.uTime.value = time;

    const trajKey = `${this.mode}|${this.selected}|${this.trajMode}`;
    if (trajKey !== this._trajKey) { this._rebuildTrajectories(); this._trajKey = trajKey; }
    this.traj.material.uniforms.uTime.value = time;
    this.traj.material.uniforms.uOpacity.value = this.attention.on ? 0.3 : 1;   // let the attention arcs read clearly
    this.traj.material.uniforms.uMarker.value = this.layer / tr.L;   // u along a trajectory is layer / L

    this._rebuildArcs();                                             // positions move with the slider
    this.arcs.material.uniforms.uTime.value = time;
  }

  radiusOf(i) { return this.radius[i]; }
}
