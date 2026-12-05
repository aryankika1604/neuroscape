// Concept Fusion. Two concepts are blended in the 512-d space with spherical
// interpolation; every blend is given a place in the 3D universe by looking up its
// nearest real concepts, so the path between A and B bends through the clusters the
// blend actually resembles.
//
// Rule that keeps this interesting: the nearest concepts to a blend of A and B are
// almost always A and B themselves, so they are excluded from retrieval and placement,
// and the path is pinned back onto A and B near its two ends.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { slerp, normalize } from '../data/embeddings.js';
import { smoothstep } from '../core/state.js';
import { TubeBatch } from './tube.js';
import { isImageKind } from './universe.js';
import { sunVertex, sunFragment } from '../shaders/planet.glsl.js';

const SAMPLES = 48;      // blends evaluated along the path
const SEG = 120;         // tube segments
const K = 8, TAU = 0.05;
const p = new THREE.Vector3(), q = new THREE.Vector3(), tan = new THREE.Vector3(), side = new THREE.Vector3();
const UP = new THREE.Vector3(0, 1, 0);

export class FusionPath {
  constructor(universe) {
    this.u = universe;
    this.group = new THREE.Group();
    this.group.visible = false;

    this.tube = new TubeBatch(1, SEG, 8);
    this.tube.material.uniforms.uPulses.value = 9;
    this.tube.material.uniforms.uSpeed.value = 0.35;
    this.tethers = new TubeBatch(6, 10, 4);
    this.tethers.material.uniforms.uPulses.value = 2;
    this.tethers.material.uniforms.uSpeed.value = 0.9;

    this.probeMaterial = new THREE.ShaderMaterial({
      vertexShader: sunVertex, fragmentShader: sunFragment,
      uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uTime: { value: 0 } },
    });
    this.probe = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 4), this.probeMaterial);
    this.probe.scale.setScalar(1.25);
    this.group.add(this.tube.mesh, this.tethers.mesh, this.probe);

    this.A = -1; this.B = -1;
    this.alpha = 0.5;
    this.blends = [];          // per sample: [{ i, w }] neighbours used for placement
    this.curve = null;
    this.results = [];         // [{ i, s }] nearest concepts to the current blend
    this.vec = new Float32Array(universe.space.dim);
    this.colA = new THREE.Color(); this.colB = new THREE.Color(); this.colMix = new THREE.Color();
    this.points = new Float32Array((SEG + 1) * 3);
    this.linePts = new Float32Array(11 * 3);
    this.reveal = 0;
    this._stamp = -1;
    this.pose = { position: new THREE.Vector3(), lookAt: new THREE.Vector3() };   // camera ride
  }

  get active() { return this.A >= 0 && this.B >= 0; }

  set(A, B) {
    this.A = A; this.B = B;
    this.group.visible = this.active;
    if (!this.active) return;
    const u = this.u, sp = u.space;
    const a = sp.vec(A), b = sp.vec(B);
    const skip = (j) => j === A || j === B || isImageKind(u.kind[j]);   // the path is laid through text concepts

    // For each blend remember *which* concepts place it and with what weight; the 3D
    // position is recomputed from those whenever the layout changes.
    this.blends = [];
    for (let s = 0; s <= SAMPLES; s++) {
      const v = normalize(slerp(a, b, s / SAMPLES, this.vec));
      const nb = sp.topK(v, K, skip);
      const top = nb[0].s;
      let wsum = 0;
      const ws = nb.map((n) => { const w = Math.exp((n.s - top) / TAU); wsum += w; return w; });
      this.blends.push(nb.map((n, k) => ({ i: n.i, w: ws[k] / wsum })));
    }
    this.colA.fromArray(u.color, A * 3);
    this.colB.fromArray(u.color, B * 3);
    this.reveal = 0;
    this._rebuild();
    this.setAlpha(this.alpha, true);
  }

  clear() { this.set(-1, -1); this.results = []; }

  _rebuild() {
    const u = this.u, cur = u.cur;
    const pa = u.position(this.A, new THREE.Vector3()), pb = u.position(this.B, new THREE.Vector3());
    let pts = [];
    for (let s = 0; s <= SAMPLES; s++) {
      const t = s / SAMPLES;
      p.set(0, 0, 0);
      for (const { i, w } of this.blends[s]) { p.x += w * cur[i * 3]; p.y += w * cur[i * 3 + 1]; p.z += w * cur[i * 3 + 2]; }
      // pin the ends onto A and B
      const interior = smoothstep(0, 0.15, t) * smoothstep(1, 0.85, t);
      q.lerpVectors(pa, pb, t).lerp(p, interior);
      pts.push(q.clone());
    }
    // the neighbour sets change abruptly from sample to sample: smooth the polyline
    for (let pass = 0; pass < 3; pass++) {
      const next = pts.map((pt) => pt.clone());
      for (let s = 1; s < SAMPLES; s++) next[s].copy(pts[s - 1]).add(pts[s + 1]).multiplyScalar(0.25).addScaledVector(pts[s], 0.5);
      pts = next;
    }
    this.curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
    for (let s = 0; s <= SEG; s++) this.curve.getPoint(s / SEG, p).toArray(this.points, s * 3);
    this.tube.write(0, this.points, 0.24, this.colA, this.colB, 1, 0);
    this.tube.commit(1);
    this._stamp = u.stamp;
    this._placeProbe();
  }

  setAlpha(alpha, force = false) {
    if (!this.active) return;
    const changed = force || Math.abs(alpha - this.alpha) > 1e-4;
    this.alpha = alpha;
    if (!changed) return;
    const sp = this.u.space;
    const v = normalize(slerp(sp.vec(this.A), sp.vec(this.B), alpha, this.vec));
    this.results = this.u.nearest(v, { kText: 4, kImage: 2, skip: (j) => j === this.A || j === this.B });
    this._placeProbe();
  }

  _placeProbe() {
    if (!this.curve) return;
    this.curve.getPoint(this.alpha, this.probe.position);
    this.colMix.copy(this.colA).lerp(this.colB, this.alpha);
    this.probeMaterial.uniforms.uColor.value.copy(this.colMix);
    this.tube.material.uniforms.uMarker.value = this.alpha;

    // thin tethers from the probe to the concepts the blend is closest to
    const col = new THREE.Color();
    this.results.forEach((r, n) => {
      this.u.position(r.i, q);
      for (let s = 0; s <= 10; s++) p.lerpVectors(this.probe.position, q, s / 10).toArray(this.linePts, s * 3);
      col.fromArray(this.u.color, r.i * 3);
      this.tethers.write(n, this.linePts, 0.07, this.colMix, col, r.rel ?? 1, n * 0.2);
    });
    this.tethers.commit(this.results.length);

    // camera pose for the ride: behind and above the probe, looking ahead along the path
    this.curve.getTangent(Math.min(0.999, Math.max(0.001, this.alpha)), tan);
    side.crossVectors(tan, UP).normalize();
    this.pose.position.copy(this.probe.position).addScaledVector(tan, -36).addScaledVector(UP, 9).addScaledVector(side, 11);
    // aim a little below the path so the probe sits in the upper half, clear of the control bar
    this.curve.getPoint(Math.min(1, this.alpha + 0.05), this.pose.lookAt).addScaledVector(UP, -11);
  }

  update(dt, time) {
    if (!this.active) return;
    if (this._stamp !== this.u.stamp) this._rebuild();
    this.reveal = Math.min(1, this.reveal + dt / 1.4);
    this.tube.material.uniforms.uTime.value = time;
    this.tube.material.uniforms.uReveal.value = this.reveal;
    this.tethers.material.uniforms.uTime.value = time;
    this.probeMaterial.uniforms.uTime.value = time;
    this.probe.rotation.y = time * 0.4;
  }
}
