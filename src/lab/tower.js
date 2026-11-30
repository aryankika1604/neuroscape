// The tower: the language model's own structure as a 3D scene.
//
// Position is structural only and carries no measured quantity:
//   x  where the token is written in the sentence (pieces of one word sit together)
//   y  the layer ("floor"): 0 at the bottom is the input, L at the top is the output
//   z  which sentence the token belongs to (one tower per sentence)
//
// Everything measured is drawn on top of that frame (see the legend in towerView.js).
//
// Reuses TubeBatch for all generated tubes and the Picker for ray casting; the floor,
// sphere, column and ring shaders are in shaders/tower.glsl.js.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { TubeBatch } from '../scene/tube.js';
import {
  floorVertex, floorFragment, tokenVertex, tokenFragment, columnVertex, columnFragment, ringVertex, ringFragment,
} from '../shaders/tower.glsl.js';
import { continuesWord, plainToken } from './trace.js';
import { SENTENCE_COLORS } from './tokenScene.js';

export const DY = 7;                  // world units between two floors
export const DEPTH = 9;               // front-to-back size of a floor
export const RADIUS = 1.0;            // every token sphere has the same size
export const TEXT = 2.3;              // height of the sentence text, world units
const CHAR = 1.5;                     // width given to one character of a token
const MIN_CHARS = 2;                  // a one-letter token still gets room for its sphere
const WORD_GAP = 2.4;                 // space between two words; pieces of one word get none
const MARGIN = 4;                     // floor overhang beyond the first and last token
const COLUMN = 0.07;                  // radius of a column that carries no data

const m4 = new THREE.Matrix4(), q0 = new THREE.Quaternion(), s3 = new THREE.Vector3();
const a = new THREE.Vector3(), b = new THREE.Vector3();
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

    // The same shape the universe exposes, so the existing Picker can be reused unchanged:
    // one entry per visible sphere, mapped back to (token, layer) by the two arrays below.
    this.space = { count: 0, cur: new Float32Array(0), kind: new Float32Array(0) };
    this.pickToken = new Int32Array(0);
    this.pickLayer = new Int32Array(0);

    this.lightDir = new THREE.Vector3(0.3, 0.7, 0.6);
    this.floorMaterial = new THREE.ShaderMaterial({
      vertexShader: floorVertex, fragmentShader: floorFragment,
      uniforms: { uCurrent: { value: 0 }, uFocus: { value: 0 }, uCell: { value: 2 }, uOpacity: { value: 1 } },
      transparent: true, depthWrite: false, side: THREE.DoubleSide,
    });
    this.tokenMaterial = new THREE.ShaderMaterial({
      vertexShader: tokenVertex, fragmentShader: tokenFragment,
      uniforms: { uLightDir: { value: this.lightDir }, uAmbient: { value: 0.55 }, uGlowGain: { value: 1.5 }, uDim: { value: 1 } },
    });
    this.columnMaterial = new THREE.ShaderMaterial({
      vertexShader: columnVertex, fragmentShader: columnFragment,
      uniforms: { uBase: { value: 0.16 }, uGain: { value: 1.5 }, uDim: { value: 1 } },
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
    this.setTowers([0]);
  }

  _dispose() {
    for (const o of [this.floors, this.spheres, this.columns?.mesh]) {
      if (!o) continue;
      this.group.remove(o);
      o.geometry.dispose();
    }
    this.floors = this.spheres = this.columns = null;
  }

  /** Choose which sentences are drawn. Each gets its own tower; they never share space. */
  setTowers(list) {
    this.towers = list.slice();
    this._rebuild();
  }

  // ------------------------------------------------------------------ layout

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
    this.gap = this.span + 16;                                 // distance between two towers
    this.towerZ = [];
    this.towers.forEach((k, j) => { this.towerZ[k] = ((this.towers.length - 1) / 2 - j) * this.gap; });

    let nf = 0, ns = 0, nc = 0;
    for (const k of this.towers) {
      const s = tr.sentence(k), z = this.towerZ[k], w = this.width[k] + 2 * MARGIN;
      col.set(SENTENCE_COLORS[k % SENTENCE_COLORS.length]);
      for (let l = 0; l <= L; l++) {
        m4.compose(a.set(this.x0 + this.width[k] / 2, l * DY, z), q0, s3.set(w, 1, DEPTH));
        this.floors.setMatrixAt(nf, m4);
        this.floorInfo.set([l, w, DEPTH], nf * 3);
        this.floorColor.set([col.r, col.g, col.b], nf * 3);
        nf++;
      }
      for (let p = 0; p < s.tokens.length; p++) {
        const i = s.start + p;
        for (let l = 0; l <= L; l++) {
          this.position(i, l, a);
          m4.compose(a, q0, s3.setScalar(RADIUS));
          this.spheres.setMatrixAt(ns, m4);
          this.sphereColor.set([col.r, col.g, col.b], ns * 3);
          this.sphereGlow[ns] = this._glow(i, l);
          a.toArray(this.space.cur, ns * 3);
          this.pickToken[ns] = i;
          this.pickLayer[ns] = l;
          ns++;
          if (l > 0) {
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
    this.space.count = ns;
  }

  /** Emitted light of token i's sphere on a floor, 0..1. */
  _glow() { return 0; }

  /** Radius and brightness (0..1) of the column that reaches token i on floor `layer`. */
  _column() { return { radius: COLUMN, strength: 0 }; }

  // ------------------------------------------------------------------- frame

  update() {
    const tr = this.trace;
    if (!tr) return;
    this.floorMaterial.uniforms.uCurrent.value = this.floor;
    this.floorMaterial.uniforms.uFocus.value = this.focus;

    // a head light a little above and to the left of the viewer, so shading never hides a sphere
    this.lightDir.set(-0.35, 0.55, 1).applyQuaternion(this.camera.quaternion).normalize();

    const whole = Math.round(this.floor);
    this._ring(this.selRing, this.selected >= 0 && this.shown(this.selected) ? { token: this.selected, layer: whole } : null);
    const h = this.hovered;
    this._ring(this.hoverRing, h && !(h.token === this.selected && h.layer === whole) ? h : null);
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
