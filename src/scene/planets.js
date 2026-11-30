// Level of detail: concepts that matter right now (the selection's neighbours, and
// whatever is close to the camera) are promoted from flat points to lit, spinning
// spheres. The selected concept becomes a sun and is the scene's point light.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { planetVertex, planetFragment, sunVertex, sunFragment } from '../shaders/planet.glsl.js';
import { isImageKind } from './universe.js';

const MAX = 56;
const NEAR_RADIUS = 34;
const m4 = new THREE.Matrix4(), q = new THREE.Quaternion(), axis = new THREE.Vector3();
const p = new THREE.Vector3(), s = new THREE.Vector3();

export class Planets {
  constructor(universe, camera) {
    this.u = universe;
    this.camera = camera;

    const geo = new THREE.IcosahedronGeometry(1, 4);
    this.colors = new Float32Array(MAX * 3);
    this.seeds = new Float32Array(MAX);
    this.attrColor = new THREE.InstancedBufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrSeed = new THREE.InstancedBufferAttribute(this.seeds, 1).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('aColor', this.attrColor);
    geo.setAttribute('aSeed', this.attrSeed);

    // The light itself: a real THREE.PointLight whose position/colour feed the shader.
    this.light = new THREE.PointLight(0xffffff, 1);
    this.material = new THREE.ShaderMaterial({
      vertexShader: planetVertex,
      fragmentShader: planetFragment,
      uniforms: {
        uLightPos: { value: this.light.position },
        uLightColor: { value: new THREE.Color(1, 1, 1) },
        uLightPower: { value: 1.6 },
        uAmbient: { value: 0.1 },
      },
    });
    this.mesh = new THREE.InstancedMesh(geo, this.material, MAX);
    this.mesh.count = 0;
    this.mesh.frustumCulled = false;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);

    this.sunMaterial = new THREE.ShaderMaterial({
      vertexShader: sunVertex,
      fragmentShader: sunFragment,
      uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uTime: { value: 0 } },
    });
    this.sun = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 5), this.sunMaterial);
    this.sun.visible = false;

    this.group = new THREE.Group();
    this.group.add(this.mesh, this.sun, this.light);

    this.selected = -1;
    this.neighbours = [];     // [{ i, s }]
    this.near = [];           // indices close to the camera
    this.items = [];          // what is currently drawn: [{ i, radius }]
    this.frame = 0;
    this.grow = 0;
    this.lightOverride = null; // Vector3: light the spheres from here instead (fusion probe)
  }

  setSelection(index, neighbours) {
    this.selected = index;
    this.neighbours = neighbours;
    this.grow = 0;
    if (index >= 0) this.sunMaterial.uniforms.uColor.value.fromArray(this.u.color, index * 3);
  }

  _findNear() {
    const u = this.u, cam = this.camera.position;
    const found = [];
    const r2 = NEAR_RADIUS * NEAR_RADIUS;
    for (let i = 0; i < u.count; i++) {
      if (isImageKind(u.kind[i])) continue;
      const dx = u.cur[i * 3] - cam.x, dy = u.cur[i * 3 + 1] - cam.y, dz = u.cur[i * 3 + 2] - cam.z;
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < r2) found.push([d2, i]);
    }
    found.sort((x, y) => x[0] - y[0]);
    this.near = found.slice(0, 30).map((f) => f[1]);
  }

  update(dt, time) {
    const u = this.u;
    if (this.frame++ % 12 === 0) this._findNear();
    this.grow = Math.min(1, this.grow + dt / 0.7);

    // Decide which items are spheres this frame.
    const items = [];
    const used = new Set();
    if (this.selected >= 0) used.add(this.selected);
    if (this.neighbours.length) {
      for (const n of this.neighbours) {
        if (isImageKind(u.kind[n.i]) || used.has(n.i)) continue;
        used.add(n.i);
        items.push({ i: n.i, radius: (0.75 + 0.9 * (n.rel ?? 1)) * easeBack(this.grow) });
      }
    }
    for (const i of this.near) {
      if (items.length >= MAX) break;
      if (used.has(i)) continue;
      used.add(i);
      // shrink to nothing as the camera gets very close, so a sphere never fills the view
      const d = u.position(i, p).distanceTo(this.camera.position);
      const fade = Math.min(1, Math.max(0, (d - 5) / 9));
      if (fade <= 0) continue;
      items.push({ i, radius: (0.55 + 0.25 * u.seed[i]) * fade });
    }
    this.items = items;

    items.forEach((it, n) => {
      u.position(it.i, p);
      // each planet spins about its own axis: rotation from an axis-angle quaternion
      const sd = u.seed[it.i];
      axis.set(Math.sin(sd * 40), 1, Math.cos(sd * 70)).normalize();
      q.setFromAxisAngle(axis, time * (0.25 + sd * 0.5) + sd * 10);
      m4.compose(p, q, s.setScalar(it.radius));
      this.mesh.setMatrixAt(n, m4);
      this.colors.set(u.color.subarray(it.i * 3, it.i * 3 + 3), n * 3);
      this.seeds[n] = sd;
    });
    this.mesh.count = items.length;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.attrColor.needsUpdate = true;
    this.attrSeed.needsUpdate = true;

    // Sun and light.
    const un = this.material.uniforms;
    if (this.selected >= 0 && !isImageKind(u.kind[this.selected])) {
      u.position(this.selected, p);
      this.sun.visible = true;
      this.sun.position.copy(p);
      this.sun.scale.setScalar(1.9 * easeBack(this.grow));
      this.sun.rotation.y = time * 0.15;
      this.sunMaterial.uniforms.uTime.value = time;
      this.light.position.copy(p);
      un.uLightColor.value.copy(this.sunMaterial.uniforms.uColor.value).lerp(WHITE, 0.6);
      un.uLightPower.value = 1.9;
      un.uAmbient.value = 0.08;
    } else {
      this.sun.visible = false;
      const lit = this.selected >= 0 || this.lightOverride;
      if (this.lightOverride) this.light.position.copy(this.lightOverride);
      else if (this.selected >= 0) this.light.position.copy(u.position(this.selected, p));
      else {
        // no selection: a headlamp above and to the right of the camera
        this.light.position.copy(this.camera.position)
          .add(p.set(12, 16, 0).applyQuaternion(this.camera.quaternion));
      }
      un.uLightColor.value.copy(WHITE);
      un.uLightPower.value = lit ? 1.9 : 1.3;
      un.uAmbient.value = lit ? 0.1 : 0.16;
    }
  }

  /** World radius of item i if it is currently a sphere (used by the picker). */
  radiusOf(i) {
    if (i === this.selected && this.sun.visible) return this.sun.scale.x;
    for (const it of this.items) if (it.i === i) return it.radius;
    return 0;
  }
}

const WHITE = new THREE.Color(1, 1, 1);
function easeBack(t) {
  const c1 = 1.70158, c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}
