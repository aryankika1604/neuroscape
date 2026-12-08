// Level of detail: concepts that matter right now (the selection's neighbours, and
// whatever is close to the camera) are promoted from flat points to lit, spinning
// spheres. The selected concept becomes a sun and is the scene's point light.

import * as THREE from 'three';
import { planetVertex, planetFragment, sunVertex, sunFragment } from '../shaders/planet.glsl.js';
import { isImageKind } from './universe.js';

const MAX_PLANETS = 56;              // the most spheres drawn at once
const NEAR_RADIUS = 34;              // concepts closer to the camera than this may become spheres
const NEAR_COUNT = 30;               // ...but only the 30 closest ones
const NEAR_EVERY_FRAMES = 12;        // they are looked for again every 12th frame
const GROW_SECONDS = 0.7;            // time a sphere takes to pop up after a selection
const SUN_RADIUS = 1.9;
const WHITE = new THREE.Color(1, 1, 1);

// Shared temporaries, reused every frame.
const instanceMatrix = new THREE.Matrix4();
const spin = new THREE.Quaternion();
const spinAxis = new THREE.Vector3();
const position = new THREE.Vector3();
const scale = new THREE.Vector3();

export class Planets {
  /** Create the spheres, the sun and the light. The camera is needed to find the concepts near it. */
  constructor(universe, camera) {
    this.u = universe;
    this.camera = camera;

    // One sphere shape, drawn many times ("instanced") with a colour and a seed per copy.
    const sphere = new THREE.IcosahedronGeometry(1, 4);
    this.colors = new Float32Array(MAX_PLANETS * 3);
    this.seeds = new Float32Array(MAX_PLANETS);
    this.attrColor = new THREE.InstancedBufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrSeed = new THREE.InstancedBufferAttribute(this.seeds, 1).setUsage(THREE.DynamicDrawUsage);
    sphere.setAttribute('aColor', this.attrColor);
    sphere.setAttribute('aSeed', this.attrSeed);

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
    this.mesh = new THREE.InstancedMesh(sphere, this.material, MAX_PLANETS);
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
    this.grow = 0;            // 0 right after a selection, 1 when its spheres are fully grown
    this.lightOverride = null; // Vector3: light the spheres from here instead (fusion probe)
  }

  /** Tell the planets which item is selected (-1 for none) and which items are its neighbours. */
  setSelection(index, neighbours) {
    this.selected = index;
    this.neighbours = neighbours;
    this.grow = 0;
    if (index >= 0) this.sunMaterial.uniforms.uColor.value.fromArray(this.u.color, index * 3);
  }

  /** Find the text items closest to the camera (straight-line distance in 3D). */
  _findNear() {
    const u = this.u;
    const eye = this.camera.position;
    const found = [];
    // squared distances are compared, which saves a square root per item
    const radiusSquared = NEAR_RADIUS * NEAR_RADIUS;
    for (let i = 0; i < u.count; i++) {
      if (isImageKind(u.kind[i])) continue;
      const dx = u.cur[i * 3] - eye.x;
      const dy = u.cur[i * 3 + 1] - eye.y;
      const dz = u.cur[i * 3 + 2] - eye.z;
      const distanceSquared = dx * dx + dy * dy + dz * dz;
      if (distanceSquared < radiusSquared) found.push({ distanceSquared, index: i });
    }
    found.sort((first, second) => first.distanceSquared - second.distanceSquared);
    this.near = [];
    for (const entry of found.slice(0, NEAR_COUNT)) this.near.push(entry.index);
  }

  /** Called every frame. */
  update(dt, time) {
    if (this.frame % NEAR_EVERY_FRAMES === 0) this._findNear();
    this.frame += 1;
    this.grow = Math.min(1, this.grow + dt / GROW_SECONDS);

    this.items = this._chooseSpheres();
    this._writeInstances(time);
    this._updateSunAndLight(time);
  }

  /** Decide which items are spheres this frame, and how big: [{ i, radius }]. */
  _chooseSpheres() {
    const u = this.u;
    const items = [];
    const used = new Set();
    if (this.selected >= 0) used.add(this.selected);       // the selection is drawn as the sun

    // the neighbours of the selection: the more similar, the bigger
    for (const neighbour of this.neighbours) {
      if (isImageKind(u.kind[neighbour.i]) || used.has(neighbour.i)) continue;
      used.add(neighbour.i);
      const relative = neighbour.rel ?? 1;
      items.push({ i: neighbour.i, radius: (0.75 + 0.9 * relative) * easeBack(this.grow) });
    }

    // whatever is close to the camera
    for (const i of this.near) {
      if (items.length >= MAX_PLANETS) break;
      if (used.has(i)) continue;
      used.add(i);
      // shrink to nothing as the camera gets very close, so a sphere never fills the view
      const distance = u.position(i, position).distanceTo(this.camera.position);
      const fade = Math.min(1, Math.max(0, (distance - 5) / 9));
      if (fade <= 0) continue;
      items.push({ i, radius: (0.55 + 0.25 * u.seed[i]) * fade });
    }
    return items;
  }

  /** Write position, spin, size and colour of every sphere into the instance buffers. */
  _writeInstances(time) {
    const u = this.u;
    for (let n = 0; n < this.items.length; n++) {
      const item = this.items[n];
      const seed = u.seed[item.i];
      u.position(item.i, position);
      // each planet spins about its own axis: rotation from an axis-angle quaternion
      // (the seed gives every planet its own axis, speed and starting angle)
      spinAxis.set(Math.sin(seed * 40), 1, Math.cos(seed * 70)).normalize();
      spin.setFromAxisAngle(spinAxis, time * (0.25 + seed * 0.5) + seed * 10);
      // one 4x4 matrix per sphere: scale, then rotate, then move into place
      instanceMatrix.compose(position, spin, scale.setScalar(item.radius));
      this.mesh.setMatrixAt(n, instanceMatrix);
      this.colors.set(u.color.subarray(item.i * 3, item.i * 3 + 3), n * 3);
      this.seeds[n] = seed;
    }
    this.mesh.count = this.items.length;
    this.mesh.instanceMatrix.needsUpdate = true;
    this.attrColor.needsUpdate = true;
    this.attrSeed.needsUpdate = true;
  }

  /** Show the sun at the selected concept and put the light where it belongs. */
  _updateSunAndLight(time) {
    const u = this.u;
    const uniforms = this.material.uniforms;
    const selectedIsText = this.selected >= 0 && !isImageKind(u.kind[this.selected]);
    if (selectedIsText) {
      // the selected concept is a sun, and the light shines from it in its own colour (made paler)
      u.position(this.selected, position);
      this.sun.visible = true;
      this.sun.position.copy(position);
      this.sun.scale.setScalar(SUN_RADIUS * easeBack(this.grow));
      this.sun.rotation.y = time * 0.15;
      this.sunMaterial.uniforms.uTime.value = time;
      this.light.position.copy(position);
      uniforms.uLightColor.value.copy(this.sunMaterial.uniforms.uColor.value).lerp(WHITE, 0.6);
      uniforms.uLightPower.value = 1.9;
      uniforms.uAmbient.value = 0.08;
      return;
    }

    this.sun.visible = false;
    const lit = this.selected >= 0 || this.lightOverride;
    if (this.lightOverride) {
      this.light.position.copy(this.lightOverride);
    } else if (this.selected >= 0) {
      this.light.position.copy(u.position(this.selected, position));
    } else {
      // no selection: a headlamp above and to the right of the camera
      position.set(12, 16, 0).applyQuaternion(this.camera.quaternion);
      this.light.position.copy(this.camera.position).add(position);
    }
    uniforms.uLightColor.value.copy(WHITE);
    uniforms.uLightPower.value = lit ? 1.9 : 1.3;
    uniforms.uAmbient.value = lit ? 0.1 : 0.16;
  }

  /** World radius of item i if it is currently a sphere (used by the picker). */
  radiusOf(i) {
    if (i === this.selected && this.sun.visible) return this.sun.scale.x;
    for (const item of this.items) {
      if (item.i === i) return item.radius;
    }
    return 0;
  }
}

/** Easing that goes a little past 1 and comes back, so a growing sphere "pops". t runs from 0 to 1. */
function easeBack(t) {
  const overshoot = 1.70158;
  return 1 + (overshoot + 1) * Math.pow(t - 1, 3) + overshoot * Math.pow(t - 1, 2);
}
