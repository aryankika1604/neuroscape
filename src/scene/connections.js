// Animated arcs from the selected concept to its true nearest neighbours.
// Thickness and brightness follow cosine similarity in the 512-d space.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { TubeBatch, sampleBezier } from './tube.js';

const SEG = 28;
const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), up = new THREE.Vector3();
const chord = new THREE.Vector3();

export class Connections {
  constructor(universe, max = 16) {
    this.u = universe;
    this.batch = new TubeBatch(max, SEG, 6);
    this.mesh = this.batch.mesh;
    this.points = new Float32Array((SEG + 1) * 3);
    this.source = -1;
    this.targets = [];
    this.reveal = 0;
    this.colA = new THREE.Color();
    this.colB = new THREE.Color();
  }

  set(source, neighbours) {
    this.source = source;
    this.targets = neighbours.slice(0, this.batch.maxTubes);
    this.reveal = 0;
    this.rebuild();
  }

  clear() {
    this.source = -1;
    this.targets = [];
    this.batch.commit(0);
  }

  rebuild() {
    if (this.source < 0) return;
    const u = this.u;
    u.position(this.source, a);
    this.colA.fromArray(u.color, this.source * 3);

    this.targets.forEach((t, n) => {
      u.position(t.i, b);
      const len = a.distanceTo(b);
      // bow the arc sideways, perpendicular to the chord, alternating direction
      c.addVectors(a, b).multiplyScalar(0.5);
      up.set(Math.sin(n * 2.4), Math.cos(n * 2.4), Math.sin(n * 1.3 + 1.0));
      chord.subVectors(b, a).normalize();
      up.addScaledVector(chord, -up.dot(chord)).normalize();   // remove the part along the chord
      c.addScaledVector(up, len * 0.22);
      sampleBezier(a, c, b, SEG, this.points);

      const strength = t.rel ?? 1;                      // similarity, 0..1 within this neighbourhood
      const radius = 0.10 + 0.22 * strength;
      this.colB.fromArray(u.color, t.i * 3);
      this.batch.write(n, this.points, (x) => radius * (0.55 + 0.45 * Math.sin(Math.PI * x)), this.colA, this.colB, strength, n * 0.37);
    });
    this.batch.commit(this.targets.length);
  }

  update(dt, time) {
    if (this.source < 0) return;
    if (this.u.moved) this.rebuild();
    this.reveal = Math.min(1, this.reveal + dt / 0.9);
    const un = this.batch.material.uniforms;
    un.uTime.value = time;
    un.uReveal.value = this.reveal;
  }
}
