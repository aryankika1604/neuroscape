// Animated arcs from the selected concept to its true nearest neighbours.
// Thickness and brightness follow cosine similarity in the 512-d space.

import * as THREE from 'three';
import { TubeBatch, sampleBezier } from './tube.js';

const ARC_SEGMENTS = 28;             // samples along each arc
const ARC_RADIAL = 6;                // vertices around each arc
const ARC_BOW = 0.22;                // how far an arc bends sideways, as a share of its length
const REVEAL_SECONDS = 0.9;          // time the arcs take to grow out from the selection

// Shared temporaries, reused for every arc.
const start = new THREE.Vector3();
const end = new THREE.Vector3();
const control = new THREE.Vector3();         // the point the arc is pulled towards
const sideways = new THREE.Vector3();
const chord = new THREE.Vector3();           // the straight direction from start to end

export class Connections {
  /** `max` is the most arcs that can be drawn at once. */
  constructor(universe, max = 16) {
    this.u = universe;
    this.batch = new TubeBatch(max, ARC_SEGMENTS, ARC_RADIAL);
    this.mesh = this.batch.mesh;
    this.points = new Float32Array((ARC_SEGMENTS + 1) * 3);
    this.source = -1;
    this.targets = [];
    this.reveal = 0;
    this.colA = new THREE.Color();
    this.colB = new THREE.Color();
  }

  /** Draw arcs from item `source` to each of `neighbours` ([{ i, rel }]). */
  set(source, neighbours) {
    this.source = source;
    this.targets = neighbours.slice(0, this.batch.maxTubes);
    this.reveal = 0;
    this.rebuild();
  }

  /** Remove all arcs. */
  clear() {
    this.source = -1;
    this.targets = [];
    this.batch.commit(0);
  }

  /** Work out the shape of every arc again from where the items are now. */
  rebuild() {
    if (this.source < 0) return;
    const u = this.u;
    u.position(this.source, start);
    this.colA.fromArray(u.color, this.source * 3);

    for (let n = 0; n < this.targets.length; n++) {
      const target = this.targets[n];
      u.position(target.i, end);
      const length = start.distanceTo(end);

      // Bow the arc sideways: the control point is the middle of the chord, pushed out
      // at a right angle to it. Each arc gets a different direction, so they fan out.
      control.addVectors(start, end).multiplyScalar(0.5);
      sideways.set(Math.sin(n * 2.4), Math.cos(n * 2.4), Math.sin(n * 1.3 + 1.0));
      chord.subVectors(end, start).normalize();
      // remove the part along the chord: sideways = sideways - (sideways . chord) * chord
      sideways.addScaledVector(chord, -sideways.dot(chord)).normalize();
      control.addScaledVector(sideways, length * ARC_BOW);
      sampleBezier(start, control, end, ARC_SEGMENTS, this.points);

      const strength = target.rel ?? 1;                 // similarity, 0..1 within this neighbourhood
      const radius = 0.10 + 0.22 * strength;
      // thin at both ends, full radius in the middle (`along` runs from 0 to 1)
      function taperedRadius(along) {
        return radius * (0.55 + 0.45 * Math.sin(Math.PI * along));
      }
      this.colB.fromArray(u.color, target.i * 3);
      this.batch.write(n, this.points, taperedRadius, this.colA, this.colB, strength, n * 0.37);
    }
    this.batch.commit(this.targets.length);
  }

  /** Called every frame: follow the items while they move and let the arcs grow out. */
  update(dt, time) {
    if (this.source < 0) return;
    if (this.u.moved) this.rebuild();
    this.reveal = Math.min(1, this.reveal + dt / REVEAL_SECONDS);
    const uniforms = this.batch.material.uniforms;
    uniforms.uTime.value = time;
    uniforms.uReveal.value = this.reveal;
  }
}
