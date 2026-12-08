// Concept Fusion. Two concepts are blended in the 512-d space with spherical
// interpolation; every blend is given a place in the 3D universe by looking up its
// nearest real concepts, so the path between A and B bends through the clusters the
// blend actually resembles.
//
// Rule that keeps this interesting: the nearest concepts to a blend of A and B are
// almost always A and B themselves, so they are excluded from retrieval and placement,
// and the path is pinned back onto A and B near its two ends.

import * as THREE from 'three';
import { slerp, normalize } from '../data/embeddings.js';
import { smoothstep } from '../core/state.js';
import { TubeBatch } from './tube.js';
import { isImageKind } from './universe.js';
import { sunVertex, sunFragment } from '../shaders/planet.glsl.js';

const SAMPLES = 48;                  // blends evaluated along the path
const PATH_SEGMENTS = 120;           // tube segments of the path
const PATH_RADIUS = 0.24;
const PLACING_NEIGHBOURS = 8;        // each blend is placed among its 8 nearest concepts
const WEIGHT_FALLOFF = 0.05;         // a neighbour this much less similar than the best one counts about a third as much
const PIN_SHARE = 0.15;              // the first and last 15% of the path are pulled onto A and B
const SMOOTHING_PASSES = 3;
const PROBE_SIZE = 1.25;             // the glowing ball that marks the current blend
const MAX_TETHERS = 6;
const TETHER_SEGMENTS = 10;
const TETHER_RADIUS = 0.07;
const RESULT_TEXTS = 4;              // how many concepts and images are listed for the current blend
const RESULT_IMAGES = 2;
const REVEAL_SECONDS = 1.4;          // time the path takes to grow from A to B
// Camera pose while riding the path: behind, above and a little beside the probe.
const RIDE_BEHIND = 36;
const RIDE_ABOVE = 9;
const RIDE_BESIDE = 11;
const RIDE_LOOK_AHEAD = 0.05;        // look at the point this far further along the path (0..1)
const RIDE_LOOK_BELOW = 11;

const UP = new THREE.Vector3(0, 1, 0);
// Shared temporaries.
const blendPoint = new THREE.Vector3();
const scratch = new THREE.Vector3();
const tangent = new THREE.Vector3();
const sideways = new THREE.Vector3();
const tetherColor = new THREE.Color();

export class FusionPath {
  /** Create the path, the tethers and the probe. They stay hidden until two concepts are chosen with set(). */
  constructor(universe) {
    this.u = universe;
    this.group = new THREE.Group();
    this.group.visible = false;

    this.tube = new TubeBatch(1, PATH_SEGMENTS, 8);
    this.tube.material.uniforms.uPulses.value = 9;
    this.tube.material.uniforms.uSpeed.value = 0.35;
    this.tethers = new TubeBatch(MAX_TETHERS, TETHER_SEGMENTS, 4);
    this.tethers.material.uniforms.uPulses.value = 2;
    this.tethers.material.uniforms.uSpeed.value = 0.9;

    this.probeMaterial = new THREE.ShaderMaterial({
      vertexShader: sunVertex, fragmentShader: sunFragment,
      uniforms: { uColor: { value: new THREE.Color(1, 1, 1) }, uTime: { value: 0 } },
    });
    this.probe = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 4), this.probeMaterial);
    this.probe.scale.setScalar(PROBE_SIZE);
    this.group.add(this.tube.mesh, this.tethers.mesh, this.probe);

    this.A = -1;               // the two concepts being blended (item indices)
    this.B = -1;
    this.alpha = 0.5;          // how far the current blend is from A (0) to B (1)
    this.blends = [];          // per sample: [{ i, w }] neighbours used for placement
    this.curve = null;
    this.results = [];         // [{ i, s }] nearest concepts to the current blend
    this.vec = new Float32Array(universe.space.dim);
    this.colA = new THREE.Color();
    this.colB = new THREE.Color();
    this.colMix = new THREE.Color();
    this.points = new Float32Array((PATH_SEGMENTS + 1) * 3);
    this.linePts = new Float32Array((TETHER_SEGMENTS + 1) * 3);
    this.reveal = 0;
    this._stamp = -1;
    this.pose = { position: new THREE.Vector3(), lookAt: new THREE.Vector3() };   // camera ride
  }

  get active() { return this.A >= 0 && this.B >= 0; }

  /** Choose the two concepts to blend and build the path between them. */
  set(A, B) {
    this.A = A;
    this.B = B;
    this.group.visible = this.active;
    if (!this.active) return;
    this._computeBlends();
    this.colA.fromArray(this.u.color, A * 3);
    this.colB.fromArray(this.u.color, B * 3);
    this.reveal = 0;
    this._rebuild();
    this.setAlpha(this.alpha, true);
  }

  /**
   * For each blend along the way remember *which* concepts place it and with what weight; the 3D
   * position is recomputed from those whenever the layout changes.
   */
  _computeBlends() {
    const u = this.u;
    const space = u.space;
    const A = this.A;
    const B = this.B;
    const vectorA = space.vec(A);
    const vectorB = space.vec(B);
    // the path is laid through text concepts, and never through A and B themselves
    function leaveOut(j) {
      return j === A || j === B || isImageKind(u.kind[j]);
    }

    this.blends = [];
    for (let sample = 0; sample <= SAMPLES; sample++) {
      // the blend: a point on the arc from A to B in 512 dimensions, scaled back to length 1
      const blend = normalize(slerp(vectorA, vectorB, sample / SAMPLES, this.vec));
      const nearest = space.topK(blend, PLACING_NEIGHBOURS, leaveOut);
      // weight = exp((similarity - best similarity) / falloff): 1 for the best match, quickly less for the others
      const bestSimilarity = nearest[0].s;
      const weights = [];
      let weightSum = 0;
      for (const neighbour of nearest) {
        const weight = Math.exp((neighbour.s - bestSimilarity) / WEIGHT_FALLOFF);
        weights.push(weight);
        weightSum += weight;
      }
      // divide by the sum so that the weights of one blend add up to 1
      const placedBy = [];
      for (let n = 0; n < nearest.length; n++) {
        placedBy.push({ i: nearest[n].i, w: weights[n] / weightSum });
      }
      this.blends.push(placedBy);
    }
  }

  /** Build the 3D path again from where the concepts are now. */
  _rebuild() {
    const pathPoints = this._pathPoints();
    // a smooth curve through the points, then PATH_SEGMENTS + 1 evenly spread samples of it for the tube
    this.curve = new THREE.CatmullRomCurve3(pathPoints, false, 'centripetal');
    for (let n = 0; n <= PATH_SEGMENTS; n++) {
      this.curve.getPoint(n / PATH_SEGMENTS, blendPoint).toArray(this.points, n * 3);
    }
    this.tube.write(0, this.points, PATH_RADIUS, this.colA, this.colB, 1, 0);
    this.tube.commit(1);
    this._stamp = this.u.stamp;
    this._placeProbe();
  }

  /** One 3D point per blend: the weighted average of where its nearest concepts sit. */
  _pathPoints() {
    const u = this.u;
    const cur = u.cur;
    const positionA = u.position(this.A, new THREE.Vector3());
    const positionB = u.position(this.B, new THREE.Vector3());
    let pathPoints = [];
    for (let sample = 0; sample <= SAMPLES; sample++) {
      const t = sample / SAMPLES;
      blendPoint.set(0, 0, 0);
      for (const { i, w } of this.blends[sample]) {
        blendPoint.x += w * cur[i * 3];
        blendPoint.y += w * cur[i * 3 + 1];
        blendPoint.z += w * cur[i * 3 + 2];
      }
      // pin the ends onto A and B: `interior` is 0 at both ends and 1 in the middle part,
      // and it mixes between the straight line from A to B and the weighted position
      const interior = smoothstep(0, PIN_SHARE, t) * smoothstep(1, 1 - PIN_SHARE, t);
      scratch.lerpVectors(positionA, positionB, t).lerp(blendPoint, interior);
      pathPoints.push(scratch.clone());
    }
    // the neighbour sets change abruptly from sample to sample: smooth the polyline
    // (each inner point becomes half itself plus a quarter of each of its two neighbours)
    for (let pass = 0; pass < SMOOTHING_PASSES; pass++) {
      const smoothed = [];
      for (const pathPoint of pathPoints) smoothed.push(pathPoint.clone());
      for (let n = 1; n < SAMPLES; n++) {
        smoothed[n].copy(pathPoints[n - 1]).add(pathPoints[n + 1]).multiplyScalar(0.25).addScaledVector(pathPoints[n], 0.5);
      }
      pathPoints = smoothed;
    }
    return pathPoints;
  }

  /** Move the blend to `alpha` (0 = A, 1 = B) and look up what it is closest to. */
  setAlpha(alpha, force = false) {
    if (!this.active) return;
    const changed = force || Math.abs(alpha - this.alpha) > 1e-4;
    this.alpha = alpha;
    if (!changed) return;
    const space = this.u.space;
    const A = this.A;
    const B = this.B;
    const blend = normalize(slerp(space.vec(A), space.vec(B), alpha, this.vec));
    this.results = this.u.nearest(blend, { kText: RESULT_TEXTS, kImage: RESULT_IMAGES, skip: (j) => j === A || j === B });
    this._placeProbe();
  }

  /** Put the glowing probe at the current blend, with its tethers and the camera pose for the ride. */
  _placeProbe() {
    if (!this.curve) return;
    this.curve.getPoint(this.alpha, this.probe.position);
    this.colMix.copy(this.colA).lerp(this.colB, this.alpha);
    this.probeMaterial.uniforms.uColor.value.copy(this.colMix);
    this.tube.material.uniforms.uMarker.value = this.alpha;
    this._drawTethers();
    this._updateRidePose();
  }

  /** Thin tethers from the probe to the concepts the blend is closest to. */
  _drawTethers() {
    for (let n = 0; n < this.results.length; n++) {
      const result = this.results[n];
      this.u.position(result.i, scratch);
      // a straight line from the probe to the concept, as TETHER_SEGMENTS + 1 points
      for (let step = 0; step <= TETHER_SEGMENTS; step++) {
        blendPoint.lerpVectors(this.probe.position, scratch, step / TETHER_SEGMENTS).toArray(this.linePts, step * 3);
      }
      tetherColor.fromArray(this.u.color, result.i * 3);
      this.tethers.write(n, this.linePts, TETHER_RADIUS, this.colMix, tetherColor, result.rel ?? 1, n * 0.2);
    }
    this.tethers.commit(this.results.length);
  }

  /** Camera pose for the ride: behind and above the probe, looking ahead along the path. */
  _updateRidePose() {
    // the tangent is the direction the path runs in at the probe; the cross product
    // with "up" gives the direction to its side
    this.curve.getTangent(Math.min(0.999, Math.max(0.001, this.alpha)), tangent);
    sideways.crossVectors(tangent, UP).normalize();
    this.pose.position.copy(this.probe.position)
      .addScaledVector(tangent, -RIDE_BEHIND)
      .addScaledVector(UP, RIDE_ABOVE)
      .addScaledVector(sideways, RIDE_BESIDE);
    // aim a little below the path so the probe sits in the upper half, clear of the control bar
    this.curve.getPoint(Math.min(1, this.alpha + RIDE_LOOK_AHEAD), this.pose.lookAt).addScaledVector(UP, -RIDE_LOOK_BELOW);
  }

  /** Called every frame. */
  update(dt, time) {
    if (!this.active) return;
    if (this._stamp !== this.u.stamp) this._rebuild();       // the concepts moved: follow them
    this.reveal = Math.min(1, this.reveal + dt / REVEAL_SECONDS);
    this.tube.material.uniforms.uTime.value = time;
    this.tube.material.uniforms.uReveal.value = this.reveal;
    this.tethers.material.uniforms.uTime.value = time;
    this.probeMaterial.uniforms.uTime.value = time;
    this.probe.rotation.y = time * 0.4;
  }
}
