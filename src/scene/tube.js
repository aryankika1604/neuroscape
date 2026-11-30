// Hand-built tube geometry. A ring of vertices is swept along a list of points using
// parallel-transport frames, and written straight into pre-allocated buffers so the
// tubes can be rebuilt every frame (while the universe morphs) without allocating.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { flowVertex, flowFragment } from '../shaders/flow.glsl.js';

const T = new THREE.Vector3(), N = new THREE.Vector3(), B = new THREE.Vector3();
const P = new THREE.Vector3(), Q = new THREE.Vector3(), tmp = new THREE.Vector3();

export class TubeBatch {
  /**
   * @param maxTubes  how many tubes fit in the buffers
   * @param segments  samples along each tube (segments + 1 rings)
   * @param radial    vertices per ring
   */
  constructor(maxTubes, segments, radial = 6) {
    this.maxTubes = maxTubes;
    this.segments = segments;
    this.radial = radial;
    this.vertsPerTube = (segments + 1) * (radial + 1);
    const nv = maxTubes * this.vertsPerTube;

    this.position = new Float32Array(nv * 3);
    this.uv = new Float32Array(nv * 2);
    this.colorA = new Float32Array(nv * 3);
    this.colorB = new Float32Array(nv * 3);
    this.param = new Float32Array(nv * 2);

    // The index buffer and the uvs never change: build them once.
    const index = new Uint32Array(maxTubes * segments * radial * 6);
    let k = 0;
    for (let t = 0; t < maxTubes; t++) {
      const base = t * this.vertsPerTube;
      for (let s = 0; s <= segments; s++) {
        for (let r = 0; r <= radial; r++) {
          const v = base + s * (radial + 1) + r;
          this.uv[v * 2] = s / segments;
          this.uv[v * 2 + 1] = r / radial;
          if (s < segments && r < radial) {
            const a = v, b = v + radial + 1, c = v + 1, d = b + 1;
            index[k++] = a; index[k++] = b; index[k++] = c;
            index[k++] = c; index[k++] = b; index[k++] = d;
          }
        }
      }
    }

    const g = new THREE.BufferGeometry();
    this.attrPos = new THREE.BufferAttribute(this.position, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrA = new THREE.BufferAttribute(this.colorA, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrB = new THREE.BufferAttribute(this.colorB, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrParam = new THREE.BufferAttribute(this.param, 2).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('position', this.attrPos);
    g.setAttribute('uv', new THREE.BufferAttribute(this.uv, 2));
    g.setAttribute('aColorA', this.attrA);
    g.setAttribute('aColorB', this.attrB);
    g.setAttribute('aParam', this.attrParam);
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.setDrawRange(0, 0);
    this.geometry = g;
    this.indicesPerTube = segments * radial * 6;

    this.material = new THREE.ShaderMaterial({
      vertexShader: flowVertex,
      fragmentShader: flowFragment,
      uniforms: {
        uTime: { value: 0 }, uReveal: { value: 1 }, uOpacity: { value: 1 },
        uPulses: { value: 3 }, uSpeed: { value: 0.55 }, uMarker: { value: -1 },
      },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    this.mesh = new THREE.Mesh(g, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 3;
    this.count = 0;
  }

  /**
   * Write tube number `slot` from `points` (flat xyz array with segments + 1 samples).
   * `radius` may be a number or a function of u in [0, 1].
   */
  write(slot, points, radius, colorA, colorB, strength = 1, phase = 0) {
    const { segments, radial } = this;
    const base = slot * this.vertsPerTube;
    const rad = typeof radius === 'function' ? radius : () => radius;

    for (let s = 0; s <= segments; s++) {
      P.fromArray(points, s * 3);
      // tangent by central differences
      const i0 = Math.max(0, s - 1), i1 = Math.min(segments, s + 1);
      T.fromArray(points, i1 * 3).sub(Q.fromArray(points, i0 * 3));
      if (T.lengthSq() < 1e-10) T.set(0, 0, 1);
      T.normalize();

      if (s === 0) {
        // any vector perpendicular to the first tangent
        N.set(0, 1, 0);
        if (Math.abs(T.y) > 0.9) N.set(1, 0, 0);
        N.sub(tmp.copy(T).multiplyScalar(N.dot(T))).normalize();
      } else {
        // parallel transport: project the previous normal onto the new normal plane
        N.sub(tmp.copy(T).multiplyScalar(N.dot(T)));
        if (N.lengthSq() < 1e-10) N.set(1, 0, 0);
        N.normalize();
      }
      B.crossVectors(T, N);

      const r = rad(s / segments);
      for (let k = 0; k <= radial; k++) {
        const ang = (k / radial) * Math.PI * 2;
        const cx = Math.cos(ang) * r, sy = Math.sin(ang) * r;
        const v = base + s * (radial + 1) + k;
        this.position[v * 3] = P.x + N.x * cx + B.x * sy;
        this.position[v * 3 + 1] = P.y + N.y * cx + B.y * sy;
        this.position[v * 3 + 2] = P.z + N.z * cx + B.z * sy;
        this.colorA[v * 3] = colorA.r; this.colorA[v * 3 + 1] = colorA.g; this.colorA[v * 3 + 2] = colorA.b;
        this.colorB[v * 3] = colorB.r; this.colorB[v * 3 + 1] = colorB.g; this.colorB[v * 3 + 2] = colorB.b;
        this.param[v * 2] = strength; this.param[v * 2 + 1] = phase;
      }
    }
  }

  commit(count) {
    this.count = count;
    this.geometry.setDrawRange(0, count * this.indicesPerTube);
    this.attrPos.needsUpdate = true;
    this.attrA.needsUpdate = true;
    this.attrB.needsUpdate = true;
    this.attrParam.needsUpdate = true;
  }
}

/** Sample a quadratic Bezier (p0, control, p1) into `out` as segments + 1 points. */
export function sampleBezier(p0, c, p1, segments, out) {
  for (let s = 0; s <= segments; s++) {
    const t = s / segments, k = 1 - t;
    out[s * 3] = k * k * p0.x + 2 * k * t * c.x + t * t * p1.x;
    out[s * 3 + 1] = k * k * p0.y + 2 * k * t * c.y + t * t * p1.y;
    out[s * 3 + 2] = k * k * p0.z + 2 * k * t * c.z + t * t * p1.z;
  }
  return out;
}
