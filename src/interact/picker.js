// 3D picking by ray casting, written out by hand.
//
// A ray is built from the camera through the mouse position. For every item we
// compute how far its centre is from that ray. A point sprite has no real size in
// the world, so its tolerance is "N pixels at that depth": pixels are converted to
// world units with the same projection scale the point shader uses. Billboards and
// spheres use their real world radius. The best candidate is the one closest to the
// ray, with a small preference for items nearer the camera.

import * as THREE from 'three';
import { isImageKind } from '../scene/universe.js';

const ndc = new THREE.Vector2();
const fwd = new THREE.Vector3();

export class Picker {
  constructor(universe, camera, view, canvas) {
    this.u = universe;
    this.camera = camera;
    this.view = view;
    this.canvas = canvas;
    this.raycaster = new THREE.Raycaster();
    this.pixelTolerance = 11;       // CSS pixels
    this.imageRadius = () => 2;     // world half-size of an image billboard (set by main)
    this.sphereRadius = () => 0;    // world radius if the item is currently a sphere
    this.imagesVisible = () => true;
  }

  /** The ray from the camera through a point of the page (in CSS pixels). */
  ray(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    ndc.set(((clientX - rect.left) / rect.width) * 2 - 1, -((clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    return this.raycaster.ray;
  }

  pick(clientX, clientY) {
    const { origin: o, direction: d } = this.ray(clientX, clientY);
    this.camera.getWorldDirection(fwd);
    const cosView = d.dot(fwd);                    // converts distance along the ray to view depth

    const u = this.u, cur = u.cur;
    const pxToWorld = (this.pixelTolerance * this.view.dpr) / this.view.scale;
    const showImages = this.imagesVisible();
    const imgR = this.imageRadius();

    let best = -1, bestScore = Infinity;
    for (let i = 0; i < u.count; i++) {
      const image = isImageKind(u.kind[i]);
      if (image && !showImages) continue;
      const vx = cur[i * 3] - o.x, vy = cur[i * 3 + 1] - o.y, vz = cur[i * 3 + 2] - o.z;
      const t = vx * d.x + vy * d.y + vz * d.z;    // distance along the ray to the closest approach
      if (t < 1) continue;                         // behind the camera
      const perp2 = vx * vx + vy * vy + vz * vz - t * t;

      let r = pxToWorld * t * cosView;             // N pixels, expressed in world units at this depth
      if (image) r = Math.max(r * 0.6, imgR);
      else { const sr = this.sphereRadius(i); if (sr > r) r = sr; }
      if (perp2 > r * r) continue;

      const score = Math.sqrt(Math.max(perp2, 0)) / r + t * 0.0025;
      if (score < bestScore) { bestScore = score; best = i; }
    }
    return best;
  }
}
