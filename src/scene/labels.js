// Text labels as a small, capped pool of DOM elements positioned by projecting
// world positions with the camera matrices each frame. Labelling thousands of
// points would be unreadable and slow, so only what matters gets a label:
// cluster names, the selection, its neighbours, the hovered item, and a few
// items nearest the camera.
//
// An entry is { i } (a universe item) or { pos: [x, y, z], text }, with optional:
//   cls      CSS class            color    text colour
//   center   centre the text on the point instead of starting beside it
//   size     text height in WORLD units: the label then grows and shrinks with distance
//            like an object in the scene (clamped to minPx..maxPx on screen)
//   opacity  0..1                 hide     skip this entry
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { isImageKind } from './universe.js';

const POOL = 288;
const v = new THREE.Vector3(), fwd = new THREE.Vector3();

export class Labels {
  constructor(universe, camera, view, root) {
    this.u = universe;
    this.camera = camera;
    this.view = view;
    this.root = root;
    this.pool = [];
    for (let i = 0; i < POOL; i++) {
      const el = document.createElement('div');
      el.style.display = 'none';
      root.appendChild(el);
      this.pool.push({ el, text: null, cls: null, shown: false });
    }
    this.groups = { sel: [], hover: [], near: [], tags: [] };   // entries: { i | pos, text?, cls, color? }
    this.showClusters = true;
    this.showNear = true;
    this.frame = 0;
  }

  set(group, entries) { this.groups[group] = entries; }

  _findNear() {
    const u = this.u, cam = this.camera;
    const fwd = cam.getWorldDirection(v).clone();
    const found = [];
    for (let i = 0; i < u.count; i++) {
      if (isImageKind(u.kind[i])) continue;
      const dx = u.cur[i * 3] - cam.position.x, dy = u.cur[i * 3 + 1] - cam.position.y, dz = u.cur[i * 3 + 2] - cam.position.z;
      const d = Math.hypot(dx, dy, dz);
      if (d > 70 || d < 2) continue;
      const along = (dx * fwd.x + dy * fwd.y + dz * fwd.z) / d;
      if (along < 0.82) continue;                 // roughly in front of the camera
      found.push([d * (1.6 - along), i]);
    }
    found.sort((a, b) => a[0] - b[0]);
    this.groups.near = this.showNear ? found.slice(0, 14).map((f) => ({ i: f[1], cls: 'near' })) : [];
  }

  update() {
    const u = this.u, cam = this.camera, { width, height } = this.view;
    if (this.frame++ % 10 === 0) this._findNear();

    const entries = [];
    const seen = new Set();
    const push = (e) => {
      if (e.i !== undefined) { if (seen.has(e.i)) return; seen.add(e.i); }
      entries.push(e);
    };
    this.groups.sel.forEach(push);
    this.groups.tags.forEach(push);
    this.groups.hover.forEach(push);
    if (this.showClusters) {
      const { pos } = u.centroids();
      u.categories.forEach((c, k) => entries.push({
        pos: [pos[k * 3], pos[k * 3 + 1] + 6, pos[k * 3 + 2]], text: c.name, cls: 'cluster', color: c.color, cluster: true,
      }));
    }
    this.groups.near.forEach(push);

    let n = 0;
    const placed = [];                             // screen positions of cluster names already shown
    cam.getWorldDirection(fwd);
    for (const e of entries) {
      if (n >= POOL) break;
      if (e.hide) continue;
      if (e.i !== undefined) v.fromArray(u.cur, e.i * 3); else v.fromArray(e.pos);
      const dist = v.distanceTo(cam.position);
      const depth = (v.x - cam.position.x) * fwd.x + (v.y - cam.position.y) * fwd.y + (v.z - cam.position.z) * fwd.z;
      v.project(cam);                              // world -> normalised device coordinates
      if (v.z > 1 || v.z < -1 || Math.abs(v.x) > 1.05 || Math.abs(v.y) > 1.05) continue;
      const x = (v.x * 0.5 + 0.5) * width;
      let y = (-v.y * 0.5 + 0.5) * height;
      if (e.cluster) {
        // cluster names that would sit on top of each other are pushed apart vertically
        for (let tries = 0; tries < 6 && placed.some((p) => Math.abs(p[0] - x) < 120 && Math.abs(p[1] - y) < 17); tries++) y += 17;
        placed.push([x, y]);
      }

      const slot = this.pool[n++];
      const text = e.text ?? u.labels[e.i];
      if (slot.text !== text) { slot.el.textContent = text; slot.text = text; }
      if (slot.cls !== e.cls) { slot.el.className = e.cls; slot.cls = e.cls; }
      let opacity = 1;
      if (e.cluster) {
        opacity = Math.min(0.85, Math.max(0, (dist - 90) / 160));      // cluster names fade as you fly in
        slot.el.style.color = e.color;
        slot.el.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) translate(-50%, 0)`;
      } else {
        if (e.cls === 'near') opacity = Math.min(1, Math.max(0, (70 - dist) / 25));
        else if (e.opacity !== undefined) opacity = e.opacity;
        slot.el.style.color = e.color ?? '';
        let tf = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0)`;
        if (e.center) tf += ' translate(-50%, -50%)';
        if (e.size) {
          // world size -> CSS pixels at this depth, with the same projection scale the point shader uses
          const px = (e.size * this.view.scale) / (Math.max(depth, 1e-3) * this.view.dpr);
          tf += ` scale(${(Math.min(e.maxPx ?? 20, Math.max(e.minPx ?? 8, px)) / 16).toFixed(3)})`;
        }
        slot.el.style.transform = tf;
      }
      slot.el.style.opacity = opacity.toFixed(2);
      if (!slot.shown) { slot.el.style.display = ''; slot.shown = true; }
    }
    for (; n < POOL; n++) {
      const slot = this.pool[n];
      if (slot.shown) { slot.el.style.display = 'none'; slot.shown = false; }
    }
  }
}
