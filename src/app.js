// Application controller: builds the scene, owns selection / mode / layout state and
// runs the frame loop. UI modules call into this; scene modules know nothing about the DOM.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { bus, state, easeOut, clamp01 } from './core/state.js';
import { createRenderer } from './core/renderer.js';
import { Universe, KIND, STATE, isImageKind } from './scene/universe.js';
import { ConceptCloud } from './scene/conceptCloud.js';
import { ImageCloud } from './scene/imageCloud.js';
import { Planets } from './scene/planets.js';
import { Connections } from './scene/connections.js';
import { Environment } from './scene/environment.js';
import { Labels } from './scene/labels.js';
import { FusionPath } from './scene/fusionPath.js';
import { TubeBatch } from './scene/tube.js';
import { Picker } from './interact/picker.js';
import { CameraRig } from './interact/cameraRig.js';
import { EmbedClient } from './ai/embedClient.js';
import { place, normalize } from './data/embeddings.js';
import { DATA_URL } from './data/loader.js';

const STORE_KEY = 'neuroscape.user.v1';

export class App {
  constructor(data, canvas, labelRoot) {
    this.canvas = canvas;
    const R = createRenderer(canvas);
    Object.assign(this, R);                       // renderer, scene, camera, composer, bloom, view
    this.u = new Universe(data);
    const u = this.u;

    // Uniforms shared by every material that draws universe items.
    this.shared = {
      uMix: { value: 1 }, uTime: { value: 0 }, uScale: { value: this.view.scale },
      uFocus: { value: 0 }, uHonesty: { value: 0 }, uHoverId: { value: -1 },
      uCat: { value: -1 }, uImageFade: { value: 1 },
    };
    this.targets = { focus: 0, honesty: 0, imageFade: 1 };

    this.env = new Environment(u);
    this.cloud = new ConceptCloud(u, this.shared);
    this.images = new ImageCloud(u, this.shared, this.renderer);
    this.planets = new Planets(u, this.camera);
    this.links = new Connections(u, 16);
    this.fusion = new FusionPath(u);
    this.axis = new TubeBatch(1, 16, 6);          // lens axis
    this.axis.mesh.visible = false;
    this.scene.add(this.env.group, this.images.mesh, this.planets.group, this.cloud.mesh,
      this.links.mesh, this.fusion.group, this.axis.mesh);

    this.labels = new Labels(u, this.camera, this.view, labelRoot);
    this.rig = new CameraRig(this.camera, canvas, () => this.updateScale());
    this.picker = new Picker(u, this.camera, this.view, canvas);
    this.picker.imageRadius = () => this.images.size * 0.5;
    this.picker.sphereRadius = (i) => this.planets.radiusOf(i);
    this.picker.imagesVisible = () => this.shared.uImageFade.value > 0.5;

    this.embed = new EmbedClient(u, (s) => bus.emit('model', s));
    this.userThumbs = new Map();                  // item index -> data URL
    this.userItems = [];                          // persisted additions
    this.searchHits = [];
    this.fusionSlot = 0;
    this.fusionPlaying = false;
    this.layer = u.meta.nLayers - 1;
    this.layerPlaying = false;
    this.lens = null;
    this.clock = new THREE.Clock();
    this.time = 0;
    this.bloomOn = true;
    this.introPending = false;
    this.lab = null;                              // LLM Lab (src/lab/lab.js), attached by main.js

    this._bindPointer();
    this._loop = this._loop.bind(this);
  }

  // ------------------------------------------------------------------ boot

  /**
   * intro       play the concept map's opening now
   * deferIntro  the app opens on the LLM Lab; play the opening the first time the map is shown
   */
  start({ intro = true, deferIntro = false } = {}) {
    if (intro) this._bigBang();
    this.introPending = deferIntro;
    this._restoreUserItems();
    requestAnimationFrame(this._loop);
  }

  /** Big bang: everything starts in a tiny ball and expands into the layout. */
  _bigBang() {
    const u = this.u;
    this.introPending = false;
    for (let i = 0; i < u.count; i++) {
      const r = 2 * Math.cbrt(Math.random()), th = Math.random() * Math.PI * 2, ph = Math.acos(2 * Math.random() - 1);
      u.cur.set([r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th)], i * 3);
    }
    u.morphTo(u.layouts.umap, 4.2, easeOut);
    this.rig.autoRotate = true;
  }

  _loop() {
    requestAnimationFrame(this._loop);
    const dt = Math.min(this.clock.getDelta(), 0.1);
    this.time += dt;
    state.time = this.time;
    const u = this.u, sh = this.shared;

    this._advanceAnimations(dt);
    u.update(dt);
    this.rig.update(dt);

    sh.uMix.value = u.mix;
    sh.uTime.value = this.time;
    sh.uScale.value = this.view.scale;
    const k = Math.min(1, dt * 5);
    sh.uFocus.value += (this.targets.focus - sh.uFocus.value) * k;
    sh.uHonesty.value += (this.targets.honesty - sh.uHonesty.value) * k;
    sh.uImageFade.value += (this.targets.imageFade - sh.uImageFade.value) * k;

    this.cloud.update();
    this.images.update();
    this.planets.update(dt, this.time);
    this.links.update(dt, this.time);
    this.fusion.update(dt, this.time);
    this.env.update(dt, this.time);
    if (this.lab?.active) this.lab.update(dt, this.time);
    if (this.axis.mesh.visible) this.axis.material.uniforms.uTime.value = this.time;
    this.labels.update();
    u.moved = false;

    this.composer.render();
    bus.emit('frame', dt);
  }

  _advanceAnimations(dt) {
    if (this.fusionPlaying) {
      const a = Math.min(1, this.fusion.alpha + dt / 11);
      this.setFusionAlpha(a);
      if (a >= 1) this.stopFusionRide();
    }
    if (this.layerPlaying) {
      const top = this.u.meta.nLayers - 1;
      const l = Math.min(top, this.layer + dt * 1.15);
      this.setLayer(l);
      if (l >= top) { this.layerPlaying = false; bus.emit('layer', this.layer); }
    }
  }

  // --------------------------------------------------------------- pointer

  _bindPointer() {
    const c = this.canvas;
    let down = null, lastMove = null, scheduled = false, lastClick = null;

    c.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY, t: performance.now() };
      this.rig.autoRotate = false;
      if (this.fusionPlaying) this.stopFusionRide();
      bus.emit('interact');
    });
    c.addEventListener('pointermove', (e) => {
      lastMove = e;
      if (scheduled) return;
      scheduled = true;
      requestAnimationFrame(() => {
        scheduled = false;
        if (down || this.rig.busy) return;
        if (state.mode === 'llm') { this.lab.hover(this.lab.pick(lastMove.clientX, lastMove.clientY)); return; }
        this.hover(this.picker.pick(lastMove.clientX, lastMove.clientY));
      });
    });
    c.addEventListener('pointerleave', () => { if (state.mode === 'llm') this.lab.hover(this.lab.kind === 'tower' ? null : -1); else this.hover(-1); });
    c.addEventListener('pointerup', (e) => {
      if (!down) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved > 5) return;                       // it was a drag, not a click
      if (state.mode === 'llm') { this.lab.select(this.lab.pick(e.clientX, e.clientY)); return; }
      const i = this.picker.pick(e.clientX, e.clientY);
      // Double click / double tap is detected here rather than with the dblclick event,
      // so it behaves the same for mouse, pen and touch.
      const now = performance.now();
      const double = lastClick && now - lastClick.t < 380 && Math.hypot(e.clientX - lastClick.x, e.clientY - lastClick.y) < 8;
      lastClick = double ? null : { t: now, x: e.clientX, y: e.clientY };
      if (i < 0) { if (state.mode !== 'fusion') this.clearSelection(); return; }
      if (double) { this.select(i); this.travelTo(i); return; }
      if (state.mode === 'fusion') this.pickFusionEndpoint(i);
      else this.select(i);
    });
    c.addEventListener('wheel', () => { this.rig.autoRotate = false; }, { passive: true });
  }

  hover(i) {
    if (i === state.hovered) return;
    state.hovered = i;
    this.shared.uHoverId.value = i;
    this.canvas.classList.toggle('pointing', i >= 0);
    this.labels.set('hover', i >= 0 ? [{ i, cls: 'nb' }] : []);
  }

  // ------------------------------------------------------------- selection

  /** Anything that acts on the CLIP universe leaves the LLM Lab first. */
  _leaveLab() { if (state.mode === 'llm') this.setMode('explore'); }

  select(i, { travel = false, silent = false } = {}) {
    if (i < 0 || i >= this.u.count) return;
    this._leaveLab();
    state.selected = i;
    state.neighbours = this.u.neighbours(i);
    this.searchHits = [];
    this.planets.setSelection(i, state.neighbours);
    this.links.set(i, state.neighbours);
    this._refreshStates();
    if (!silent) bus.emit('select', i);
    if (travel) this.travelTo(i);
  }

  clearSelection() {
    if (state.selected < 0 && !this.searchHits.length) return;
    state.selected = -1;
    state.neighbours = [];
    this.searchHits = [];
    this.planets.setSelection(-1, []);
    this.links.clear();
    this._refreshStates();
    bus.emit('select', -1);
  }

  /** Push selection / fusion / search state into the per-item state attribute and the labels. */
  _refreshStates() {
    const pairs = [], sel = [];
    const fusing = state.mode === 'fusion' && this.fusion.active;
    if (fusing) {
      for (const r of this.fusion.results) { pairs.push([r.i, STATE.NEIGHBOUR]); sel.push({ i: r.i, cls: 'nb' }); }
      for (const e of [this.fusion.A, this.fusion.B]) { pairs.push([e, STATE.SELECTED]); sel.unshift({ i: e, cls: 'sel' }); }
    } else if (state.selected >= 0) {
      for (const n of state.neighbours) { pairs.push([n.i, STATE.NEIGHBOUR]); sel.push({ i: n.i, cls: 'nb' }); }
      pairs.push([state.selected, STATE.SELECTED]);
      sel.unshift({ i: state.selected, cls: 'sel' });
    } else if (this.searchHits.length) {
      for (const h of this.searchHits) { pairs.push([h.i, STATE.HIT]); sel.push({ i: h.i, cls: 'nb' }); }
    }
    this.u.setStates(pairs);
    this.labels.set('sel', sel);
    this.targets.focus = pairs.length ? 1 : 0;
    this.labels.showNear = !pairs.length;
  }

  travelTo(i, distance) {
    const p = this.u.position(i);
    const d = distance ?? (isImageKind(this.u.kind[i]) ? 32 : 40);
    this.rig.autoRotate = false;
    return this.rig.travelTo(p, d);
  }

  travelToCategory(c) {
    const { pos, spread } = this.u.centroids();
    const p = new THREE.Vector3(pos[c * 3], pos[c * 3 + 1], pos[c * 3 + 2]);
    this.rig.autoRotate = false;
    return this.rig.travelTo(p, Math.max(70, spread[c] * 3.2));
  }

  setCategory(c) {
    state.category = state.category === c ? -1 : c;
    this.shared.uCat.value = state.category;
    bus.emit('category', state.category);
    if (state.category >= 0) this.travelToCategory(c);
  }

  // ----------------------------------------------------------- mode/layout

  setMode(mode) {
    if (mode === state.mode) return;
    const prev = state.mode;
    state.mode = mode;
    const u = this.u;

    // leave the previous mode
    if (prev === 'fusion') {
      this.stopFusionRide();
      this.fusion.group.visible = false;
      this.planets.lightOverride = null;
      if (state.selected >= 0) this.select(state.selected, { silent: true });   // restore its arcs and planets
      else this.planets.setSelection(-1, []);
    }
    if (prev === 'layers') { this.layerPlaying = false; this.targets.imageFade = 1; }
    if (prev === 'lens') { this.axis.mesh.visible = false; this.labels.set('tags', []); }
    if (prev === 'llm') {
      this.lab.exit();
      this._showUniverse(true);
      this.rig.reset();
      if (this.introPending && mode === 'explore') this._bigBang();    // first look at the map
      this.introPending = false;
    }
    if ((prev === 'layers' || prev === 'lens') && mode !== 'layers' && !(mode === 'lens' && this.lens)) {
      u.morphTo(u.layouts[state.layout], 1.6);
    }
    this.labels.showClusters = true;

    // enter the new mode
    if (mode === 'fusion') {
      this.fusion.group.visible = this.fusion.active;
      if (!this.fusion.active) {
        const a = state.selected >= 0 ? state.selected : u.find('doctor');
        const b = u.find('robot') === a ? u.find('human') : u.find('robot');
        if (a >= 0 && b >= 0) this.setFusion(a, b);
      } else this._afterFusionChange();
    }
    if (mode === 'layers') {
      this.targets.imageFade = 0;
      this.layer = u.meta.nLayers - 1;
      u.morphTo(u.layerLayouts[this.layer], 1.6);
    }
    if (mode === 'lens' && this.lens) this._showLens();
    if (mode === 'llm') {
      this.clearSelection();
      this.hover(-1);
      if (state.category >= 0) this.setCategory(state.category);   // clear the legend filter
      this._showUniverse(false);
      this.lab.enter();
    }
    this._refreshStates();
    if (mode === 'llm') { this.labels.showNear = false; this.labels.showClusters = false; }
    bus.emit('mode', mode);
  }

  /** Show or hide everything that belongs to the CLIP universe (the sky stays). */
  _showUniverse(on) {
    for (const o of [this.cloud.mesh, this.images.mesh, this.planets.group, this.links.mesh, this.env.nebulae]) o.visible = on;
    document.getElementById('legend').hidden = !on;
  }

  setLayout(name) {
    if (!this.u.layouts[name]) return;
    const changed = state.layout !== name;
    state.layout = name;
    this.u.setTrustLayout(name);
    if (state.mode === 'layers' || state.mode === 'lens' || state.mode === 'llm') this.setMode('explore');
    else if (changed) this.u.morphTo(this.u.layouts[name], 2.2);
    bus.emit('layout', name);
    if (state.selected >= 0) bus.emit('select', state.selected);
  }

  setHonesty(on) {
    state.honesty = on;
    this.targets.honesty = on ? 1 : 0;
    this.env.nebulaTarget = on ? 0.25 : 1;
    bus.emit('honesty', on);
  }

  toggleFly() {
    this.rig.setMode(this.rig.mode === 'fly' ? 'orbit' : 'fly');
    this.rig.autoRotate = false;
  }

  toggleBloom() {
    this.bloomOn = !this.bloomOn;
    this.bloom.enabled = this.bloomOn;
  }

  // ---------------------------------------------------------------- fusion

  setFusion(a, b, { frame = true } = {}) {
    if (a < 0 || b < 0 || a === b) return;
    this.fusion.set(a, b);
    this._afterFusionChange();
    if (frame && state.mode === 'fusion' && !this.fusionPlaying) this.frameFusion();
  }

  /** Move the camera so the whole path from A to B is in view, seen from the side. */
  frameFusion() {
    const f = this.fusion;
    if (!f.active) return;
    const a = this.u.position(f.A), b = this.u.position(f.B);
    const mid = f.curve.getPoint(0.5, new THREE.Vector3()).add(a).add(b).multiplyScalar(1 / 3);
    const chord = b.clone().sub(a);
    // look at the path from the side the camera is already on, perpendicular to the chord
    const toCam = this.camera.position.clone().sub(mid);
    const dir = chord.clone().normalize();
    toCam.addScaledVector(dir, -toCam.dot(dir));
    if (toCam.lengthSq() < 1e-4) toCam.set(0, 1, 0);
    toCam.normalize();
    const dist = Math.max(70, chord.length() * 1.7);
    // shift the framing down so the path sits in the upper part of the screen, clear of the control bar
    const up = new THREE.Vector3(0, 1, 0).addScaledVector(toCam, -toCam.y).normalize();
    mid.addScaledVector(up, -dist * 0.17);
    this.rig.autoRotate = false;
    return this.rig.travelToPose(mid.clone().addScaledVector(toCam, dist), mid, 1.6);
  }

  pickFusionEndpoint(i) {
    const f = this.fusion;
    if (this.fusionSlot === 0) this.setFusion(i, f.B === i ? f.A : f.B);
    else this.setFusion(f.A === i ? f.B : f.A, i);
    this.fusionSlot = 1 - this.fusionSlot;
  }

  setFusionAlpha(alpha) {
    this.fusion.setAlpha(clamp01(alpha));
    this._afterFusionChange(true);
  }

  _afterFusionChange(alphaOnly = false) {
    const f = this.fusion;
    if (!f.active || state.mode !== 'fusion') return;
    this.links.clear();
    this.planets.selected = -1;
    this.planets.neighbours = f.results;
    this.planets.lightOverride = f.probe.position;
    this._refreshStates();
    bus.emit('fusion', { alphaOnly });
  }

  playFusion() {
    if (!this.fusion.active) return;
    this.setFusionAlpha(0);
    this.fusionPlaying = true;
    this.rig.setFollow(this.fusion.pose);
    bus.emit('fusion', { alphaOnly: true });
  }

  stopFusionRide() {
    if (!this.fusionPlaying) return;
    this.fusionPlaying = false;
    this.rig.clearFollow();
    bus.emit('fusion', { alphaOnly: true });
  }

  // ---------------------------------------------------------------- layers

  setLayer(l) {
    const u = this.u, top = u.meta.nLayers - 1;
    this.layer = Math.min(top, Math.max(0, l));
    const lo = Math.floor(this.layer), hi = Math.min(top, lo + 1);
    u.setBlend(u.layerLayouts[lo], u.layerLayouts[hi], this.layer - lo);
    bus.emit('layer', this.layer);
  }

  playLayers() {
    this.setLayer(0);
    this.layerPlaying = true;
  }

  // ------------------------------------------------------------------ lens

  /** Vector for a phrase: an existing concept if there is one, otherwise ask the model. */
  async vectorFor(text) {
    const i = this.u.find(text);
    return i >= 0 ? this.u.space.vec(i) : this.embed.text(text);
  }

  /** Semantic Lens: re-sort the universe along the direction from one idea to another. */
  async applyLens(from, to) {
    const u = this.u;
    const [va, vb] = await Promise.all([this.vectorFor(from), this.vectorFor(to)]);
    const dir = new Float32Array(u.space.dim);
    for (let j = 0; j < dir.length; j++) dir[j] = vb[j] - va[j];
    normalize(dir);

    const n = u.count;
    const score = Float32Array.from(u.space.sims(dir).subarray(0, n));   // projection onto the axis
    let mean = 0;
    for (let i = 0; i < n; i++) mean += score[i];
    mean /= n;
    let sd = 0;
    for (let i = 0; i < n; i++) sd += (score[i] - mean) ** 2;
    sd = Math.sqrt(sd / n) || 1;

    const base = u.layouts.umap;
    const L = u.layouts.lens ?? new Float32Array(u.capacity * 3);
    for (let i = 0; i < n; i++) {
      const z = Math.max(-3.4, Math.min(3.4, (score[i] - mean) / sd));
      L[i * 3] = z * 52;
      L[i * 3 + 1] = base[i * 3 + 1] * 0.38;
      L[i * 3 + 2] = base[i * 3 + 2] * 0.38;
    }
    u.layouts.lens = L;
    const order = Array.from({ length: n }, (_, i) => i).filter((i) => !isImageKind(u.kind[i])).sort((p, q) => score[q] - score[p]);
    this.lens = { from, to, high: order.slice(0, 7), low: order.slice(-7).reverse() };
    if (state.mode === 'lens') this._showLens();
    bus.emit('lens', this.lens);
    return this.lens;
  }

  _showLens() {
    const u = this.u, { from, to } = this.lens;
    u.morphTo(u.layouts.lens, 2.2);
    const pts = new Float32Array(17 * 3);
    for (let s = 0; s <= 16; s++) pts[s * 3] = -185 + 370 * (s / 16);
    this.axis.write(0, pts, 0.3, new THREE.Color(0x78e5d7), new THREE.Color(0xb4a2ff), 1, 0);
    this.axis.commit(1);
    this.axis.material.uniforms.uPulses.value = 12;
    this.axis.mesh.visible = true;
    this.labels.set('tags', [
      { pos: [-190, 0, 0], text: `◀ ${from}`, cls: 'tag' },
      { pos: [190, 0, 0], text: `${to} ▶`, cls: 'tag' },
    ]);
    this.labels.showClusters = false;
    this.rig.travelToPose(new THREE.Vector3(0, 55, 275), new THREE.Vector3(0, 0, 0));
  }

  clearLens() {
    this.lens = null;
    this.axis.mesh.visible = false;
    this.labels.set('tags', []);
    this.labels.showClusters = true;
    this.u.morphTo(this.u.layouts[state.layout], 1.8);
    bus.emit('lens', null);
  }

  // ---------------------------------------------------- search and growth

  /** Embed any phrase and light up the closest things in the universe. */
  async semanticSearch(query) {
    this._leaveLab();
    const vec = await this.embed.text(query);
    const hits = this.u.nearest(vec);
    state.selected = -1;
    state.neighbours = [];
    this.planets.setSelection(-1, hits);
    this.links.clear();
    this.searchHits = hits;
    this._refreshStates();
    const { pos } = place(this.u.space, vec, this.u.cur, { skip: (j) => isImageKind(this.u.kind[j]), anchor: 0.25 });
    this.rig.autoRotate = false;
    this.rig.travelTo(new THREE.Vector3(...pos), 46);
    bus.emit('search', { query, hits, vec });
    return hits;
  }

  /** Add a brand-new concept to the universe. */
  async addConcept(label, vec, { persist = true, announce = true } = {}) {
    if (announce) this._leaveLab();
    label = label.trim().slice(0, 80);
    const existing = this.u.find(label);
    if (existing >= 0) { this.select(existing, { travel: true }); return existing; }
    vec = vec ?? await this.embed.text(label);
    const i = this.u.add({ label, vec, kind: KIND.USER_TEXT, now: announce ? this.time : -100, extraLayouts: this.u.layouts.lens ? [this.u.layouts.lens] : [] });
    if (persist) this._persist({ label, kind: 'text', vec });
    if (announce) {
      this.env.shockwave(i, this.u.categories[this.u.cats[i]].rgb);
      this.select(i, { travel: true });
    }
    bus.emit('added', i);
    return i;
  }

  /** Add an uploaded image. It is embedded locally and never leaves the browser. */
  async addImage(file) {
    this._leaveLab();
    const bitmap = await createImageBitmap(file);
    const vec = await this.embed.image(file);
    const tile = this.images.addUserImage(bitmap);
    const thumb = this.images.userThumb(tile);
    const label = (file.name || 'your image').replace(/\.[^.]+$/, '').slice(0, 40) || 'your image';
    const i = this._insertUserImage({ label, vec, tile, thumb, now: this.time });
    this._persist({ label, kind: 'image', vec, thumb });
    this.env.shockwave(i, this.u.categories[this.u.cats[i]].rgb);
    this.select(i, { travel: true });
    bus.emit('added', i);
    return i;
  }

  _insertUserImage({ label, vec, tile, thumb, now = -100 }) {
    const i = this.u.add({ label, vec, kind: KIND.USER_IMAGE, tile, now, extraLayouts: this.u.layouts.lens ? [this.u.layouts.lens] : [] });
    this.userThumbs.set(i, thumb);
    return i;
  }

  /** Small image URL for an image item (curated or uploaded), or null for text. */
  thumb(i) {
    const k = this.u.kind[i];
    if (k === KIND.IMAGE) return new URL(`images/${i - this.u.nText}.webp`, DATA_URL).href;
    if (k === KIND.USER_IMAGE) return this.userThumbs.get(i) ?? null;
    return null;
  }

  credit(i) {
    return this.u.kind[i] === KIND.IMAGE ? this.u.credits[i - this.u.nText] : null;
  }

  // Additions are kept in localStorage so they survive a reload. This is a
  // convenience only: if storage is unavailable the app works without it.
  _persist(item) {
    this.userItems.push({ ...item, vec: encodeVec(item.vec) });
    if (this.userItems.length > 48) this.userItems.shift();
    try { localStorage.setItem(STORE_KEY, JSON.stringify(this.userItems)); } catch { /* storage full or blocked */ }
  }

  async _restoreUserItems() {
    let saved = [];
    try { saved = JSON.parse(localStorage.getItem(STORE_KEY) ?? '[]'); } catch { return; }
    if (!Array.isArray(saved)) return;
    for (const item of saved) {
      try {
        const vec = decodeVec(item.vec);
        if (vec.length !== this.u.space.dim || typeof item.label !== 'string') continue;
        if (item.kind === 'image' && item.thumb) {
          const img = new Image();
          img.src = item.thumb;
          await img.decode();
          const tile = this.images.addUserImage(img);
          this._insertUserImage({ label: item.label, vec, tile, thumb: item.thumb });
        } else {
          await this.addConcept(item.label, vec, { persist: false, announce: false });
        }
        this.userItems.push(item);
      } catch { /* skip a damaged entry */ }
    }
  }

  clearUserItems() {
    try { localStorage.removeItem(STORE_KEY); } catch { /* nothing to clear */ }
    location.reload();
  }
}

function encodeVec(v) {
  const bytes = new Uint8Array(v.buffer, v.byteOffset, v.byteLength);
  let s = '';
  for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s);
}

function decodeVec(b64) {
  const s = atob(b64);
  const bytes = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}
