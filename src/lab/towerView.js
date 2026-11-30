// Controller for the tower view of the LLM Lab: camera poses, floor travel, input,
// the layer ruler, the sentence written along the bottom and the control strip.
// The 3D objects themselves are in tower.js.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { escapeHtml as esc } from '../core/state.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { plainToken } from './trace.js';
import { TowerScene, DY, DEPTH, TEXT } from './tower.js';
import { SENTENCE_COLORS } from './tokenScene.js';

const DEG = Math.PI / 180;
const tmp = new THREE.Vector3();

export class TowerView {
  constructor(lab) {
    this.lab = lab;
    this.app = lab.app;
    this.scene = new TowerScene(this.app.camera);
    this.app.scene.add(this.scene.group);
    this.picker = new Picker(this.scene.space, this.app.camera, this.app.view, this.app.canvas);
    this.picker.pixelTolerance = 5;
    this.picker.sphereRadius = () => 1.15;

    this.visible = false;
    this.pose = 'overview';         // overview | floor
    this.floorTarget = 0;           // the floor we are going to (fractional only while playing)
    this.camFloor = 0;              // the floor the camera is framed on
    this.playing = false;
    this.playRate = 1.6;            // floors per second
    this.words = [];                // label entries: the sentence along the bottom
    this.copies = [];               // label entries: the same words beside the current floor
    this._whole = -1;

    this.el = document.getElementById('context');
    this.ruler = document.getElementById('ruler');
    this.ruler.addEventListener('click', (e) => {
      const f = e.target.closest('[data-f]');
      if (f) this.setFloor(Number(f.dataset.f));
    });

    // Scroll moves one floor. OrbitControls would turn the wheel into zoom, so the event is
    // taken in the capture phase before it reaches the canvas; zoom is pinch or Ctrl/Cmd + scroll.
    this._wheel = { acc: 0, last: 0, locked: false };
    document.addEventListener('wheel', (e) => this._onWheel(e), { capture: true, passive: false });
    window.addEventListener('keydown', (e) => this._onKey(e));
  }

  get trace() { return this.lab.trace; }
  get floor() { return Math.round(this.floorTarget); }

  // ------------------------------------------------------------ show / hide

  setVisible(on) {
    this.visible = on;
    this.scene.group.visible = on && !!this.trace;
    this.ruler.hidden = !on || !this.trace;
    if (!on) { this.playing = false; return; }
    if (this.trace) { this._labels(); this.overview(1.6); }
    this.render();
  }

  setTrace(trace) {
    this.scene.setTrace(trace);
    this.floorTarget = this.camFloor = this.scene.floor = 0;
    this.playing = false;
    this.select(trace.lastOf(0));
    if (!this.visible) return;
    this.scene.group.visible = true;
    this._labels();
    this.overview(1.2);
    this.render();
  }

  // ----------------------------------------------------------------- camera

  _direction(azimuth, elevation, out = new THREE.Vector3()) {
    return out.set(Math.sin(azimuth) * Math.cos(elevation), Math.sin(elevation), Math.cos(azimuth) * Math.cos(elevation));
  }

  /** Screen space the page chrome leaves free, as { top, bottom } in CSS pixels. */
  _free() {
    const dock = document.getElementById('dock'), bar = document.getElementById('topbar');
    const h = this.app.view.height;
    return { top: bar && !bar.hidden ? bar.offsetHeight : 0, bottom: dock && !dock.hidden ? dock.offsetHeight : 0, height: h };
  }

  /**
   * Camera pose that fits a box of the given half-size (as seen from the camera direction)
   * into the part of the screen the chrome leaves free, looking at `centre`.
   */
  _frame(centre, halfWidth, halfHeight, azimuth, elevation) {
    const cam = this.app.camera, t = Math.tan((cam.fov * DEG) / 2);
    const free = this._free(), share = Math.max(0.4, (free.height - free.top - free.bottom) / free.height);
    const dist = Math.max(halfHeight / (t * share), halfWidth / (t * cam.aspect * 0.9));
    // the free area is not centred on the screen: aim a little lower so the box sits inside it
    const target = centre.clone();
    target.y -= ((free.bottom - free.top) / free.height) * dist * t;
    return { position: target.clone().addScaledVector(this._direction(azimuth, elevation, tmp), dist), target };
  }

  _azimuth() {
    // several towers are seen from the corner, so that none hides another
    return (this.scene.towers.length > 1 ? 46 : 12) * DEG;
  }

  /** The whole tower (or all towers) in view. */
  overview(duration = 1.3) {
    if (!this.trace) return;
    const b = this.scene.bounds(), az = this._azimuth(), el = 16 * DEG;   // high enough to see every floor from above
    // seen from this direction; the near side looks larger, hence the extra depth term
    const halfW = (b.size.x * Math.cos(az) + b.size.z * Math.sin(az)) / 2 + 6;
    const halfH = b.size.y / 2 + 9 + (b.size.x * Math.sin(az) + b.size.z) * 0.12;
    const p = this._frame(b.centre.clone().setY(b.centre.y - 2.5), halfW, halfH * 1.06, az, el);
    this.pose = 'overview';
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(p.position, p.target, duration, 0);
  }

  /** Camera pose that frames one floor, a little from above. */
  _floorPose(l) {
    const b = this.scene.bounds(), az = this._azimuth(), el = 17 * DEG;
    const halfW = ((b.size.x * Math.cos(az) + b.size.z * Math.sin(az)) / 2) * 1.12 + 4;
    return this._frame(new THREE.Vector3(b.centre.x, l * DY, b.centre.z), halfW, DY * 2.4, az, el);
  }

  _enterFloor(l, duration = 1.0) {
    const p = this._floorPose(l);
    this.pose = 'floor';
    this.camFloor = l;
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(p.position, p.target, duration, 0);
  }

  // ----------------------------------------------------------------- floors

  /** Go to a floor. From the overview the camera flies in; after that it glides one floor at a time. */
  setFloor(l, { animate = true } = {}) {
    if (!this.trace) return;
    const next = Math.min(this.trace.L, Math.max(0, Math.round(l)));
    this.playing = false;
    this.floorTarget = next;
    if (!animate) this.scene.floor = next;
    if (this.pose === 'overview') this._enterFloor(next, animate ? 1.0 : 0.05);
  }

  stepFloor(d) { this.setFloor(this.floor + d); }

  /** Ride from the bottom floor to the top. */
  play(rate = 1.6) {
    if (!this.trace) return;
    if (this.playing) { this.playing = false; return; }
    this.playRate = rate;
    if (this.floorTarget >= this.trace.L - 1e-3) { this.floorTarget = 0; this.pose = 'overview'; }
    if (this.pose === 'overview') this._enterFloor(this.floor, 1.0);
    this.playing = true;
  }

  // -------------------------------------------------------------- selection

  /** hit: { token, layer } from a click, a token index, or -1 / null for "nothing". */
  select(hit) {
    if (hit === null || hit === undefined || hit === -1) return;
    const token = typeof hit === 'number' ? hit : hit.token;
    this.scene.selected = token;
    for (const w of [...this.words, ...this.copies]) w.cls = w.token === token ? `${w.base} sel` : w.base;
    if (typeof hit !== 'number' && hit.layer !== this.floor) this.setFloor(hit.layer);
  }

  /** Select the neighbouring token in the same sentence. */
  stepToken(d) {
    const tr = this.trace, t = tr.tokens[this.scene.selected];
    if (!t) return;
    const s = tr.sentence(t.sentence);
    this.select(s.start + Math.min(s.tokens.length - 1, Math.max(0, t.pos + d)));
  }

  hover(hit) {
    this.scene.hovered = hit;
    this.app.canvas.classList.toggle('pointing', !!hit);
  }

  pick(x, y) { return this.scene.hit(this.picker.pick(x, y)); }

  // ------------------------------------------------------------------ input

  _usable(e) {
    return this.visible && this.lab.active && this.trace && this.app.rig.mode === 'orbit' && !e.target.matches?.('input, textarea, select');
  }

  _onWheel(e) {
    if (!this._usable(e) || e.target !== this.app.canvas || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    e.stopPropagation();
    const w = this._wheel, now = performance.now();
    const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaY;
    if (Math.abs(dy) >= 50) {                                  // a mouse wheel notch: one floor each
      if (now - w.last > 60) this.stepFloor(dy < 0 ? 1 : -1);
      w.last = now;
      return;
    }
    // A trackpad swipe arrives as many small deltas followed by inertia. Add them up and
    // move exactly one floor per swipe; a pause ends the swipe.
    if (now - w.last > 180) { w.acc = 0; w.locked = false; }
    w.last = now;
    if (w.locked) return;
    w.acc += dy;
    if (Math.abs(w.acc) >= 24) { this.stepFloor(w.acc < 0 ? 1 : -1); w.locked = true; }
  }

  _onKey(e) {
    if (!this._usable(e) || e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'ArrowUp': this.stepFloor(1); break;
      case 'ArrowDown': this.stepFloor(-1); break;
      case 'ArrowRight': this.stepToken(1); break;
      case 'ArrowLeft': this.stepToken(-1); break;
      case 'Home': this.setFloor(0); break;
      case 'End': this.setFloor(this.trace.L); break;
      case ' ': if (e.target.matches?.('button')) return; this.play(); break;   // a focused button handles Space itself
      case 'o': case 'O': this.overview(); break;
      default: return;
    }
    e.preventDefault();
  }

  // ----------------------------------------------------------------- labels

  /** The sentence, written along the bottom in reading order with the real tokens. */
  _labels() {
    const tr = this.trace, sc = this.scene;
    this.words = [];
    this.copies = [];
    for (const k of sc.towers) {
      const s = tr.sentence(k), color = SENTENCE_COLORS[k % SENTENCE_COLORS.length];
      s.tokens.forEach((text, p) => {
        const i = s.start + p;
        sc.position(i, 0, tmp);
        const entry = { text: plainToken(text), center: true, size: TEXT, minPx: 7, maxPx: 22, color, token: i };
        this.words.push({ ...entry, pos: [tmp.x, -3.4, tmp.z + DEPTH / 2], base: 'twr-word', cls: 'twr-word' });
        // a second copy travels with the viewer, so the words stay readable high up the tower
        this.copies.push({ ...entry, pos: [tmp.x, 0, tmp.z + DEPTH / 2 + 0.6], base: 'twr-word here', cls: 'twr-word here', hide: true });
      });
    }
    this.select(sc.selected);
    this.app.labels.set('tags', [...this.words, ...this.copies]);
  }

  // ------------------------------------------------------------------ frame

  update(dt) {
    const tr = this.trace, sc = this.scene, rig = this.app.rig;
    if (!tr || !this.visible) return;

    if (this.playing && !rig.travel) {
      this.floorTarget = Math.min(tr.L, this.floorTarget + dt * this.playRate);
      if (this.floorTarget >= tr.L) this.playing = false;
    }
    const k = 1 - Math.exp(-dt * 9);
    const ease = (from, to) => (Math.abs(to - from) < 1e-3 ? to : from + (to - from) * k);
    sc.floor = ease(sc.floor, this.floorTarget);

    // Gliding between floors moves the camera and its orbit centre by the same amount, so
    // whatever angle the viewer has chosen is kept and orbiting keeps working on the way.
    if (this.pose === 'floor' && !rig.travel && rig.mode === 'orbit') {
      const next = ease(this.camFloor, this.floorTarget);
      const dy = (next - this.camFloor) * DY;
      if (dy !== 0) { this.app.camera.position.y += dy; rig.controls.target.y += dy; }
      this.camFloor = next;
    }
    sc.focus += ((this.pose === 'floor' ? 1 : 0) - sc.focus) * (1 - Math.exp(-dt * 4));
    sc.update(dt);

    const lifted = this.pose === 'floor' && sc.floor > 1.2;
    for (const c of this.copies) { c.hide = !lifted; c.pos[1] = sc.floor * DY - 2.6; }

    const whole = Math.round(sc.floor);
    if (whole !== this._whole) { this._whole = whole; this._readouts(); }
    const play = this.el.querySelector('#tw-play');
    if (play) { const label = this.playing ? 'Pause' : 'Play'; if (play.textContent !== label) play.textContent = label; }
  }

  // --------------------------------------------------------------------- UI

  render() {
    if (!this.visible || !this.lab.active) return;
    const tr = this.trace;
    if (!tr) { this.el.innerHTML = '<div class="row muted">Loading the model’s activations…</div>'; this.el.hidden = false; return; }
    const ex = this.lab.index?.examples ?? [];
    const options = ex.map((e) => `<option value="${esc(e.id)}"${e.id === this.lab.exampleId ? ' selected' : ''}>${esc(e.title)}</option>`).join('')
      + (this.lab.exampleId ? '' : '<option value="" selected>Your text</option>');

    this.el.classList.remove('wide');
    this.el.innerHTML = `
      <div class="row tower">
        <select id="tw-example" aria-label="Example" title="Recorded runs of the model">${options}</select>
        <button id="tw-down" title="Down one floor (↓ or scroll)" aria-label="Down one floor">▼</button>
        <span class="title" id="tw-floor"></span>
        <button id="tw-up" title="Up one floor (↑ or scroll)" aria-label="Up one floor">▲</button>
        <button id="tw-play" class="primary" title="Ride from the bottom floor to the top (Space)">Play</button>
        <button id="tw-whole" title="Show the whole tower (O)">Whole tower</button>
        <button id="tw-space" title="The older view: tokens placed by a 3D projection of their states">Space view</button>
      </div>`;
    this.el.hidden = false;
    const $ = (id) => this.el.querySelector(id);
    $('#tw-example').addEventListener('change', (e) => { if (e.target.value) this.lab.loadExample(e.target.value).catch((err) => toast(err.message)); });
    $('#tw-down').addEventListener('click', () => this.stepFloor(-1));
    $('#tw-up').addEventListener('click', () => this.stepFloor(1));
    $('#tw-play').addEventListener('click', () => this.play());
    $('#tw-whole').addEventListener('click', () => this.overview());
    $('#tw-space').addEventListener('click', () => this.lab.setKind('space'));

    // the ruler: one mark per floor, the top floor at the top
    let marks = '<span class="cap">floor</span>';
    for (let l = tr.L; l >= 0; l--) marks += `<button data-f="${l}" title="Go to floor ${l}${l === 0 ? ' (the input)' : l === tr.L ? ' (the output)' : ''}">${l}</button>`;
    this.ruler.innerHTML = marks;
    this.ruler.hidden = false;
    this._whole = -1;
  }

  _readouts() {
    const tr = this.trace, whole = this._whole;
    const n = this.el.querySelector('#tw-floor');
    if (n) n.textContent = `Floor ${whole} of ${tr.L}`;
    this.ruler.querySelectorAll('[data-f]').forEach((b) => b.classList.toggle('now', Number(b.dataset.f) === whole));
  }
}
