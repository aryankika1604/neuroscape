// Controller for the tower view of the LLM Lab: camera poses, floor travel, input,
// the layer ruler, the sentence written along the bottom, the next-word guess beside
// every floor, the legend, the token drawer, story mode and the control strip.
// The 3D objects themselves are in tower.js.
//
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { bus, escapeHtml as esc } from '../core/state.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { plainToken, showToken } from './trace.js';
import { TowerScene, DY, DEPTH, TEXT, ARC_MIN } from './tower.js';
import { SENTENCE_COLORS } from './tokenScene.js';

const DEG = Math.PI / 180;
const LENS = 28;                  // field of view in the tower, degrees: a long lens keeps the columns nearly parallel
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
    this.picker.imagesVisible = () => false;     // entries flagged as not drawn are skipped (see tower.js)

    this.visible = false;
    this.pose = 'overview';         // overview | floor
    this.floorTarget = 0;           // the floor we are going to (fractional only while playing)
    this.camFloor = 0;              // the floor the camera is framed on
    this.playing = false;
    this.playRate = 1.6;            // floors per second
    this.words = [];                // label entries: the sentence along the bottom
    this.copies = [];               // label entries: the same words beside the current floor
    this.guesses = [];              // label entries: the next-word guess beside every floor
    this.drawerOpen = false;
    this.compare = false;           // one tower per sentence, side by side
    this.story = null;              // { i, wait } while the example's story is playing
    this.textOpen = false;          // the "your text" row of the strip
    this._whole = -1;
    this._drawerKey = '';

    this.el = document.getElementById('context');
    this.panel = document.getElementById('panel');
    this.legend = document.getElementById('twlegend');
    this.caption = document.getElementById('caption');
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

    // the free screen area changes when the controls are hidden or the window is resized
    let pending = 0;
    const refit = () => { clearTimeout(pending); pending = setTimeout(() => this.refit(), 120); };
    bus.on('present', refit);
    window.addEventListener('resize', refit);
  }

  get trace() { return this.lab.trace; }
  get floor() { return Math.round(this.floorTarget); }

  // ------------------------------------------------------------ show / hide

  setVisible(on) {
    this.visible = on;
    this.scene.group.visible = on && !!this.trace;
    this.ruler.hidden = !on || !this.trace;
    this.legend.hidden = true;
    this.app.rig.baseFov = on ? LENS : 55;                     // reached smoothly during the next camera travel
    if (!on) { this.playing = false; this.stopStory(); return; }
    if (this.trace) { this._labels(); this.overview(1.6); }
    this.render();
  }

  /** Every sentence as its own tower, side by side (true), or the first sentence alone (false). */
  setCompare(on) {
    const tr = this.trace, sc = this.scene;
    if (!tr) return;
    on = on && tr.meta.sentences.length > 1;
    if (on === this.compare) return;
    this.compare = on;
    sc.setTowers(on ? tr.meta.sentences.map((_, k) => k) : [0]);
    if (!sc.shown(sc.selected)) sc.selected = tr.lastOf(0);
    this._labels();
    if (this.pose === 'floor') this._enterFloor(this.floor, 1.1); else this.overview(1.1);
    this.render();
  }

  setTrace(trace) {
    this.compare = false;
    this.scene.setTrace(trace);
    this.floorTarget = this.camFloor = this.scene.floor = 0;
    this.playing = false;
    this.drawerOpen = false;
    this.stopStory();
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

  /**
   * Screen space the page chrome leaves free, in CSS pixels. `drawer` also keeps the right
   * edge clear for the token drawer and for the guess labels, which hang off the last word.
   */
  _free(drawer = false) {
    const dock = document.getElementById('dock'), bar = document.getElementById('topbar');
    const { width, height } = this.app.view;
    const wide = width > 900 && !document.body.classList.contains('present');     // nothing to keep clear of when presenting
    return {
      top: bar ? bar.offsetHeight : 0, bottom: (dock ? dock.offsetHeight : 0) + (this.story ? 70 : 0),    // a caption sits above the strip
      left: wide ? 56 : 0, right: wide ? (drawer ? 324 : 56) : 0, width, height,
    };
  }

  /**
   * Camera pose, seen from a given direction, in which the box min..max just fills the part
   * of the screen the chrome leaves free. The eight corners are projected by hand with the
   * camera's own basis and field of view; distance and aim are corrected until they fit
   * (perspective makes the near side of the box larger, so there is no closed form).
   */
  _fitPose(min, max, azimuth, elevation, drawer = false) {
    const cam = this.app.camera, t = Math.tan((LENS * DEG) / 2), free = this._free(drawer);
    const x0 = -1 + (2 * free.left) / free.width, x1 = 1 - (2 * free.right) / free.width;
    const y0 = -1 + (2 * free.bottom) / free.height, y1 = 1 - (2 * free.top) / free.height;
    const back = this._direction(azimuth, elevation);                   // from the target towards the camera
    const right = new THREE.Vector3(Math.cos(azimuth), 0, -Math.sin(azimuth));
    const up = new THREE.Vector3().crossVectors(back, right);
    const target = min.clone().add(max).multiplyScalar(0.5);
    let dist = min.distanceTo(max);
    const v = new THREE.Vector3();
    for (let pass = 0; pass < 20; pass++) {
      let lo = [Infinity, Infinity], hi = [-Infinity, -Infinity];
      for (let k = 0; k < 8; k++) {
        v.set(k & 1 ? max.x : min.x, k & 2 ? max.y : min.y, k & 4 ? max.z : min.z).sub(target).addScaledVector(back, -dist);
        const depth = Math.max(1e-3, -v.dot(back));
        const px = v.dot(right) / (depth * t * cam.aspect), py = v.dot(up) / (depth * t);
        lo = [Math.min(lo[0], px), Math.min(lo[1], py)];
        hi = [Math.max(hi[0], px), Math.max(hi[1], py)];
      }
      const fill = Math.max((hi[0] - lo[0]) / (x1 - x0), (hi[1] - lo[1]) / (y1 - y0));
      target.addScaledVector(right, ((lo[0] + hi[0]) / 2 - (x0 + x1) / 2) * dist * t * cam.aspect);
      target.addScaledVector(up, ((lo[1] + hi[1]) / 2 - (y0 + y1) / 2) * dist * t);
      dist *= Math.min(2, Math.max(0.5, fill / 0.95));
    }
    return { position: target.clone().addScaledVector(back, dist), target };
  }

  /** Viewing direction: several towers are seen from the corner, so that none hides another. */
  _azimuth() { return (this.scene.towers.length > 1 ? 52 : 12) * DEG; }

  /** The whole tower (or all towers) in view, with the sentence below and the guesses beside it. */
  overview(duration = 1.3) {
    if (!this.trace) return;
    const b = this.scene.bounds();
    const p = this._fitPose(b.min.clone().add(tmp.set(0, -6, 0)), b.max.clone().add(tmp.set(14, 4, 4)), this._azimuth(), 16 * DEG);
    this.pose = 'overview';
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(p.position, p.target, duration, 0);
  }

  /** Camera pose that frames one floor, a little from above, with two floors either side. */
  _floorPose(l) {
    const b = this.scene.bounds(), many = this.scene.towers.length > 1;
    const min = b.min.clone().setY(l * DY - DY * (many ? 0.6 : 2.3)), max = b.max.clone().setY(l * DY + DY * (many ? 0.8 : 2.3));
    max.x += 14;                                                        // the guess labels hang off the last word
    // With several towers the floor is seen from higher up and more from the front, so the
    // sentences read like lines of text, one behind the other, with the bridges between them.
    return many ? this._fitPose(min, max, 22 * DEG, 38 * DEG, true) : this._fitPose(min, max, this._azimuth(), 17 * DEG, true);
  }

  /** Frame the current pose again (after the free screen area has changed). */
  refit() {
    if (!this.visible || !this.lab.active || !this.trace || this.app.rig.mode !== 'orbit') return;
    if (this.pose === 'floor') this._enterFloor(this.floor, 0.6); else this.overview(0.6);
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
  setFloor(l, opts) {
    this.stopStory();                                          // the viewer has taken over
    this._setFloor(l, opts);
  }

  _setFloor(l, { animate = true } = {}) {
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
    this.stopStory();
    if (this.playing) { this.playing = false; return; }
    this.playRate = rate;
    if (this.floorTarget >= this.trace.L - 1e-3) { this.floorTarget = 0; this.pose = 'overview'; }
    if (this.pose === 'overview') this._enterFloor(this.floor, 1.0);
    this.playing = true;
  }

  // -------------------------------------------------------------- selection

  /**
   * hit: { token, layer } from a click on a sphere (also opens the drawer), a plain token
   * index, or -1 / null for "nothing" (closes the drawer; the selection itself stays, because
   * the arcs on every floor belong to it).
   */
  select(hit) {
    this._drawerKey = '';
    if (hit === null || hit === undefined || hit === -1) { this.drawerOpen = false; return; }
    const token = typeof hit === 'number' ? hit : hit.token;
    if (!this.scene.shown(token)) { this.scene.selected = token; this.setCompare(true); }   // it lives in another sentence
    this.scene.selected = token;
    for (const w of [...this.words, ...this.copies]) w.cls = w.token === token ? `${w.base} sel` : w.base;
    if (typeof hit !== 'number') {
      this.stopStory();
      this.drawerOpen = true;
      if (hit.layer !== this.floor) this.setFloor(hit.layer);
    }
    this._legend();
  }

  // ------------------------------------------------------------------ story

  /**
   * Play the example's story: each step shows its one-line caption while the camera goes to
   * the step's floor and the step's token is selected. Esc, or any move of the viewer's own,
   * hands control back.
   */
  startStory() {
    if (!this.trace?.story.length) return;
    this.playing = false;
    this.story = { i: -1, wait: 0 };
    this._storyStep(0);
    this.render();
  }

  _storyStep(i) {
    const tr = this.trace, step = tr.story[i];
    this.story.i = i;
    this.story.wait = 6.5;                                     // seconds, counted once the camera has arrived
    this.drawerOpen = false;
    this.setCompare(tr.meta.storyCompare || step.sentence > 0 || this.compare);
    this.select(tr.at(step.sentence, step.pos));
    this.setHead(step.head ?? -1);
    this._setFloor(step.layer);
    this.caption.innerHTML = `<span>${esc(step.text)}</span><small>${i + 1} of ${tr.story.length} · Esc to take over</small>`;
    this.caption.hidden = false;
  }

  stopStory() {
    if (!this.story) return;
    this.story = null;
    this.caption.hidden = true;
    this.render();
  }

  /** Esc: stop the story, else close the drawer or the text row. False if there was nothing to do. */
  escape() {
    if (this.story) { this.stopStory(); return true; }
    if (this.textOpen) { this.textOpen = false; this.render(); return true; }
    if (this.drawerOpen) { this.select(-1); return true; }
    return false;
  }

  /** Show the row where a sentence can be typed and run through the model (local server only). */
  openText() {
    if (!this.lab.server) { toast('Typing your own sentence needs the local server: cd pipeline && uv run python llm_server.py', 6000); return; }
    this.textOpen = true;
    this.render();
    this.el.querySelector('#tw-text')?.focus();
  }

  /** Which attention head the arcs show: 0-based, or -1 for the mean of all heads. */
  setHead(h) {
    if (!this.trace) return;
    this.scene.head = Math.min(this.trace.H - 1, Math.max(-1, h));
    this._drawerKey = '';
    const sel = this.el.querySelector('#tw-head');
    if (sel) sel.value = String(this.scene.head);
    this._legend();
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
      case ']': this.setHead(this.scene.head + 1); break;
      case '[': this.setHead(this.scene.head - 1); break;
      case 'c': case 'C': this.stopStory(); this.setCompare(!this.compare); break;
      case 's': case 'S': if (this.story) this.stopStory(); else this.startStory(); break;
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
    // Next to the last word of each sentence, on every floor: the model's top guess for the
    // word that comes next if it were read out there. Faintness is the probability.
    this.guesses = [];
    for (const k of sc.towers) {
      const last = tr.lastOf(k);
      for (let l = 0; l <= tr.L; l++) {
        const top = tr.lens(l, last)[0];
        sc.position(last, l, tmp);
        const out = l === tr.L;
        this.guesses.push({
          pos: [tmp.x + sc.tokW[last] / 2 + 0.9, tmp.y + 1.7, tmp.z], size: 1.9, minPx: 7, maxPx: 17,
          text: `${shorten(plainToken(top.text))} ${Math.round(top.p * 100)}%`,
          cls: out ? 'twr-guess out' : 'twr-guess',
          opacity: out ? 1 : 0.22 + 0.78 * top.p,             // the real output is always fully visible
          layer: l, sentence: k, p: top.p,
        });
      }
    }
    this.select(sc.selected);
    this.app.labels.set('tags', [...this.words, ...this.copies, ...this.guesses]);
  }

  // ------------------------------------------------------------------ frame

  update(dt, time) {
    const tr = this.trace, sc = this.scene, rig = this.app.rig;
    if (!tr || !this.visible) return;

    if (this.playing && !rig.travel) {
      this.floorTarget = Math.min(tr.L, this.floorTarget + dt * this.playRate);
      if (this.floorTarget >= tr.L) this.playing = false;
    }
    if (this.story && !rig.travel) {
      this.story.wait -= dt;
      if (this.story.wait <= 0) {
        if (this.story.i + 1 < tr.story.length) this._storyStep(this.story.i + 1); else this.stopStory();
      }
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
    sc.update(dt, time);

    const lifted = this.pose === 'floor' && sc.floor > 1.2;
    for (const c of this.copies) { c.hide = !lifted; c.pos[1] = sc.floor * DY - 2.6; }
    // Close up, guesses of floors far above or below would only pile up on screen. They are
    // hidden, never faded: for these labels faintness means probability.
    // With several towers close up, only the current floor and its neighbours are drawn at all.
    sc.slab = this.compare && this.pose === 'floor' ? 1 : Infinity;
    const near = this.compare ? 1.5 : 6.5;
    for (const w of this.words) w.hide = Number.isFinite(sc.slab) && sc.floor > 1.5;      // their floor is not drawn
    for (const g of this.guesses) g.hide = this.pose === 'floor' && Math.abs(g.layer - sc.floor) > near;

    const whole = Math.round(sc.floor);
    if (whole !== this._whole) { this._whole = whole; this._readouts(); this._legend(); }
    const key = `${whole}|${sc.selected}|${sc.head}|${this.drawerOpen}|${sc.towers.join()}`;
    if (key !== this._drawerKey) { this._drawerKey = key; this._drawer(); }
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
    this.el.innerHTML = `
      <div class="row tower">
        <select id="tw-example" aria-label="Example" title="Recorded runs of the model">${options}</select>
        <button id="tw-down" title="Down one floor (↓ or scroll)" aria-label="Down one floor">▼</button>
        <span class="title" id="tw-floor"></span>
        <button id="tw-up" title="Up one floor (↑ or scroll)" aria-label="Up one floor">▲</button>
        <button id="tw-play" class="primary" title="Ride from the bottom floor to the top (Space)">Play</button>
        <button id="tw-story" class="${this.story ? 'active' : ''}" ${tr.story.length ? '' : 'disabled'} title="A guided reading of this example in ${tr.story.length || 'a few'} short steps (S). Every caption is checked against the model.">${this.story ? 'Stop story' : 'Story'}</button>
        <button id="tw-whole" title="Show the whole tower (O)">Whole tower</button>
        <select id="tw-head" aria-label="Attention heads" title="Which of the ${tr.H} attention heads the arcs show ([ and ] step through them)">
          <option value="-1">Average of ${tr.H} heads</option>
          ${Array.from({ length: tr.H }, (_, h) => `<option value="${h}">Head ${h + 1}</option>`).join('')}
        </select>
        <button id="tw-compare" class="${this.compare ? 'active' : ''}" ${tr.meta.sentences.length > 1 ? '' : 'disabled'} title="Put each sentence of this example in its own tower, side by side, and join the words they share (C). Close up, only the current floor and the ones next to it are drawn.">Compare</button>
      </div>
      ${this.textOpen ? `<div class="row tower">
        <textarea id="tw-text" rows="2" spellcheck="false" placeholder="One sentence per line, up to ${this.lab.server?.maxSentences ?? 4}"></textarea>
        <button id="tw-run" class="primary"${this.lab.busy ? ' disabled' : ''}>${this.lab.busy ? 'Running…' : 'Run the model'}</button>
        <button id="tw-text-close" aria-label="Close" title="Close (Esc)">×</button>
      </div>` : ''}`;
    this.el.hidden = false;
    const $ = (id) => this.el.querySelector(id);
    $('#tw-example').addEventListener('change', (e) => { if (e.target.value) this.lab.loadExample(e.target.value).catch((err) => toast(err.message)); });
    $('#tw-down').addEventListener('click', () => this.stepFloor(-1));
    $('#tw-up').addEventListener('click', () => this.stepFloor(1));
    $('#tw-play').addEventListener('click', () => this.play());
    $('#tw-whole').addEventListener('click', () => this.overview());
    $('#tw-story').addEventListener('click', () => (this.story ? this.stopStory() : this.startStory()));
    if (this.textOpen) {
      const text = $('#tw-text');
      text.value = this._typed ?? '';
      text.addEventListener('input', () => { this._typed = text.value; });
      $('#tw-text-close').addEventListener('click', () => { this.textOpen = false; this.render(); });
      $('#tw-run').addEventListener('click', () => {
        const lines = text.value.split('\n').map((x) => x.trim()).filter(Boolean);
        if (!lines.length) { toast('Type at least one sentence.'); return; }
        this.lab.runCustom(lines.slice(0, this.lab.server?.maxSentences ?? 4));
      });
    }
    $('#tw-compare').addEventListener('click', () => { this.stopStory(); this.setCompare(!this.compare); });
    $('#tw-head').value = String(this.scene.head);
    $('#tw-head').addEventListener('change', (e) => this.setHead(Number(e.target.value)));

    // the ruler: one mark per floor, the top floor at the top
    let marks = '<span class="cap">floor</span>';
    for (let l = tr.L; l >= 0; l--) marks += `<button data-f="${l}" title="Go to floor ${l}${l === 0 ? ' (the input)' : l === tr.L ? ' (the output)' : ''}">${l}</button>`;
    this.ruler.innerHTML = marks;
    this.ruler.hidden = false;
    this._whole = -1;
    this._drawerKey = '';
    this._legend();
  }

  _headName() { return this.scene.head < 0 ? `average of ${this.trace.H} heads` : `head ${this.scene.head + 1}`; }

  /** The small legend: one short line per visual channel, with the scale's real numbers. */
  _legend() {
    const tr = this.trace, sc = this.scene;
    if (!this.visible || !tr) { this.legend.hidden = true; return; }
    const c = tr.meta.change, whole = Math.round(sc.floor);
    const word = sc.selected >= 0 ? plainToken(tr.tokens[sc.selected].text) : '';
    const arcs = whole === 0 ? 'Floor 0 is the input: no attention yet'
      : `Arc = where “${esc(word)}” looks, not why · ${this._headName()}`;
    const first = c.scaleExcludesFirst
      ? `<div class="row dim" title="The first token of a sentence is a known outlier in this model: its length explodes after a few layers and its direction then stops changing. It is drawn with its true values, but it is left out when the scale is chosen.">First word: not used to set the scale${c.firstStill ? ` · still on floors ${c.firstStill[0]}–${c.firstStill[1]}` : ''}</div>` : '';
    this.legend.innerHTML = `
      <div class="row" title="How far the token’s 1,024-number state turned between the floor below and this one: the angle between the two, from 0° (unchanged) to ${c.scaleDeg}° (the largest in this example). In this example a typical step is ${c.medianDeg}°; the step from floor 0 to 1 is ${c.floor1Deg[0]}–${c.floor1Deg[1]}°."><span class="sw glow"></span><span>Glow, thick line = word changed · 0°–${c.scaleDeg}°</span></div>
      <div class="row" title="Attention at this floor: the share of its attention the selected word gives to each earlier word (and to itself, the small loop). Thickness is the share; shares under ${ARC_MIN * 100}% are not drawn. The pulse runs from the word looked at to the word looking. Attention shows where a word looks, not why the model answers as it does."><span class="sw arc"></span><span id="twl-arc">${arcs}</span></div>
      <div class="row" title="The model’s own read-out applied to this floor: its top guess for the next word, and how sure it is. Only the top floor is the model’s real output; the model was never trained to be read lower down, so early floors are rough."><span class="sw guess">Aa</span><span>Label = next-word guess · faint = unsure · rough low down</span></div>
      ${this.compare ? `<div class="row" title="Where two sentences contain the same token, a bridge joins the two on every floor. Its thickness and brightness are the cosine similarity of the two 1,024-number states: 1 = identical, 0 = unrelated (no bridge). If the selected word is shared, only its bridges are drawn."><span class="sw bridge"></span><span>Bridge = same word in two sentences · thick = alike</span></div>` : ''}
      ${first}
      <div class="row dim" title="The model computes whole layers only. The glide of the camera and of the highlight between two floors is animation for the eye; no value is ever interpolated.">Gliding between floors is animation only</div>`;
    this.legend.hidden = false;
  }

  /** Details of the selected token on the current floor. Numbers and short labels only. */
  _drawer() {
    const tr = this.trace, sc = this.scene, i = sc.selected;
    if (!this.visible || !this.lab.active || !tr || !this.drawerOpen || i < 0 || !sc.shown(i)) { this.panel.hidden = true; return; }
    const layer = Math.round(sc.floor), tok = tr.tokens[i], sent = tr.sentence(tok.sentence);
    const color = SENTENCE_COLORS[tok.sentence % SENTENCE_COLORS.length];
    const bar = (p) => `<i class="bar" style="width:${Math.max(2, Math.min(100, p * 100)).toFixed(0)}%"></i>`;

    const guesses = tr.lens(layer, i).map((c) =>
      `<div class="nb static" style="color:var(--purple)"><span class="dot"></span><span class="l">${esc(showToken(c.text))}</span><span class="s">${(c.p * 100).toFixed(0)}%</span>${bar(c.p)}</div>`).join('');

    const row = tr.attentionRow(i, layer, sc.head);
    const looks = row
      ? [...row].sort((x, y) => y.w - x.w).slice(0, 4).map((r) =>
        `<div class="nb" data-i="${r.i}" style="color:${color}"><span class="dot"></span><span class="l">${r.i === i ? 'itself' : esc(showToken(tr.tokens[r.i].text))}</span><span class="s">${(r.w * 100).toFixed(0)}%</span>${bar(r.w)}</div>`).join('')
      : '<div class="note">Floor 0 is the input: no attention yet</div>';

    const twins = tr.twins(i).filter((j) => tr.tokens[j].sentence !== tok.sentence);
    const spark = (j) => {
      const w = 150, h = 30;
      const pts = Array.from({ length: tr.L + 1 }, (_, l) => `${(l / tr.L * w).toFixed(1)},${(h - 3 - Math.max(0, tr.cos(l, i, j)) * (h - 6)).toFixed(1)}`).join(' ');
      const x = (layer / tr.L * w).toFixed(1);
      return `<svg width="100%" height="${h}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Similarity on every floor"><polyline points="${pts}" fill="none" stroke="#78e5d7" stroke-width="1.6"/><line x1="${x}" x2="${x}" y1="0" y2="${h}" stroke="#b4a2ff" stroke-width="1.6"/></svg>`;
    };
    const same = twins.map((j) => {
      const t = tr.tokens[j];
      return `<div class="twin" data-i="${j}" title="Cosine similarity of the two 1,024-number states on every floor; the line marks this floor"><span class="dot" style="color:${SENTENCE_COLORS[t.sentence % SENTENCE_COLORS.length]}"></span>
        <span class="where">sentence ${t.sentence + 1}</span>${spark(j)}<span class="s">${tr.cos(layer, i, j).toFixed(2)}</span></div>`;
    }).join('');

    const turned = layer > 0 ? ` · turned ${tr.turn(layer, i).toFixed(0)}°` : '';
    this.panel.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>${esc(plainToken(tok.text))}</h2>
      <div class="cat"><span class="dot" style="color:${color}"></span>sentence ${tok.sentence + 1} · word ${tok.pos + 1} of ${sent.tokens.length} · floor ${layer}${turned}</div>
      <h3 title="The model’s read-out applied to this token on this floor: its five most likely next words.">Next-word guess</h3>
      ${guesses}
      <div class="note">${layer === tr.L ? 'Top floor: the model’s real output' : 'Rough on early floors'}</div>
      <h3 title="The share of this token’s attention that goes to each earlier token on this floor.">Looks at · ${this._headName()}</h3>
      ${looks}
      ${row ? '<div class="note">Where it looks, not why</div>' : ''}
      ${twins.length ? `<h3 title="How alike this token’s state is to the same token in the other sentence, measured in all 1,024 dimensions.">Same word elsewhere</h3>${same}` : ''}`;
    this.panel.hidden = false;
    this.panel.querySelector('.x').addEventListener('click', () => this.select(-1));
    this.panel.querySelectorAll('[data-i]').forEach((r) => r.addEventListener('click', () => { this.select(Number(r.dataset.i)); this.drawerOpen = true; }));
  }

  _readouts() {
    const tr = this.trace, whole = this._whole;
    const n = this.el.querySelector('#tw-floor');
    if (n) n.textContent = `Floor ${whole} of ${tr.L}`;
    this.ruler.querySelectorAll('[data-f]').forEach((b) => b.classList.toggle('now', Number(b.dataset.f) === whole));
  }
}

/** Guesses can be long tokens (for example <|endoftext|>): keep the label short. */
function shorten(text, max = 12) {
  const chars = [...text];
  return chars.length > max ? `${chars.slice(0, max - 1).join('')}…` : text;
}
