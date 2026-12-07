// Controller for the tower view of the LLM Lab: camera poses, floor travel, input,
// the layer ruler, the sentence written along the bottom, the answer card at the end of
// the sentence, the legend, the token drawer, the story ride (which also plays by itself
// on a first visit), removing an attention head and the control strip.
// The 3D objects themselves are in tower.js.

import * as THREE from 'three';
import { bus, escapeHtml as esc } from '../core/state.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { plainToken, showToken } from './trace.js';
import { TowerScene, DY, DEPTH, TEXT, ATTENTION_MIN } from './tower.js';
import { TILE_HEIGHT } from './tiles.js';
import { AnswerCards, guessWord, percent, screenPoint } from './card.js';
import { AlikeMeters } from './meters.js';

const DEG = Math.PI / 180;
const LENS = 28;                  // field of view in the tower, degrees: a long lens keeps the columns nearly parallel
// What the camera frames when it is parked at a floor, in world units around that floor.
const FLOOR_VIEW_BELOW = 3;
const FLOOR_VIEW_ABOVE = 9;
const FLOOR_VIEW_RIGHT = 14;      // room beside the last word, for the answer card
// From where a floor is looked at, in degrees: to the side (azimuth) and from above (elevation).
// Two rows are seen from higher up, so that the back row shows over the front row.
const ONE_ROW_AZIMUTH = 12, ONE_ROW_ELEVATION = 17;
const TWO_ROWS_AZIMUTH = 5, TWO_ROWS_ELEVATION = 34;
const WHOLE_AZIMUTH = 12, WHOLE_ELEVATION = 16;        // the whole tower
const METER_PLACE = 0.66;         // a meter sits this far along the way from the front word to the back word
const CARD_GAP = 1.6;             // world units between the last word and the answer card
const CARD_GUESSES = 3;           // the top guess and up to two runner-ups
// Attention: the exact percentage is written on the floor in front of each lit tile, and
// the note about the first word one row further forward.
const SHARE_TEXT = 1.25;          // height of that text, world units
const SHARE_FRONT = 1.5;          // how far in front of the tile it is written
const NOTE_FRONT = DEPTH / 2 + 0.6;       // the note about the first word sits just in front of the floor's edge
const LINE_PICK_PIXELS = 9;       // a click this close to an attention line counts as a click on it
// The story ride. A caption appears when its floor is reached and is held for a moment;
// then the floor glides to the next step's floor. This is animation only: no value is
// interpolated, and every caption is checked against the model in pipeline/build_llm.py.
const HOLD = 3.0;                 // seconds a caption is held before the ride goes on (Play)
const HOLD_FIRST = 1.0;           // the same on a first visit, where the answer should be reached quickly
const GLIDE_PER_FLOOR = 0.13;     // seconds of gliding per floor between two steps ...
const GLIDE_MIN = 0.9, GLIDE_MAX = 2.2;      // ... kept within these limits
const QUIET_KEYS = ['Shift', 'Control', 'Alt', 'Meta', 'CapsLock', 'Escape', 'p', 'P'];   // do not end a ride (Esc and P are handled in chrome.js)
const tmp = new THREE.Vector3();
const otherPoint = new THREE.Vector3();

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
    this.drawerOpen = false;
    this.compare = false;           // a second sentence is shown as a second row
    this.compareWith = 1;           // which sentence that is
    this.story = null;              // { i, t, last, hold, done } while the example's story is playing or its last caption is up
    this.textOpen = false;          // the "your text" row of the strip
    this.lineChoice = null;         // { from, layer, head, share, sentence }: the attention line that was clicked
    this.shares = [];               // label entries: the exact attention percentage in front of each lit tile
    this._attentionSeen = -1;       // the scene's attentionVersion these labels were made for
    this.cards = new AnswerCards(document.getElementById('cards'), this.app.camera, this.app.canvas);
    this._cardKey = '';
    this.meters = new AlikeMeters(document.getElementById('cards'), this.app.camera, this.app.canvas);
    this.meterPairs = [];           // [[token, token]]: the matching words that have a meter
    this._meterKey = '';
    this._whole = -1;
    this._drawerKey = '';

    this.el = document.getElementById('context');
    this.panel = document.getElementById('panel');
    this.legend = document.getElementById('twlegend');
    this.caption = document.getElementById('caption');
    this.question = document.getElementById('question');
    this.firstNote = document.getElementById('first-note');
    this.firstNote.addEventListener('click', () => {
      this.scene.showFirst = !this.scene.showFirst;
    });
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
    // Any click hands control to the viewer. Taken in the capture phase, so the ride has
    // already stopped when the click does its own work. (Play and Present deal with it themselves.)
    document.addEventListener('pointerdown', (e) => {
      if (this.story && !e.target.closest?.('#tw-play, #btn-present')) this.stopStory();
    }, true);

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
    this._question();
    if (!on) { this.playing = false; this.stopStory(); this.cards.clear(); this.meters.clear(); this.firstNote.hidden = true; return; }
    if (this.trace) { this._labels(); this.overview(1.6); }
    this.render();
  }

  /** The one line above the tower that says what this example asks. */
  _question() {
    const text = this.visible ? this.trace?.question ?? '' : '';
    this.question.textContent = text;
    this.question.hidden = !text;
  }

  /**
   * Show a second sentence as a second row behind the first (true), or the first sentence
   * alone (false). `other` says which sentence the second row is.
   */
  setCompare(on, other = this.compareWith) {
    const trace = this.trace;
    const scene = this.scene;
    if (!trace) return;
    const sentenceCount = trace.meta.sentences.length;
    if (sentenceCount < 2 || trace.intervention) on = false;   // a removed head is already a comparison, with itself
    if (other < 1 || other >= sentenceCount) other = 1;
    if (on === this.compare && other === this.compareWith) return;
    this.compare = on;
    this.compareWith = other;
    scene.setTowers(on ? [0, other] : [0]);
    if (!scene.shown(scene.selected)) scene.selected = trace.lastOf(0);
    this._labels();
    if (this.pose === 'floor') this._enterFloor(this.floor, 1.1); else this.overview(1.1);
    this.render();
  }

  setTrace(trace) {
    this.compare = false;
    this.compareWith = 1;
    this.scene.setTrace(trace);
    this.floorTarget = this.camFloor = this.scene.floor = 0;
    this.playing = false;
    this.drawerOpen = false;
    this.lineChoice = null;
    this.stopStory();
    this.select(trace.lastOf(0));
    this._question();
    this.app.canvas.setAttribute('aria-label', `The tower of the sentence: ${trace.sentence(0).text}`);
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
      top: (bar ? bar.offsetHeight : 0) + (this.question.hidden ? 0 : 52),      // the question sits under the top bar
      bottom: (dock ? dock.offsetHeight : 0) + (this.story ? 70 : 0),    // a caption sits above the strip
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

  /** The whole tower (or all towers) in view, with the sentence below and the guesses beside it. */
  overview(duration = 1.3) {
    if (!this.trace) return;
    const b = this.scene.bounds();
    const p = this._fitPose(b.min.clone().add(tmp.set(0, -6, 0)), b.max.clone().add(tmp.set(14, 4, 4)), WHOLE_AZIMUTH * DEG, WHOLE_ELEVATION * DEG);
    this.pose = 'overview';
    this.app.rig.setMode('orbit');
    return this.app.rig.travelToPose(p.position, p.target, duration, 0);
  }

  /**
   * Camera pose that frames one floor from a little above: the row of word tiles, some room
   * over it for the lines between words, and room on the right for what the model guesses.
   */
  _floorPose(l) {
    const bounds = this.scene.bounds();
    const floorY = l * DY;
    const min = bounds.min.clone().setY(floorY - FLOOR_VIEW_BELOW);
    const max = bounds.max.clone().setY(floorY + FLOOR_VIEW_ABOVE);
    max.x += FLOOR_VIEW_RIGHT;
    if (this.scene.towers.length > 1) return this._fitPose(min, max, TWO_ROWS_AZIMUTH * DEG, TWO_ROWS_ELEVATION * DEG, true);
    return this._fitPose(min, max, ONE_ROW_AZIMUTH * DEG, ONE_ROW_ELEVATION * DEG, true);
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

  /** A ride is going on (the story, or the plain ride). */
  get riding() { return this.playing || (!!this.story && !this.story.done); }

  /**
   * Play / Pause. An example with a story plays it: a ride from floor to floor with one
   * caption each. A trace without one (your own text, a removed head) or `plain` gives a
   * steady ride from the bottom floor to the top.
   */
  play(rate = 1.6, plain = false) {
    if (!this.trace) return;
    const riding = this.riding;
    this.stopStory();
    this.playing = false;
    if (riding) return;                                        // it was Pause
    if (!plain && this.trace.story.length) { this.startStory(); return; }
    this.playRate = rate;
    if (this.floorTarget >= this.trace.L - 1e-3) { this.floorTarget = 0; this.pose = 'overview'; }
    if (this.pose === 'overview') this._enterFloor(this.floor, 1.0);
    this.playing = true;
  }

  // -------------------------------------------------------------- selection

  /**
   * hit: { token, layer } from a click on a word (also opens the drawer), a plain token
   * index, or -1 / null for "nothing" (closes the drawer; the selection itself stays, because
   * the attention shown on every floor belongs to it).
   */
  select(hit) {
    this._drawerKey = '';
    if (hit === null || hit === undefined || hit === -1) { this.drawerOpen = false; return; }
    if (hit.line !== undefined) { this._chooseLine(hit.line); return; }
    const token = typeof hit === 'number' ? hit : hit.token;
    if (!this.scene.shown(token)) {                            // it lives in a sentence that is not shown: make that the second row
      this.scene.selected = token;
      this.setCompare(true, this.trace.tokens[token].sentence);
    }
    this.scene.selected = token;
    for (const w of this.words) w.cls = w.token === token ? `${w.base} sel` : w.base;
    if (typeof hit !== 'number') {
      this.stopStory();
      this.drawerOpen = true;
      if (hit.layer !== this.floor) this.setFloor(hit.layer);
    }
    this._legend();
  }

  // ------------------------------------------------------------------ story

  /**
   * Play the example's story as a ride: a caption appears when its floor is reached, the
   * step's token is selected, and after a short hold the floor glides on to the next step.
   * The last caption stays up. Any click, key or scroll hands control back.
   * `last` is the step to stop at, `hold` the seconds per caption; `instant` starts with
   * the camera already in place.
   */
  startStory({ last = Infinity, hold = HOLD, instant = false } = {}) {
    const steps = this.trace?.story ?? [];
    if (!steps.length) return;
    this.playing = false;
    this.story = { i: -1, t: 0, last: Math.min(steps.length - 1, last), hold, done: false };
    if (instant) { this.floorTarget = this.camFloor = this.scene.floor = steps[0].layer; this.pose = 'overview'; }
    this._storyStep(0, instant ? 0.05 : 1.0);
  }

  /**
   * On a first visit the story plays by itself, quickly, up to the floor where the answer
   * appears (computed from the trace, see Trace.answer), and stops there.
   */
  firstLook() {
    const tr = this.trace, answer = tr?.answer(0);
    if (!this.visible || !tr || !answer || tr.intervention || !tr.story.length) return;
    const at = tr.story.findIndex((s) => s.sentence === 0 && s.layer >= answer.floor);
    this.startStory({ last: at < 0 ? Infinity : at, hold: HOLD_FIRST, instant: true });
  }

  /** Arrive at step i: its caption, its token, and the camera on its floor. */
  _storyStep(i, travel = 1.0) {
    const tr = this.trace, step = tr.story[i];
    this.story.i = i;
    this.story.t = 0;                                          // seconds here, counted once the camera has arrived
    const wantCompare = tr.meta.storyCompare || step.sentence > 0 || this.compare;
    this.setCompare(wantCompare, step.sentence > 0 ? step.sentence : this.compareWith);
    const token = tr.at(step.sentence, step.pos);
    this.select(token);
    // close up on a word that other sentences share, the drawer gives the exact similarities the caption talks about
    this.drawerOpen = !step.whole && tr.twins(token).some((j) => tr.tokens[j].sentence !== step.sentence && this.scene.shown(j));
    this._drawerKey = '';
    this.setHead(step.head ?? -1);
    this.floorTarget = step.layer;
    // a step about "every floor" is shown on the whole tower; its floor is only highlighted
    if (step.whole) this.overview(1.2);
    else if (this.pose !== 'floor') this._enterFloor(step.layer, travel);
    this.caption.innerHTML = `<span>${esc(step.text)}</span>${i < this.story.last ? '<small>click or press a key to take over</small>' : ''}`;
    this.caption.hidden = false;
  }

  /** One frame of the ride: hold the caption, then glide to the next step's floor. */
  _storyFrame(dt) {
    const s = this.story, steps = this.trace.story;
    if (s.done || this.app.rig.travel) return;
    s.t += dt;
    if (s.t < s.hold) return;
    if (s.i >= s.last) { s.done = true; return; }              // the last caption stays until the viewer does something
    const a = steps[s.i].layer, b = steps[s.i + 1].layer;
    const glide = a === b ? 0 : Math.min(GLIDE_MAX, Math.max(GLIDE_MIN, Math.abs(b - a) * GLIDE_PER_FLOOR));
    const u = glide ? Math.min(1, (s.t - s.hold) / glide) : 1;
    this.floorTarget = a + (b - a) * u * u * (3 - 2 * u);      // eased, so the ride starts and stops gently
    if (u >= 1) this._storyStep(s.i + 1);
  }

  stopStory() {
    if (!this.story) return;
    this.story = null;
    this.floorTarget = Math.round(this.floorTarget);           // stopped between two floors: settle on the nearer one
    this.caption.hidden = true;
    this.drawerOpen = false;                                   // the story opened it; the viewer did not
    this._drawerKey = '';
  }

  /** Esc: stop the story, else close the drawer or the text row. False if there was nothing to do. */
  escape() {
    if (this.story) { this.stopStory(); return true; }
    if (this.lineChoice) { this._clearLine(); return true; }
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

  /** Which attention head is shown: 0-based, or -1 for the mean of all heads. */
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
    this.scene.hovered = hit && hit.line === undefined ? hit : null;
    this.app.canvas.classList.toggle('pointing', !!hit);
  }

  /** What is under the pointer: a word tile or a sphere { token, layer }, else an attention line { line }, else null. */
  pick(x, y) {
    const tileToken = this.scene.tiles.pick(this.picker.ray(x, y));
    if (tileToken >= 0) return { token: tileToken, layer: Math.round(this.scene.floor) };
    const sphere = this.scene.hit(this.picker.pick(x, y));
    if (sphere) return sphere;
    const line = this._pickLine(x, y);
    if (line >= 0) return { line };
    return null;
  }

  /**
   * Which attention line is under a point of the screen? Returns its number in
   * scene.lineList, or -1. The lines are thin, so they are picked on screen: the sample
   * points of every line are projected with the camera, and the pointer has to be within
   * a few pixels of one of the straight pieces between them.
   */
  _pickLine(x, y) {
    const lines = this.scene.lineList;
    const liftY = this.scene.lines.mesh.position.y;
    let best = -1;
    let bestDistance = LINE_PICK_PIXELS;
    for (let k = 0; k < lines.length; k++) {
      const points = lines[k].points;
      let previous = null;
      for (let s = 0; s < points.length; s += 3) {
        tmp.fromArray(points, s);
        tmp.y += liftY;
        const here = screenPoint(tmp, this.app.camera, this.app.canvas);
        if (here && previous) {
          const distance = distanceToSegment(x, y, previous, here);
          if (distance < bestDistance) {
            bestDistance = distance;
            best = k;
          }
        }
        previous = here;
      }
    }
    return best;
  }

  // ----------------------------------------------------- removing a head

  /**
   * Clicking an attention line picks the head behind it. An averaged line is 16 heads at
   * once, so the head that carries most of it is chosen and the view switches to that head.
   */
  _chooseLine(k) {
    const trace = this.trace;
    const scene = this.scene;
    const line = scene.lineList[k];
    if (!line) return;
    this.stopStory();
    const layer = this.floor;
    let head = scene.head;
    if (head < 0) head = trace.strongestHead(scene.selected, line.from, layer);
    if (head !== scene.head) this.setHead(head);
    let share = 0;
    for (const entry of trace.attentionRow(scene.selected, layer, head)) {
      if (entry.i === line.from) share = entry.w;
    }
    // which sentence of the untouched trace this line belongs to (a shown removal is already one sentence of it)
    let sentence = trace.tokens[scene.selected].sentence;
    if (this.lab.base) sentence = this.lab.baseSentence;
    this.lineChoice = { from: line.from, layer, head, share, sentence };
    this.render();
  }

  _clearLine() {
    if (!this.lineChoice) return;
    this.lineChoice = null;
    this.render();
  }

  /** True while the line that was clicked is still what the view shows. */
  _lineChoiceStillShown() {
    const choice = this.lineChoice;
    if (choice.layer !== Math.round(this.scene.floor)) return false;
    if (choice.head !== this.scene.head) return false;
    for (const line of this.scene.lineList) {
      if (line.from === choice.from) return true;
    }
    return false;
  }

  /**
   * Run the model again with one attention head of one sentence switched off: the head of
   * the line that was clicked (Delete), or any head by number.
   */
  async removeHead(layer = this.lineChoice?.layer, head = this.lineChoice?.head, sentence = this.lineChoice?.sentence ?? 0) {
    if (layer === undefined || head === undefined) return;
    this.stopStory();
    await this.lab.removeHead(layer, head, sentence);
  }

  // ------------------------------------------------------------------ input

  _usable(e) {
    return this.visible && this.lab.active && this.trace && this.app.rig.mode === 'orbit' && !e.target.matches?.('input, textarea, select');
  }

  _onWheel(e) {
    if (!this._usable(e) || e.target !== this.app.canvas || e.ctrlKey || e.metaKey) return;
    e.preventDefault();
    e.stopPropagation();
    this.stopStory();                                          // the viewer has taken over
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
    const onButton = (e.key === ' ' || e.key === 'Enter') && e.target.matches?.('button');    // the focused button acts on it itself
    if (this.story && !QUIET_KEYS.includes(e.key) && !onButton) {           // any key hands control to the viewer
      const riding = !this.story.done;
      this.stopStory();
      if (riding && e.key === ' ') { e.preventDefault(); return; }      // Space was Pause
    }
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
      case 'Delete': case 'Backspace': if (!this.lineChoice) return; this.removeHead(); break;
      default: return;
    }
    e.preventDefault();
  }

  // ----------------------------------------------------------------- labels

  /** The sentence, written along the bottom in reading order with the real tokens. */
  _labels() {
    const tr = this.trace, sc = this.scene;
    this.words = [];
    const ghost = sc.ghost?.sentence;                          // the untouched run behind an intervention: no text of its own
    for (const k of sc.towers) {
      if (k === ghost) continue;
      const s = tr.sentence(k), color = sc.colorOf(k);
      s.tokens.forEach((text, p) => {
        const i = s.start + p;
        sc.position(i, 0, tmp);
        const entry = { text: plainToken(text), center: true, size: TEXT, minPx: 7, maxPx: 22, color, token: i };
        this.words.push({ ...entry, pos: [tmp.x, -3.4, tmp.z + DEPTH / 2], base: 'twr-word', cls: 'twr-word' });
      });
    }
    this.select(sc.selected);
    this._setLabels();
    this._cardKey = '';
  }

  /** Hand the label system everything the tower writes: the sentence and the attention percentages. */
  _setLabels() {
    this.app.labels.set('tags', [...this.words, ...this.shares]);
  }

  // ----------------------------------------------------- "how alike" meters

  /** Decide which pairs of matching words get a meter, and give every meter its value for a floor. */
  _fillMeters(layer) {
    const scene = this.scene;
    this.meterPairs = [];
    if (scene.tilesOn && scene.towers.length === 2) this.meterPairs = scene.bridgePairs();
    this.meters.setCount(this.meterPairs.length);
    for (let n = 0; n < this.meterPairs.length; n++) {
      const pair = this.meterPairs[n];
      this.meters.setValue(n, this.trace.cos(layer, pair[0], pair[1]));
    }
  }

  /** Keep every meter between its two words, on the floor. */
  _placeMeters() {
    const scene = this.scene;
    for (let n = 0; n < this.meterPairs.length; n++) {
      const pair = this.meterPairs[n];
      scene.position(pair[0], scene.floor, tmp);
      scene.position(pair[1], scene.floor, otherPoint);
      tmp.lerp(otherPoint, METER_PLACE);                     // nearer the back row, where the front tiles do not cover it
      this.meters.place(n, tmp);
    }
  }

  // -------------------------------------------------------------- attention

  /** One label per lit tile with the exact share of attention, for example "12%". */
  _makeShareLabels() {
    this.shares = [];
    const firstToken = this.scene.attention.first?.token;
    for (const item of this.scene.litWords()) {
      if (item.token === firstToken) continue;                 // the note about the first word gives its share
      this.shares.push({ token: item.token, text: percent(item.share), cls: 'twr-share', center: true, size: SHARE_TEXT, minPx: 9, maxPx: 17, pos: [0, 0, 0], hide: true });
    }
    this._setLabels();
  }

  /** Keep every percentage on the floor in front of its tile while the floor moves. */
  _placeShareLabels() {
    const scene = this.scene;
    for (const label of this.shares) {
      label.hide = !scene.tilesOn || !scene.tiles.footOf(label.token, tmp);
      label.pos[0] = tmp.x;
      label.pos[1] = tmp.y;
      label.pos[2] = tmp.z + SHARE_FRONT;
    }
  }

  /**
   * The note about the first word, for example "62% resting on the first word". The first
   * word takes a large share of attention on most floors, so its tile is not lit unless
   * the viewer clicks this note.
   */
  _updateFirstNote() {
    const scene = this.scene;
    const first = scene.attention.first;
    const note = this.firstNote;
    const point = first && scene.tilesOn && scene.tiles.footOf(first.token, tmp) ? screenPoint(tmp.setZ(tmp.z + NOTE_FRONT), this.app.camera, this.app.canvas) : null;
    if (!point) {
      note.hidden = true;
      return;
    }
    const text = `${percent(first.share)} resting on the first word`;
    if (note.dataset.text !== text + this._headName()) {
      note.dataset.text = text + this._headName();
      note.innerHTML = `<span>${text}</span><small>${this._headName()}</small>`;
    }
    note.setAttribute('aria-pressed', scene.showFirst ? 'true' : 'false');
    note.title = scene.showFirst ? 'Click to stop lighting the first word' : 'Click to light the first word too';
    note.style.transform = `translate(${point.x.toFixed(1)}px, ${point.y.toFixed(1)}px) translate(-28px, 0)`;
    note.hidden = false;
  }

  // ------------------------------------------------------------ answer card

  /** The sentences that get an answer card: every one that is shown, except a ghost copy. */
  _cardSentences() {
    const ghost = this.scene.ghost?.sentence;
    const sentences = [];
    for (const k of this.scene.towers) {
      if (k !== ghost) sentences.push(k);
    }
    return sentences;
  }

  /** What the card of one sentence says on a floor (see card.js for the format). */
  _cardContent(sentence, layer) {
    const trace = this.trace;
    const content = { heading: 'Guess on this floor', final: false, compact: false, guesses: [], note: 'Only the top floor is the model’s real answer', before: '' };
    if (this._cardSentences().length > 1) content.compact = true;      // two rows, two cards: each shows its top guess only
    if (layer === 0) {
      // Floor 0 is the typed words themselves; reading a guess off it only gives the last word back.
      content.note = 'Floor 0 is the sentence as it was typed';
      return content;
    }
    if (layer === trace.L) {
      content.heading = 'The model’s answer';
      content.final = true;
      content.note = '';
    }
    const candidates = trace.lens(layer, trace.lastOf(sentence)).slice(0, CARD_GUESSES);
    for (const candidate of candidates) {
      const isRunnerUp = content.guesses.length > 0;
      if (isRunnerUp && Math.round(candidate.p * 100) === 0) continue;       // a runner-up at 0% says nothing
      content.guesses.push({ word: guessWord(candidate.text), share: candidate.p });
    }
    content.before = this._guessBefore(sentence, layer, content.guesses[0]);
    return content;
  }

  /**
   * After a head was removed: one line saying what the untouched model guessed on this
   * floor, if that differs from the guess that is shown. Otherwise an empty string.
   */
  _guessBefore(sentence, layer, shownGuess) {
    const ghost = this.scene.ghost;
    if (!ghost || sentence !== 0 || layer < ghost.from) return '';
    const original = this.trace.lens(layer, this.trace.lastOf(ghost.sentence))[0];
    const line = `${guessWord(original.text)} ${percent(original.p)}`;
    if (line === `${shownGuess.word} ${percent(shownGuess.share)}`) return '';
    return `Before the head was removed: ${line}`;
  }

  /** Fill the cards for a floor. */
  _fillCards(layer) {
    const sentences = this._cardSentences();
    this.cards.setCount(sentences.length);
    for (let n = 0; n < sentences.length; n++) {
      this.cards.setContent(n, this._cardContent(sentences[n], layer));
    }
  }

  /** Keep every card at the end of its sentence, level with the words of the current floor. */
  _placeCards() {
    const scene = this.scene;
    const sentences = this._cardSentences();
    const free = this._free();
    const area = { top: free.top, bottom: free.height - free.bottom };
    for (let n = 0; n < sentences.length; n++) {
      const lastToken = this.trace.lastOf(sentences[n]);
      scene.position(lastToken, 0, tmp);
      tmp.x += scene.tokW[lastToken] / 2 + CARD_GAP;
      tmp.y = scene.floor * DY;
      if (scene.tilesOn) tmp.y += TILE_HEIGHT / 2;             // level with the middle of the word tiles
      const cardTop = this.cards.place(n, tmp, area);
      // the next card belongs to the row behind, which is higher on screen: keep it above this one
      if (cardTop !== null) area.bottom = cardTop;
    }
  }

  // ------------------------------------------------------------------ frame

  update(dt, time) {
    const tr = this.trace, sc = this.scene, rig = this.app.rig;
    if (!tr || !this.visible) return;

    if (this.playing && !rig.travel) {
      this.floorTarget = Math.min(tr.L, this.floorTarget + dt * this.playRate);
      if (this.floorTarget >= tr.L) this.playing = false;
    }
    if (this.story) this._storyFrame(dt);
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
    sc.tilesOn = this.pose === 'floor';                        // close up: word tiles; whole tower: spheres
    sc.update(dt, time);
    // Close up, only the current floor is drawn in full: its own guess, and the bridges on it.
    const closeUp = this.pose === 'floor';
    sc.slab = closeUp ? 0 : Infinity;
    for (const w of this.words) w.hide = sc.tilesOn;           // close up the tiles carry the words
    if (sc.attentionVersion !== this._attentionSeen) {
      this._attentionSeen = sc.attentionVersion;
      this._makeShareLabels();
    }
    this._placeShareLabels();
    this._updateFirstNote();
    if (this.lineChoice && !this._lineChoiceStillShown()) this._clearLine();

    const whole = Math.round(sc.floor);
    if (whole !== this._whole) { this._whole = whole; this._readouts(); this._legend(); }
    const cardKey = `${whole}|${sc.towers.join()}`;
    if (cardKey !== this._cardKey) { this._cardKey = cardKey; this._fillCards(whole); }
    this._placeCards();
    const meterKey = `${whole}|${sc.towers.join()}|${sc.selected}|${sc.tilesOn}`;
    if (meterKey !== this._meterKey) { this._meterKey = meterKey; this._fillMeters(whole); }
    this._placeMeters();
    const key = `${whole}|${sc.selected}|${sc.head}|${this.drawerOpen}|${sc.towers.join()}`;
    if (key !== this._drawerKey) { this._drawerKey = key; this._drawer(); }
    const play = this.el.querySelector('#tw-play');
    if (play) { const label = this.riding ? 'Pause' : 'Play'; if (play.textContent !== label) play.textContent = label; }
  }

  // --------------------------------------------------------------------- UI

  render() {
    if (!this.visible || !this.lab.active) return;
    const tr = this.trace;
    if (!tr) { this.el.innerHTML = '<div class="row muted">Loading the model’s activations…</div>'; this.el.hidden = false; return; }
    const ex = this.lab.index?.examples ?? [];
    const iv = tr.intervention, recorded = this.lab.recorded();
    const pct = (p) => `${Math.round(p * 100)}%`, word = (t) => esc(plainToken(t));
    // one line: what was removed and what it did to the answer, or what the clicked attention line is
    const note = iv
      ? `<span>Floor ${iv.layer} · head ${iv.head + 1} removed: <b>${word(iv.before.text)} ${pct(iv.before.p)}</b> → <b>${word(iv.after.text)} ${pct(iv.after.p)}</b>${iv.after.text !== iv.before.text ? ` · ${word(iv.before.text)} now ${pct(iv.beforeNow)}` : ''}</span><button id="tw-reset" title="Back to the untouched model">Reset</button>`
      : this.lineChoice ? `<span>Head ${this.lineChoice.head + 1} carries ${pct(this.lineChoice.share)} of this look</span><button id="tw-remove" title="Run the model again without this head (Delete)">Remove head ${this.lineChoice.head + 1}</button>` : '';
    const options = ex.map((e) => `<option value="${esc(e.id)}"${e.id === this.lab.exampleId ? ' selected' : ''}>${esc(e.title)}</option>`).join('')
      + (this.lab.exampleId ? '' : '<option value="" selected>Your text</option>');
    this.el.innerHTML = `
      <div class="row tower">
        <select id="tw-example" aria-label="Example" title="Recorded runs of the model">${options}</select>
        <button id="tw-down" title="Down one floor (↓ or scroll)" aria-label="Down one floor">▼</button>
        <span class="title" id="tw-floor"></span>
        <button id="tw-up" title="Up one floor (↑ or scroll)" aria-label="Up one floor">▲</button>
        <button id="tw-play" class="primary" title="${tr.story.length ? `Ride up the tower with ${tr.story.length} short captions (Space). Every caption is checked against the model.` : 'Ride from the bottom floor to the top (Space)'}">Play</button>
        <button id="tw-whole" title="Show the whole tower (O)">Whole tower</button>
        <select id="tw-head" aria-label="Attention heads" title="Which of the ${tr.H} attention heads the amber highlighting shows ([ and ] step through them)">
          <option value="-1">Average of ${tr.H} heads</option>
          ${Array.from({ length: tr.H }, (_, h) => `<option value="${h}">Head ${h + 1}</option>`).join('')}
        </select>
        <button id="tw-compare" class="${this.compare ? 'active' : ''}" ${tr.meta.sentences.length > 1 && !iv ? '' : 'disabled'} title="Put a second sentence of this example behind the first, as a second row, and show how alike the words they share are (C).">Compare</button>
        ${recorded.length ? `<select id="tw-cut" aria-label="Remove an attention head" title="Run the model again with one attention head switched off. These runs are recorded; they were picked by measuring every head, not by how they look. With the local server you can remove any head: click an amber line, then press Delete.">
          <option value="">Remove a head…</option>
          ${recorded.map((r, k) => `<option value="${k}"${iv && iv.layer === r.layer && iv.head === r.head ? ' selected' : ''}>Floor ${r.layer} · head ${r.head + 1} · ${esc(r.why)}</option>`).join('')}
        </select>` : ''}
      </div>
      ${note ? `<div class="row tower note">${note}</div>` : ''}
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
    $('#tw-cut')?.addEventListener('change', (e) => {
      const r = recorded[Number(e.target.value)];
      if (e.target.value === '') this.lab.resetIntervention(); else if (r) this.removeHead(r.layer, r.head, 0);    // recordings are of the first sentence
    });
    $('#tw-reset')?.addEventListener('click', () => this.lab.resetIntervention());
    $('#tw-remove')?.addEventListener('click', () => this.removeHead());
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
    this.ruler.innerHTML = this._rulerHtml();
    this.ruler.hidden = false;
    this._whole = -1;
    this._drawerKey = '';
    this._legend();
  }

  /** The ruler: one button per floor, the top floor first. A dot marks a floor where the top guess changes. */
  _rulerHtml() {
    const trace = this.trace;
    const changes = trace.guessChanges(trace.lastOf(0));
    let html = '<span class="cap">floor</span>';
    for (let layer = trace.L; layer >= 0; layer--) {
      let title = `Go to floor ${layer}`;
      if (layer === 0) title += ' (the input)';
      if (layer === trace.L) title += ' (the output)';
      let cls = '';
      if (changes.includes(layer)) {
        cls = ' class="turn"';
        title += ' · the top guess changes here';
      }
      html += `<button data-f="${layer}"${cls} title="${title}">${layer}</button>`;
    }
    return html;
  }

  _headName() { return this.scene.head < 0 ? `average of ${this.trace.H} heads` : `head ${this.scene.head + 1}`; }

  /** The small legend: one short line per visual channel, with the scale's real numbers. */
  _legend() {
    const tr = this.trace, sc = this.scene;
    if (!this.visible || !tr) { this.legend.hidden = true; return; }
    const c = tr.meta.change, whole = Math.round(sc.floor);
    const scaleTop = Math.round(tr.turnScale);
    const word = sc.selected >= 0 ? plainToken(tr.tokens[sc.selected].text) : '';
    const arcs = whole === 0 ? 'Floor 0 is the input: no attention yet'
      : `Amber = where “${esc(word)}” looks, not why · ${this._headName()}`;
    const first = c.scaleExcludesFirst
      ? `<div class="row dim" title="The first token of a sentence is a known outlier in this model: its length explodes after a few layers and its direction then stops changing. It is drawn with its true values, but it is left out when the scale is chosen.">First word: not used to set the scale${c.firstStill ? ` · still on floors ${c.firstStill[0]}–${c.firstStill[1]}` : ''}</div>` : '';
    this.legend.innerHTML = `
      <div class="row" title="How far the token’s 1,024-number state turned between the floor below and this one: the angle between the two. The scale runs from 0° (unchanged) to ${scaleTop}°, the largest turn on floors 2 and up in this example. Floor 1 turns more than that (${c.floor1Deg[0]}–${c.floor1Deg[1]}°) and is drawn at full."><span class="sw glow"></span><span>Bright, lifted, thick = word changed · 0°–${scaleTop}°</span></div>
      <div class="row" title="Attention at this floor: the share of its attention the selected word gives to each earlier word and to itself. The percentages are exact. How amber a tile is, is relative to the strongest word other than the first; shares under ${ATTENTION_MIN * 100}% are not shown. Attention shows where a word looks, not why the model answers as it does."><span class="sw arc"></span><span id="twl-arc">${arcs}</span></div>
      ${this.compare ? `<div class="row" title="Where two sentences contain the same token, a bridge joins the two on every floor. Its thickness and brightness are the cosine similarity of the two 1,024-number states: 1 = identical, 0 = unrelated (no bridge). If the selected word is shared, only its bridges are drawn."><span class="sw bridge"></span><span>Meter = same word in two sentences · how alike</span></div>` : ''}
      ${tr.intervention ? '<div class="row" title="One attention head has been switched off at one floor and the model run again from there. The bright tower is the changed run. Behind it, from that floor up, stands a faint copy of the untouched run. A bridge joins each word to its copy: thick means the removal barely changed that state, thin means it changed it a lot (cosine similarity in 1,024 dimensions)."><span class="sw ghost"></span><span>Faint = before the head was removed · bridge = still alike</span></div>' : ''}
      ${first}
      <div class="row dim" title="The model computes whole layers only. The glide of the camera and of the highlight between two floors is animation for the eye; no value is ever interpolated.">Gliding between floors is animation only</div>`;
    this.legend.hidden = false;
    this.legend.style.bottom = `${(document.getElementById('dock')?.offsetHeight ?? 76) + 12}px`;      // sits just above the strip, however tall it is
  }

  /** Details of the selected token on the current floor. Numbers and short labels only. */
  _drawer() {
    const tr = this.trace, sc = this.scene, i = sc.selected;
    if (!this.visible || !this.lab.active || !tr || !this.drawerOpen || i < 0 || !sc.shown(i)) { this.panel.hidden = true; return; }
    const layer = Math.round(sc.floor), tok = tr.tokens[i], sent = tr.sentence(tok.sentence);
    const color = sc.colorOf(tok.sentence);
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
      return `<div class="twin" data-i="${j}" title="Cosine similarity of the two 1,024-number states on every floor; the line marks this floor"><span class="dot" style="color:${sc.colorOf(t.sentence)}"></span>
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

/**
 * Distance in pixels from the point (x, y) to the straight piece from a to b.
 * The nearest point of the piece is found by projecting (x, y) onto it; `along` says
 * how far along the piece that is, from 0 (at a) to 1 (at b).
 */
function distanceToSegment(x, y, a, b) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lengthSquared = dx * dx + dy * dy || 1;
  let along = ((x - a.x) * dx + (y - a.y) * dy) / lengthSquared;
  along = Math.min(1, Math.max(0, along));
  return Math.hypot(x - (a.x + along * dx), y - (a.y + along * dy));
}
