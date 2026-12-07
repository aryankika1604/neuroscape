// LLM Lab controller. Shows real activations of a small causal language model.
//
// The Lab has two views of the same trace:
//   tower  (default) the model's structure as the scene: one floor per layer. Its
//          controller is towerView.js and its scene tower.js.
//   space  the earlier view, kept as it was: tokens placed by one shared 3D projection
//          of their states, with trajectories, attention arcs and the logit-lens table.
//          Its controller is the rest of this file and its scene tokenScene.js.
// This class loads traces, talks to the optional local server, and hands frames, picking
// and selection to whichever view is showing.
//
// Example traces are static files, so this works on a plain static host. If the optional
// local server (pipeline/llm_server.py) is running, any typed sentences can be traced live.

import * as THREE from 'three';
import { bus, state, escapeHtml as esc } from '../core/state.js';
import { DATA_URL } from '../data/loader.js';
import { Picker } from '../interact/picker.js';
import { toast } from '../ui/chrome.js';
import { parseTrace, showToken } from './trace.js';
import { TokenScene, SENTENCE_COLORS } from './tokenScene.js';
import { TowerView } from './towerView.js';

const LLM_URL = new URL('llm/', DATA_URL);
const API_URL = new URL('../../api/', import.meta.url);

export class Lab {
  constructor(app) {
    this.app = app;
    this.scene = new TokenScene(app.camera);
    app.scene.add(this.scene.group);
    this.picker = new Picker(this.scene.space, app.camera, app.view, app.canvas);
    this.picker.pixelTolerance = 7;
    this.picker.sphereRadius = (i) => this.scene.radiusOf(i);

    this.kind = 'tower';            // which view is showing: tower | space
    this.tower = new TowerView(this);

    this.active = false;
    this.index = null;
    this.trace = null;
    this.exampleId = null;
    this.base = null;               // the untouched trace, kept while an intervention on it is shown
    this.baseSentence = 0;          // which of its sentences the intervention was made on
    this.baseCompare = false;       // whether its towers were side by side
    this.server = null;             // { model, ... } when the local server answers
    this.layer = 0;
    this.layerTarget = 0;
    this.playing = false;
    this.playRate = 1.25;
    this.centredCos = false;
    this.lensOpen = false;
    this.busy = false;
    this._panelKey = '';
    this.labels = [];

    this.el = document.getElementById('context');
    this.panel = document.getElementById('panel');
    this.side = document.getElementById('labside');
    this.lensEl = document.getElementById('lenstable');

    window.addEventListener('keydown', (e) => {
      if (!this.active || this.kind !== 'space' || !this.trace || e.target.matches?.('input, textarea, select') || app.rig.mode === 'fly') return;
      if (e.key === 'ArrowRight') { this.stepLayer(1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { this.stepLayer(-1); e.preventDefault(); }
      else if (e.key === 'ArrowUp') { this.setHead(Math.min(this.trace.H - 1, this.scene.attention.head + 1)); e.preventDefault(); }
      else if (e.key === 'ArrowDown') { this.setHead(Math.max(-1, this.scene.attention.head - 1)); e.preventDefault(); }
    });
  }

  // ------------------------------------------------------------ enter / exit

  async enter() {
    this.active = true;
    this.app.rig.autoRotate = false;
    this._showKind();
    try {
      if (!this.index) this.index = await (await fetch(new URL('index.json', LLM_URL))).json();
      if (!this.trace) await this.loadExample(this.index.examples[0].id);
      else this.renderContext();
    } catch (err) {
      toast(`Could not load the LLM traces: ${err.message}`);
    }
    this.probeServer();
  }

  exit() {
    this.active = false;
    this.playing = false;
    this._hideAll();
  }

  _hideAll() {
    this.scene.group.visible = false;
    this.tower.setVisible(false);
    this.app.labels.set('tags', []);
    this.lensEl.hidden = true;
    this.panel.hidden = true;
    this.side.hidden = true;
    this.app.canvas.classList.remove('pointing');
  }

  /** Bring up the view named by this.kind (the other one is hidden first). */
  _showKind() {
    this._hideAll();
    if (this.kind === 'tower') { this.tower.setVisible(true); return; }
    this.scene.group.visible = true;
    this.app.rig.travelToPose(new THREE.Vector3(0, 28, 185), new THREE.Vector3(0, -8, 0), 1.6);
    if (this.trace) this._afterTraceChange(); else this.renderContext();
  }

  /** Switch between the tower and the space view. The trace is kept. */
  setKind(kind) {
    if (kind !== 'tower' && kind !== 'space') return;
    if (kind === this.kind) return;
    this.kind = kind;
    this.playing = false;
    if (this.active) this._showKind();
    bus.emit('labkind', kind);
  }

  /** Stop a story that is playing. Returns false if none was. */
  stopStory() {
    if (this.kind !== 'tower' || !this.tower.story) return false;
    this.tower.stopStory();
    return true;
  }

  /** Esc: close or stop whatever is in the way. Returns false if there was nothing to do. */
  escape() {
    if (this.kind === 'tower') return this.tower.escape();
    if (this.scene.selected < 0) return false;
    this.select(-1);
    return true;
  }

  /** Put the camera back where the current view starts. */
  resetView() {
    if (this.kind === 'tower') this.tower.overview();
    else this.frame();
  }

  async probeServer() {
    // The live server only ever runs on this machine, so do not probe (and log a 404) on a public host.
    if (!['localhost', '127.0.0.1', '[::1]'].includes(location.hostname)) { this.server = null; return; }
    try {
      const res = await fetch(new URL('health', API_URL), { cache: 'no-store' });
      this.server = res.ok ? await res.json() : null;
      if (!this.server?.ok) this.server = null;
    } catch { this.server = null; }
    bus.emit('labserver', this.server);
    if (this.active) this.renderContext();
  }

  // ------------------------------------------------------------------ traces

  async loadExample(id) {
    const res = await fetch(new URL(`${id}.nst`, LLM_URL));
    if (!res.ok) throw new Error(`trace "${id}" not found`);
    this.exampleId = id;
    this.setTrace(parseTrace(await res.arrayBuffer()));
  }

  /** The entry of the current example in data/llm/index.json. Typed text has none. */
  exampleEntry() {
    if (!this.index) return undefined;
    return this.index.examples.find((example) => example.id === this.exampleId);
  }

  /** Interventions recorded for the current example: these work without the server. */
  recorded() { return this.exampleEntry()?.interventions ?? []; }

  /**
   * Switch one attention head off at one layer (layer 1..L, head 0-based) for one sentence
   * of the untouched trace, and show the model's changed run in front of a faint copy of
   * the original. Recordings exist for the first sentence of each example only; anything
   * else is computed by the local server.
   */
  async removeHead(layer, head, sentence = 0) {
    if (this.busy || !this.trace) return false;
    const base = this.base ?? this.trace;
    const rec = sentence === 0 ? this.recorded().find((r) => r.layer === layer && r.head === head) : undefined;
    if (!rec && !this.server) {
      const list = this.recorded().map((r) => `floor ${r.layer} head ${r.head + 1}`).join(', ');
      toast(list ? `Without the local server only recorded removals can be shown, on the first sentence: ${list}.` : 'Removing a head here needs the local server.', 6500);
      return false;
    }
    this.busy = true;
    try {
      const res = rec ? await fetch(new URL(rec.file, LLM_URL)) : await fetch(new URL('intervene', API_URL), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sentence: base.sentence(sentence).text, layer, head }),
      });
      if (!res.ok) {
        const detail = (await res.json().catch(() => ({}))).detail;
        throw new Error(typeof detail === 'string' ? detail : `the server answered ${res.status}`);
      }
      const floor = this.tower.floor, compare = this.base ? this.baseCompare : this.tower.compare;
      this.setTrace(parseTrace(await res.arrayBuffer()), base);
      this.baseSentence = sentence;
      this.baseCompare = compare;
      if (this.kind === 'tower') this.tower.setFloor(Math.max(floor, layer));
      return true;
    } catch (err) {
      toast(`Could not remove that head: ${err.message}`);
      return false;
    } finally {
      this.busy = false;
      this.renderContext();
    }
  }

  /** Back to the untouched run. */
  resetIntervention() {
    if (!this.base) return;
    const floor = this.tower.floor, compare = this.baseCompare, sentence = this.baseSentence;
    this.setTrace(this.base);
    if (this.kind !== 'tower') return;
    if (compare || sentence > 0) this.tower.setCompare(true, Math.max(1, sentence));     // the sentence that was changed must be on screen again
    this.tower.select(this.trace.lastOf(sentence));
    this.tower.setFloor(floor);
  }

  /** Trace the given sentences live through the local server. */
  async runCustom(sentences) {
    if (this.busy) return;
    this.busy = true;
    this.renderContext();
    try {
      const res = await fetch(new URL('trace', API_URL), {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sentences }),
      });
      if (!res.ok) {
        const detail = (await res.json().catch(() => ({}))).detail;
        throw new Error(typeof detail === 'string' ? detail : `the server answered ${res.status}`);
      }
      this.exampleId = null;
      this.setTrace(parseTrace(await res.arrayBuffer()));
    } catch (err) {
      toast(`Could not trace that: ${err.message}`);
    } finally {
      this.busy = false;
      this.renderContext();
    }
  }

  /** Show a trace. `base` is the untouched trace when `trace` is an intervention on it. */
  setTrace(trace, base = null) {
    this.trace = trace;
    this.base = base;
    this.scene.setTrace(trace);
    this.tower.setTrace(trace);
    // An example marked "twoRows" is shown in the tower as its first two sentences only,
    // as two rows, from the start. Its trace file still holds every sentence.
    const twoRows = this.exampleEntry()?.twoRows === true;
    this.tower.sentenceLimit = twoRows ? 2 : Infinity;
    if (twoRows && !trace.intervention) this.tower.setCompare(true, 1);
    this.layer = this.layerTarget = 0;
    this.playing = false;
    if (this.kind === 'space') this._afterTraceChange();
    // start on the token the example is about (or the last token of the first sentence)
    const focus = trace.meta.focus;
    const pick = (focus && [...trace.tokens].reverse().find((t) => t.text === focus && t.sentence === 0))
      ?? trace.tokens.find((t) => t.sentence === 0 && t.last);
    // (the tower makes its own default selection: the last token of the first sentence)
    this.scene.selected = pick ? pick.index : -1;
    this._panelKey = '';
    if (this.kind === 'space') this.renderLens();
  }

  _afterTraceChange() {
    const tr = this.trace;
    const A = this.scene.axisLength;
    this.labels = tr.tokens.map((t) => ({ pos: [0, 0, 0], text: showToken(t.text), cls: 'tok', color: SENTENCE_COLORS[t.sentence % SENTENCE_COLORS.length] }));
    const pct = tr.meta.explained.map((x) => `${(x * 100).toFixed(0)}%`);
    this.labels.push(
      { pos: [A + 4, 0, 0], text: `axis 1 · ${pct[0]}`, cls: 'axis' },
      { pos: [0, A + 4, 0], text: `axis 2 · ${pct[1]}`, cls: 'axis' },
      { pos: [0, 0, A + 4], text: `axis 3 · ${pct[2]}`, cls: 'axis' },
    );
    this.app.labels.set('tags', this.labels);
    this._panelKey = '';
    this.renderContext();
    this.renderLens();
  }

  // ----------------------------------------------------------------- actions

  setLayer(l, animate = false) {
    if (this.kind === 'tower') { this.tower.setFloor(l, { animate }); return; }
    const L = this.trace.L;
    this.layerTarget = Math.min(L, Math.max(0, l));
    if (!animate) this.layer = this.layerTarget;
    this.playing = false;
  }

  stepLayer(d) { this.setLayer(Math.round(this.layerTarget) + d, true); }

  play(rate = 1.25) {
    if (this.kind === 'tower') { this.tower.play(rate); return; }
    if (this.playing) { this.playing = false; return; }
    this.playRate = rate;                            // layers per second
    if (this.layerTarget >= this.trace.L - 1e-3) this.layer = this.layerTarget = 0;
    this.playing = true;
  }

  setView(mode) { this.scene.mode = mode; this.renderContext(); }
  setTrajectories(mode) { this.scene.trajMode = mode; this.renderContext(); }
  setAttention(on) { this.scene.attention.on = on; this._panelKey = ''; this.renderContext(); }
  setHead(h) { this.scene.attention.head = h; this._panelKey = ''; this.renderContext(); }
  setCentredCos(on) { this.centredCos = on; this._panelKey = ''; this.renderContext(); }

  select(i) {
    if (this.kind === 'tower') { this.tower.select(i); return; }
    const now = performance.now();
    const again = i >= 0 && i === this.scene.selected && now - (this._selectedAt ?? 0) < 420;
    this._selectedAt = now;
    this.scene.selected = i;
    this._panelKey = '';
    this.renderLens();
    if (again) this.frame(this.trace.tokens[i].sentence);       // double click: zoom to that sentence
  }

  /** Move the camera to fit one sentence (or, with no argument, every token that is on scale). */
  frame(sentence = -1) {
    const tr = this.trace, sc = this.scene;
    if (!tr) return;
    const centre = new THREE.Vector3(), p = new THREE.Vector3();
    const pick = tr.tokens.filter((t) => !sc.offScale[t.index] && (sentence < 0 || t.sentence === sentence));
    if (!pick.length) return;
    for (const t of pick) centre.add(sc.position(t.index, p));
    centre.multiplyScalar(1 / pick.length);
    let r = 6;
    for (const t of pick) r = Math.max(r, centre.distanceTo(sc.position(t.index, p)));
    const dir = this.app.camera.position.clone().sub(centre).normalize();
    this.app.rig.travelToPose(centre.clone().addScaledVector(dir, r * 2.7 + 10), centre, 1.3);
  }

  hover(i) {
    if (this.kind === 'tower') { this.tower.hover(i); return; }
    this.scene.hovered = i;
    this.app.canvas.classList.toggle('pointing', i >= 0);
  }

  /** What is under the pointer: a token index in the space view, { token, layer } or null in the tower. */
  pick(x, y) { return this.kind === 'tower' ? this.tower.pick(x, y) : this.picker.pick(x, y); }

  // ------------------------------------------------------------------- frame

  update(dt, time) {
    const tr = this.trace;
    if (!tr) return;
    if (this.kind === 'tower') { this.tower.update(dt, time); return; }
    if (this.playing) {
      this.layerTarget = Math.min(tr.L, this.layerTarget + dt * (this.playRate ?? 1.25));
      if (this.layerTarget >= tr.L) this.playing = false;
    }
    const k = 1 - Math.exp(-dt * 10);
    this.layer += (this.layerTarget - this.layer) * k;
    if (Math.abs(this.layerTarget - this.layer) < 1e-3) this.layer = this.layerTarget;

    const sc = this.scene;
    sc.layer = this.layer;
    sc.update(dt, time);

    // labels follow the tokens
    const twins = sc.selected >= 0 ? new Set(tr.twins(sc.selected)) : null;
    for (let i = 0; i < tr.N; i++) {
      const e = this.labels[i];
      e.pos[0] = sc.cur[i * 3]; e.pos[1] = sc.cur[i * 3 + 1] + sc.radius[i] * 0.2; e.pos[2] = sc.cur[i * 3 + 2];
      e.cls = i === sc.selected ? 'tok sel' : twins?.has(i) ? 'tok twin' : sc.offScale[i] ? 'tok off' : i === sc.hovered ? 'tok twin' : 'tok';
    }

    const whole = Math.round(this.layer);
    const key = `${whole}|${sc.selected}|${sc.attention.on}|${sc.attention.head}|${this.centredCos}`;
    if (key !== this._panelKey) { this._panelKey = key; this.renderPanel(); this.markLensRow(); }
    this.syncReadouts();
  }

  // --------------------------------------------------------------- context UI

  renderContext() {
    if (!this.active) return;
    if (this.kind === 'tower') { this.tower.render(); return; }
    const tr = this.trace, sc = this.scene;
    if (!tr) { this.el.innerHTML = '<div class="row muted">Loading model activations…</div>'; this.el.hidden = false; return; }
    const ex = this.index?.examples ?? [];
    const options = ex.map((e) => `<option value="${esc(e.id)}"${e.id === this.exampleId ? ' selected' : ''}>${esc(e.title)}</option>`).join('')
      + (this.exampleId ? '' : '<option value="" selected>Your text</option>');
    const heads = ['<option value="-1">all heads (mean)</option>']
      .concat(Array.from({ length: tr.H }, (_, h) => `<option value="${h}"${h === sc.attention.head ? ' selected' : ''}>head ${h + 1}</option>`)).join('');
    const seg = (name, value, current, label) => `<button data-${name}="${value}" class="${value === current ? 'active' : ''}">${label}</button>`;
    const legend = tr.meta.sentences.map((s, k) =>
      `<span class="sent"><span class="dot" style="color:${SENTENCE_COLORS[k % SENTENCE_COLORS.length]}"></span>${esc(s.text)}${s.truncated ? ' <small style="color:var(--warn)">(cut to the first ' + s.tokens.length + ' tokens)</small>' : ''}</span>`).join('');
    const live = this.server
      ? `<textarea id="lab-text" rows="3" spellcheck="false" placeholder="One sentence per line, up to ${this.server.maxSentences}. To compare a word across contexts, put it after different words."></textarea><button id="lab-run" class="primary"${this.busy ? ' disabled' : ''}>${this.busy ? 'Running…' : 'Run the model'}</button>`
      : '<p>The examples above are recorded runs. To trace your own sentences, start the local server and open the address it prints:</p><p><code>cd pipeline &amp;&amp; uv run python llm_server.py</code></p>';

    const typed = this._typed ?? '';
    // left sidebar: what is being shown and how
    this.side.innerHTML = `
      <h3>Example</h3>
      <select id="lab-example">${options}</select>
      <div class="sentences">${legend}</div>
      <p>${esc(tr.meta.note || '')}</p>
      <h3>View</h3>
      <div class="opts">
        <span class="seg" title="How each layer is placed in the shared projection">${seg('view', 'centred', sc.mode, 'Layer-normalised')}${seg('view', 'raw', sc.mode, 'Raw')}</span>
        <span class="seg" title="Trajectories through the layers">${seg('traj', 'selected', sc.trajMode, 'Path: selected')}${seg('traj', 'all', sc.trajMode, 'all')}</span>
        <span class="seg">${seg('lens', 'toggle', this.lensOpen ? 'toggle' : '', 'Logit-lens table')}</span>
        <span class="seg"><button id="lab-frame" title="Fit every token in view. Double-click a token to zoom to its sentence.">Fit view</button></span>
        <span class="seg"><button id="lab-tower" title="Back to the tower: one floor per layer">Tower view</button></span>
      </div>
      <h3>Attention</h3>
      <div class="opts">
        <span class="seg">${seg('attn', 'off', sc.attention.on ? 'on' : 'off', 'Off')}${seg('attn', 'on', sc.attention.on ? 'on' : 'off', 'On')}</span>
        <select id="lab-head" ${sc.attention.on ? '' : 'disabled'} aria-label="Attention head">${heads}</select>
      </div>
      <h3>Your text</h3>
      ${live}
      <p class="small" id="lab-caption"></p>
      <p class="small">${esc(tr.meta.model)} · ${tr.L} layers · ${tr.H} heads · ${tr.meta.dim} dimensions. Every value shown comes from a real forward pass.</p>`;
    this.side.hidden = false;

    // bottom bar: the layer slider
    this.el.innerHTML = `
      <div class="row">
        <label>Layer</label>
        <input type="range" id="lab-layer" min="0" max="${tr.L}" step="0.01" value="${this.layer}" aria-label="Transformer layer">
        <span class="title" id="lab-layer-n"></span>
        <button id="lab-play" class="primary"></button>
      </div>`;
    this.el.hidden = false;

    const $ = (sel) => this.side.querySelector(sel) ?? this.el.querySelector(sel);
    if ($('#lab-text')) { $('#lab-text').value = typed; $('#lab-text').addEventListener('input', (e) => { this._typed = e.target.value; }); }
    $('#lab-example').addEventListener('change', (e) => { if (e.target.value) this.loadExample(e.target.value).catch((err) => toast(err.message)); });
    $('#lab-layer').addEventListener('input', (e) => this.setLayer(Number(e.target.value)));
    $('#lab-play').addEventListener('click', () => this.play());
    $('#lab-frame').addEventListener('click', () => this.frame());
    $('#lab-tower').addEventListener('click', () => this.setKind('tower'));
    this.side.querySelectorAll('[data-view]').forEach((b) => b.addEventListener('click', () => this.setView(b.dataset.view)));
    this.side.querySelectorAll('[data-traj]').forEach((b) => b.addEventListener('click', () => this.setTrajectories(b.dataset.traj)));
    this.side.querySelectorAll('[data-attn]').forEach((b) => b.addEventListener('click', () => this.setAttention(b.dataset.attn === 'on')));
    $('[data-lens]').addEventListener('click', () => { this.lensOpen = !this.lensOpen; this.renderLens(); this.renderContext(); });
    $('#lab-head').addEventListener('change', (e) => this.setHead(Number(e.target.value)));
    $('#lab-run')?.addEventListener('click', () => {
      const lines = $('#lab-text').value.split('\n').map((s) => s.trim()).filter(Boolean);
      if (!lines.length) { toast('Type at least one sentence.'); return; }
      this.runCustom(lines.slice(0, this.server.maxSentences));
    });
    this.syncReadouts(true);
  }

  syncReadouts(force = false) {
    const tr = this.trace, range = this.el.querySelector('#lab-layer');
    if (!tr || !range) return;
    if (document.activeElement !== range) range.value = this.layer;
    const whole = Math.round(this.layer);
    const txt = `${whole === 0 ? 'embeddings' : `layer ${whole}`} / ${tr.L}`;
    const n = this.el.querySelector('#lab-layer-n');
    if (n.textContent !== txt) n.textContent = txt;
    const play = this.el.querySelector('#lab-play');
    const label = this.playing ? 'Pause' : `Play 0 → ${tr.L}`;
    if (play.textContent !== label) play.textContent = label;
    if (force) {
      const sum = tr.meta.explained.reduce((x, y) => x + y, 0);
      const how = this.scene.mode === 'raw'
        ? 'Raw view: no per-layer adjustment, so you see the residual stream drift and grow.'
        : 'Layer-normalised view: each layer is centred and scaled as a whole; its axes never rotate.';
      // say exactly where the first position is an outlier in THIS trace, from its recorded norms
      let first = '';
      if (tr.meta.fitExcludesFirst) {
        const firsts = tr.tokens.filter((t) => t.pos === 0);
        const big = [];
        let peak = 0;
        for (let l = 0; l <= tr.L; l++) {
          const ratio = firsts.reduce((s, t) => s + tr.norm(l, t.index), 0) / firsts.length / tr.meanNorm(l);
          if (ratio > 5) { big.push(l); peak = Math.max(peak, ratio); }
        }
        first = big.length
          ? ` In layers ${big[0]} to ${big[big.length - 1]} the first token of each sentence has a norm up to ${Math.round(peak)} times the others; it is left out when fitting the axes and drawn small at the edge when off-scale.`
          : ' The first token of each sentence is left out when fitting the axes.';
      }
      this.side.querySelector('#lab-caption').textContent =
        `All layers and sentences share one projection (3 fixed axes, ${(sum * 100).toFixed(0)}% of the variance). ${how} Between whole layers the motion is interpolation for the eye only.${first}`;
    }
  }

  // ----------------------------------------------------------------- panel UI

  renderPanel() {
    const tr = this.trace, sc = this.scene, i = sc.selected;
    if (!this.active || !tr) return;
    if (i < 0) { this.panel.hidden = true; return; }
    const layer = Math.round(this.layer);
    const tok = tr.tokens[i];
    const sent = tr.sentence(tok.sentence);
    const color = SENTENCE_COLORS[tok.sentence % SENTENCE_COLORS.length];
    const norm = tr.norm(layer, i), mean = tr.meanNorm(layer);
    const bar = (p) => `<i class="bar" style="width:${Math.max(2, Math.min(100, p * 100)).toFixed(0)}%"></i>`;

    // ---- logit lens
    const lens = tr.lens(layer, i);
    const actual = tok.last ? null : tr.tokens[i + 1];
    const actualP = tr.nextProb(layer, i);
    const lensRows = lens.map((c) => {
      const hit = actual && c.text === actual.text;
      return `<div class="nb static${hit ? ' hit' : ''}" style="color:${hit ? '#5ef0c8' : 'var(--purple)'}"><span class="dot"></span><span class="l">${esc(showToken(c.text))}</span><span class="s">${(c.p * 100).toFixed(1)}%</span>${bar(c.p)}</div>`;
    }).join('');
    const lensNote = layer === tr.L ? 'This is the model’s real output.'
      : layer === 0 ? 'Read straight off the input embedding, before any layer has run.'
      : 'The model’s own read-out applied early. A rough view: the model was only trained to be read at the last layer.';
    const actualLine = actual ? `<p>The sentence continues with <b style="color:var(--text)">${esc(showToken(actual.text))}</b>: ${(actualP * 100).toFixed(1)}% at this layer.</p>` : '';

    // ---- same token elsewhere
    const twins = tr.twins(i);
    const spark = (j) => {
      const w = 150, h = 34;
      const pts = Array.from({ length: tr.L + 1 }, (_, l) => `${(l / tr.L * w).toFixed(1)},${(h - 3 - Math.max(0, tr.cos(l, i, j, this.centredCos)) * (h - 6)).toFixed(1)}`).join(' ');
      const x = (layer / tr.L * w).toFixed(1);
      return `<svg width="100%" height="${h}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="Cosine similarity by layer"><polyline points="${pts}" fill="none" stroke="#78e5d7" stroke-width="1.6"/><line x1="${x}" x2="${x}" y1="0" y2="${h}" stroke="#b4a2ff" stroke-width="1.6"/></svg>`;
    };
    const twinRows = twins.map((j) => {
      const t = tr.tokens[j];
      return `<div class="twin" data-i="${j}"><span class="dot" style="color:${SENTENCE_COLORS[t.sentence % SENTENCE_COLORS.length]}"></span>
        <span class="where">sentence ${t.sentence + 1}</span>${spark(j)}<span class="s">${tr.cos(layer, i, j, this.centredCos).toFixed(2)}</span></div>`;
    }).join('');

    // ---- nearest tokens at this layer
    const near = tr.nearest(layer, i, 6, this.centredCos).map((n) => {
      const t = tr.tokens[n.i];
      return `<div class="nb" data-i="${n.i}" style="color:${SENTENCE_COLORS[t.sentence % SENTENCE_COLORS.length]}"><span class="dot"></span><span class="l">${esc(showToken(t.text))} <small>s${t.sentence + 1}·${t.pos + 1}</small></span><span class="s">${n.s.toFixed(2)}</span>${bar(Math.max(0, n.s))}</div>`;
    }).join('');

    // ---- attention
    let attn = '';
    if (sc.attention.on) {
      const row = sc.attentionRow();
      if (!row) attn = '<h3>Attention</h3><p>Embeddings (layer 0) come before any attention. Move the slider to layer 1 or later.</p>';
      else {
        const top = [...row].sort((x, y) => y.w - x.w).slice(0, 5).map((r) =>
          `<div class="nb" data-i="${r.i}" style="color:${color}"><span class="dot"></span><span class="l">${esc(showToken(tr.tokens[r.i].text))} <small>position ${tr.tokens[r.i].pos + 1}${r.i === i ? ', itself' : ''}</small></span><span class="s">${(r.w * 100).toFixed(0)}%</span>${bar(r.w)}</div>`).join('');
        const which = sc.attention.head < 0 ? `mean of ${tr.H} heads` : `head ${sc.attention.head + 1}`;
        attn = `<h3>Attention · layer ${layer}, ${which}</h3>
          <p>Where this token looks when layer ${layer} builds its new state. A token can only look at itself and earlier tokens.</p>${top}
          <canvas id="lab-heat" width="252" height="252" aria-label="Attention matrix of the sentence"></canvas>
          <p id="lab-heat-tip" class="small">Rows look at columns. The outlined row is this token.</p>`;
      }
    }

    this.panel.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>${esc(showToken(tok.text))}</h2>
      <div class="cat"><span class="dot" style="color:${color}"></span>sentence ${tok.sentence + 1}, position ${tok.pos + 1} of ${sent.tokens.length} · ${layer === 0 ? 'embeddings' : `after layer ${layer}`}</div>
      <p>State norm ${norm.toFixed(1)} (others average ${mean.toFixed(1)})${sc.offScale[i] ? '. <span style="color:var(--warn)">Too far from the rest to draw to scale: shown at the edge.</span>' : ''}</p>
      ${attn}
      <h3>Logit lens · next token if the model stopped here</h3>
      ${lensRows}<p>${lensNote}</p>${actualLine}
      ${twins.length ? `<h3>Same token, other context · cosine by layer</h3>${twinRows}<p>Identical at layer 0, where only the token itself is known; any gap after that was put there by context.</p>` : ''}
      <h3>Most similar tokens at this layer</h3>${near}
      <div class="actions"><button data-cos="${this.centredCos ? 'raw' : 'centred'}">${this.centredCos ? 'Showing: layer mean removed' : 'Showing: raw cosine'} · switch</button></div>
      <p class="small">Similarity is the cosine between ${tr.meta.dim}-dimensional hidden states, not distance in the 3D view.${this.centredCos ? ' The mean state of this layer (over the tokens shown) is subtracted first.' : ''}</p>`;
    this.panel.hidden = false;

    this.panel.querySelector('.x').addEventListener('click', () => this.select(-1));
    this.panel.querySelectorAll('[data-i]').forEach((row) => {
      const j = Number(row.dataset.i);
      row.addEventListener('click', () => this.select(j));
      row.addEventListener('mouseenter', () => this.hover(j));
      row.addEventListener('mouseleave', () => this.hover(-1));
    });
    this.panel.querySelector('[data-cos]').addEventListener('click', () => this.setCentredCos(!this.centredCos));
    this.drawHeatmap();
  }

  drawHeatmap() {
    const canvas = this.panel.querySelector('#lab-heat');
    if (!canvas) return;
    const tr = this.trace, sc = this.scene, tok = tr.tokens[sc.selected];
    const A = tr.attention(tok.sentence, Math.round(this.layer), sc.attention.head);
    if (!A) return;
    const ctx = canvas.getContext('2d');
    const T = A.T, cell = Math.floor(canvas.width / T), size = cell * T;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = '#0c1322';
    ctx.fillRect(0, 0, size, size);
    for (let r = 0; r < T; r++) for (let c = 0; c <= r; c++) {
      const w = A.data[r * T + c];
      ctx.fillStyle = `rgba(120, 229, 215, ${Math.min(1, w * 1.15).toFixed(3)})`;
      ctx.fillRect(c * cell + 0.5, r * cell + 0.5, cell - 1, cell - 1);
    }
    ctx.strokeStyle = '#b4a2ff';
    ctx.lineWidth = 2;
    ctx.strokeRect(1, tok.pos * cell + 1, size - 2, cell - 2);
    const tip = this.panel.querySelector('#lab-heat-tip');
    const s = tr.sentence(tok.sentence);
    canvas.onmousemove = (e) => {
      const rect = canvas.getBoundingClientRect();
      const c = Math.floor((e.clientX - rect.left) / rect.width * canvas.width / cell);
      const r = Math.floor((e.clientY - rect.top) / rect.height * canvas.height / cell);
      if (r < 0 || c < 0 || r >= T || c >= T) return;
      tip.textContent = c > r ? 'A token cannot look at later tokens.'
        : `${showToken(s.tokens[r])} looks at ${showToken(s.tokens[c])}: ${(A.data[r * T + c] * 100).toFixed(0)}%`;
    };
    canvas.onclick = (e) => {
      const rect = canvas.getBoundingClientRect();
      const r = Math.floor((e.clientY - rect.top) / rect.height * canvas.height / cell);
      if (r >= 0 && r < T) this.select(s.start + r);
    };
  }

  // ---------------------------------------------------------------- lens table

  /** Logit-lens table of one sentence: rows are layers, columns are positions, cells the top guess. */
  renderLens() {
    const tr = this.trace;
    if (!this.active || !tr || !this.lensOpen) { this.lensEl.hidden = true; return; }
    const k = this.scene.selected >= 0 ? tr.tokens[this.scene.selected].sentence : 0;
    const s = tr.sentence(k);
    const head = s.tokens.map((t, p) => `<th data-i="${s.start + p}" class="${s.start + p === this.scene.selected ? 'on' : ''}">${esc(showToken(t))}</th>`).join('');
    let body = '';
    for (let l = tr.L; l >= 0; l--) {
      let cells = '';
      for (let p = 0; p < s.tokens.length; p++) {
        const i = s.start + p, top = tr.lens(l, i)[0];
        const right = p + 1 < s.tokens.length && top.text === s.tokens[p + 1];
        cells += `<td data-i="${i}" data-l="${l}" class="${right ? 'right' : ''}" style="background:rgba(180,162,255,${(top.p * 0.75).toFixed(3)})" title="${(top.p * 100).toFixed(1)}%">${esc(showToken(top.text))}</td>`;
      }
      body += `<tr data-l="${l}"><th>${l === 0 ? 'emb' : l}</th>${cells}</tr>`;
    }
    this.lensEl.innerHTML = `
      <div class="lens-head"><b>Logit lens</b> · sentence ${k + 1} <button class="x" aria-label="Close">×</button></div>
      <p>Each cell is the model’s top guess for the <i>next</i> token if it were read out at that layer. Brighter means more confident; a green outline means the guess matches the token that really follows. The top row is the real output.</p>
      <div class="scroll"><table><thead><tr><th></th>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    this.lensEl.hidden = false;
    this.lensEl.querySelector('.x').addEventListener('click', () => { this.lensOpen = false; this.renderLens(); this.renderContext(); });
    this.lensEl.querySelectorAll('td').forEach((td) => td.addEventListener('click', () => {
      this.setLayer(Number(td.dataset.l), true);
      this.select(Number(td.dataset.i));
    }));
    this.lensEl.querySelectorAll('thead th[data-i]').forEach((th) => th.addEventListener('click', () => this.select(Number(th.dataset.i))));
    this.markLensRow();
  }

  markLensRow() {
    if (this.lensEl.hidden) return;
    const whole = String(Math.round(this.layer));
    this.lensEl.querySelectorAll('tbody tr').forEach((tr) => tr.classList.toggle('now', tr.dataset.l === whole));
  }
}
