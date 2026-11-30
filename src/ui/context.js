// The context bar above the mode buttons: controls for Fusion, Layers and Lens.
// Written with AI assistance (Claude Code).

import { bus, state, escapeHtml as esc } from '../core/state.js';
import { toast } from './chrome.js';

export function initContext(app) {
  const el = document.getElementById('context');
  const u = app.u;

  // One shared <datalist> of concept labels for the text inputs.
  const list = document.createElement('datalist');
  list.id = 'concepts';
  const frag = document.createDocumentFragment();
  for (let i = 0; i < u.nText; i++) { const o = document.createElement('option'); o.value = u.labels[i]; frag.appendChild(o); }
  list.appendChild(frag);
  document.body.appendChild(list);

  const pill = (r) => {
    const cat = u.categories[u.cats[r.i]];
    const thumb = app.thumb(r.i);
    const lead = thumb ? `<img src="${esc(thumb)}" alt="">` : `<span class="dot" style="color:${cat.color}"></span>`;
    const score = r.s !== undefined ? `<small>${r.s.toFixed(2)}</small>` : '';
    return `<span class="pill" data-i="${r.i}">${lead}<b>${esc(u.labels[r.i])}</b>${score}</span>`;
  };
  const wirePills = (root) => root.querySelectorAll('.pill').forEach((p) => {
    const i = Number(p.dataset.i);
    p.addEventListener('click', () => app.travelTo(i));
    p.addEventListener('mouseenter', () => app.hover(i));
    p.addEventListener('mouseleave', () => app.hover(-1));
  });

  /** Resolve what was typed to an item: an existing concept, or a new one embedded by the model. */
  async function resolve(text) {
    const i = u.find(text);
    if (i >= 0) return i;
    toast(`“${text}” is new: asking the model where it belongs…`, 8000);
    return app.addConcept(text, undefined, { announce: false });
  }

  // ----------------------------------------------------------------- fusion
  function renderFusion() {
    const f = app.fusion;
    el.innerHTML = `
      <div class="row">
        <label>Blend</label>
        <input type="text" id="fa" list="concepts" value="${f.A >= 0 ? esc(u.labels[f.A]) : ''}" aria-label="First concept">
        <span class="muted">with</span>
        <input type="text" id="fb" list="concepts" value="${f.B >= 0 ? esc(u.labels[f.B]) : ''}" aria-label="Second concept">
        <button id="fswap" title="Swap">⇄</button>
        <button id="fplay" class="primary">Ride the path</button>
      </div>
      <div class="row">
        <span class="pct" id="fpa"></span>
        <input type="range" id="falpha" min="0" max="1" step="0.005" value="${f.alpha}" aria-label="Blend amount">
        <span class="pct" id="fpb"></span>
      </div>
      <div class="row"><label>In between</label><div class="results" id="fres"></div></div>
      <div class="row muted">z = slerp(z₁, z₂, α) in 512 dimensions. The two endpoints are left out of the results, and the path is drawn through the concepts each blend is closest to.</div>`;
    const set = async () => {
      const a = el.querySelector('#fa').value.trim(), b = el.querySelector('#fb').value.trim();
      if (!a || !b) return;
      try {
        const [ia, ib] = [await resolve(a), await resolve(b)];
        if (ia === ib) { toast('Pick two different concepts.'); return; }
        app.setFusion(ia, ib);
      } catch (err) { toast(`Could not embed that: ${err.message}`); }
    };
    el.querySelector('#fa').addEventListener('change', set);
    el.querySelector('#fb').addEventListener('change', set);
    el.querySelector('#fswap').addEventListener('click', () => app.setFusion(f.B, f.A));
    el.querySelector('#falpha').addEventListener('input', (e) => { app.stopFusionRide(); app.setFusionAlpha(Number(e.target.value)); });
    el.querySelector('#fplay').addEventListener('click', () => (app.fusionPlaying ? app.stopFusionRide() : app.playFusion()));
    updateFusion();
  }

  function updateFusion() {
    const f = app.fusion;
    const range = el.querySelector('#falpha');
    if (!range) return;
    if (document.activeElement !== range) range.value = f.alpha;
    el.querySelector('#fpa').textContent = `${Math.round((1 - f.alpha) * 100)}%`;
    el.querySelector('#fpb').textContent = `${Math.round(f.alpha * 100)}%`;
    el.querySelector('#fplay').textContent = app.fusionPlaying ? 'Stop' : 'Ride the path';
    const res = el.querySelector('#fres');
    res.innerHTML = f.results.slice(0, 5).map(pill).join('');
    wirePills(res);
  }

  // ----------------------------------------------------------------- layers
  function renderLayers() {
    const top = u.meta.nLayers - 1;
    const pur = u.meta.layerPurity;
    const w = 260, h = 44, max = Math.max(...pur);
    const pts = pur.map((p, i) => `${(i / top * w).toFixed(1)},${(h - 4 - (p / max) * (h - 10)).toFixed(1)}`).join(' ');
    el.innerHTML = `
      <div class="row">
        <label>Layer</label>
        <input type="range" id="lrange" min="0" max="${top}" step="0.01" value="${app.layer}" aria-label="Model layer">
        <span class="title" id="lnum"></span>
        <button id="lplay" class="primary">Play 0 → ${top}</button>
      </div>
      <div class="row">
        <svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" role="img" aria-label="Cluster quality by layer">
          <polyline points="${pts}" fill="none" stroke="#78e5d7" stroke-width="2"/>
          <line id="lmark" x1="0" x2="0" y1="0" y2="${h}" stroke="#b4a2ff" stroke-width="2"/>
        </svg>
        <div class="muted" style="flex:1;min-width:220px"><span id="ltext"></span></div>
      </div>`;
    el.querySelector('#lrange').addEventListener('input', (e) => { app.layerPlaying = false; app.setLayer(Number(e.target.value)); });
    el.querySelector('#lplay').addEventListener('click', () => app.playLayers());
    updateLayers();
  }

  function updateLayers() {
    const range = el.querySelector('#lrange');
    if (!range) return;
    const top = u.meta.nLayers - 1, pur = u.meta.layerPurity;
    const l = app.layer, lo = Math.floor(l), hi = Math.min(top, lo + 1);
    const q = pur[lo] + (pur[hi] - pur[lo]) * (l - lo);
    if (document.activeElement !== range) range.value = l;
    el.querySelector('#lnum').textContent = `${l.toFixed(1)} / ${top}`;
    el.querySelector('#lmark').setAttribute('x1', (l / top * 260).toFixed(1));
    el.querySelector('#lmark').setAttribute('x2', (l / top * 260).toFixed(1));
    const story = l < 1 ? 'Before any attention the read-out token only knows how long the phrase is, so everything collapses into a few blobs.'
      : l < 4 ? 'Early layers: words start to separate, mostly by surface form.'
      : l < 9 ? 'Middle layers: categories pull apart into regions.'
      : 'Late layers: the structure the model actually uses for matching text to images.';
    el.querySelector('#ltext').innerHTML = `<b style="color:var(--text)">${(q * 100).toFixed(0)}%</b> of each word's 10 nearest neighbours share its category at this layer. ${story}`;
  }

  // ------------------------------------------------------------------- lens
  function renderLens() {
    const lens = app.lens;
    el.innerHTML = `
      <div class="row">
        <label>From</label>
        <input type="text" id="la" list="concepts" value="${esc(lens?.from ?? 'nature')}" aria-label="Axis start">
        <label>to</label>
        <input type="text" id="lb" list="concepts" value="${esc(lens?.to ?? 'technology')}" aria-label="Axis end">
        <button id="lapply" class="primary">Apply lens</button>
        <button id="lreset" ${lens ? '' : 'disabled'}>Remove</button>
      </div>
      ${lens ? `<div class="row"><label>Most “${esc(lens.to)}”</label><div class="results">${lens.high.map((i) => pill({ i })).join('')}</div></div>
      <div class="row"><label>Most “${esc(lens.from)}”</label><div class="results">${lens.low.map((i) => pill({ i })).join('')}</div></div>` : ''}
      <div class="row muted">Every concept is projected onto the direction (to − from) in 512 dimensions and laid out left to right along it. Any phrase works; new phrases are embedded by the model.</div>`;
    const apply = async () => {
      const a = el.querySelector('#la').value.trim(), b = el.querySelector('#lb').value.trim();
      if (!a || !b || a.toLowerCase() === b.toLowerCase()) { toast('Type two different ideas.'); return; }
      const btn = el.querySelector('#lapply');
      btn.disabled = true;
      try { await app.applyLens(a, b); } catch (err) { toast(`Could not embed that: ${err.message}`); btn.disabled = false; }
    };
    el.querySelector('#lapply').addEventListener('click', apply);
    el.querySelectorAll('#la, #lb').forEach((inp) => inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') apply(); }));
    el.querySelector('#lreset').addEventListener('click', () => app.clearLens());
    wirePills(el);
  }

  // ------------------------------------------------------------------ wiring
  function render() {
    const m = state.mode;
    if (m === 'llm') return;                 // the LLM Lab draws its own controls (src/lab/)
    el.hidden = m === 'explore';
    if (m === 'fusion') renderFusion();
    else if (m === 'layers') renderLayers();
    else if (m === 'lens') renderLens();
  }
  bus.on('mode', render);
  bus.on('fusion', ({ alphaOnly }) => { if (state.mode !== 'fusion') return; if (alphaOnly && el.querySelector('#falpha')) updateFusion(); else renderFusion(); });
  bus.on('layer', () => { if (state.mode === 'layers') updateLayers(); });

  // Keys typed into a field of the bar must not trigger global shortcuts or fly controls.
  el.addEventListener('keydown', (e) => { if (e.target.matches('input, textarea, select')) e.stopPropagation(); });
}
