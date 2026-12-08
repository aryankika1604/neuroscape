// The context bar above the mode buttons: controls for Fusion, Layers and Lens.

import { bus, state, escapeHtml } from '../core/state.js';
import { toast } from './chrome.js';

const FUSION_RESULTS_SHOWN = 5;      // pills listed under the fusion slider
const CHART_WIDTH = 260;             // the small "cluster quality by layer" chart, in pixels
const CHART_HEIGHT = 44;
const DEFAULT_LENS_FROM = 'nature';
const DEFAULT_LENS_TO = 'technology';

/** Connect the context bar to the app: it shows the controls of the mode the map is in. */
export function initContext(app) {
  const bar = document.getElementById('context');
  addConceptList(app);

  bus.on('mode', () => render(app, bar));
  bus.on('fusion', ({ alphaOnly }) => {
    if (state.mode !== 'fusion') return;
    // when only the slider moved, the two text fields are left alone (the user may be typing in one)
    if (alphaOnly && bar.querySelector('#falpha')) updateFusion(app, bar);
    else renderFusion(app, bar);
  });
  bus.on('layer', () => {
    if (state.mode === 'layers') updateLayers(app, bar);
  });

  // Keys typed into a field of the bar must not trigger global shortcuts or fly controls.
  bar.addEventListener('keydown', (event) => {
    if (event.target.matches('input, textarea, select')) event.stopPropagation();
  });
}

/** One shared <datalist> of concept labels: the suggestions of every text field in the bar. */
function addConceptList(app) {
  const u = app.u;
  const list = document.createElement('datalist');
  list.id = 'concepts';
  const fragment = document.createDocumentFragment();
  for (let i = 0; i < u.nText; i++) {
    const option = document.createElement('option');
    option.value = u.labels[i];
    fragment.appendChild(option);
  }
  list.appendChild(fragment);
  document.body.appendChild(list);
}

/** Draw the controls of the current mode. */
function render(app, bar) {
  const mode = state.mode;
  if (mode === 'llm') return;                 // the LLM Lab draws its own controls (src/lab/)
  bar.hidden = mode === 'explore';
  if (mode === 'fusion') renderFusion(app, bar);
  else if (mode === 'layers') renderLayers(app, bar);
  else if (mode === 'lens') renderLens(app, bar);
}

/** A small clickable tag for one item: picture or dot, label and (if given) its similarity `s`. */
function pillHtml(app, result) {
  const u = app.u;
  const category = u.categories[u.cats[result.i]];
  const thumb = app.thumb(result.i);
  let lead;
  if (thumb) lead = `<img src="${escapeHtml(thumb)}" alt="">`;
  else lead = `<span class="dot" style="color:${category.color}"></span>`;
  let score = '';
  if (result.s !== undefined) score = `<small>${result.s.toFixed(2)}</small>`;
  return `<span class="pill" data-i="${result.i}">${lead}<b>${escapeHtml(u.labels[result.i])}</b>${score}</span>`;
}

/** Pills travel to their item when clicked and highlight it when pointed at. */
function wirePills(app, root) {
  for (const pill of root.querySelectorAll('.pill')) {
    const index = Number(pill.dataset.i);
    pill.addEventListener('click', () => app.travelTo(index));
    pill.addEventListener('mouseenter', () => app.hover(index));
    pill.addEventListener('mouseleave', () => app.hover(-1));
  }
}

/** Resolve what was typed to an item: an existing concept, or a new one embedded by the model. */
async function resolveConcept(app, text) {
  const index = app.u.find(text);
  if (index >= 0) return index;
  toast(`“${text}” is new: asking the model where it belongs…`, 8000);
  return app.addConcept(text, undefined, { announce: false });
}

// ----------------------------------------------------------------- fusion

/** The label of a fusion endpoint, ready to go into a text field (empty when there is none). */
function endpointLabel(app, index) {
  if (index < 0) return '';
  return escapeHtml(app.u.labels[index]);
}

/** Draw the Fusion controls: two text fields, the blend slider and the concepts in between. */
function renderFusion(app, bar) {
  const fusion = app.fusion;
  bar.innerHTML = `
    <div class="row">
      <label>Blend</label>
      <input type="text" id="fa" list="concepts" value="${endpointLabel(app, fusion.A)}" aria-label="First concept">
      <span class="muted">with</span>
      <input type="text" id="fb" list="concepts" value="${endpointLabel(app, fusion.B)}" aria-label="Second concept">
      <button id="fswap" title="Swap">⇄</button>
      <button id="fplay" class="primary">Ride the path</button>
    </div>
    <div class="row">
      <span class="pct" id="fpa"></span>
      <input type="range" id="falpha" min="0" max="1" step="0.005" value="${fusion.alpha}" aria-label="Blend amount">
      <span class="pct" id="fpb"></span>
    </div>
    <div class="row"><label>In between</label><div class="results" id="fres"></div></div>
    <div class="row muted">z = slerp(z₁, z₂, α) in 512 dimensions. The two endpoints are left out of the results, and the path is drawn through the concepts each blend is closest to.</div>`;
  bar.querySelector('#fa').addEventListener('change', () => applyFusionFields(app, bar));
  bar.querySelector('#fb').addEventListener('change', () => applyFusionFields(app, bar));
  bar.querySelector('#fswap').addEventListener('click', () => app.setFusion(fusion.B, fusion.A));
  bar.querySelector('#falpha').addEventListener('input', (event) => {
    app.stopFusionRide();
    app.setFusionAlpha(Number(event.target.value));
  });
  bar.querySelector('#fplay').addEventListener('click', () => {
    if (app.fusionPlaying) app.stopFusionRide();
    else app.playFusion();
  });
  updateFusion(app, bar);
}

/** Blend the two concepts typed into the fields (a phrase that is new is embedded first). */
async function applyFusionFields(app, bar) {
  const first = bar.querySelector('#fa').value.trim();
  const second = bar.querySelector('#fb').value.trim();
  if (!first || !second) return;
  try {
    const firstIndex = await resolveConcept(app, first);
    const secondIndex = await resolveConcept(app, second);
    if (firstIndex === secondIndex) {
      toast('Pick two different concepts.');
      return;
    }
    app.setFusion(firstIndex, secondIndex);
  } catch (err) {
    toast(`Could not embed that: ${err.message}`);
  }
}

/** Bring slider, percentages, button text and result pills up to date without redrawing the fields. */
function updateFusion(app, bar) {
  const fusion = app.fusion;
  const slider = bar.querySelector('#falpha');
  if (!slider) return;
  if (document.activeElement !== slider) slider.value = fusion.alpha;       // not while the user drags it
  bar.querySelector('#fpa').textContent = `${Math.round((1 - fusion.alpha) * 100)}%`;
  bar.querySelector('#fpb').textContent = `${Math.round(fusion.alpha * 100)}%`;
  bar.querySelector('#fplay').textContent = app.fusionPlaying ? 'Stop' : 'Ride the path';
  const results = bar.querySelector('#fres');
  let html = '';
  for (const result of fusion.results.slice(0, FUSION_RESULTS_SHOWN)) html += pillHtml(app, result);
  results.innerHTML = html;
  wirePills(app, results);
}

// ----------------------------------------------------------------- layers

/** Draw the Layers controls: the layer slider, a Play button and a small chart of cluster quality. */
function renderLayers(app, bar) {
  const topLayer = app.u.meta.nLayers - 1;
  // A line chart of cluster quality ("purity") per layer: x runs over the layers, the best layer touches the top.
  const purity = app.u.meta.layerPurity;
  const best = Math.max(...purity);
  const chartPoints = [];
  for (let layer = 0; layer < purity.length; layer++) {
    const x = layer / topLayer * CHART_WIDTH;
    const y = CHART_HEIGHT - 4 - (purity[layer] / best) * (CHART_HEIGHT - 10);
    chartPoints.push(`${x.toFixed(1)},${y.toFixed(1)}`);
  }
  bar.innerHTML = `
    <div class="row">
      <label>Layer</label>
      <input type="range" id="lrange" min="0" max="${topLayer}" step="0.01" value="${app.layer}" aria-label="Model layer">
      <span class="title" id="lnum"></span>
      <button id="lplay" class="primary">Play 0 → ${topLayer}</button>
    </div>
    <div class="row">
      <svg width="${CHART_WIDTH}" height="${CHART_HEIGHT}" viewBox="0 0 ${CHART_WIDTH} ${CHART_HEIGHT}" role="img" aria-label="Cluster quality by layer">
        <polyline points="${chartPoints.join(' ')}" fill="none" stroke="#78e5d7" stroke-width="2"/>
        <line id="lmark" x1="0" x2="0" y1="0" y2="${CHART_HEIGHT}" stroke="#b4a2ff" stroke-width="2"/>
      </svg>
      <div class="muted" style="flex:1;min-width:220px"><span id="ltext"></span></div>
    </div>`;
  bar.querySelector('#lrange').addEventListener('input', (event) => {
    app.layerPlaying = false;
    app.setLayer(Number(event.target.value));
  });
  bar.querySelector('#lplay').addEventListener('click', () => app.playLayers());
  updateLayers(app, bar);
}

/** One sentence about what the model has worked out by this layer. */
function layerStory(layer) {
  if (layer < 1) return 'Before any attention the read-out token only knows how long the phrase is, so everything collapses into a few blobs.';
  if (layer < 4) return 'Early layers: words start to separate, mostly by surface form.';
  if (layer < 9) return 'Middle layers: categories pull apart into regions.';
  return 'Late layers: the structure the model actually uses for matching text to images.';
}

/** Bring slider, layer number, chart marker and text up to date. */
function updateLayers(app, bar) {
  const slider = bar.querySelector('#lrange');
  if (!slider) return;
  const topLayer = app.u.meta.nLayers - 1;
  const purity = app.u.meta.layerPurity;
  const layer = app.layer;                      // may lie between two layers, e.g. 2.5
  // the purity between two layers is read off the straight line between their two values
  const below = Math.floor(layer);
  const above = Math.min(topLayer, below + 1);
  const purityHere = purity[below] + (purity[above] - purity[below]) * (layer - below);

  if (document.activeElement !== slider) slider.value = layer;
  bar.querySelector('#lnum').textContent = `${layer.toFixed(1)} / ${topLayer}`;
  const markerX = (layer / topLayer * CHART_WIDTH).toFixed(1);
  bar.querySelector('#lmark').setAttribute('x1', markerX);
  bar.querySelector('#lmark').setAttribute('x2', markerX);
  bar.querySelector('#ltext').innerHTML = `<b style="color:var(--text)">${(purityHere * 100).toFixed(0)}%</b> of each word's 10 nearest neighbours share its category at this layer. ${layerStory(layer)}`;
}

// ------------------------------------------------------------------- lens

/** One row of pills: the concepts furthest towards one end of the lens axis. */
function lensRowHtml(app, title, items) {
  let pills = '';
  for (const index of items) pills += pillHtml(app, { i: index });
  return `<div class="row"><label>Most “${escapeHtml(title)}”</label><div class="results">${pills}</div></div>`;
}

/** Draw the Lens controls: two text fields for the axis and, once applied, the concepts at each end. */
function renderLens(app, bar) {
  const lens = app.lens;                        // null until a lens has been applied
  let extremesHtml = '';
  if (lens) {
    extremesHtml = `${lensRowHtml(app, lens.to, lens.high)}
    ${lensRowHtml(app, lens.from, lens.low)}`;
  }
  bar.innerHTML = `
    <div class="row">
      <label>From</label>
      <input type="text" id="la" list="concepts" value="${escapeHtml(lens?.from ?? DEFAULT_LENS_FROM)}" aria-label="Axis start">
      <label>to</label>
      <input type="text" id="lb" list="concepts" value="${escapeHtml(lens?.to ?? DEFAULT_LENS_TO)}" aria-label="Axis end">
      <button id="lapply" class="primary">Apply lens</button>
      <button id="lreset" ${lens ? '' : 'disabled'}>Remove</button>
    </div>
    ${extremesHtml}
    <div class="row muted">Every concept is projected onto the direction (to − from) in 512 dimensions and laid out left to right along it. Any phrase works; new phrases are embedded by the model.</div>`;
  bar.querySelector('#lapply').addEventListener('click', () => applyLensFields(app, bar));
  for (const field of bar.querySelectorAll('#la, #lb')) {
    field.addEventListener('keydown', (event) => {
      if (event.key === 'Enter') applyLensFields(app, bar);
    });
  }
  bar.querySelector('#lreset').addEventListener('click', () => app.clearLens());
  wirePills(app, bar);
}

/** Apply the lens between the two ideas typed into the fields. */
async function applyLensFields(app, bar) {
  const from = bar.querySelector('#la').value.trim();
  const to = bar.querySelector('#lb').value.trim();
  if (!from || !to || from.toLowerCase() === to.toLowerCase()) {
    toast('Type two different ideas.');
    return;
  }
  const button = bar.querySelector('#lapply');
  button.disabled = true;                       // until the model has answered
  try {
    await app.applyLens(from, to);
  } catch (err) {
    toast(`Could not embed that: ${err.message}`);
    button.disabled = false;
  }
}
