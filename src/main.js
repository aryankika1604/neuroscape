// NeuroScape entry point. Written with AI assistance (Claude Code); see ATTRIBUTION.md.

import { loadUniverse } from './data/loader.js';
import { App } from './app.js';
import { Tour } from './interact/tour.js';
import { Lab } from './lab/lab.js';
import { initPanel } from './ui/panel.js';
import { initSearch } from './ui/search.js';
import { initContext } from './ui/context.js';
import { initChrome, toast } from './ui/chrome.js';
import { bus, state } from './core/state.js';

const loading = document.getElementById('loading');
const bar = document.getElementById('loadbar');
const msg = document.getElementById('loadmsg');

async function main() {
  const params = new URLSearchParams(location.search);
  const data = await loadUniverse((f) => { bar.style.width = `${(f * 100).toFixed(0)}%`; });
  msg.textContent = `${data.meta.nText.toLocaleString()} concepts · ${data.meta.nImage.toLocaleString()} images`;

  const app = new App(data, document.getElementById('scene'), document.getElementById('labels'));
  const tour = new Tour(app);
  app.lab = new Lab(app);
  initChrome(app, tour);
  initPanel(app);
  initSearch(app);
  initContext(app);
  bus.on('added', (i) => toast(`“${app.u.labels[i]}” is now part of the map.`));

  if (params.has('debug')) {
    const { default: Stats } = await import('https://cdn.jsdelivr.net/npm/stats.js@0.17.0/+esm');
    const stats = new Stats();
    document.body.appendChild(stats.dom);
    stats.dom.style.cssText = 'position:fixed;left:8px;bottom:8px;z-index:30';
    bus.on('frame', () => stats.update());
  }
  window.neuroscape = app;        // handy in the console: neuroscape.select(neuroscape.u.find('dog'))

  // The app opens on the LLM Lab. A link that names something on the concept map opens the map.
  const mode = params.get('mode');
  const onMap = (mode && mode !== 'llm') || MAP_PARAMS.some((k) => params.has(k)) || (params.has('layer') && mode !== 'llm');
  const intro = !params.has('nointro');
  app.start({ intro: onMap && intro, deferIntro: !onMap && intro });
  if (!onMap) app.setMode('llm');
  loading.classList.add('done');
  setTimeout(() => loading.remove(), 900);
  applyDeepLink(app, tour, params, onMap && intro ? 4300 : 0);
}

const MAP_PARAMS = ['select', 'fusion', 'lens', 'q', 'layout', 'honesty', 'cat', 'tour', 'fly'];

// A URL can open the app in a particular state, e.g.
//   ?floor=9&trace=bank   ?mode=explore   ?select=dog   ?fusion=doctor,robot&alpha=0.5   ?mode=layers&layer=4
//   ?layout=pca&honesty=1   ?lens=past,future   ?q=underwater research laboratory   ?tour=1
function applyDeepLink(app, tour, params, delay) {
  const u = app.u;
  setTimeout(async () => {
    try {
      if (params.get('layout')) app.setLayout(params.get('layout'));
      if (params.has('honesty')) app.setHonesty(true);
      if (params.get('cat')) {
        const c = u.categories.find((x) => x.slug === params.get('cat'));
        if (c) app.setCategory(c.id);
      }
      if (params.get('select')) {
        const i = u.find(params.get('select'));
        if (i >= 0) app.select(i, { travel: true });
      }
      if (params.get('fusion')) {
        const [a, b] = params.get('fusion').split(',').map((s) => u.find(s));
        app.setMode('fusion');
        if (a >= 0 && b >= 0) app.setFusion(a, b);
        if (params.get('alpha')) app.setFusionAlpha(Number(params.get('alpha')));
        if (params.has('ride')) app.playFusion();
      }
      if (params.get('mode')) app.setMode(params.get('mode'));
      if (state.mode === 'llm') await openLab(app.lab, params);
      if (params.get('layer') && params.get('mode') !== 'llm') { app.setMode('layers'); setTimeout(() => app.setLayer(Number(params.get('layer'))), 1700); }
      if (params.get('lens')) {
        const [a, b] = params.get('lens').split(',');
        app.setMode('lens');
        await app.applyLens(a, b);
      }
      if (params.get('q')) await app.semanticSearch(params.get('q'));
      if (params.has('fly')) app.toggleFly();
      if (params.has('tour')) tour.start();
    } catch (err) {
      toast(err.message);
    }
  }, delay);
}

// Tower (default):  ?trace=capital&floor=24&token=4&compare=1&play=1  or  &story=1     (layer= means the same as floor=;
//                   play= and story= both start the ride with captions)
//                   ?trace=repeat&cut=2-5      the same example with floor 2, head 5 switched off
//                   ?trace=repeat&floor=4&head=11   one attention head instead of the average
// Space view:       ?view=space&trace=capital&layer=24&token=4&attn=1&head=3&paths=all&table=1&play=1
//                   (view=raw or view=centred also open the space view, in that projection)
async function openLab(lab, params) {
  // Links written for the earlier view keep their meaning: its table and its paths only exist there.
  const view = params.get('view');
  if (view === 'space' || view === 'raw' || view === 'centred' || params.has('table') || params.get('paths')) lab.setKind('space');
  for (let tries = 0; tries < 100 && !lab.trace; tries++) await new Promise((r) => setTimeout(r, 50));
  if (params.get('trace') && params.get('trace') !== lab.exampleId) await lab.loadExample(params.get('trace'));
  const floor = params.get('floor') ?? params.get('layer');
  if (lab.kind === 'space') {
    if (view === 'raw' || view === 'centred') lab.setView(view);
    if (params.get('paths')) lab.setTrajectories(params.get('paths'));
    if (params.has('attn')) lab.setAttention(true);
    if (params.get('head')) lab.setHead(Number(params.get('head')) - 1);
    if (params.has('table')) { lab.lensOpen = true; lab.renderLens(); lab.renderContext(); }
  } else if (params.get('head')) lab.tower.setHead(Number(params.get('head')) - 1);     // attn= needs nothing: the tower always draws its arcs
  if (params.get('token')) lab.select(Number(params.get('token')));
  if (floor !== null) lab.setLayer(Number(floor));
  if (params.get('cut')) { const [layer, head] = params.get('cut').split('-').map(Number); await lab.removeHead(layer, head - 1); }
  if (params.has('compare')) lab.tower.setCompare(true);
  if (params.has('story')) lab.tower.startStory();
  else if (params.has('play')) lab.play();
  // A plain visit (no link to a particular state): the default example plays by itself, once.
  else if (lab.kind === 'tower' && !LAB_PARAMS.some((k) => params.has(k))) lab.tower.firstLook();
}

const LAB_PARAMS = ['trace', 'floor', 'layer', 'token', 'head', 'cut', 'compare', 'view', 'table', 'paths', 'attn'];

main().catch((err) => {
  console.error(err);
  msg.textContent = err.message;
  msg.style.color = '#ff8f8f';
});
