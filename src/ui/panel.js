// Right-hand panel: details of the selected item, or the results of a semantic search.
// All text that can come from a user (labels of added concepts, queries) is escaped.
// Written with AI assistance (Claude Code).

import { bus, state, escapeHtml as esc } from '../core/state.js';
import { KIND, isImageKind } from '../scene/universe.js';

export function initPanel(app) {
  const el = document.getElementById('panel');
  const u = app.u;

  const rowHtml = (n) => {
    const cat = u.categories[u.cats[n.i]];
    const thumb = app.thumb(n.i);
    const lead = thumb ? `<img src="${esc(thumb)}" alt="" loading="lazy">` : `<span class="dot" style="color:${cat.color}"></span>`;
    const width = 14 + 86 * (n.rel ?? 1);
    return `<div class="nb" data-i="${n.i}" style="color:${cat.color}" title="${esc(cat.name)}">
      ${lead}<span class="l">${esc(u.labels[n.i])}</span><span class="s">${n.s.toFixed(2)}</span>
      <i class="bar" style="width:${width.toFixed(0)}%"></i></div>`;
  };

  const listHtml = (items) => items.map(rowHtml).join('');

  // Text and image neighbours are listed separately (see Universe.nearest for why).
  const groupsHtml = (items, textTitle, imageTitle) => {
    const text = items.filter((n) => !n.image), imgs = items.filter((n) => n.image);
    const note = '<span style="color:var(--muted);letter-spacing:0;text-transform:none">· cosine similarity in 512-d</span>';
    return (text.length ? `<h3>${textTitle} ${note}</h3>${listHtml(text)}` : '')
      + (imgs.length ? `<h3>${imageTitle}</h3>${listHtml(imgs)}` : '');
  };

  function wire() {
    el.querySelectorAll('.nb').forEach((row) => {
      const i = Number(row.dataset.i);
      row.addEventListener('click', () => app.select(i, { travel: true }));
      row.addEventListener('mouseenter', () => app.hover(i));
      row.addEventListener('mouseleave', () => app.hover(-1));
    });
    el.querySelector('.x')?.addEventListener('click', () => app.clearSelection());
  }

  function renderSelection(i) {
    if (i < 0) { el.hidden = true; return; }
    const cat = u.categories[u.cats[i]];
    const kind = u.kind[i];
    const thumb = app.thumb(i);
    const credit = app.credit(i);
    const trust = u.trustOf(i);
    const k = u.meta.k;
    const kindNote = kind === KIND.IMAGE ? 'photograph' : kind === KIND.USER_TEXT ? 'added by you' : kind === KIND.USER_IMAGE ? 'your image' : 'concept';

    let media = '';
    if (thumb) media += `<img class="preview" src="${esc(thumb)}" alt="${esc(u.labels[i])}">`;
    if (credit) {
      const link = /^https?:\/\//.test(credit.landing_url) ? `<a href="${esc(credit.landing_url)}" target="_blank" rel="noopener">source</a>` : '';
      media += `<div class="credit">“${esc(credit.title)}” by ${esc(credit.creator)} · ${esc(credit.license.toUpperCase())} ${esc(credit.license_version)} · ${esc(credit.source)} ${link}</div>`;
    }
    if (kind === KIND.USER_IMAGE) {
      media += `<div class="credit">Embedded in your browser. This image was not uploaded anywhere.</div>`;
      const best = state.neighbours.find((n) => !n.image);
      // be honest when the model has nothing close: the position is then only a compromise
      if (best && best.s < 0.22) media += `<div class="credit" style="color:var(--warn)">The model has no strong match for this image. It is placed beside its closest concept anyway.</div>`;
    }

    el.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>${esc(u.labels[i])}</h2>
      <div class="cat"><span class="dot" style="color:${cat.color}"></span>${esc(cat.name)} · ${kindNote}</div>
      ${media}
      <div class="actions">
        <button data-act="travel">Travel here</button>
        <button data-act="fa">Fusion A</button>
        <button data-act="fb">Fusion B</button>
      </div>
      ${isImageKind(kind) ? groupsHtml(state.neighbours, 'What the model sees', 'Similar images') : groupsHtml(state.neighbours, 'True neighbours', 'Closest images')}
      <h3>Map honesty</h3>
      <div class="trust"><i style="width:${(trust * 100).toFixed(0)}%"></i></div>
      <p>${Math.round(trust * k)} of its ${k} true neighbours are also among its ${k} nearest in the ${esc(state.layout.toUpperCase())} map${state.mode === 'layers' || (state.mode === 'lens' && app.lens) ? ' (the view on screen now is a different arrangement)' : ''}.</p>`;
    el.hidden = false;
    el.scrollTop = 0;
    wire();
    el.querySelector('[data-act=travel]').addEventListener('click', () => app.travelTo(i));
    el.querySelector('[data-act=fa]').addEventListener('click', () => {
      const b = app.fusion.B >= 0 && app.fusion.B !== i ? app.fusion.B : u.find('robot');
      app.setMode('fusion'); app.setFusion(i, b);
    });
    el.querySelector('[data-act=fb]').addEventListener('click', () => {
      const a = app.fusion.A >= 0 && app.fusion.A !== i ? app.fusion.A : u.find('human');
      app.setMode('fusion'); app.setFusion(a, i);
    });
  }

  function renderSearch({ query, hits, vec }) {
    const exists = u.find(query) >= 0;
    el.innerHTML = `
      <button class="x" aria-label="Close">×</button>
      <h2>“${esc(query)}”</h2>
      <div class="cat">semantic search · embedded by CLIP in your browser</div>
      ${exists ? '' : `<div class="actions"><button class="primary" data-act="add">Add to the universe</button></div>
      <p>This phrase is not in the universe yet. Adding it places a new star among the concepts below.</p>`}
      ${groupsHtml(hits, 'Closest concepts', 'Closest images')}`;
    el.hidden = false;
    el.scrollTop = 0;
    wire();
    el.querySelector('[data-act=add]')?.addEventListener('click', () => app.addConcept(query, vec));
  }

  bus.on('select', (i) => { if (state.mode === 'llm') return; if (i >= 0 || !app.searchHits.length) renderSelection(i); });
  bus.on('search', renderSearch);
  bus.on('mode', (mode) => { if (mode === 'llm') return; if (mode === 'fusion') el.hidden = true; else if (state.selected >= 0) renderSelection(state.selected); else el.hidden = true; });
  bus.on('layout', () => { if (state.mode !== 'llm' && state.selected >= 0 && !el.hidden) renderSelection(state.selected); });
}
