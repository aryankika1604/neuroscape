// Right-hand panel: details of the selected item, or the results of a semantic search.
// All text that can come from a user (labels of added concepts, queries) is escaped.

import { bus, state, escapeHtml } from '../core/state.js';
import { KIND, isImageKind } from '../scene/universe.js';

const WEAK_MATCH = 0.22;             // below this similarity an uploaded image has no really close concept
const BAR_MIN_PERCENT = 14;          // width of the similarity bar of the least similar neighbour in a list
const BAR_RANGE_PERCENT = 86;        // the most similar one gets 14 + 86 = 100%

/** Connect the panel to the app: it redraws itself when the selection, the mode or the layout changes. */
export function initPanel(app) {
  const panel = document.getElementById('panel');

  bus.on('select', (index) => {
    if (state.mode === 'llm') return;
    // after a search nothing is selected, and the panel keeps showing the search results
    if (index >= 0 || !app.searchHits.length) renderSelection(app, panel, index);
  });
  bus.on('search', (search) => renderSearch(app, panel, search));
  bus.on('mode', (mode) => {
    if (mode === 'llm') return;
    if (mode !== 'fusion' && state.selected >= 0) renderSelection(app, panel, state.selected);
    else panel.hidden = true;
  });
  bus.on('layout', () => {
    if (state.mode !== 'llm' && state.selected >= 0 && !panel.hidden) renderSelection(app, panel, state.selected);
  });
}

/** A small picture for image items, a coloured dot for text items. */
function leadHtml(app, index) {
  const thumb = app.thumb(index);
  if (thumb) return `<img src="${escapeHtml(thumb)}" alt="" loading="lazy">`;
  const category = app.u.categories[app.u.cats[index]];
  return `<span class="dot" style="color:${category.color}"></span>`;
}

/** One row of a neighbour list: picture or dot, label, similarity, and a bar for the similarity. */
function rowHtml(app, neighbour) {
  const u = app.u;
  const category = u.categories[u.cats[neighbour.i]];
  const barWidth = BAR_MIN_PERCENT + BAR_RANGE_PERCENT * (neighbour.rel ?? 1);
  return `<div class="nb" data-i="${neighbour.i}" style="color:${category.color}" title="${escapeHtml(category.name)}">
    ${leadHtml(app, neighbour.i)}<span class="l">${escapeHtml(u.labels[neighbour.i])}</span><span class="s">${neighbour.s.toFixed(2)}</span>
    <i class="bar" style="width:${barWidth.toFixed(0)}%"></i></div>`;
}

/** A heading followed by one row per item, or nothing at all when the list is empty. */
function listHtml(app, heading, items) {
  if (!items.length) return '';
  let html = `<h3>${heading}</h3>`;
  for (const item of items) html += rowHtml(app, item);
  return html;
}

/** Text and image neighbours are listed separately (see Universe.nearest for why). */
function groupsHtml(app, items, textTitle, imageTitle) {
  const texts = items.filter((item) => !item.image);
  const images = items.filter((item) => item.image);
  const note = '<span style="color:var(--muted);letter-spacing:0;text-transform:none">· cosine similarity in 512-d</span>';
  return listHtml(app, `${textTitle} ${note}`, texts) + listHtml(app, imageTitle, images);
}

/** Rows travel to their item when clicked and highlight it when pointed at; the × closes the panel. */
function wireRows(app, panel) {
  for (const row of panel.querySelectorAll('.nb')) {
    const index = Number(row.dataset.i);
    row.addEventListener('click', () => app.select(index, { travel: true }));
    row.addEventListener('mouseenter', () => app.hover(index));
    row.addEventListener('mouseleave', () => app.hover(-1));
  }
  panel.querySelector('.x')?.addEventListener('click', () => app.clearSelection());
}

/** The few words after the category name that say what kind of item this is. */
function kindNote(kind) {
  if (kind === KIND.IMAGE) return 'photograph';
  if (kind === KIND.USER_TEXT) return 'added by you';
  if (kind === KIND.USER_IMAGE) return 'your image';
  return 'concept';
}

/** The picture of an image item, with its credit line or a note about uploads. Empty for text items. */
function mediaHtml(app, index) {
  const u = app.u;
  const thumb = app.thumb(index);
  const credit = app.credit(index);
  let html = '';
  if (thumb) html += `<img class="preview" src="${escapeHtml(thumb)}" alt="${escapeHtml(u.labels[index])}">`;
  if (credit) {
    let link = '';
    if (/^https?:\/\//.test(credit.landing_url)) {
      link = `<a href="${escapeHtml(credit.landing_url)}" target="_blank" rel="noopener">source</a>`;
    }
    html += `<div class="credit">“${escapeHtml(credit.title)}” by ${escapeHtml(credit.creator)} · ${escapeHtml(credit.license.toUpperCase())} ${escapeHtml(credit.license_version)} · ${escapeHtml(credit.source)} ${link}</div>`;
  }
  if (u.kind[index] === KIND.USER_IMAGE) {
    html += `<div class="credit">Embedded in your browser. This image was not uploaded anywhere.</div>`;
    const bestText = state.neighbours.find((neighbour) => !neighbour.image);
    // be honest when the model has nothing close: the position is then only a compromise
    if (bestText && bestText.s < WEAK_MATCH) {
      html += `<div class="credit" style="color:var(--warn)">The model has no strong match for this image. It is placed beside its closest concept anyway.</div>`;
    }
  }
  return html;
}

/** "Map honesty": how many of the item's true neighbours are also near it in the 3D map. */
function honestyHtml(app, index) {
  const trust = app.u.trustOf(index);
  const k = app.u.meta.k;                  // how many neighbours the score was computed from
  const otherArrangement = state.mode === 'layers' || (state.mode === 'lens' && app.lens);
  const remark = otherArrangement ? ' (the view on screen now is a different arrangement)' : '';
  return `<h3>Map honesty</h3>
    <div class="trust"><i style="width:${(trust * 100).toFixed(0)}%"></i></div>
    <p>${Math.round(trust * k)} of its ${k} true neighbours are also among its ${k} nearest in the ${escapeHtml(state.layout.toUpperCase())} map${remark}.</p>`;
}

/** Show the details of item `index`, or hide the panel when nothing is selected (-1). */
function renderSelection(app, panel, index) {
  if (index < 0) {
    panel.hidden = true;
    return;
  }
  const u = app.u;
  const category = u.categories[u.cats[index]];
  const kind = u.kind[index];
  let neighboursHtml;
  if (isImageKind(kind)) neighboursHtml = groupsHtml(app, state.neighbours, 'What the model sees', 'Similar images');
  else neighboursHtml = groupsHtml(app, state.neighbours, 'True neighbours', 'Closest images');

  panel.innerHTML = `
    <button class="x" aria-label="Close">×</button>
    <h2>${escapeHtml(u.labels[index])}</h2>
    <div class="cat"><span class="dot" style="color:${category.color}"></span>${escapeHtml(category.name)} · ${kindNote(kind)}</div>
    ${mediaHtml(app, index)}
    <div class="actions">
      <button data-act="travel">Travel here</button>
      <button data-act="fa">Fusion A</button>
      <button data-act="fb">Fusion B</button>
    </div>
    ${neighboursHtml}
    ${honestyHtml(app, index)}`;
  panel.hidden = false;
  panel.scrollTop = 0;
  wireRows(app, panel);
  wireActions(app, panel, index);
}

/** The three buttons under the title: travel to the item, or use it as one end of a fusion. */
function wireActions(app, panel, index) {
  const u = app.u;
  panel.querySelector('[data-act=travel]').addEventListener('click', () => app.travelTo(index));
  panel.querySelector('[data-act=fa]').addEventListener('click', () => {
    // keep the other end if there is one, otherwise blend with "robot"
    let other;
    if (app.fusion.B >= 0 && app.fusion.B !== index) other = app.fusion.B;
    else other = u.find('robot');
    app.setMode('fusion');
    app.setFusion(index, other);
  });
  panel.querySelector('[data-act=fb]').addEventListener('click', () => {
    let other;
    if (app.fusion.A >= 0 && app.fusion.A !== index) other = app.fusion.A;
    else other = u.find('human');
    app.setMode('fusion');
    app.setFusion(other, index);
  });
}

/** Show the results of a semantic search, with a button to add the phrase if it is new. */
function renderSearch(app, panel, { query, hits, vec }) {
  const alreadyThere = app.u.find(query) >= 0;
  let addHtml = '';
  if (!alreadyThere) {
    addHtml = `<div class="actions"><button class="primary" data-act="add">Add to the universe</button></div>
    <p>This phrase is not in the universe yet. Adding it places a new star among the concepts below.</p>`;
  }
  panel.innerHTML = `
    <button class="x" aria-label="Close">×</button>
    <h2>“${escapeHtml(query)}”</h2>
    <div class="cat">semantic search · embedded by CLIP in your browser</div>
    ${addHtml}
    ${groupsHtml(app, hits, 'Closest concepts', 'Closest images')}`;
  panel.hidden = false;
  panel.scrollTop = 0;
  wireRows(app, panel);
  panel.querySelector('[data-act=add]')?.addEventListener('click', () => app.addConcept(query, vec));
}
