// Search box: instant label matches, plus "ask the AI" semantic search that embeds
// whatever was typed with CLIP running in the browser.
// Written with AI assistance (Claude Code).

import { escapeHtml as esc } from '../core/state.js';
import { isImageKind } from '../scene/universe.js';
import { toast } from './chrome.js';

export function initSearch(app) {
  const input = document.getElementById('q');
  const box = document.getElementById('suggest');
  const u = app.u;
  let rows = [];      // [{ type: 'item', i } | { type: 'ai', query }]
  let active = -1;

  function matches(query) {
    const q = query.toLowerCase();
    const starts = [], contains = [];
    for (let i = 0; i < u.count && starts.length < 8; i++) {
      if (isImageKind(u.kind[i])) continue;
      const l = u.labels[i].toLowerCase();
      if (l.startsWith(q)) starts.push(i);
      else if (contains.length < 8 && l.includes(q)) contains.push(i);
    }
    starts.sort((a, b) => u.labels[a].length - u.labels[b].length);
    return [...starts, ...contains].slice(0, 7);
  }

  function render() {
    const query = input.value.trim();
    if (!query) { box.hidden = true; rows = []; return; }
    rows = matches(query).map((i) => ({ type: 'item', i }));
    rows.push({ type: 'ai', query });
    active = rows.length > 1 && u.labels[rows[0].i].toLowerCase() === query.toLowerCase() ? 0 : -1;
    box.innerHTML = rows.map((r, n) => {
      if (r.type === 'ai') return `<div class="row ai" data-n="${n}">✦ Ask the AI where “${esc(r.query)}” belongs<small>Enter</small></div>`;
      const cat = u.categories[u.cats[r.i]];
      return `<div class="row${n === active ? ' on' : ''}" data-n="${n}"><span class="dot" style="color:${cat.color}"></span>${esc(u.labels[r.i])}<small>${esc(cat.name)}</small></div>`;
    }).join('');
    box.hidden = false;
    box.querySelectorAll('.row').forEach((el) => el.addEventListener('mousedown', (e) => { e.preventDefault(); choose(Number(el.dataset.n)); }));
  }

  function highlight() {
    box.querySelectorAll('.row').forEach((el, n) => el.classList.toggle('on', n === active));
  }

  async function choose(n) {
    const r = rows[n] ?? rows[rows.length - 1];
    if (!r) return;
    box.hidden = true;
    input.blur();
    if (r.type === 'item') { app.select(r.i, { travel: true }); return; }
    try {
      await app.semanticSearch(r.query);
    } catch (err) {
      toast(`The AI model could not run: ${err.message}`);
    }
  }

  input.addEventListener('input', render);
  input.addEventListener('focus', render);
  input.addEventListener('blur', () => setTimeout(() => { box.hidden = true; }, 120));
  input.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown') { active = Math.min(rows.length - 1, active + 1); highlight(); e.preventDefault(); }
    else if (e.key === 'ArrowUp') { active = Math.max(-1, active - 1); highlight(); e.preventDefault(); }
    else if (e.key === 'Enter') { choose(active >= 0 ? active : rows.length - 1); e.preventDefault(); }
    else if (e.key === 'Escape') { input.blur(); }
    e.stopPropagation();
  });
}
