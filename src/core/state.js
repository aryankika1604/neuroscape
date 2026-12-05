// Tiny event bus + shared app state. Written with AI assistance (Claude Code).

const listeners = new Map();

export const bus = {
  on(evt, fn) {
    if (!listeners.has(evt)) listeners.set(evt, []);
    listeners.get(evt).push(fn);
  },
  emit(evt, payload) {
    for (const fn of listeners.get(evt) ?? []) fn(payload);
  },
};

export const state = {
  mode: 'explore',     // llm (the LLM Lab) | explore | fusion | layers | lens (the concept map)
  layout: 'umap',      // umap | pca
  selected: -1,
  hovered: -1,
  neighbours: [],      // [{ i, s }] true 512-d neighbours of the selection
  category: -1,        // legend filter
  honesty: false,
  time: 0,
};

export const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
export const easeOut = (t) => 1 - Math.pow(1 - t, 3);
export const clamp01 = (x) => Math.min(1, Math.max(0, x));
export const smoothstep = (a, b, x) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
