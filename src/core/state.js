// A small event bus, the shared app state, and a few maths helpers used everywhere.

// event name -> list of functions to call when that event is emitted
const listeners = new Map();

export const bus = {
  /** Call `callback` every time `eventName` is emitted. */
  on(eventName, callback) {
    if (!listeners.has(eventName)) listeners.set(eventName, []);
    listeners.get(eventName).push(callback);
  },
  /** Tell everyone who listens for `eventName`, in the order they signed up. */
  emit(eventName, payload) {
    const callbacks = listeners.get(eventName) ?? [];
    for (const callback of callbacks) callback(payload);
  },
};

export const state = {
  mode: 'explore',     // llm (the LLM Lab) | explore | fusion | layers | lens (the concept map)
  layout: 'umap',      // umap | pca
  selected: -1,
  hovered: -1,
  photos: [],          // [{ i, s }] stored photos that match the selected word (at most three, often fewer)
  neighbours: [],      // [{ i, s }] true 512-d neighbours of the selection
  category: -1,        // legend filter
  honesty: false,
  time: 0,
};

/** Easing for animations, t from 0 to 1: slow start, fast middle, slow end. */
export function easeInOut(t) {
  if (t < 0.5) return 4 * t * t * t;
  return 1 - Math.pow(-2 * t + 2, 3) / 2;
}

/** Easing for animations, t from 0 to 1: fast start, slow end. */
export function easeOut(t) {
  return 1 - Math.pow(1 - t, 3);
}

/** Keep a number between 0 and 1. */
export function clamp01(x) {
  return Math.min(1, Math.max(0, x));
}

/** 0 below `edge0`, 1 above `edge1`, and a smooth S-shaped ramp in between (same as GLSL smoothstep). */
export function smoothstep(edge0, edge1, x) {
  const t = clamp01((x - edge0) / (edge1 - edge0));
  return t * t * (3 - 2 * t);
}

// The five characters that have a special meaning in HTML, and what to write instead.
const HTML_ESCAPES = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };

/** Make any text safe to put inside HTML (labels typed by the user go through this). */
export function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (character) => HTML_ESCAPES[character]);
}
