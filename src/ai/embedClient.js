// The page's side of the embedding worker (embedWorker.js runs the CLIP model off the main
// thread). Every request sent to the worker gets a number, and the answer comes back with
// the same number: that is how each promise finds its own answer. Returned vectors are
// already moved into the stored space (modality mean removed, unit length).

import { centre } from '../data/embeddings.js';

const START_ERROR = 'The AI model could not be started';

/** Used when nobody wants to hear about the model's status. */
function ignoreStatus() {}

export class EmbedClient {
  /** `universe` gives the name of the model, the templates and the stored averages; `onStatus` is told about loading. */
  constructor(universe, onStatus = ignoreStatus) {
    this.u = universe;
    this.onStatus = onStatus;                     // called with { state: 'loading' | 'ready' | 'error', ... }
    this.worker = null;                           // created on first use, so the model is only downloaded if needed
    this.pending = new Map();                     // request number -> { resolve, reject } of its promise
    this.nextId = 1;
    this.ready = { text: false, vision: false };  // which half of the model has answered at least once
    this.cache = new Map();                       // phrase -> vector, so a phrase is only embedded once
  }

  /** Create the worker (once) and tell it which model to use. */
  _start() {
    if (this.worker) return;
    this.worker = new Worker(new URL('./embedWorker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = (event) => this._onMessage(event.data);
    this.worker.onerror = (event) => this._onError(event);
    // ?lite in the address asks for the smaller 8-bit weights
    const lite = new URLSearchParams(location.search).has('lite');
    this._call({ type: 'config', model: this.u.meta.browserModel, dtype: lite ? 'q8' : 'fp16' });
  }

  /** A message from the worker: either download progress, or the answer to one request. */
  _onMessage(data) {
    if (data.type === 'progress') {
      let fraction = 0;
      if (data.total) fraction = data.loaded / data.total;
      this.onStatus({ state: 'loading', part: data.part, fraction, bytes: data.total });
      return;
    }
    const request = this.pending.get(data.id);
    if (!request) return;
    this.pending.delete(data.id);
    if (data.ok) request.resolve(data.vec);
    else request.reject(new Error(data.error));
  }

  /** The worker itself failed: every request that is still waiting fails with it. */
  _onError(event) {
    for (const request of this.pending.values()) request.reject(new Error(event.message || START_ERROR));
    this.pending.clear();
    this.onStatus({ state: 'error', message: event.message });
  }

  /** Send one request to the worker. Returns a promise for its answer. */
  _call(message, transfer = []) {
    this._start();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  /** Embed a phrase with the text tower (same prompt templates as the offline pipeline). */
  async text(query) {
    const key = query.trim().toLowerCase();
    if (this.cache.has(key)) return this.cache.get(key);
    if (!this.ready.text) this.onStatus({ state: 'loading', part: 'text', fraction: 0 });
    try {
      const raw = await this._call({ type: 'text', query: query.trim(), templates: this.u.meta.templates });
      this.ready.text = true;
      this.onStatus({ state: 'ready' });
      const vec = centre(raw, this.u.means.text);
      this.cache.set(key, vec);
      return vec;
    } catch (err) {
      this.onStatus({ state: 'error', message: err.message });
      throw err;
    }
  }

  /** Embed an image (File or Blob) with the vision tower. The image never leaves the browser. */
  async image(blob) {
    if (!this.ready.vision) this.onStatus({ state: 'loading', part: 'vision', fraction: 0 });
    try {
      const raw = await this._call({ type: 'image', blob });
      this.ready.vision = true;
      this.onStatus({ state: 'ready' });
      return centre(raw, this.u.means.image);
    } catch (err) {
      this.onStatus({ state: 'error', message: err.message });
      throw err;
    }
  }
}
