// Promise wrapper around the embedding worker. Returned vectors are already
// moved into the stored space (modality mean removed, unit length).
// Written with AI assistance (Claude Code).

import { centre } from '../data/embeddings.js';

export class EmbedClient {
  constructor(universe, onStatus = () => {}) {
    this.u = universe;
    this.onStatus = onStatus;
    this.worker = null;
    this.pending = new Map();
    this.nextId = 1;
    this.ready = { text: false, vision: false };
    this.cache = new Map();
  }

  _start() {
    if (this.worker) return;
    this.worker = new Worker(new URL('./embedWorker.js', import.meta.url), { type: 'module' });
    this.worker.onmessage = ({ data }) => {
      if (data.type === 'progress') {
        this.onStatus({ state: 'loading', part: data.part, fraction: data.total ? data.loaded / data.total : 0, bytes: data.total });
        return;
      }
      const p = this.pending.get(data.id);
      if (!p) return;
      this.pending.delete(data.id);
      if (data.ok) p.resolve(data.vec); else p.reject(new Error(data.error));
    };
    this.worker.onerror = (e) => {
      for (const p of this.pending.values()) p.reject(new Error(e.message || 'The AI model could not be started'));
      this.pending.clear();
      this.onStatus({ state: 'error', message: e.message });
    };
    const lite = new URLSearchParams(location.search).has('lite');
    this._call({ type: 'config', model: this.u.meta.browserModel, dtype: lite ? 'q8' : 'fp16' });
  }

  _call(msg, transfer = []) {
    this._start();
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...msg, id }, transfer);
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
