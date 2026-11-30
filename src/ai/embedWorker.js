// Runs CLIP in the browser, off the main thread, with transformers.js (ONNX Runtime Web).
// The text and vision towers are separate downloads and each is loaded only when first needed.
//
// Import maps do not apply inside workers, so the library is imported by full URL.
// Written with AI assistance (Claude Code).

import {
  AutoTokenizer, AutoProcessor, CLIPTextModelWithProjection, CLIPVisionModelWithProjection, RawImage,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

let MODEL = 'Xenova/clip-vit-base-patch32';
// Half-precision weights reproduce the offline PyTorch vectors (cosine 1.000 for text, 0.99 for
// images). The 8-bit weights are half the download but only reach about 0.93 in the browser,
// so they are offered as an opt-in "lite" mode (?lite in the URL) rather than the default.
let DTYPE = 'fp16';
const DEVICE = 'wasm';
let text = null;      // Promise<{ tokenizer, model }>
let vision = null;    // Promise<{ processor, model }>

function progress(part) {
  const files = new Map();
  return (p) => {
    if (p.status !== 'progress' || !p.total) return;
    files.set(p.file, [p.loaded, p.total]);
    let loaded = 0, total = 0;
    for (const [l, t] of files.values()) { loaded += l; total += t; }
    self.postMessage({ type: 'progress', part, loaded, total });
  };
}

function loadText() {
  text ??= (async () => {
    const progress_callback = progress('text');
    const tokenizer = await AutoTokenizer.from_pretrained(MODEL, { progress_callback });
    const model = await CLIPTextModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE, device: DEVICE, progress_callback });
    return { tokenizer, model };
  })();
  return text;
}

function loadVision() {
  vision ??= (async () => {
    const progress_callback = progress('vision');
    const processor = await AutoProcessor.from_pretrained(MODEL, { progress_callback });
    const model = await CLIPVisionModelWithProjection.from_pretrained(MODEL, { dtype: DTYPE, device: DEVICE, progress_callback });
    return { processor, model };
  })();
  return vision;
}

function unit(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  s = Math.sqrt(s) || 1;
  const out = new Float32Array(v.length);
  for (let i = 0; i < v.length; i++) out[i] = v[i] / s;
  return out;
}

// Same recipe as pipeline/common.py clip_text(): embed every template, L2-normalise each,
// average, L2-normalise again.
async function embedText(query, templates) {
  const { tokenizer, model } = await loadText();
  const inputs = tokenizer(templates.map((t) => t.replace('{}', query)), { padding: true, truncation: true });
  const { text_embeds } = await model(inputs);
  const [n, d] = text_embeds.dims;
  const acc = new Float32Array(d);
  for (let r = 0; r < n; r++) {
    const row = unit(text_embeds.data.subarray(r * d, (r + 1) * d));
    for (let i = 0; i < d; i++) acc[i] += row[i];
  }
  return unit(acc);
}

async function embedImage(blob) {
  const { processor, model } = await loadVision();
  const image = await RawImage.fromBlob(blob);
  const { image_embeds } = await model(await processor(image));
  return unit(image_embeds.data);
}

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  try {
    if (type === 'config') { MODEL = data.model; DTYPE = data.dtype ?? DTYPE; self.postMessage({ id, ok: true }); return; }
    if (type === 'warm') { await loadText(); self.postMessage({ id, ok: true }); return; }
    const vec = type === 'text' ? await embedText(data.query, data.templates) : await embedImage(data.blob);
    self.postMessage({ id, ok: true, vec }, [vec.buffer]);
  } catch (err) {
    self.postMessage({ id, ok: false, error: String(err?.message ?? err) });
  }
};
