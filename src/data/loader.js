// Loads the files written by pipeline/build.py. Written with AI assistance (Claude Code).

export const DATA_URL = new URL('../../data/', import.meta.url);

async function get(name, tries = 3) {
  for (let attempt = 1; ; attempt++) {
    try {
      const res = await fetch(new URL(name, DATA_URL));
      if (!res.ok) throw new Error(`Could not load data/${name} (${res.status})`);
      return res;
    } catch (err) {
      if (attempt >= tries) throw err;       // a dropped connection is retried, then reported
      await new Promise((r) => setTimeout(r, 300 * attempt));
    }
  }
}

async function bin(name, Type) {
  return new Type(await (await get(name)).arrayBuffer());
}

export async function loadUniverse(onProgress = () => {}) {
  const res = await fetch(new URL('universe.json', DATA_URL));
  if (!res.ok) throw new Error('Could not load data/universe.json. Run pipeline/build.py first.');
  const meta = await res.json();

  const jobs = {
    emb: bin('embeddings.f32', Float32Array),
    means: bin('means.f32', Float32Array),
    umap: bin('layout_umap.f32', Float32Array),
    pca: bin('layout_pca.f32', Float32Array),
    layers: bin('layers.f32', Float32Array),
    knn: bin('knn.u16', Uint16Array),
    trustUmap: bin('trust_umap.f32', Float32Array),
    trustPca: bin('trust_pca.f32', Float32Array),
    credits: meta.nImage ? get('credits.json').then((r) => r.json()) : Promise.resolve([]),
  };
  const names = Object.keys(jobs);
  let done = 0;
  const out = { meta };
  await Promise.all(names.map(async (k) => {
    out[k] = await jobs[k];
    onProgress(++done / names.length);
  }));

  const { count, dim, nText, nLayers } = meta;
  if (out.emb.length !== count * dim) throw new Error('embeddings.f32 does not match universe.json');
  if (out.layers.length !== nLayers * nText * 3) throw new Error('layers.f32 does not match universe.json');
  return out;
}
