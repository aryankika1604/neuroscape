// Browser test for the concept map (the CLIP universe), driven with real mouse and keyboard events in headless Chrome.
//   1. cd pipeline && uv run python llm_server.py          (serves the site on port 8000)
//   2. cd tools/tests && npm install && node e2e.mjs
// Set BASE to test another address and CHROME to use another browser binary.
// Written with AI assistance (Claude Code).
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const shots = new URL('./shots/', import.meta.url).pathname;
fs.mkdirSync(shots, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1440,900', '--hide-scrollbars'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});
const page = await browser.newPage();
const logs = [];
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') logs.push(`[${m.type()}] ${m.text()}`); });
page.on('pageerror', (e) => logs.push(`[pageerror] ${e.message}`));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const ev = (fn, ...a) => page.evaluate(fn, ...a);
const results = {};
const check = (name, ok, detail = '') => { results[name] = ok ? 'PASS' : `FAIL ${detail}`; };
// Fusion, Lens and the Tour live in the "More" menu
const more = async (selector) => { await page.click('#btn-more'); await sleep(150); await page.click(selector); };

// ---- 1. intro plays and ends in the UMAP layout
await page.goto(`${BASE}/index.html?mode=explore`, { waitUntil: 'load' });       // the app opens on the LLM Lab; this link opens the map
await sleep(1200);
await page.screenshot({ path: `${shots}e2e-intro.png` });
const midMix = await ev(() => neuroscape.u.mix);
await sleep(4200);
const endMix = await ev(() => neuroscape.u.mix);
check('intro morph', midMix > 0 && midMix < 1 && endMix === 1, `${midMix} -> ${endMix}`);
const tab = await ev(() => ({ mode: document.querySelector('#tabs .active').textContent, lab: document.body.classList.contains('lab'), search: getComputedStyle(document.getElementById('search')).display, tools: getComputedStyle(document.getElementById('modes')).display,
  toolbar: [...document.querySelectorAll('#modes [data-mode]')].map((b) => b.textContent).join(), more: [...document.querySelectorAll('#more button')].map((b) => b.textContent).join() }));
check('a link to the map opens the "Concept map" tab; Fusion and Lens are under More', tab.mode === 'Concept map' && !tab.lab && tab.search !== 'none' && tab.tools !== 'none' && tab.toolbar === 'Explore,Layers' && tab.more === 'Space view,Your text,Fusion,Lens,Tour', JSON.stringify(tab));

// ---- 2. real click selects the star under the cursor; dblclick travels
const target = await ev(() => {
  const a = neuroscape, i = a.u.find('volcano');
  const v = a.u.position(i).project(a.camera);
  return { i, x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight };
});
await page.mouse.move(target.x, target.y);
await sleep(200);
const hovered = await ev(() => neuroscape.shared.uHoverId.value);
await page.mouse.click(target.x, target.y);
await sleep(300);
const sel = await ev(() => ({ i: neuroscape.u.labels[neuroscape.shared && neuroscape.planets.selected] }));
check('hover', hovered >= 0, hovered);
check('click selects', sel.i !== undefined, JSON.stringify(sel));
const camBefore = await ev(() => neuroscape.camera.position.toArray());
await page.mouse.click(target.x, target.y, { clickCount: 2 });
await sleep(3500);
const camAfter = await ev(() => neuroscape.camera.position.toArray());
const dist = await ev(() => neuroscape.camera.position.distanceTo(neuroscape.u.position(neuroscape.planets.selected)));
check('double-click travels', Math.hypot(...camAfter.map((v, k) => v - camBefore[k])) > 20 && dist < 60, `dist ${dist.toFixed(1)}`);
await page.screenshot({ path: `${shots}e2e-selected.png` });

// ---- 3. panel neighbour click, Esc clears
await page.click('#panel .nb');
await sleep(2600);
const sel2 = await ev(() => neuroscape.u.labels[neuroscape.planets.selected]);
check('panel neighbour click', sel2 && sel2 !== sel.i, `${sel.i} -> ${sel2}`);
await page.keyboard.press('Escape');
await sleep(200);
check('escape clears', await ev(() => neuroscape.planets.selected === -1 && document.getElementById('panel').hidden));

// ---- 4. fly mode with the keyboard
await page.keyboard.press('f');
const p0 = await ev(() => neuroscape.camera.position.toArray());
await page.keyboard.down('KeyW'); await sleep(900); await page.keyboard.up('KeyW');
await sleep(300);
const p1 = await ev(() => neuroscape.camera.position.toArray());
check('fly W moves camera', Math.hypot(...p1.map((v, k) => v - p0[k])) > 10, Math.hypot(...p1.map((v, k) => v - p0[k])).toFixed(1));
await page.screenshot({ path: `${shots}e2e-fly.png` });
await page.keyboard.press('f');
await page.keyboard.press('r');
await sleep(2600);

// ---- 5. layout morph, layers scrub, lens, honesty via the real buttons
await page.click('[data-layout=pca]');
await sleep(700);
const morphing = await ev(() => neuroscape.u.animating);
await sleep(2200);
check('PCA morph', morphing && await ev(() => !neuroscape.u.animating && neuroscape.u.target === neuroscape.u.layouts.pca));
await page.click('[data-layout=umap]'); await sleep(2500);
await page.click('[data-mode=layers]'); await sleep(1900);
await ev(() => { const r = document.getElementById('lrange'); r.value = 2.5; r.dispatchEvent(new Event('input', { bubbles: true })); });
await sleep(400);
check('layer scrub', await ev(() => Math.abs(neuroscape.layer - 2.5) < 1e-6 && Math.abs(neuroscape.u.mix - 0.5) < 1e-6 && neuroscape.shared.uImageFade.value < 0.2));
await page.click('#lplay'); await sleep(1500);
check('layer play', await ev(() => neuroscape.layerPlaying && neuroscape.layer > 1));
await page.screenshot({ path: `${shots}e2e-layers.png` });
await more('[data-mode=lens]'); await sleep(300);
await page.click('#lapply'); await page.waitForFunction(() => !!neuroscape.lens, { timeout: 120000 }); await sleep(3200);
check('lens applied', await ev(() => !!neuroscape.lens && neuroscape.u.target === neuroscape.u.layouts.lens));
await page.screenshot({ path: `${shots}e2e-lens.png` });
await page.click('[data-mode=explore]'); await sleep(2200);
check('back to layout', await ev(() => neuroscape.u.target === neuroscape.u.layouts.umap));
await page.click('#btn-honesty'); await sleep(900);
check('honesty', await ev(() => neuroscape.shared.uHonesty.value > 0.9));
await page.screenshot({ path: `${shots}e2e-honesty.png` });
await page.click('#btn-honesty');

// ---- 6. fusion: click two stars, slider, ride
await more('[data-mode=fusion]'); await sleep(2500);
const fz = await ev(() => ({ a: neuroscape.u.labels[neuroscape.fusion.A], b: neuroscape.u.labels[neuroscape.fusion.B], n: neuroscape.fusion.results.length }));
check('fusion default', fz.a === 'doctor' && fz.b === 'robot' && fz.n > 0, JSON.stringify(fz));
const ends = await ev(() => {
  const f = neuroscape.fusion, u = neuroscape.u, out = {};
  neuroscape.setFusionAlpha(0); out.d0 = f.probe.position.distanceTo(u.position(f.A));
  neuroscape.setFusionAlpha(1); out.d1 = f.probe.position.distanceTo(u.position(f.B));
  neuroscape.setFusionAlpha(0.5);
  out.len = f.curve.getLength(); out.chord = u.position(f.A).distanceTo(u.position(f.B));
  return out;
});
check('fusion endpoints land on A and B', ends.d0 < 0.5 && ends.d1 < 0.5, JSON.stringify(ends));
check('fusion path bends', ends.len > ends.chord * 1.02, `len ${ends.len.toFixed(1)} chord ${ends.chord.toFixed(1)}`);
await sleep(1500);
await page.screenshot({ path: `${shots}e2e-fusion.png` });
await page.click('#fplay'); await sleep(4000);
check('fusion ride', await ev(() => neuroscape.fusionPlaying && neuroscape.fusion.alpha > 0.2 && neuroscape.rig.follow !== null));
await page.screenshot({ path: `${shots}e2e-ride.png` });
await page.click('#fplay'); await sleep(300);
await page.click('[data-mode=explore]');

// ---- 7. search box: typed suggestion, then semantic search + add, then reload persistence
await page.click('#q');
await page.keyboard.type('volc');
await sleep(300);
const sug = await ev(() => [...document.querySelectorAll('#suggest .row')].map((r) => r.textContent).slice(0, 3));
check('suggestions', sug.some((s) => s.startsWith('volcano')), JSON.stringify(sug));
await ev(() => { document.getElementById('q').value = ''; });
await page.keyboard.type('a sleepy dragon guarding a library');
await page.keyboard.press('Enter');
await page.waitForFunction(() => neuroscape.searchHits.length > 0, { timeout: 120000 });
await sleep(2800);
await page.screenshot({ path: `${shots}e2e-search.png` });
const before = await ev(() => neuroscape.u.count);
await page.click('#panel [data-act=add]');
await sleep(3000);
const added = await ev(() => ({ count: neuroscape.u.count, label: neuroscape.u.labels[neuroscape.u.count - 1], nb: neuroscape.u.neighbours(neuroscape.u.count - 1).slice(0, 4).map((n) => neuroscape.u.labels[n.i]) }));
check('add concept', added.count === before + 1 && added.label.includes('dragon'), JSON.stringify(added));
await page.screenshot({ path: `${shots}e2e-added.png` });
await page.reload({ waitUntil: 'load' });
await sleep(2500);
const restored = await ev(() => neuroscape.u.find('a sleepy dragon guarding a library'));
check('addition survives reload', restored >= 0, restored);

// ---- 7b. similarity code agrees with the pipeline's stored neighbours
const knn = await ev(async () => {
  const u = neuroscape.u, k = u.meta.k;
  const nn = new Uint16Array(await (await fetch('data/knn.u16')).arrayBuffer());
  let same = 0, total = 0, first = 0, n = 0;
  for (let i = 0; i < u.baseCount; i += 37) {
    const mine = u.space.topK(u.space.vec(i), k, (j) => j === i || j >= u.baseCount).map((x) => x.i);
    const theirs = new Set(nn.subarray(i * k, (i + 1) * k));
    same += mine.filter((x) => theirs.has(x)).length; total += k; n++;
    if (mine[0] === nn[i * k]) first++;
  }
  return { overlap: same / total, first, n };
});
check('JS neighbours match pipeline knn.u16', knn.overlap > 0.995 && knn.first === knn.n, JSON.stringify(knn));

// ---- 7c. real file input with an image that has no twin in the universe (a UI screenshot).
// The file is a fixed fixture: a screenshot taken during the run differs a little every time,
// and so did the result of this check.
const countBefore = await ev(() => neuroscape.u.count);
const input = await page.$('#file');
await input.uploadFile(new URL('./fixtures/ui-screenshot.png', import.meta.url).pathname);
await page.waitForFunction((c) => neuroscape.u.count > c, { timeout: 180000 }, countBefore);
await sleep(3200);
const up = await ev(() => {
  const u = neuroscape.u, i = u.count - 1, nb = u.neighbours(i);
  const text = nb.filter((x) => !x.image).slice(0, 3);
  const d = text.map((x) => u.position(i).distanceTo(u.position(x.i)));
  // rank of its best-matching concept among all text items by 3D distance (1 = closest star)
  const p = u.position(i), dTop = p.distanceTo(u.position(text[0].i));
  let rank = 1;
  for (let j = 0; j < u.nText; j++) if (j !== text[0].i && p.distanceTo(u.position(j)) < dTop) rank++;
  return { label: u.labels[i], sees: text.map((x) => `${u.labels[x.i]} ${x.s.toFixed(2)}`), images: nb.filter((x) => x.image).length, dist: d.map((x) => +x.toFixed(1)), rank3d: rank, cat: u.categories[u.cats[i]].name };
});
check('off-coverage upload: best-matching concept is among its 10 closest stars', up.rank3d <= 10, JSON.stringify(up));
console.log('upload:', JSON.stringify(up));
await page.screenshot({ path: `${shots}e2e-upload.png` });

// ---- 7d. fusion text box with a phrase that is not in the universe
await more('[data-mode=fusion]'); await sleep(600);
await ev(() => { const a = document.getElementById('fa'); a.value = 'a haunted lighthouse'; a.dispatchEvent(new Event('change', { bubbles: true })); });
await page.waitForFunction(() => neuroscape.u.labels[neuroscape.fusion.A] === 'a haunted lighthouse', { timeout: 60000 });
const fres = await ev(() => neuroscape.fusion.results.map((r) => neuroscape.u.labels[r.i]));
check('fusion with a new phrase', fres.length > 0, JSON.stringify(fres));
console.log('fusion haunted lighthouse + robot:', fres.join(', '));
await page.click('[data-mode=explore]');

// ---- 7e. lite mode downloads the 8-bit weights
{
  const p2 = await browser.newPage();
  const urls = [];
  p2.on('request', (r) => { if (r.url().includes('.onnx')) urls.push(r.url().split('/').pop()); });
  await p2.goto(`${BASE}/index.html?nointro=1&lite=1`, { waitUntil: 'load' });
  await sleep(1500);
  const hits = await p2.evaluate(async () => (await neuroscape.semanticSearch('a red sports car')).slice(0, 3).map((h) => neuroscape.u.labels[h.i]));
  check('lite mode', urls.some((u) => u.includes('quantized')) && hits.length === 3, JSON.stringify({ urls, hits }));
  await p2.close();
}

// ---- 8. tour runs through without errors (shortened by speeding timers is not possible; sample 20 s)
await more('#btn-tour');
await sleep(20000);
check('tour running', await ev(() => !document.getElementById('caption').hidden));
await page.screenshot({ path: `${shots}e2e-tour.png` });
await page.keyboard.press('Escape');

const fps = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 2000) res(n / 2); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
console.log(JSON.stringify(results, null, 1));
console.log('fps at dpr 2:', fps);
console.log(logs.slice(0, 20).join('\n') || '(no console errors or warnings)');
await browser.close();

if (Object.values(results).some((r) => r !== 'PASS')) process.exitCode = 1;
