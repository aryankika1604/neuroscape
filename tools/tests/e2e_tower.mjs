// Browser test for the LLM Lab's tower view, driven with real mouse, wheel and keyboard
// events in headless Chrome.
//   1. cd pipeline && uv run python llm_server.py          (serves the site on port 8000)
//   2. cd tools/tests && npm install && node e2e_tower.mjs
// Set BASE to test another address and CHROME to use another browser binary.
// Written with AI assistance (Claude Code).
import fs from 'node:fs';
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const shots = new URL('./shots/', import.meta.url).pathname;
fs.mkdirSync(shots, { recursive: true });
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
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
const check = (name, ok, detail = '') => { results[name] = ok ? 'PASS' : `FAIL ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`; };
const floorNow = () => ev(() => neuroscape.lab.tower.floor);
// screen position of the sphere of token `i` on floor `l`
const screenOf = (i, l) => ev((i, l) => {
  const v = neuroscape.lab.tower.scene.position(i, l).project(neuroscape.camera);
  return { x: (v.x * 0.5 + 0.5) * innerWidth, y: (-v.y * 0.5 + 0.5) * innerHeight };
}, i, l);

await page.goto(`${BASE}/index.html?nointro=1`, { waitUntil: 'load' });
await sleep(2000);
await page.click('[data-mode=llm]');
await page.waitForFunction(() => neuroscape.lab.trace, { timeout: 20000 });
await sleep(2600);

// ------------------------------------------------------------ structure
const st = await ev(() => {
  const lab = neuroscape.lab, t = lab.tower, sc = t.scene, tr = lab.trace, s = tr.sentence(0), T = s.tokens.length;
  const P = (i, l) => sc.position(i, l);
  let dyBad = 0, zBad = 0, xBad = 0;
  for (let i = 0; i < T; i++) for (let l = 1; l <= tr.L; l++) {
    const a = P(i, l), b = P(i, l - 1);
    if (Math.abs(a.y - b.y - 7) > 1e-6) dyBad++;
    if (a.z !== P(0, 0).z) zBad++;
    if (a.x !== b.x) xBad++;
  }
  const gap = (p) => sc.tokX[p + 1] - sc.tokX[p] - (sc.tokW[p] + sc.tokW[p + 1]) / 2;
  const b = sc.bounds(), cam = neuroscape.camera;
  const corners = [[b.min.x, b.min.y], [b.max.x, b.max.y], [b.min.x, b.max.y], [b.max.x, b.min.y]].map(([x, y]) => {
    const v = cam.position.clone().set(x, y, 0).project(cam); return [(v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight];
  });
  return {
    kind: lab.kind, visible: sc.group.visible, spaceHidden: !lab.scene.group.visible && document.getElementById('labside').hidden,
    floors: sc.floors.count, spheres: sc.spheres.count, columns: sc.columns.count, T, L: tr.L, picks: sc.space.count,
    dyBad, zBad, xBad, increasing: Array.from({ length: T - 1 }, (_, p) => sc.tokX[p + 1] > sc.tokX[p]).every(Boolean),
    tokens: s.tokens, pieceGap: gap(1), wordGap: gap(2), selected: tr.tokens[sc.selected].text, pose: t.pose,
    onScreen: corners.every(([x, y]) => x > 50 && x < innerWidth - 10 && y > 55 && y < innerHeight - 150), corners,
  };
});
check('the lab opens on the tower, not the space view', st.kind === 'tower' && st.visible && st.spaceHidden && st.pose === 'overview', st);
check('29 floors, one sphere per token per floor, one column between floors', st.L === 28 && st.floors === 29 && st.spheres === st.T * 29 && st.columns === st.T * 28 && st.picks === st.spheres, st);
check('position is structural: y = floor, x = place in the sentence, z = sentence', st.dyBad === 0 && st.zBad === 0 && st.xBad === 0 && st.increasing, st);
check('pieces of one word sit together (fish|erman), separate words do not', st.tokens[1] === ' fish' && st.tokens[2] === 'erman' && Math.abs(st.pieceGap) < 1e-5 && st.wordGap > 2, st);
check('overview shows the whole tower clear of the controls', st.onScreen, st.corners);
check('default selection is the last token', st.selected === ' bank', st.selected);
await page.screenshot({ path: `${shots}e2e-tower-overview.png` });

// ---- the sentence along the bottom
const words = await ev(() => {
  const els = [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none' && !e.classList.contains('here'));
  const xs = els.map((e) => e.getBoundingClientRect().x);
  return { text: els.map((e) => e.textContent), xs, sel: els.filter((e) => e.classList.contains('sel')).map((e) => e.textContent) };
});
check('the sentence is written along the bottom with the real tokens, in reading order',
  words.text.join(' ') === 'The fish erman sat on the river bank' && words.xs.every((x, k) => k === 0 || x > words.xs[k - 1]) && words.sel.join() === 'bank', words);

// ------------------------------------------------------------ picking: (token, layer)
// from the overview, where neighbouring floors are only a few pixels apart
const far = await screenOf(3, 20);
await page.mouse.move(far.x, far.y); await sleep(250);
const hov = await ev(() => neuroscape.lab.tower.scene.hovered);
await page.mouse.click(far.x, far.y); await sleep(1700);
const picked1 = await ev(() => ({ sel: neuroscape.lab.tower.scene.selected, floor: neuroscape.lab.tower.floor, pose: neuroscape.lab.tower.pose }));
check('picking from the overview returns the right (token, layer)', hov && hov.token === 3 && hov.layer === 20 && picked1.sel === 3 && picked1.floor === 20 && picked1.pose === 'floor', { hov, picked1 });
// and close up
const near = await screenOf(5, 22);
await page.mouse.click(near.x, near.y); await sleep(900);
const picked2 = await ev(() => ({ sel: neuroscape.lab.tower.scene.selected, floor: neuroscape.lab.tower.floor }));
check('picking close up returns the right (token, layer)', picked2.sel === 5 && picked2.floor === 22, picked2);
const miss = await ev(() => neuroscape.lab.tower.pick(innerWidth - 40, 200));
check('picking empty space returns nothing', miss === null, miss);

// ------------------------------------------------------------ ruler
const ruler = await ev(() => ({ n: document.querySelectorAll('#ruler [data-f]').length, now: document.querySelector('#ruler .now')?.dataset.f, top: document.querySelector('#ruler [data-f]').dataset.f }));
check('ruler: floors 0 to 28 with the current one marked', ruler.n === 29 && ruler.now === '22' && ruler.top === '28', ruler);
await page.click('#ruler [data-f="7"]');
const mid = []; for (let k = 0; k < 6; k++) { await sleep(60); mid.push(await ev(() => neuroscape.lab.tower.scene.floor)); }
await sleep(1600);
const afterRuler = await ev(() => ({ floor: neuroscape.lab.tower.floor, shown: neuroscape.lab.tower.scene.floor, now: document.querySelector('#ruler .now')?.dataset.f, text: document.getElementById('tw-floor').textContent,
  camY: neuroscape.rig.controls.target.y, cam: neuroscape.lab.tower.camFloor }));
check('clicking the ruler travels to that floor with easing (not a jump)', afterRuler.floor === 7 && Math.abs(afterRuler.shown - 7) < 0.01 && afterRuler.now === '7' && afterRuler.text === 'Floor 7 of 28'
  && mid.some((f) => f > 7.2 && f < 21.8) && Math.abs(afterRuler.cam - 7) < 0.01, { afterRuler, mid });

// ------------------------------------------------------------ keys
await page.focus('#scene');
const y0 = await ev(() => [neuroscape.camera.position.y, neuroscape.rig.controls.target.y]);
await page.keyboard.press('ArrowUp'); await sleep(900);
const y1 = await ev(() => [neuroscape.camera.position.y, neuroscape.rig.controls.target.y]);
check('arrow up moves one floor; camera and orbit centre rise by one floor height', await floorNow() === 8 && Math.abs(y1[0] - y0[0] - 7) < 0.05 && Math.abs(y1[1] - y0[1] - 7) < 0.05, { y0, y1 });
await page.keyboard.press('ArrowDown'); await page.keyboard.press('ArrowDown'); await sleep(900);
check('arrow down moves down', await floorNow() === 6);
await page.keyboard.press('ArrowLeft'); await sleep(100);
check('arrow left selects the previous token', await ev(() => neuroscape.lab.tower.scene.selected === 4));

// ------------------------------------------------------------ wheel
await page.mouse.move(760, 330);
for (let k = 0; k < 14; k++) { await page.mouse.wheel({ deltaY: -7 }); await sleep(16); }      // one trackpad swipe, with inertia
await sleep(700);
const swipe = await floorNow();
await page.mouse.wheel({ deltaY: -120 }); await sleep(120); await page.mouse.wheel({ deltaY: -120 }); await sleep(700);   // two mouse-wheel notches
const notches = await floorNow();
await page.mouse.wheel({ deltaY: 120 }); await sleep(700);
check('scroll: one trackpad swipe = one floor, one wheel notch = one floor', swipe === 7 && notches === 9 && await floorNow() === 8, { swipe, notches });
const d0 = await ev(() => neuroscape.camera.position.distanceTo(neuroscape.rig.controls.target));
await page.keyboard.down('Control'); await page.mouse.wheel({ deltaY: 240 }); await page.keyboard.up('Control'); await sleep(700);
const d1 = await ev(() => neuroscape.camera.position.distanceTo(neuroscape.rig.controls.target));
check('Ctrl + scroll zooms instead of changing floor', await floorNow() === 8 && Math.abs(d1 - d0) > 2, { d0, d1 });

// ------------------------------------------------------------ orbit
const az = () => ev(() => { const c = neuroscape.camera.position, t = neuroscape.rig.controls.target; return Math.atan2(c.x - t.x, c.z - t.z); });
const a0 = await az();
await page.mouse.move(980, 300); await page.mouse.down(); await page.mouse.move(1100, 300, { steps: 8 }); await page.mouse.up(); await sleep(600);
const a1 = await az();
await page.keyboard.press('ArrowUp'); await sleep(900);
const a2 = await az();
check('drag still orbits, and the chosen angle is kept when changing floor', Math.abs(a1 - a0) > 0.1 && Math.abs(a2 - a1) < 0.02 && await floorNow() === 9, { a0, a1, a2 });
await page.screenshot({ path: `${shots}e2e-tower-floor.png` });

// ------------------------------------------------------------ whole tower, play
await page.click('#tw-whole'); await sleep(1700);
check('"Whole tower" returns to the overview', await ev(() => neuroscape.lab.tower.pose === 'overview'));
await ev(() => neuroscape.lab.tower.setFloor(0, { animate: false })); await sleep(400);
await page.click('#tw-play'); await sleep(3200);
const riding = await ev(() => ({ playing: neuroscape.lab.tower.playing, floor: neuroscape.lab.tower.scene.floor, cam: neuroscape.lab.tower.camFloor, label: document.getElementById('tw-play').textContent }));
check('Play rides upwards from floor 0', riding.playing && riding.floor > 1.5 && riding.floor < 8 && Math.abs(riding.cam - riding.floor) < 1 && riding.label === 'Pause', riding);
await ev(() => { neuroscape.lab.tower.playRate = 14; }); await sleep(3000);
const top = await ev(() => ({ playing: neuroscape.lab.tower.playing, floor: neuroscape.lab.tower.floor, now: document.querySelector('#ruler .now')?.dataset.f }));
check('the ride ends on the top floor', !top.playing && top.floor === 28 && top.now === '28', top);

// ------------------------------------------------------------ the old view stays reachable
await page.click('#tw-space'); await sleep(2200);
const space = await ev(() => ({ kind: neuroscape.lab.kind, tower: neuroscape.lab.tower.scene.group.visible, tokens: neuroscape.lab.scene.group.visible, side: !document.getElementById('labside').hidden, ruler: document.getElementById('ruler').hidden,
  words: [...document.querySelectorAll('#labels div.twr-word')].filter((e) => e.style.display !== 'none').length }));
check('"Space view" shows the earlier projection view', space.kind === 'space' && !space.tower && space.tokens && space.side && space.ruler && space.words === 0, space);
await page.click('#lab-tower'); await sleep(2000);
check('"Tower view" comes back', await ev(() => neuroscape.lab.kind === 'tower' && neuroscape.lab.tower.scene.group.visible && document.getElementById('labside').hidden));

const fps = await ev(() => new Promise((res) => { let n = 0; const t0 = performance.now(); const f = () => { n++; if (performance.now() - t0 > 2000) res(n / 2); else requestAnimationFrame(f); }; requestAnimationFrame(f); }));
check('60 fps on the whole tower at dpr 2', fps > 55, fps);

// ------------------------------------------------------------ deep links
await page.goto(`${BASE}/index.html?nointro=1&mode=llm&trace=capital&floor=24&token=3`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'capital', { timeout: 20000 });
await sleep(1800);
const link = await ev(() => ({ kind: neuroscape.lab.kind, floor: neuroscape.lab.tower.floor, sel: neuroscape.lab.tower.scene.selected, pose: neuroscape.lab.tower.pose }));
check('deep link ?floor= opens the tower on that floor', link.kind === 'tower' && link.floor === 24 && link.sel === 3 && link.pose === 'floor', link);
await page.goto(`${BASE}/index.html?nointro=1&mode=llm&view=space&trace=capital&layer=24`, { waitUntil: 'load' });
await page.waitForFunction(() => window.neuroscape?.lab?.exampleId === 'capital', { timeout: 20000 });
await sleep(1500);
const link2 = await ev(() => ({ kind: neuroscape.lab.kind, layer: neuroscape.lab.layer }));
check('deep link ?view=space&layer= still opens the space view', link2.kind === 'space' && Math.abs(link2.layer - 24) < 0.05, link2);

console.log(JSON.stringify(results, null, 1));
console.log('fps on the tower at dpr 2:', fps);
console.log(logs.slice(0, 20).join('\n') || '(no console errors or warnings)');
await browser.close();

if (Object.values(results).some((r) => r !== 'PASS')) process.exitCode = 1;
