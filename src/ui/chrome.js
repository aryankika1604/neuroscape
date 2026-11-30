// Small pieces of page chrome: toast, legend, model status chip, mode buttons,
// help sheet, drag-and-drop upload and keyboard shortcuts.
// Written with AI assistance (Claude Code).

import { bus, state, escapeHtml as esc } from '../core/state.js';

let toastTimer = 0;
export function toast(message, ms = 3800) {
  const el = document.getElementById('toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, ms);
}

export function initChrome(app, tour) {
  const u = app.u;
  const $ = (id) => document.getElementById(id);

  // ---- legend
  const legend = $('legend');
  legend.innerHTML = '<div class="head">Regions</div>' + u.categories.map((c) =>
    `<button data-c="${c.id}"><span class="dot" style="color:${c.color}"></span>${esc(c.name)}</button>`).join('');
  legend.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => app.setCategory(Number(b.dataset.c))));
  bus.on('category', (c) => legend.querySelectorAll('button').forEach((b) => b.classList.toggle('active', Number(b.dataset.c) === c)));

  // ---- modes, layout, toggles
  const modes = $('modes');
  modes.querySelectorAll('[data-mode]').forEach((b) => b.addEventListener('click', () => app.setMode(b.dataset.mode)));
  modes.querySelectorAll('[data-layout]').forEach((b) => b.addEventListener('click', () => app.setLayout(b.dataset.layout)));
  bus.on('mode', (m) => {
    modes.querySelectorAll('[data-mode]').forEach((b) => b.classList.toggle('active', b.dataset.mode === m));
    const positionsOverridden = m === 'layers' || m === 'llm' || (m === 'lens' && app.lens);
    modes.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('active', !positionsOverridden && b.dataset.layout === state.layout));
    $('hint').textContent = {
      explore: 'Drag to orbit · scroll to zoom · click a star · double-click to travel',
      fusion: 'Click two stars to choose what to blend, then drag the slider or press Ride',
      layers: 'Drag the slider: the same words after each layer of the model',
      lens: 'Type two ideas to define an axis and the universe re-sorts along it',
      llm: 'Scroll or ↑ ↓ to change floor · click a token · drag to orbit · pinch or Ctrl + scroll to zoom',
    }[m];
  });
  bus.on('layout', (l) => modes.querySelectorAll('[data-layout]').forEach((b) => b.classList.toggle('active', b.dataset.layout === l)));
  bus.on('lens', () => bus.emit('mode', state.mode));

  $('btn-honesty').addEventListener('click', () => app.setHonesty(!state.honesty));
  bus.on('honesty', (on) => {
    $('btn-honesty').classList.toggle('active', on);
    if (on) toast('Honesty view: green stars keep their true neighbours in this 3D map, red stars do not.', 5200);
  });
  $('btn-fly').addEventListener('click', () => app.toggleFly());
  app.rig.onModeChange = (m) => {
    $('btn-fly').classList.toggle('active', m === 'fly');
    if (m === 'fly') toast('Fly mode: W A S D to move, Q / E down and up, drag to look, Shift to boost.');
  };
  const resetView = () => { if (state.mode === 'llm') app.lab.resetView(); else { app.clearSelection(); app.rig.reset(); } };
  $('btn-reset').addEventListener('click', resetView);

  // ---- model status
  const chip = $('model-chip');
  bus.on('model', (s) => {
    chip.classList.remove('ready', 'busy');
    if (s.state === 'loading') {
      chip.classList.add('busy');
      const what = s.part === 'vision' ? 'vision model' : 'text model';
      chip.textContent = s.fraction ? `Downloading ${what} ${(s.fraction * 100).toFixed(0)}%` : `Starting ${what}…`;
    } else if (s.state === 'ready') {
      chip.classList.add('ready');
      chip.textContent = 'AI model: running in your browser';
    } else if (s.state === 'error') {
      chip.textContent = 'AI model: unavailable';
    }
  });

  // ---- upload (button, file picker, drag and drop)
  const file = $('file');
  async function addFiles(files) {
    const images = [...files].filter((f) => f.type.startsWith('image/')).slice(0, 4);
    if (!images.length) { toast('That is not an image file.'); return; }
    for (const f of images) {
      try {
        toast('Embedding your image with CLIP in the browser…', 20000);
        await app.addImage(f);
        toast('Placed next to the concepts the model thinks it resembles. It never left your browser.', 5000);
      } catch (err) {
        toast(`Could not add that image: ${err.message}`);
      }
    }
  }
  $('btn-upload').addEventListener('click', () => file.click());
  file.addEventListener('change', () => { addFiles(file.files); file.value = ''; });
  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => { if (e.dataTransfer?.types.includes('Files')) { dragDepth++; $('drop').hidden = false; } });
  window.addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $('drop').hidden = true; });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    $('drop').hidden = true;
    if (e.dataTransfer?.files.length) addFiles(e.dataTransfer.files);
  });

  // ---- help
  const help = $('help');
  const sheet = help.querySelector('.sheet');
  if (app.userItems !== undefined) {
    const clear = document.createElement('p');
    clear.className = 'small';
    clear.innerHTML = 'Concepts and images you add are remembered in this browser only. <button id="btn-clear-user">Forget my additions</button>';
    sheet.appendChild(clear);
    clear.querySelector('button').addEventListener('click', () => app.clearUserItems());
  }
  $('btn-help').addEventListener('click', () => { help.hidden = false; });
  help.addEventListener('click', (e) => { if (e.target === help || e.target.classList.contains('close')) help.hidden = true; });

  // ---- tour
  $('btn-tour').addEventListener('click', () => (tour.running ? tour.stop() : tour.start()));
  bus.on('tour', (running) => { $('btn-tour').classList.toggle('active', running); $('btn-tour').textContent = running ? 'Stop tour' : 'Tour'; });

  // ---- keyboard
  window.addEventListener('keydown', (e) => {
    if (e.target.matches?.('input, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
    switch (e.key) {
      case 'f': case 'F': app.toggleFly(); break;
      case 'r': case 'R': resetView(); break;
      case 'h': case 'H': app.setHonesty(!state.honesty); break;
      case 'b': case 'B': app.toggleBloom(); toast(app.bloomOn ? 'Bloom on' : 'Bloom off', 1200); break;
      case '/': $('q').focus(); e.preventDefault(); break;
      case '?': help.hidden = !help.hidden; break;
      case 'Escape':
        if (!help.hidden) help.hidden = true;
        else if (tour.running) tour.stop();
        else if (app.rig.mode === 'fly') app.toggleFly();
        else if (state.mode === 'llm') app.lab.select(-1);
        else app.clearSelection();
        break;
      default: return;
    }
  });
}
