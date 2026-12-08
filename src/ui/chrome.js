// Small pieces of page chrome: toast, the two tabs, the More menu, the concept map's
// legend and tool buttons, model status chip, help sheet, presentation mode,
// drag-and-drop upload and keyboard shortcuts.

import { bus, state, escapeHtml } from '../core/state.js';

const TOAST_MS = 3800;               // how long a message stays on screen unless the caller says otherwise
const MAX_UPLOADS = 4;               // images taken from one drop or one file choice

// The line of help under the tools of the concept map, one per mode.
const HINTS = {
  explore: 'Drag to orbit · scroll to zoom · click a star · double-click to travel',
  fusion: 'Click two stars to choose what to blend, then drag the slider or press Ride',
  layers: 'Drag the slider: the same words after each layer of the model',
  lens: 'Type two ideas to define an axis and the map re-sorts along it',
};

let toastTimer = 0;
let dragDepth = 0;                   // how many nested elements a dragged file is over right now

/** Short for document.getElementById. */
function byId(id) {
  return document.getElementById(id);
}

/** Show a short message at the bottom of the page for `ms` milliseconds. */
export function toast(message, ms = TOAST_MS) {
  const element = byId('toast');
  element.textContent = message;
  element.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { element.hidden = true; }, ms);
}

/** Connect every button, menu and key of the page frame to the app. Called once at start-up. */
export function initChrome(app, tour) {
  initLegend(app);
  initMoreMenu();
  initModeButtons(app);
  initToolButtons(app);
  initModelChip();
  initUpload(app);
  initHelp(app);
  initTourButton(tour);
  initPresentation();
  initKeyboard(app, tour);
}

// ------------------------------------------------------------------ legend

/** The list of categories ("Regions") on the concept map. A click shows only that category. */
function initLegend(app) {
  const legend = byId('legend');
  let html = '<div class="head">Regions</div>';
  for (const category of app.u.categories) {
    html += `<button data-c="${category.id}"><span class="dot" style="color:${category.color}"></span>${escapeHtml(category.name)}</button>`;
  }
  legend.innerHTML = html;
  const buttons = legend.querySelectorAll('button');
  for (const button of buttons) {
    button.addEventListener('click', () => app.setCategory(Number(button.dataset.c)));
  }
  bus.on('category', (selected) => {
    for (const button of legend.querySelectorAll('button')) {
      button.classList.toggle('active', Number(button.dataset.c) === selected);
    }
  });
}

// ------------------------------------------------- tabs, tools, More menu

/** Open or close the More menu. */
function openMore(isOpen) {
  byId('more').hidden = !isOpen;
  byId('btn-more').setAttribute('aria-expanded', String(isOpen));
}

/** The More menu opens from its button and closes after a choice or a click elsewhere. */
function initMoreMenu() {
  const more = byId('more');
  byId('btn-more').addEventListener('click', (event) => {
    event.stopPropagation();
    openMore(more.hidden);
  });
  window.addEventListener('pointerdown', (event) => {
    if (!more.hidden && !event.target.closest('#more-wrap')) openMore(false);
  });
  // The menu closes when one of its buttons is pressed or one of its lists is changed
  // (a click that only opens a list must leave it open).
  more.addEventListener('click', (event) => {
    if (event.target.closest('button')) openMore(false);
  });
  more.addEventListener('change', () => openMore(false));
}

/** The two tabs, the mode and layout buttons of the concept map, and the lab entries of the More menu. */
function initModeButtons(app) {
  const modes = byId('modes');
  const more = byId('more');

  for (const button of document.querySelectorAll('#tabs [data-mode], #modes [data-mode], #more [data-mode]')) {
    button.addEventListener('click', () => {
      if (button.dataset.mode === 'llm') app.lab.setKind('tower');
      app.setMode(button.dataset.mode);
    });
  }
  for (const button of modes.querySelectorAll('[data-layout]')) {
    button.addEventListener('click', () => app.setLayout(button.dataset.layout));
  }
  more.querySelector('[data-kind=space]').addEventListener('click', () => {
    app.lab.setKind('space');
    app.setMode('llm');
  });
  byId('more-text').addEventListener('click', () => {
    app.lab.setKind('tower');
    app.setMode('llm');
    app.lab.tower.openText();
  });

  bus.on('mode', () => syncMode(app));
  bus.on('labkind', () => syncMode(app));
  bus.on('layout', (layout) => {
    for (const button of modes.querySelectorAll('[data-layout]')) {
      button.classList.toggle('active', button.dataset.layout === layout);
    }
  });
  bus.on('lens', () => syncMode(app));
  // "Your text" needs the local server; say so instead of offering something that cannot work
  bus.on('labserver', (hasServer) => {
    const button = byId('more-text');
    button.disabled = !hasServer;
    if (hasServer) button.title = 'Run the model on a sentence you type';
    else button.title = 'Needs the local server. In a terminal: cd pipeline && uv run python llm_server.py';
  });
  byId('more-text').disabled = true;
  syncMode(app);
}

/** Make the tabs, buttons and hint show the mode the app is in. */
function syncMode(app) {
  const mode = state.mode;
  const inLab = mode === 'llm';
  const tabs = byId('tabs');
  const modes = byId('modes');
  const more = byId('more');

  document.body.classList.toggle('lab', inLab);
  tabs.querySelector('[data-mode=llm]').classList.toggle('active', inLab);
  tabs.querySelector('[data-mode=explore]').classList.toggle('active', !inLab);
  for (const button of document.querySelectorAll('#modes [data-mode], #more [data-mode]')) {
    button.classList.toggle('active', button.dataset.mode === mode);
  }
  const spaceView = inLab && app.lab.kind === 'space';
  more.querySelector('[data-kind=space]').classList.toggle('active', spaceView);
  byId('btn-more').classList.toggle('active', spaceView || mode === 'fusion' || mode === 'lens');

  // Neither layout button is lit while the positions on screen come from something else.
  const positionsOverridden = mode === 'layers' || inLab || (mode === 'lens' && app.lens);
  for (const button of modes.querySelectorAll('[data-layout]')) {
    button.classList.toggle('active', !positionsOverridden && button.dataset.layout === state.layout);
  }
  byId('hint').textContent = HINTS[mode] ?? '';
}

/** In the lab, "reset" belongs to the lab; on the map it clears the selection and flies home. */
function resetView(app) {
  if (state.mode === 'llm') {
    app.lab.resetView();
    return;
  }
  app.clearSelection();
  app.rig.reset();
}

/** The Honesty, Fly and Reset buttons. */
function initToolButtons(app) {
  byId('btn-honesty').addEventListener('click', () => app.setHonesty(!state.honesty));
  bus.on('honesty', (isOn) => {
    byId('btn-honesty').classList.toggle('active', isOn);
    if (isOn) toast('Honesty view: green stars keep their true neighbours in this 3D map, red stars do not.', 5200);
  });
  byId('btn-fly').addEventListener('click', () => app.toggleFly());
  app.rig.onModeChange = (cameraMode) => {
    byId('btn-fly').classList.toggle('active', cameraMode === 'fly');
    if (cameraMode === 'fly') toast('Fly mode: W A S D to move, Q / E down and up, drag to look, Shift to boost.');
  };
  byId('btn-reset').addEventListener('click', () => resetView(app));
}

// ------------------------------------------------------------ model status

/** The chip that says whether the CLIP model in the browser is downloading, ready or unavailable. */
function initModelChip() {
  const chip = byId('model-chip');
  bus.on('model', (status) => {
    chip.classList.remove('ready', 'busy');
    if (status.state === 'loading') {
      chip.classList.add('busy');
      const what = status.part === 'vision' ? 'vision model' : 'text model';
      if (status.fraction) chip.textContent = `Downloading ${what} ${(status.fraction * 100).toFixed(0)}%`;
      else chip.textContent = `Starting ${what}…`;
    } else if (status.state === 'ready') {
      chip.classList.add('ready');
      chip.textContent = 'AI model: running in your browser';
    } else if (status.state === 'error') {
      chip.textContent = 'AI model: unavailable';
    }
  });
}

// ----------------------------------- upload (button, file picker, drag and drop)

/** Add the images among `files` to the map, one after another. */
async function addFiles(app, files) {
  const images = [...files].filter((file) => file.type.startsWith('image/')).slice(0, MAX_UPLOADS);
  if (!images.length) {
    toast('That is not an image file.');
    return;
  }
  for (const image of images) {
    try {
      toast('Embedding your image with CLIP in the browser…', 20000);
      await app.addImage(image);
      toast('Placed next to the concepts the model thinks it resembles. It never left your browser.', 5000);
    } catch (err) {
      toast(`Could not add that image: ${err.message}`);
    }
  }
}

/** The upload button, the hidden file picker, and dropping files anywhere on the page. */
function initUpload(app) {
  const fileInput = byId('file');
  byId('btn-upload').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', () => {
    addFiles(app, fileInput.files);
    fileInput.value = '';
  });
  // The "drop here" sheet shows while a file is dragged over the page. Enter and leave events
  // also fire for every element inside the page, so they are counted.
  window.addEventListener('dragenter', (event) => {
    if (event.dataTransfer?.types.includes('Files')) {
      dragDepth++;
      byId('drop').hidden = false;
    }
  });
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (!dragDepth) byId('drop').hidden = true;
  });
  window.addEventListener('dragover', (event) => event.preventDefault());
  window.addEventListener('drop', (event) => {
    event.preventDefault();
    dragDepth = 0;
    byId('drop').hidden = true;
    if (event.dataTransfer?.files.length) addFiles(app, event.dataTransfer.files);
  });
}

// -------------------------------------------------------------------- help

/** The help sheet, with a line that lets the user forget what they added to the map. */
function initHelp(app) {
  const help = byId('help');
  const sheet = help.querySelector('.sheet');
  if (app.userItems !== undefined) {
    const note = document.createElement('p');
    note.className = 'small';
    note.innerHTML = 'Concepts and images you add to the map are remembered in this browser only. <button id="btn-clear-user">Forget my additions</button>';
    sheet.appendChild(note);
    note.querySelector('button').addEventListener('click', () => app.clearUserItems());
  }
  byId('btn-help').addEventListener('click', () => { help.hidden = false; });
  // a click on the dark area around the sheet, or on its close button, closes it
  help.addEventListener('click', (event) => {
    if (event.target === help || event.target.classList.contains('close')) help.hidden = true;
  });
}

// -------------------------------------------------------------------- tour

/** The Tour button starts the tour, or stops it while it runs. */
function initTourButton(tour) {
  byId('btn-tour').addEventListener('click', () => {
    if (tour.running) tour.stop();
    else tour.start();
  });
  bus.on('tour', (running) => {
    byId('btn-tour').classList.toggle('active', running);
    byId('btn-tour').textContent = running ? 'Stop tour' : 'Tour';
  });
}

// ------ presentation mode: one key or one button hides every control and goes full screen

/** True while presentation mode is on. */
function isPresenting() {
  return document.body.classList.contains('present');
}

/** Turn presentation mode on or off. */
function setPresent(isOn) {
  if (isOn === isPresenting()) return;
  document.body.classList.toggle('present', isOn);
  openMore(false);
  if (isOn) {
    document.documentElement.requestFullscreen?.().catch(() => { /* not allowed here: the controls are still hidden */ });
  } else if (document.fullscreenElement) {
    document.exitFullscreen?.().catch(() => { /* already left */ });
  }
  if (isOn) toast('Press P or Esc to bring the controls back', 2600);
  bus.emit('present', isOn);
}

/** The Present button, and leaving presentation mode when full screen ends. */
function initPresentation() {
  byId('btn-present').addEventListener('click', () => setPresent(true));
  // leaving full screen by any other route (the browser handles Esc itself) also brings the controls back
  document.addEventListener('fullscreenchange', () => {
    if (!document.fullscreenElement) setPresent(false);
  });
}

// ---------------------------------------------------------------- keyboard

/** Esc closes or stops one thing at a time: whatever is "on top" goes first. */
function handleEscape(app, tour) {
  const help = byId('help');
  const inLab = state.mode === 'llm';
  if (!help.hidden) { help.hidden = true; return; }
  if (!byId('more').hidden) { openMore(false); return; }
  if (tour.running) { tour.stop(); return; }
  if (inLab && app.lab.stopStory()) return;          // Esc first hands control back from a story
  if (isPresenting()) { setPresent(false); return; }
  if (inLab && app.lab.escape()) return;             // the lab had something to close
  if (app.rig.mode === 'fly') { app.toggleFly(); return; }
  if (!inLab) app.clearSelection();
}

/** Keyboard shortcuts: F fly, R reset, H honesty, B bloom, P present, / search, ? help, Esc. */
function initKeyboard(app, tour) {
  window.addEventListener('keydown', (event) => {
    // keys typed into a field, and browser shortcuts, are left alone
    if (event.target.matches?.('input, textarea') || event.metaKey || event.ctrlKey || event.altKey) return;
    const inLab = state.mode === 'llm';
    switch (event.key) {
      case 'f': case 'F':
        if (!inLab) app.toggleFly();
        break;
      case 'r': case 'R':
        resetView(app);
        break;
      case 'h': case 'H':
        if (!inLab) app.setHonesty(!state.honesty);
        break;
      case 'b': case 'B':
        app.toggleBloom();
        toast(app.bloomOn ? 'Bloom on' : 'Bloom off', 1200);
        break;
      case 'p': case 'P':
        setPresent(!isPresenting());
        break;
      case '/':
        if (!inLab) {
          byId('q').focus();
          event.preventDefault();
        }
        break;
      case '?':
        byId('help').hidden = !byId('help').hidden;
        break;
      case 'Escape':
        handleEscape(app, tour);
        break;
      default:
        return;
    }
  });
}
