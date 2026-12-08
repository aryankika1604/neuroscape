// The "Related words" tab: the line that says what to do, five words to try, and the first look
// (if the viewer does nothing for two seconds, the first word is chosen for them).

import { bus, state, escapeHtml } from '../core/state.js';

// Five everyday things to start from. Each one has at least three photos above the photo cut-off
// and eight neighbours that are easy to read (both measured from the stored vectors).
export const START_WORDS = ['dog', 'ocean', 'coffee', 'piano', 'bicycle'];
const FIRST_LOOK_MS = 2000;                               // how long the page waits before it picks the first word itself
const INPUT_EVENTS = ['pointerdown', 'keydown', 'wheel']; // any of these means the viewer has taken over

let firstLookTimer = null;                                // the waiting timer, or null when nothing is waiting
let previousMode = state.mode;                            // the mode before the latest change

/** Connect the line and the five words to the app. */
export function initWords(app) {
  const section = document.getElementById('words');
  const chips = document.getElementById('words-chips');
  drawChips(app, chips);
  showSection(section);

  bus.on('mode', (mode) => {
    const cameFromLab = previousMode === 'llm';
    previousMode = mode;
    showSection(section);
    // the first look belongs to opening the tab, not to coming back from another tool of the map
    if (mode === 'explore' && cameFromLab) startFirstLook(app);
    else cancelFirstLook();
  });
  bus.on('select', () => {
    cancelFirstLook();
    markChosenChip(app, chips);
  });
  // capture: a field that stops its own key events from spreading must still count as input
  for (const name of INPUT_EVENTS) {
    window.addEventListener(name, cancelFirstLook, { capture: true, passive: true });
  }
}

/** The line and the words are shown on the Related words tab only. */
function showSection(section) {
  section.hidden = state.mode !== 'explore';
}

/** One button per start word. A click chooses that word. */
function drawChips(app, chips) {
  let html = '';
  for (const word of START_WORDS) {
    if (app.u.find(word) < 0) continue;          // not in the vocabulary: no button for it
    html += `<button data-word="${escapeHtml(word)}" aria-pressed="false">${escapeHtml(word)}</button>`;
  }
  chips.innerHTML = html;
  for (const button of chips.querySelectorAll('button')) {
    button.addEventListener('click', () => chooseWord(app, button.dataset.word));
  }
}

/** Light the button of the word that is chosen now, if it is one of the five. */
function markChosenChip(app, chips) {
  let chosenWord = '';
  if (state.selected >= 0) chosenWord = app.u.labels[state.selected];
  for (const button of chips.querySelectorAll('button')) {
    const isChosen = button.dataset.word === chosenWord;
    button.classList.toggle('active', isChosen);
    button.setAttribute('aria-pressed', String(isChosen));
  }
}

/** Make `word` the chosen word and fly to it. */
function chooseWord(app, word) {
  const index = app.u.find(word);
  if (index >= 0) app.select(index, { travel: true });
}

/** Start waiting: if the viewer does nothing for two seconds, the first word is chosen. */
export function startFirstLook(app) {
  cancelFirstLook();
  if (state.selected >= 0) return;               // a word is chosen already
  firstLookTimer = setTimeout(() => endFirstLook(app), FIRST_LOOK_MS);
}

/** Stop waiting. Called on any input, and when a word is chosen or the tab is left. */
function cancelFirstLook() {
  if (firstLookTimer === null) return;
  clearTimeout(firstLookTimer);
  firstLookTimer = null;
}

/** The two seconds are over: choose the first word, unless something is on screen by now. */
function endFirstLook(app) {
  firstLookTimer = null;
  const nothingChosen = state.mode === 'explore' && state.selected < 0 && app.searchHits.length === 0;
  if (nothingChosen) chooseWord(app, START_WORDS[0]);
}
