// Browser test: the "Related words" tab.
//
// Step 1, the first look: the tab shows one line, a search box and five words to try.
// If the viewer does nothing for two seconds, the first word is chosen for them.
//
//   1. python3 tools/serve.py            (or: cd pipeline && uv run python llm_server.py)
//   2. cd tools/tests && npm install && node e2e_words.mjs
// Set BASE to test another address and CHROME to use another browser binary.
import puppeteer from 'puppeteer-core';

const BASE = process.env.BASE ?? 'http://127.0.0.1:8000';
const CHROME = process.env.CHROME ?? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';

const THE_LINE = 'Pick a word. See what the AI thinks is related.';
const START_WORDS = ['dog', 'ocean', 'coffee', 'piano', 'bicycle'];
const PHOTO_CUT_OFF = 0.2;        // a photo counts as a match from this similarity on (the app's own rule)
const BEFORE_CHOICE_MS = 1000;    // a moment inside the two seconds of waiting
const AFTER_CHOICE_MS = 3500;     // a moment well after the two seconds

const results = {};

/** Write down one check: PASS, or FAIL with the details that explain it. */
function check(name, passed, detail) {
  if (passed) {
    results[name] = 'PASS';
  } else {
    results[name] = `FAIL ${JSON.stringify(detail)}`;
  }
}

function sleep(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

/** Runs inside the page. Reports what the Related words tab shows right now. */
function lookAtPage() {
  const app = window.neuroscape;
  const report = { ready: false };
  if (!app) return report;
  report.ready = true;

  function isShown(element) {
    if (!element || element.hidden) return false;
    if (getComputedStyle(element).display === 'none') return false;
    return element.getBoundingClientRect().width > 0;
  }

  report.tab = document.querySelector('#tabs button.active').textContent;
  report.tabs = [];
  for (const button of document.querySelectorAll('#tabs button')) report.tabs.push(button.textContent);

  const line = document.getElementById('words-line');
  report.line = isShown(line) ? line.textContent : null;
  report.searchShown = isShown(document.getElementById('q'));

  report.chips = [];
  report.litChips = [];
  for (const button of document.querySelectorAll('#words-chips button')) {
    if (!isShown(button)) continue;
    report.chips.push(button.textContent);
    if (button.classList.contains('active')) report.litChips.push(button.textContent);
  }

  const selected = app.planets.selected;            // the chosen word, or -1
  report.chosen = selected >= 0 ? app.u.labels[selected] : null;
  report.mix = app.u.mix;                           // 1 = nothing is moving between two layouts
  return report;
}

/**
 * Runs inside the page. For each start word: is it a stored word, how many photos are above
 * the cut-off, and its 8 most similar words. Everything is computed from the stored vectors.
 */
function measureStartWords(words, photoCutOff) {
  const universe = window.neuroscape.u;
  const measured = [];
  for (const word of words) {
    const index = universe.find(word);
    const entry = { word, isStoredWord: index >= 0 && index < universe.nText, photos: 0, neighbours: [] };
    if (index >= 0) {
      const vector = universe.space.vec(index);
      const similarities = universe.space.sims(vector);
      const order = [];
      for (let other = 0; other < universe.nText; other++) {
        if (other !== index) order.push(other);
      }
      order.sort((first, second) => similarities[second] - similarities[first]);
      for (const other of order.slice(0, 8)) entry.neighbours.push(universe.labels[other]);
      // photos are the stored items that come after the words
      for (let other = universe.nText; other < universe.nText + universe.meta.nImage; other++) {
        if (similarities[other] >= photoCutOff) entry.photos += 1;
      }
    }
    measured.push(entry);
  }
  return measured;
}

const browser = await puppeteer.launch({
  executablePath: CHROME,
  headless: 'new',
  args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist', '--window-size=1440,900', '--hide-scrollbars'],
  defaultViewport: { width: 1440, height: 900, deviceScaleFactor: 2 },
});
const page = await browser.newPage();
const problems = [];
page.on('console', (message) => {
  if (message.type() !== 'error') return;
  // The page asks once whether the local model server is running. On a plain static
  // server (and on GitHub Pages) that question gets a 404, which is expected.
  const address = message.location().url ?? '';
  if (address.endsWith('/api/health')) return;
  problems.push(`[error] ${message.text()} ${address}`);
});
page.on('pageerror', (error) => problems.push(`[pageerror] ${error.message}`));

/** Open the page at `query` and wait until the app is there. */
async function open(query) {
  await page.goto(`${BASE}/index.html${query}`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.neuroscape !== undefined, { timeout: 20000 });
}

// ------------------------------------------------------------ the first look, with no input at all
await open('?mode=explore');
await sleep(BEFORE_CHOICE_MS);
const waiting = await page.evaluate(lookAtPage);
check('the second tab is called "Related words"',
  waiting.tab === 'Related words' && waiting.tabs.join() === 'LLM Lab,Related words', waiting);
check('the tab opens with one line, the search box and five words to try',
  waiting.line === THE_LINE && waiting.searchShown && waiting.chips.join() === START_WORDS.join(), waiting);
check('the map is there at once: there is no opening animation', waiting.mix === 1, waiting);
check('during the first two seconds no word is chosen', waiting.chosen === null && waiting.litChips.length === 0, waiting);

const measured = await page.evaluate(measureStartWords, START_WORDS, PHOTO_CUT_OFF);
let wordsAreGood = true;
for (const entry of measured) {
  if (!entry.isStoredWord || entry.photos < 2 || entry.neighbours.length !== 8) wordsAreGood = false;
}
check('each of the five words is a stored word with at least two photos above the cut-off', wordsAreGood, measured);
console.log('the five start words, measured from the stored vectors:');
for (const entry of measured) {
  console.log(`  ${entry.word}: ${entry.photos} photos above the cut-off; nearest words: ${entry.neighbours.join(', ')}`);
}

await sleep(AFTER_CHOICE_MS - BEFORE_CHOICE_MS);
const chosen = await page.evaluate(lookAtPage);
check('with no input, the first word is chosen after two seconds, and the line stays',
  chosen.chosen === START_WORDS[0] && chosen.litChips.join() === START_WORDS[0] && chosen.line === THE_LINE, chosen);

// ------------------------------------------------------------ any input hands over to the viewer
await open('?mode=explore');
await sleep(500);
await page.keyboard.press('Shift');
await sleep(AFTER_CHOICE_MS);
const afterKey = await page.evaluate(lookAtPage);
check('a key press during the two seconds stops the page from choosing a word', afterKey.chosen === null, afterKey);

await page.click('#words-chips button[data-word=piano]');
await sleep(600);
const afterClick = await page.evaluate(lookAtPage);
check('a click on one of the five words chooses it',
  afterClick.chosen === 'piano' && afterClick.litChips.join() === 'piano', afterClick);

// ------------------------------------------------------------ other ways into the tab
await open('?trace=capital');                      // the LLM Lab
const inLab = await page.evaluate(lookAtPage);
await page.click('#tabs [data-mode=explore]');
await sleep(AFTER_CHOICE_MS);
const fromLab = await page.evaluate(lookAtPage);
check('in the LLM Lab the line and the words are hidden; opening the tab from there starts the same first look',
  inLab.line === null && inLab.chips.length === 0 && fromLab.line === THE_LINE && fromLab.chosen === START_WORDS[0], { inLab, fromLab });

await open('?select=ocean');
await sleep(AFTER_CHOICE_MS);
const linked = await page.evaluate(lookAtPage);
check('a link that names a word shows that word and is not replaced by the first word',
  linked.chosen === 'ocean' && linked.litChips.join() === 'ocean', linked);

check('no errors in the browser console', problems.length === 0, problems);

await browser.close();
console.log(JSON.stringify(results, null, 1));
const failed = Object.values(results).filter((value) => value !== 'PASS').length;
process.exit(failed > 0 ? 1 : 0);
