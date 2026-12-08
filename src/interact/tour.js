// Guided tour: a scripted sequence of camera moves and mode changes with captions.
// Used for the two-minute pitch and the demo video; anyone can stop it at any time.

import { bus, state } from '../core/state.js';

const LAB_WAIT_TRIES = 80;           // the tour waits up to 80 x 0.1 seconds for the lab's data to load
const LAB_RIDE_RATE = 2.6;           // speed of the ride up the tower, in floors per second

export class Tour {
  /** The tour drives the app through its ordinary methods, as a visitor would with the mouse. */
  constructor(app) {
    this.app = app;
    this.running = false;
    // Every start and every stop adds one to this number. A step that wakes up from a wait and
    // finds a different number than the one it started with knows that its tour was stopped.
    this.token = 0;
    this.caption = document.getElementById('caption');
  }

  /** Show one caption, with the reminder of how to stop the tour. */
  say(text) {
    this.caption.innerHTML = '';
    const span = document.createElement('span');
    span.textContent = text;
    const small = document.createElement('small');
    small.textContent = 'Press Esc to take over';
    this.caption.append(span, small);
    this.caption.hidden = false;
  }

  /** Wait a number of seconds. If the tour was stopped in the meantime, the wait ends with an error. */
  wait(seconds, token) {
    return new Promise((resolve, reject) => {
      setTimeout(() => {
        if (token === this.token) resolve();
        else reject(new Error('stopped'));
      }, seconds * 1000);
    });
  }

  /** End this run of the tour if it was stopped while something else was awaited. */
  _stopIfCancelled(token) {
    if (token !== this.token) throw new Error('stopped');
  }

  /** Index of the first of these words that is on the map (0 if none is). */
  _firstKnown(...words) {
    for (const word of words) {
      const index = this.app.u.find(word);
      if (index >= 0) return index;
    }
    return 0;
  }

  /** Play the whole tour: seven scenes, one after another. */
  async start() {
    this.token += 1;
    const token = this.token;
    this.running = true;
    bus.emit('tour', true);

    try {
      await this._sceneOverview(token);
      await this._sceneNeighbours(token);
      await this._sceneFusion(token);
      await this._sceneLayers(token);
      await this._sceneLab(token);
      await this._sceneHonesty(token);
      await this._sceneYours(token);
    } catch { /* stopped by the user */ }
    if (token === this.token) this.stop();
  }

  /** Scene 1: the whole map, slowly turning. */
  async _sceneOverview(token) {
    const app = this.app;
    app.setMode('explore');
    app.setLayout('umap');
    app.setHonesty(false);
    app.clearSelection();
    app.rig.reset();
    app.rig.autoRotate = true;
    this.say('Every star is a word. Every picture is a photograph. An AI model called CLIP decided where each one goes.');
    await this.wait(7, token);
  }

  /** Scene 2: select one concept and fly to it. */
  async _sceneNeighbours(token) {
    const dog = this._firstKnown('dog', 'cat');
    this.app.select(dog, { travel: true });
    this.say('Pick any concept and its true neighbours light up. Similarity is measured in 512 dimensions, not in this 3D map.');
    await this.wait(8, token);
  }

  /** Scene 3: blend two concepts and ride the path between them. */
  async _sceneFusion(token) {
    const app = this.app;
    app.setMode('fusion');
    app.setFusion(this._firstKnown('doctor'), this._firstKnown('robot'));
    this.say('Blend two ideas and ride the path between them. Halfway from doctor to robot the model finds surgeons, scientists and humanoid robots.');
    await this.wait(1.5, token);
    app.playFusion();
    await this.wait(12, token);
    app.stopFusionRide();
  }

  /** Scene 4: play through the layers of the text model. */
  async _sceneLayers(token) {
    const app = this.app;
    app.setMode('layers');
    app.clearSelection();
    await app.rig.reset();
    this._stopIfCancelled(token);          // stopped while the camera was moving
    this.say('Watch meaning form: the same words after each of the model’s 12 layers.');
    await this.wait(1.5, token);
    app.playLayers();
    await this.wait(12, token);
  }

  /** A second model: a small language model, shown through recorded activations. */
  async _sceneLab(token) {
    const app = this.app;
    app.setMode('llm');
    for (let tries = 0; tries < LAB_WAIT_TRIES && !app.lab.trace; tries++) {
      await this.wait(0.1, token);
    }
    if (app.lab.exampleId !== 'bank') await app.lab.loadExample('bank');
    this._stopIfCancelled(token);
    app.lab.setKind('tower');
    this.say('Inside a language model. Each floor is one layer: the ride goes from the typed words at the bottom to the answer at the top.');
    await this.wait(2.5, token);
    app.lab.tower.setFloor(0);
    app.lab.tower.play(LAB_RIDE_RATE, true);          // the plain ride: the tour shows its own caption
    await this.wait(12, token);
  }

  /** Scene 6: the honesty view, first in the UMAP layout, then in PCA. */
  async _sceneHonesty(token) {
    const app = this.app;
    app.setMode('explore');
    app.setHonesty(true);
    this.say('A 3D map of 512 dimensions is an approximation. Green stars kept their true neighbours; red ones did not.');
    await this.wait(6, token);
    app.setLayout('pca');
    this.say('Switch the projection from UMAP to PCA and most of the map turns red. Same model, different flattening.');
    await this.wait(7, token);
    app.setLayout('umap');
    app.setHonesty(false);
  }

  /** Scene 7: the closing caption. */
  async _sceneYours(token) {
    this.say('Now it is yours. Search any idea, add your own words and images, and see where the model puts them.');
    await this.wait(6, token);
  }

  /** Stop the tour and give control back. Safe to call when no tour is running. */
  stop() {
    this.token++;
    if (!this.running) return;
    this.running = false;
    this.caption.hidden = true;
    this.app.stopFusionRide();
    this.app.layerPlaying = false;
    if (this.app.lab) {
      this.app.lab.playing = false;
      this.app.lab.tower.playing = false;
    }
    this.app.rig.autoRotate = false;
    if (state.honesty) this.app.setHonesty(false);
    bus.emit('tour', false);
  }
}
