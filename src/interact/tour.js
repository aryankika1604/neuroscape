// Guided tour: a scripted sequence of camera moves and mode changes with captions.
// Used for the two-minute pitch and the demo video; anyone can stop it at any time.
// Written with AI assistance (Claude Code).

import { bus, state } from '../core/state.js';

export class Tour {
  constructor(app) {
    this.app = app;
    this.running = false;
    this.token = 0;
    this.caption = document.getElementById('caption');
  }

  say(text) {
    this.caption.innerHTML = '';
    const span = document.createElement('span');
    span.textContent = text;
    const small = document.createElement('small');
    small.textContent = 'Press Esc to take over';
    this.caption.append(span, small);
    this.caption.hidden = false;
  }

  wait(seconds, token) {
    return new Promise((resolve, reject) => {
      setTimeout(() => (token === this.token ? resolve() : reject(new Error('stopped'))), seconds * 1000);
    });
  }

  async start() {
    const app = this.app, u = app.u;
    const token = ++this.token;
    this.running = true;
    bus.emit('tour', true);
    const pick = (...names) => { for (const n of names) { const i = u.find(n); if (i >= 0) return i; } return 0; };

    try {
      app.setMode('explore');
      app.setLayout('umap');
      app.setHonesty(false);
      app.clearSelection();
      app.rig.reset();
      app.rig.autoRotate = true;
      this.say('Every star is a word. Every picture is a photograph. An AI model called CLIP decided where each one goes.');
      await this.wait(7, token);

      const dog = pick('dog', 'cat');
      app.select(dog, { travel: true });
      this.say('Pick any concept and its true neighbours light up. Similarity is measured in 512 dimensions, not in this 3D map.');
      await this.wait(8, token);

      app.setMode('fusion');
      app.setFusion(pick('doctor'), pick('robot'));
      this.say('Blend two ideas and ride the path between them. Halfway from doctor to robot the model finds surgeons, scientists and humanoid robots.');
      await this.wait(1.5, token);
      app.playFusion();
      await this.wait(12, token);
      app.stopFusionRide();

      app.setMode('layers');
      app.clearSelection();
      await app.rig.reset();
      if (token !== this.token) return;          // stopped while the camera was moving
      this.say('Watch meaning form: the same words after each of the model’s 12 layers.');
      await this.wait(1.5, token);
      app.playLayers();
      await this.wait(12, token);

      // a second model: a small language model, shown through recorded activations
      app.setMode('llm');
      for (let tries = 0; tries < 80 && !app.lab.trace; tries++) await this.wait(0.1, token);
      if (app.lab.exampleId !== 'bank') await app.lab.loadExample('bank');
      if (token !== this.token) return;
      app.lab.setKind('tower');
      this.say('Inside a language model. Each floor is one layer: the ride goes from the typed words at the bottom to the answer at the top.');
      await this.wait(2.5, token);
      app.lab.tower.setFloor(0);
      app.lab.tower.play(2.6, true);          // the plain ride: the tour shows its own caption
      await this.wait(12, token);

      app.setMode('explore');
      app.setHonesty(true);
      this.say('A 3D map of 512 dimensions is an approximation. Green stars kept their true neighbours; red ones did not.');
      await this.wait(6, token);
      app.setLayout('pca');
      this.say('Switch the projection from UMAP to PCA and most of the map turns red. Same model, different flattening.');
      await this.wait(7, token);
      app.setLayout('umap');
      app.setHonesty(false);

      this.say('Now it is yours. Search any idea, add your own words and images, and see where the model puts them.');
      await this.wait(6, token);
    } catch { /* stopped by the user */ }
    if (token === this.token) this.stop();
  }

  stop() {
    this.token++;
    if (!this.running) return;
    this.running = false;
    this.caption.hidden = true;
    this.app.stopFusionRide();
    this.app.layerPlaying = false;
    if (this.app.lab) { this.app.lab.playing = false; this.app.lab.tower.playing = false; }
    this.app.rig.autoRotate = false;
    if (state.honesty) this.app.setHonesty(false);
    bus.emit('tour', false);
  }
}
