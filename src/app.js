// Application controller: builds the scene, owns selection / mode / layout state and
// runs the frame loop. UI modules call into this; scene modules know nothing about the DOM.

import * as THREE from 'three';
import { bus, state, clamp01 } from './core/state.js';
import { createRenderer } from './core/renderer.js';
import { Universe, KIND, STATE, isImageKind } from './scene/universe.js';
import { ConceptCloud } from './scene/conceptCloud.js';
import { ImageCloud } from './scene/imageCloud.js';
import { Planets } from './scene/planets.js';
import { Connections } from './scene/connections.js';
import { Environment } from './scene/environment.js';
import { Labels } from './scene/labels.js';
import { Board, NEIGHBOUR_COUNT, percent } from './scene/board.js';
import { PhotoRow, PHOTO_COUNT } from './scene/photoRow.js';
import { FusionPath } from './scene/fusionPath.js';
import { TubeBatch } from './scene/tube.js';
import { Picker } from './interact/picker.js';
import { CameraRig } from './interact/cameraRig.js';
import { EmbedClient } from './ai/embedClient.js';
import { place, normalize } from './data/embeddings.js';
import { DATA_URL } from './data/loader.js';

const STORE_KEY = 'neuroscape.user.v1';      // where the user's additions are kept in localStorage
const MAX_SAVED_ITEMS = 48;
const LONG_AGO = -100;                       // "birth time" of an item that should not play its pop-in animation
const MAX_LINKS = 16;                        // arcs drawn from a selected concept

// Frame loop
const MAX_FRAME_SECONDS = 0.1;               // a long pause (another tab was in front) counts as one tenth of a second
const UNIFORM_FOLLOW_RATE = 5;               // how quickly dimming, honesty colours and image fading follow their targets

// The board
const BOARD_MORPH_SECONDS = 1.4;             // the neighbours take this long to move onto the board
const BOARD_TRAVEL_SECONDS = 1.6;            // the camera takes this long to fly to the board
const BOARD_FOV_KICK = 6;                    // degrees the view widens in the middle of that flight
const BOARD_CAMERA_OFFSET = new THREE.Vector3(0, 38, 72);   // from the point the camera looks at to the camera: above and in front
const BOARD_LOOK_BELOW = 8;                  // the camera looks at a point this far under the middle of the board
const REGION_NAMES_SHOWN = 5;                // region names written large on the dimmed map behind a board
const INPUT_EVENTS = ['pointerdown', 'keydown', 'wheel'];   // any of these stops the slow turn of the camera

// A phrase typed by the viewer
const MAX_PHRASE_LENGTH = 80;                // letters kept of a typed phrase
const TYPED_NOTE = 'computed in your browser';   // written beside a typed phrase in the middle of the board

// Pointer
const CLICK_MAX_MOVE = 5;                    // pixels; a press that moves further is a drag

// Camera distances
const TEXT_VIEW_DISTANCE = 40;               // how far the camera stops from a concept it travels to
const IMAGE_VIEW_DISTANCE = 32;
const SEARCH_VIEW_DISTANCE = 46;
const CATEGORY_MIN_DISTANCE = 70;
const CATEGORY_DISTANCE_FACTOR = 3.2;        // times the spread of the category
const FUSION_MIN_DISTANCE = 70;
const FUSION_DISTANCE_FACTOR = 1.7;          // times the straight distance from A to B
const FUSION_FRAME_DROP = 0.17;              // the path is shown this share of the distance above the middle of the screen
const FUSION_FRAME_SECONDS = 1.6;

// Animations
const MODE_MORPH_SECONDS = 1.6;
const LAYOUT_MORPH_SECONDS = 2.2;
const LENS_CLEAR_SECONDS = 1.8;
const FUSION_RIDE_SECONDS = 11;              // the ride from A to B
const LAYERS_PER_SECOND = 1.15;              // speed of "Play" in Layers mode

// Semantic Lens
const LENS_MAX_Z = 3.4;                      // concepts further than 3.4 standard deviations from the mean are pulled in
const LENS_UNITS_PER_Z = 52;                 // world units along x for one standard deviation
const LENS_FLATTEN = 0.38;                   // the other two directions keep 38% of their UMAP size
const LENS_EXTREMES = 7;                     // concepts listed at each end of the axis
const LENS_AXIS_START = -185;
const LENS_AXIS_LENGTH = 370;
const LENS_AXIS_SEGMENTS = 16;
const LENS_TAG_X = 190;                      // where the two labels at the ends of the axis sit
const NEW_ITEM_ANCHOR = 0.25;                // see place() in data/embeddings.js

export class App {
  /** `data` is what loadUniverse() returns, `canvas` the 3D picture, `labelRoot` the element the labels go into. */
  constructor(data, canvas, labelRoot) {
    this.canvas = canvas;
    const made = createRenderer(canvas);
    this.renderer = made.renderer;
    this.scene = made.scene;
    this.camera = made.camera;
    this.composer = made.composer;
    this.bloom = made.bloom;
    this.view = made.view;
    this.resize = made.resize;
    this.updateScale = made.updateScale;
    this.u = new Universe(data);
    this.state = state;                           // what is shown now (handy in the console and for the tests)

    // Uniforms shared by every material that draws universe items.
    this.shared = {
      uMix: { value: 1 }, uTime: { value: 0 }, uScale: { value: this.view.scale },
      uFocus: { value: 0 }, uHonesty: { value: 0 }, uHoverId: { value: -1 },
      uCat: { value: -1 }, uImageFade: { value: 1 },
    };
    // Three of them change smoothly: each frame they move a little towards these values.
    this.targets = { focus: 0, honesty: 0, imageFade: 1 };

    this._buildScene();
    this._buildInteraction(labelRoot);

    this.embed = new EmbedClient(this.u, (status) => bus.emit('model', status));
    this.userThumbs = new Map();                  // item index -> data URL
    this.userItems = [];                          // persisted additions
    this.searchHits = [];
    this.fusionSlot = 0;                          // which end of the fusion the next clicked star replaces (0 = A, 1 = B)
    this.fusionPlaying = false;
    this.layer = this.u.meta.nLayers - 1;
    this.layerPlaying = false;
    this.lens = null;                             // { from, to, high, low } while a Semantic Lens is applied
    this.clock = new THREE.Clock();
    this.time = 0;
    this.bloomOn = true;
    this.lab = null;                              // LLM Lab (src/lab/lab.js), attached by main.js

    this._bindPointer();
    this._loop = this._loop.bind(this);
  }

  /** Create everything that is drawn on the concept map and add it to the scene. */
  _buildScene() {
    const u = this.u;
    this.env = new Environment(u);
    this.cloud = new ConceptCloud(u, this.shared);
    this.images = new ImageCloud(u, this.shared, this.renderer);
    this.planets = new Planets(u, this.camera);
    this.links = new Connections(u, MAX_LINKS);
    this.fusion = new FusionPath(u);
    this.axis = new TubeBatch(1, LENS_AXIS_SEGMENTS, 6);          // lens axis
    this.axis.mesh.visible = false;
    this.board = new Board(u.capacity);
    this.photoRow = new PhotoRow(u, this.camera, this.canvas);
    this.scene.add(this.env.group, this.board.mesh, this.images.mesh, this.planets.group, this.cloud.mesh,
      this.links.mesh, this.fusion.group, this.axis.mesh, this.photoRow.group);
  }

  /** Labels, camera control and picking. */
  _buildInteraction(labelRoot) {
    this.labels = new Labels(this.u, this.camera, this.view, labelRoot);
    this.rig = new CameraRig(this.camera, this.canvas, () => this.updateScale());
    this.picker = new Picker(this.u, this.camera, this.view, this.canvas);
    // The picker asks the scene three things: how big photos are, whether an item is
    // a sphere right now (and how big), and whether photos are shown at all.
    this.picker.imageRadius = () => this.images.size * 0.5;
    this.picker.sphereRadius = (index) => this.planets.radiusOf(index);
    this.picker.imagesVisible = () => this.shared.uImageFade.value > 0.5;
    this.picker.canPick = (index) => this._canPick(index);
  }

  // ------------------------------------------------------------------ boot

  /** Start drawing. `onMap` is true when the page opens on the Related words tab and not on the LLM Lab. */
  start({ onMap = false } = {}) {
    if (onMap) this.rig.autoRotate = true;       // the map turns slowly until the viewer touches it
    this._restoreUserItems();
    requestAnimationFrame(this._loop);
  }

  /** One frame: move everything forward by the time that has passed, then draw. */
  _loop() {
    requestAnimationFrame(this._loop);
    const dt = Math.min(this.clock.getDelta(), MAX_FRAME_SECONDS);     // seconds since the last frame
    this.time += dt;
    state.time = this.time;
    const u = this.u;
    const shared = this.shared;

    this._advanceAnimations(dt);
    u.update(dt);
    this.rig.update(dt);

    shared.uMix.value = u.mix;
    shared.uTime.value = this.time;
    shared.uScale.value = this.view.scale;
    // each frame these three cover a share of the remaining way to their target, so they ease in
    const share = Math.min(1, dt * UNIFORM_FOLLOW_RATE);
    shared.uFocus.value += (this.targets.focus - shared.uFocus.value) * share;
    shared.uHonesty.value += (this.targets.honesty - shared.uHonesty.value) * share;
    shared.uImageFade.value += (this.targets.imageFade - shared.uImageFade.value) * share;

    this.cloud.update();
    this.images.update();
    this.planets.update(dt, this.time);
    this.links.update(dt, this.time);
    this.fusion.update(dt, this.time);
    this.env.update(dt, this.time);
    this.board.update(dt);
    this.photoRow.update(dt, this.images.atlas);
    if (this.lab?.active) this.lab.update(dt, this.time);
    if (this.axis.mesh.visible) this.axis.material.uniforms.uTime.value = this.time;
    this.labels.update();
    u.moved = false;

    this.composer.render();
    bus.emit('frame', dt);
  }

  /** The two things that play by themselves: the fusion ride and "Play" in Layers mode. */
  _advanceAnimations(dt) {
    if (this.fusionPlaying) {
      const alpha = Math.min(1, this.fusion.alpha + dt / FUSION_RIDE_SECONDS);
      this.setFusionAlpha(alpha);
      if (alpha >= 1) this.stopFusionRide();
    }
    if (this.layerPlaying) {
      const topLayer = this.u.meta.nLayers - 1;
      const layer = Math.min(topLayer, this.layer + dt * LAYERS_PER_SECOND);
      this.setLayer(layer);
      if (layer >= topLayer) {
        this.layerPlaying = false;
        bus.emit('layer', this.layer);
      }
    }
  }

  // --------------------------------------------------------------- pointer

  /** Mouse, pen and touch on the 3D picture: hover and click. (Dragging is the camera rig's job.) */
  _bindPointer() {
    this.pointer = {
      down: null,               // { x, y } where the button went down, while it is down
      lastMove: null,           // the latest move event
      hoverScheduled: false,    // true while a hover check is waiting for the next frame
    };
    const canvas = this.canvas;
    canvas.addEventListener('pointerdown', (event) => this._onPointerDown(event));
    canvas.addEventListener('pointermove', (event) => this._onPointerMove(event));
    canvas.addEventListener('pointerleave', () => this._onPointerLeave());
    canvas.addEventListener('pointerup', (event) => this._onPointerUp(event));
    // The camera turns slowly around the scene by itself. Any input, anywhere on the page, stops it.
    for (const name of INPUT_EVENTS) {
      window.addEventListener(name, () => { this.rig.autoRotate = false; }, { capture: true, passive: true });
    }
  }

  /** A press stops everything that moves the camera by itself. */
  _onPointerDown(event) {
    this.pointer.down = { x: event.clientX, y: event.clientY };
    this.rig.autoRotate = false;
    if (this.fusionPlaying) this.stopFusionRide();
    bus.emit('interact');
  }

  /** Picking is costly, so it runs at most once per frame, with the latest mouse position. */
  _onPointerMove(event) {
    const pointer = this.pointer;
    pointer.lastMove = event;
    if (pointer.hoverScheduled) return;
    pointer.hoverScheduled = true;
    requestAnimationFrame(() => {
      pointer.hoverScheduled = false;
      if (pointer.down || this.rig.busy) return;          // no hover while dragging or while the camera flies
      const { clientX, clientY } = pointer.lastMove;
      if (state.mode === 'llm') {
        this.lab.hover(this.lab.pick(clientX, clientY));
        return;
      }
      // a photo of the row shows its credit; otherwise the word under the pointer is highlighted
      const photoTile = this.photoRow.tileAt(clientX, clientY);
      this.photoRow.setHovered(photoTile);
      if (photoTile >= 0) this.hover(-1);
      else this.hover(this.picker.pick(clientX, clientY));
    });
  }

  /** The pointer left the picture: nothing is hovered any more. */
  _onPointerLeave() {
    if (state.mode === 'llm') {
      this.lab.hover(this.lab.kind === 'tower' ? null : -1);
      return;
    }
    this.hover(-1);
    this.photoRow.setHovered(-1);
  }

  /** A release without much movement is a click: the word under it becomes the middle of the board. */
  _onPointerUp(event) {
    const pointer = this.pointer;
    if (!pointer.down) return;
    const moved = Math.hypot(event.clientX - pointer.down.x, event.clientY - pointer.down.y);
    pointer.down = null;
    if (moved > CLICK_MAX_MOVE) return;                   // it was a drag, not a click
    if (state.mode === 'llm') {
      this.lab.select(this.lab.pick(event.clientX, event.clientY));
      return;
    }
    const index = this.picker.pick(event.clientX, event.clientY);
    if (index < 0) return;                                // empty space: nothing happens (Esc clears the board)
    if (state.mode === 'fusion') this.pickFusionEndpoint(index);
    else this.select(index);
  }

  /**
   * May item `index` be hovered and clicked right now? Photos never (only a word can be the
   * middle). While a board is shown, only its 8 words: the dimmed map behind it is a backdrop.
   */
  _canPick(index) {
    if (state.mode !== 'explore') return true;
    if (isImageKind(this.u.kind[index])) return false;
    if (state.selected < 0) return true;
    for (const neighbour of state.neighbours) {
      if (neighbour.i === index) return true;
    }
    return false;
  }

  /** Highlight the item under the pointer (-1 for none) and show its label. */
  hover(index) {
    if (index === state.hovered) return;
    state.hovered = index;
    this.shared.uHoverId.value = index;
    this.canvas.classList.toggle('pointing', index >= 0);
    if (index >= 0) this.labels.set('hover', [{ i: index, cls: 'nb' }]);
    else this.labels.set('hover', []);
  }

  // ------------------------------------------------------------- selection

  /** Anything that acts on the CLIP universe leaves the LLM Lab first. */
  _leaveLab() {
    if (state.mode === 'llm') this.setMode('explore');
  }

  /**
   * Choose word `index`. It becomes the middle of the board, and its 8 most similar words
   * (measured on the full stored vectors, not on the map) move from the map onto the board.
   * silent  do not tell the rest of the page (used when a selection is only restored)
   */
  select(index, { silent = false } = {}) {
    if (index < 0 || index >= this.u.count) return;
    if (isImageKind(this.u.kind[index])) return;          // only a word can be the middle
    this._leaveLab();
    state.selected = index;
    const vector = this.u.space.vec(index);
    state.neighbours = this.u.nearestWords(vector, NEIGHBOUR_COUNT, index);
    state.photos = this.u.nearestPhotos(vector, PHOTO_COUNT);
    this.searchHits = [];
    this._showBoard();
    if (!silent) bus.emit('select', index);
  }

  /** Deselect, and also forget the results of the last search. */
  clearSelection() {
    if (state.selected < 0 && !this.searchHits.length) return;
    if (state.selected >= 0) this._hideBoard();
    state.selected = -1;
    state.neighbours = [];
    state.photos = [];
    this.searchHits = [];
    this._refreshStates();
    bus.emit('select', -1);
  }

  /** Move the neighbours onto the board, light them up and fly the camera to its viewing place. */
  _showBoard() {
    const u = this.u;
    const layout = this.board.layoutFor(u.layouts[state.layout], state.selected, state.neighbours);
    u.morphTo(layout, BOARD_MORPH_SECONDS);
    this.board.show();
    this.photoRow.show(state.photos, this.board.centre);
    this.labels.set('board', [...this.board.ringLabels(), ...this.photoRow.labels()]);
    this.labels.regions = this._regionsNear(this.board.centre, REGION_NAMES_SHOWN);
    this._refreshStates();
    // The camera always ends at the same place relative to the board, so every board looks the
    // same size. It looks at a point straight under the middle: that lifts the board in the
    // picture and leaves room for the photos, and turning around that point keeps the board in place.
    const target = this.board.centre.clone();
    target.y -= BOARD_LOOK_BELOW;
    const position = target.clone().add(BOARD_CAMERA_OFFSET);
    this.rig.travelToPose(position, target, BOARD_TRAVEL_SECONDS, BOARD_FOV_KICK);
  }

  /** The `count` regions (category numbers) whose middles are nearest to `point`, nearest first. */
  _regionsNear(point, count) {
    const { pos } = this.u.centroids();
    const regions = [];
    for (let c = 0; c < this.u.categories.length; c++) {
      const distance = Math.hypot(pos[c * 3] - point.x, pos[c * 3 + 1] - point.y, pos[c * 3 + 2] - point.z);
      regions.push({ category: c, distance });
    }
    regions.sort((first, second) => first.distance - second.distance);
    const nearest = [];
    for (const region of regions.slice(0, count)) nearest.push(region.category);
    return nearest;
  }

  /** Send the neighbours back to their places on the map and let the rings fade. */
  _hideBoard() {
    this.u.morphTo(this.u.layouts[state.layout], BOARD_MORPH_SECONDS);
    this.board.hide();
    this.photoRow.hide();
    this.labels.set('board', []);
    this.labels.regions = null;
  }

  /** Push selection / fusion / search state into the per-item state attribute and the labels. */
  _refreshStates() {
    const itemStates = [];           // [[index, STATE.x]] for the star shader
    const labelled = [];             // [{ i, cls }] for the labels, most important first
    const fusing = state.mode === 'fusion' && this.fusion.active;
    if (fusing) {
      for (const result of this.fusion.results) {
        itemStates.push([result.i, STATE.NEIGHBOUR]);
        labelled.push({ i: result.i, cls: 'nb' });
      }
      for (const endpoint of [this.fusion.A, this.fusion.B]) {
        itemStates.push([endpoint, STATE.SELECTED]);
        labelled.unshift({ i: endpoint, cls: 'sel' });
      }
    } else if (state.selected >= 0) {
      // each neighbour is labelled with its word and how alike it is to the word in the middle
      for (const neighbour of state.neighbours) {
        itemStates.push([neighbour.i, STATE.NEIGHBOUR]);
        labelled.push({ i: neighbour.i, text: `${this.u.labels[neighbour.i]} ${percent(neighbour.s)}`, cls: 'word' });
      }
      itemStates.push([state.selected, STATE.SELECTED]);
      labelled.unshift({ i: state.selected, text: this._middleLabel(state.selected), cls: 'sel' });
    } else if (this.searchHits.length) {
      for (const hit of this.searchHits) {
        itemStates.push([hit.i, STATE.HIT]);
        labelled.push({ i: hit.i, cls: 'nb' });
      }
    }
    this.u.setStates(itemStates);
    this.labels.set('sel', labelled);
    // when something is highlighted, everything else is dimmed and the "near" labels are hidden
    const anythingHighlighted = itemStates.length > 0;
    this.targets.focus = anythingHighlighted ? 1 : 0;
    this.labels.showNear = !anythingHighlighted;
  }

  /** What is written beside the word in the middle. A typed phrase says where its numbers come from. */
  _middleLabel(index) {
    const label = this.u.labels[index];
    if (this.u.kind[index] === KIND.USER_TEXT) return `${label} · ${TYPED_NOTE}`;
    return label;
  }

  /**
   * A phrase typed by the viewer becomes the middle of the board. A stored word is simply
   * chosen. Anything else is turned into a vector by the CLIP model running in the browser,
   * and its 8 words are the stored words most similar to that vector. Nothing is saved:
   * the phrase is gone after a reload. Returns the item number of the phrase.
   */
  async choosePhrase(text) {
    const phrase = text.trim().slice(0, MAX_PHRASE_LENGTH);
    if (!phrase) return -1;
    this._leaveLab();
    const known = this.u.find(phrase);            // a stored word, or a phrase typed earlier
    if (known >= 0) {
      this.select(known);
      return known;
    }
    if (this.u.count >= this.u.capacity) throw new Error('there is no room for more phrases; reload the page to start again');
    const vector = await this.embed.text(phrase);
    const index = this.u.add({ label: phrase, vec: vector, kind: KIND.USER_TEXT, now: this.time, extraLayouts: this._extraLayouts() });
    this.env.shockwave(index, this.u.categories[this.u.cats[index]].rgb);
    this.select(index);
    return index;
  }

  /** Fly the camera to item `index`. Returns a promise that resolves on arrival. */
  travelTo(index, distance) {
    const position = this.u.position(index);
    // photos are looked at from a little closer than words
    const usualDistance = isImageKind(this.u.kind[index]) ? IMAGE_VIEW_DISTANCE : TEXT_VIEW_DISTANCE;
    this.rig.autoRotate = false;
    return this.rig.travelTo(position, distance ?? usualDistance);
  }

  /** Fly the camera to where the whole of category number `category` is in view. */
  travelToCategory(category) {
    const { pos, spread } = this.u.centroids();
    const middle = new THREE.Vector3(pos[category * 3], pos[category * 3 + 1], pos[category * 3 + 2]);
    this.rig.autoRotate = false;
    return this.rig.travelTo(middle, Math.max(CATEGORY_MIN_DISTANCE, spread[category] * CATEGORY_DISTANCE_FACTOR));
  }

  /** Legend filter: show only one category. Choosing the same category again shows all. */
  setCategory(category) {
    if (state.category === category) state.category = -1;
    else state.category = category;
    this.shared.uCat.value = state.category;
    bus.emit('category', state.category);
    if (state.category >= 0) this.travelToCategory(category);
  }

  // ----------------------------------------------------------- mode/layout

  /** Switch between 'llm' (the LLM Lab), 'explore', 'fusion', 'layers' and 'lens'. */
  setMode(mode) {
    if (mode === state.mode) return;
    const previous = state.mode;
    state.mode = mode;
    const u = this.u;

    this._leaveMode(previous);
    // Layers and Lens put the items somewhere else: go back to the chosen layout,
    // unless the new mode has positions of its own.
    const hadOwnPositions = previous === 'layers' || previous === 'lens';
    const keepsOwnPositions = mode === 'layers' || (mode === 'lens' && this.lens);
    if (hadOwnPositions && !keepsOwnPositions) {
      u.morphTo(u.layouts[state.layout], MODE_MORPH_SECONDS);
    }
    this.labels.showClusters = true;

    this._enterMode(mode);
    this._refreshStates();
    if (mode === 'llm') {
      this.labels.showNear = false;
      this.labels.showClusters = false;
    }
    bus.emit('mode', mode);
  }

  /** Undo what the previous mode had set up. */
  _leaveMode(previous) {
    if (previous === 'fusion') {
      this.stopFusionRide();
      this.fusion.group.visible = false;
      this.planets.lightOverride = null;
      if (state.selected >= 0) this.select(state.selected, { silent: true });   // restore its arcs and planets
      else this.planets.setSelection(-1, []);
    }
    if (previous === 'layers') {
      this.layerPlaying = false;
      this.targets.imageFade = 1;
    }
    if (previous === 'lens') {
      this.axis.mesh.visible = false;
      this.labels.set('tags', []);
    }
    if (previous === 'llm') {
      this.lab.exit();
      this._showUniverse(true);
      this.rig.reset();
      this.rig.autoRotate = true;                // the map turns slowly until the viewer touches it
    }
  }

  /** Set up the mode we are entering. */
  _enterMode(mode) {
    const u = this.u;
    if (mode === 'fusion') {
      this.fusion.group.visible = this.fusion.active;
      if (!this.fusion.active) {
        // nothing chosen yet: blend the selected concept (or "doctor") with "robot" (or "human")
        const first = state.selected >= 0 ? state.selected : u.find('doctor');
        const second = u.find('robot') === first ? u.find('human') : u.find('robot');
        if (first >= 0 && second >= 0) this.setFusion(first, second);
      } else {
        this._afterFusionChange();
      }
    }
    if (mode === 'layers') {
      // images have no per-layer positions, so they fade out; start at the last layer
      this.targets.imageFade = 0;
      this.layer = u.meta.nLayers - 1;
      u.morphTo(u.layerLayouts[this.layer], MODE_MORPH_SECONDS);
    }
    if (mode === 'lens' && this.lens) this._showLens();
    if (mode === 'llm') {
      this.clearSelection();
      this.hover(-1);
      if (state.category >= 0) this.setCategory(state.category);   // clear the legend filter
      this._showUniverse(false);
      this.lab.enter();
    }
  }

  /** Show or hide everything that belongs to the CLIP universe (the sky stays). */
  _showUniverse(isVisible) {
    const parts = [this.cloud.mesh, this.images.mesh, this.planets.group, this.links.mesh, this.env.nebulae];
    for (const part of parts) part.visible = isVisible;
    document.getElementById('legend').hidden = !isVisible;
  }

  /** Choose the 3D layout: 'umap' or 'pca'. */
  setLayout(name) {
    if (!this.u.layouts[name]) return;
    const changed = state.layout !== name;
    state.layout = name;
    this.u.setTrustLayout(name);
    // modes that show other positions are left, so that the chosen layout is what is on screen
    if (state.mode === 'layers' || state.mode === 'lens' || state.mode === 'llm') this.setMode('explore');
    else if (changed) this.u.morphTo(this.u.layouts[name], LAYOUT_MORPH_SECONDS);
    bus.emit('layout', name);
    if (state.selected >= 0) bus.emit('select', state.selected);
  }

  /** Honesty view: colour every star by how well the 3D map keeps its true neighbours. */
  setHonesty(isOn) {
    state.honesty = isOn;
    this.targets.honesty = isOn ? 1 : 0;
    this.env.nebulaTarget = isOn ? 0.25 : 1;       // the coloured clouds are dimmed so the star colours can be read
    bus.emit('honesty', isOn);
  }

  /** Switch the camera between orbiting and free flight. */
  toggleFly() {
    this.rig.setMode(this.rig.mode === 'fly' ? 'orbit' : 'fly');
    this.rig.autoRotate = false;
  }

  /** Switch the glow around bright things on or off. */
  toggleBloom() {
    this.bloomOn = !this.bloomOn;
    this.bloom.enabled = this.bloomOn;
  }

  // ---------------------------------------------------------------- fusion

  /** Blend items `first` and `second`. `frame: false` leaves the camera where it is. */
  setFusion(first, second, { frame = true } = {}) {
    if (first < 0 || second < 0 || first === second) return;
    this.fusion.set(first, second);
    this._afterFusionChange();
    if (frame && state.mode === 'fusion' && !this.fusionPlaying) this.frameFusion();
  }

  /** Move the camera so the whole path from A to B is in view, seen from the side. */
  frameFusion() {
    const fusion = this.fusion;
    if (!fusion.active) return;
    const positionA = this.u.position(fusion.A);
    const positionB = this.u.position(fusion.B);
    // the point to look at: the average of A, B and the middle of the path
    const lookAt = fusion.curve.getPoint(0.5, new THREE.Vector3()).add(positionA).add(positionB).multiplyScalar(1 / 3);
    const chord = positionB.clone().sub(positionA);          // the straight line from A to B
    const chordDirection = chord.clone().normalize();

    // Look at the path from the side the camera is already on, at a right angle to the chord:
    // take the direction to the camera and remove the part of it that runs along the chord.
    const toCamera = this.camera.position.clone().sub(lookAt);
    toCamera.addScaledVector(chordDirection, -toCamera.dot(chordDirection));
    if (toCamera.lengthSq() < 1e-4) toCamera.set(0, 1, 0);
    toCamera.normalize();
    const distance = Math.max(FUSION_MIN_DISTANCE, chord.length() * FUSION_DISTANCE_FACTOR);

    // shift the framing down so the path sits in the upper part of the screen, clear of the control bar
    // ("up on the screen" is the world's up with the part towards the camera removed)
    const screenUp = new THREE.Vector3(0, 1, 0).addScaledVector(toCamera, -toCamera.y).normalize();
    lookAt.addScaledVector(screenUp, -distance * FUSION_FRAME_DROP);
    this.rig.autoRotate = false;
    return this.rig.travelToPose(lookAt.clone().addScaledVector(toCamera, distance), lookAt, FUSION_FRAME_SECONDS);
  }

  /** In Fusion mode a click on a star replaces one end of the blend: first A, then B, then A again. */
  pickFusionEndpoint(index) {
    const fusion = this.fusion;
    // if the clicked star is already the other end, the two ends swap
    if (this.fusionSlot === 0) this.setFusion(index, fusion.B === index ? fusion.A : fusion.B);
    else this.setFusion(fusion.A === index ? fusion.B : fusion.A, index);
    this.fusionSlot = 1 - this.fusionSlot;
  }

  /** Move the blend along the path: 0 = all A, 1 = all B. */
  setFusionAlpha(alpha) {
    this.fusion.setAlpha(clamp01(alpha));
    this._afterFusionChange(true);
  }

  /** After the blend changed: light up what it is closest to and tell the context bar. */
  _afterFusionChange(alphaOnly = false) {
    const fusion = this.fusion;
    if (!fusion.active || state.mode !== 'fusion') return;
    this.links.clear();
    this.planets.selected = -1;
    this.planets.neighbours = fusion.results;
    this.planets.lightOverride = fusion.probe.position;      // the spheres are lit from the probe
    this._refreshStates();
    bus.emit('fusion', { alphaOnly });
  }

  /** Ride the path from A to B with the camera following. */
  playFusion() {
    if (!this.fusion.active) return;
    this.setFusionAlpha(0);
    this.fusionPlaying = true;
    this.rig.setFollow(this.fusion.pose);
    bus.emit('fusion', { alphaOnly: true });
  }

  /** End the ride and give the camera back. */
  stopFusionRide() {
    if (!this.fusionPlaying) return;
    this.fusionPlaying = false;
    this.rig.clearFollow();
    bus.emit('fusion', { alphaOnly: true });
  }

  // ---------------------------------------------------------------- layers

  /** Show the words as they are after layer `layer` of the text model. 2.5 means halfway between layers 2 and 3. */
  setLayer(layer) {
    const u = this.u;
    const topLayer = u.meta.nLayers - 1;
    this.layer = Math.min(topLayer, Math.max(0, layer));
    const below = Math.floor(this.layer);
    const above = Math.min(topLayer, below + 1);
    u.setBlend(u.layerLayouts[below], u.layerLayouts[above], this.layer - below);
    bus.emit('layer', this.layer);
  }

  /** Play through the layers from the first to the last. */
  playLayers() {
    this.setLayer(0);
    this.layerPlaying = true;
  }

  // ------------------------------------------------------------------ lens

  /** Vector for a phrase: an existing concept if there is one, otherwise ask the model. */
  async vectorFor(text) {
    const index = this.u.find(text);
    if (index >= 0) return this.u.space.vec(index);
    return this.embed.text(text);
  }

  /** Semantic Lens: re-sort the universe along the direction from one idea to another. */
  async applyLens(from, to) {
    const u = this.u;
    const [fromVector, toVector] = await Promise.all([this.vectorFor(from), this.vectorFor(to)]);
    // the axis: the direction from one idea to the other in 512 dimensions, scaled to length 1
    const axis = new Float32Array(u.space.dim);
    for (let j = 0; j < axis.length; j++) axis[j] = toVector[j] - fromVector[j];
    normalize(axis);

    // The dot product of an item with the axis says how far along the axis it lies (its projection).
    const count = u.count;
    const score = Float32Array.from(u.space.sims(axis).subarray(0, count));
    this._buildLensLayout(score, count);

    // the text concepts furthest towards each end of the axis
    const ranked = [];
    for (let i = 0; i < count; i++) {
      if (!isImageKind(u.kind[i])) ranked.push(i);
    }
    ranked.sort((first, second) => score[second] - score[first]);
    this.lens = { from, to, high: ranked.slice(0, LENS_EXTREMES), low: ranked.slice(-LENS_EXTREMES).reverse() };
    if (state.mode === 'lens') this._showLens();
    bus.emit('lens', this.lens);
    return this.lens;
  }

  /** The lens layout: x = position along the axis, y and z = a flattened copy of the UMAP layout. */
  _buildLensLayout(score, count) {
    const u = this.u;
    // Scores are turned into z-scores, (score - mean) / standard deviation, so that the
    // picture has the same width whatever the two ideas are.
    let mean = 0;
    for (let i = 0; i < count; i++) mean += score[i];
    mean /= count;
    let deviation = 0;
    for (let i = 0; i < count; i++) deviation += (score[i] - mean) ** 2;
    deviation = Math.sqrt(deviation / count) || 1;

    const umap = u.layouts.umap;
    const layout = u.layouts.lens ?? new Float32Array(u.capacity * 3);
    for (let i = 0; i < count; i++) {
      const z = Math.max(-LENS_MAX_Z, Math.min(LENS_MAX_Z, (score[i] - mean) / deviation));
      layout[i * 3] = z * LENS_UNITS_PER_Z;
      layout[i * 3 + 1] = umap[i * 3 + 1] * LENS_FLATTEN;
      layout[i * 3 + 2] = umap[i * 3 + 2] * LENS_FLATTEN;
    }
    u.layouts.lens = layout;
  }

  /** Move the items into the lens layout and draw the axis with a label at each end. */
  _showLens() {
    const u = this.u;
    const { from, to } = this.lens;
    u.morphTo(u.layouts.lens, LAYOUT_MORPH_SECONDS);
    // the axis: a straight tube along x, given as 17 points
    const points = new Float32Array((LENS_AXIS_SEGMENTS + 1) * 3);
    for (let n = 0; n <= LENS_AXIS_SEGMENTS; n++) {
      points[n * 3] = LENS_AXIS_START + LENS_AXIS_LENGTH * (n / LENS_AXIS_SEGMENTS);
    }
    this.axis.write(0, points, 0.3, new THREE.Color(0x78e5d7), new THREE.Color(0xb4a2ff), 1, 0);
    this.axis.commit(1);
    this.axis.material.uniforms.uPulses.value = 12;
    this.axis.mesh.visible = true;
    this.labels.set('tags', [
      { pos: [-LENS_TAG_X, 0, 0], text: `◀ ${from}`, cls: 'tag' },
      { pos: [LENS_TAG_X, 0, 0], text: `${to} ▶`, cls: 'tag' },
    ]);
    this.labels.showClusters = false;
    this.rig.travelToPose(new THREE.Vector3(0, 55, 275), new THREE.Vector3(0, 0, 0));
  }

  /** Remove the lens: the items go back to the chosen layout. */
  clearLens() {
    this.lens = null;
    this.axis.mesh.visible = false;
    this.labels.set('tags', []);
    this.labels.showClusters = true;
    this.u.morphTo(this.u.layouts[state.layout], LENS_CLEAR_SECONDS);
    bus.emit('lens', null);
  }

  // ---------------------------------------------------- search and growth

  /** Embed any phrase and light up the closest things in the universe. */
  async semanticSearch(query) {
    this._leaveLab();
    const u = this.u;
    const vec = await this.embed.text(query);
    const hits = u.nearest(vec);
    if (state.selected >= 0) this._hideBoard();
    state.selected = -1;
    state.neighbours = [];
    this.searchHits = hits;
    this._refreshStates();
    // fly to where the phrase would sit if it were on the map: among its nearest text concepts
    const { pos } = place(u.space, vec, u.cur, { skip: (j) => isImageKind(u.kind[j]), anchor: NEW_ITEM_ANCHOR });
    this.rig.autoRotate = false;
    this.rig.travelTo(new THREE.Vector3(...pos), SEARCH_VIEW_DISTANCE);
    bus.emit('search', { query, hits, vec });
    return hits;
  }

  /** The layouts, besides the standard ones, in which a new item also needs a position. */
  _extraLayouts() {
    if (this.u.layouts.lens) return [this.u.layouts.lens];
    return [];
  }

  /**
   * Add a brand-new concept to the universe. Returns its index.
   * persist   remember it in this browser
   * announce  show it off: shockwave, select it and fly to it (not when restoring saved items)
   */
  async addConcept(label, vec, { persist = true, announce = true } = {}) {
    if (announce) this._leaveLab();
    label = label.trim().slice(0, 80);
    const existing = this.u.find(label);
    if (existing >= 0) {
      this.select(existing);
      return existing;
    }
    vec = vec ?? await this.embed.text(label);
    const index = this.u.add({
      label, vec, kind: KIND.USER_TEXT,
      now: announce ? this.time : LONG_AGO,
      extraLayouts: this._extraLayouts(),
    });
    if (persist) this._persist({ label, kind: 'text', vec });
    if (announce) {
      this.env.shockwave(index, this.u.categories[this.u.cats[index]].rgb);
      this.select(index);
    }
    bus.emit('added', index);
    return index;
  }

  /** Add an uploaded image. It is embedded locally and never leaves the browser. */
  async addImage(file) {
    this._leaveLab();
    const bitmap = await createImageBitmap(file);
    const vec = await this.embed.image(file);
    const tile = this.images.addUserImage(bitmap);
    const thumb = this.images.userThumb(tile);
    // the file name without its ending is the label
    const label = (file.name || 'your image').replace(/\.[^.]+$/, '').slice(0, 40) || 'your image';
    const index = this._insertUserImage({ label, vec, tile, thumb, now: this.time });
    this._persist({ label, kind: 'image', vec, thumb });
    this.env.shockwave(index, this.u.categories[this.u.cats[index]].rgb);
    this.select(index);
    bus.emit('added', index);
    return index;
  }

  /** Add an image item whose picture is already in the user atlas. */
  _insertUserImage({ label, vec, tile, thumb, now = LONG_AGO }) {
    const index = this.u.add({ label, vec, kind: KIND.USER_IMAGE, tile, now, extraLayouts: this._extraLayouts() });
    this.userThumbs.set(index, thumb);
    return index;
  }

  /** Small image URL for an image item (curated or uploaded), or null for text. */
  thumb(index) {
    const kind = this.u.kind[index];
    if (kind === KIND.IMAGE) return new URL(`images/${index - this.u.nText}.webp`, DATA_URL).href;
    if (kind === KIND.USER_IMAGE) return this.userThumbs.get(index) ?? null;
    return null;
  }

  /** Author, licence and source of a curated photo, or null for anything else. */
  credit(index) {
    if (this.u.kind[index] === KIND.IMAGE) return this.u.credits[index - this.u.nText];
    return null;
  }

  // Additions are kept in localStorage so they survive a reload. This is a
  // convenience only: if storage is unavailable the app works without it.
  _persist(item) {
    this.userItems.push({ ...item, vec: encodeVec(item.vec) });
    if (this.userItems.length > MAX_SAVED_ITEMS) this.userItems.shift();       // the oldest one is forgotten
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(this.userItems));
    } catch { /* storage full or blocked */ }
  }

  /** Put back the concepts and images that were saved in this browser. */
  async _restoreUserItems() {
    let saved = [];
    try {
      saved = JSON.parse(localStorage.getItem(STORE_KEY) ?? '[]');
    } catch {
      return;
    }
    if (!Array.isArray(saved)) return;
    for (const item of saved) {
      try {
        const vec = decodeVec(item.vec);
        if (vec.length !== this.u.space.dim || typeof item.label !== 'string') continue;
        if (item.kind === 'image' && item.thumb) {
          const picture = new Image();
          picture.src = item.thumb;
          await picture.decode();
          const tile = this.images.addUserImage(picture);
          this._insertUserImage({ label: item.label, vec, tile, thumb: item.thumb });
        } else {
          await this.addConcept(item.label, vec, { persist: false, announce: false });
        }
        this.userItems.push(item);
      } catch { /* skip a damaged entry */ }
    }
  }

  /** Forget everything the user added, and start again. */
  clearUserItems() {
    try {
      localStorage.removeItem(STORE_KEY);
    } catch { /* nothing to clear */ }
    location.reload();
  }
}

/** A vector as text, so it can be stored: its bytes written in base64. */
function encodeVec(vector) {
  const bytes = new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength);
  let binary = '';
  for (let n = 0; n < bytes.length; n++) binary += String.fromCharCode(bytes[n]);
  return btoa(binary);
}

/** The reverse of encodeVec: base64 text back to a vector. */
function decodeVec(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let n = 0; n < binary.length; n++) bytes[n] = binary.charCodeAt(n);
  return new Float32Array(bytes.buffer);
}
