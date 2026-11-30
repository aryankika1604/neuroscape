// Textured billboards for image items. One instanced quad; the instance index is the
// item index, so it shares the universe's arrays (non-image instances are clipped away
// in the vertex shader). Uploaded images are painted into a second, canvas-backed atlas.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { imageVertex, imageFragment } from '../shaders/image.glsl.js';
import { USER_ATLAS } from './universe.js';
import { DATA_URL } from '../data/loader.js';

export class ImageCloud {
  constructor(universe, shared, renderer) {
    this.u = universe;
    const quad = new THREE.PlaneGeometry(1, 1);
    const g = new THREE.InstancedBufferGeometry();
    g.index = quad.index;
    g.setAttribute('position', quad.attributes.position);
    g.setAttribute('uv', quad.attributes.uv);
    g.setAttribute('iA', universe.attribute('a', true));
    g.setAttribute('iB', universe.attribute('b', true));
    g.setAttribute('iColor', universe.attribute('color', true));
    g.setAttribute('iTile', universe.attribute('tile', true));
    g.setAttribute('iKind', universe.attribute('kind', true));
    g.setAttribute('iState', universe.attribute('state', true));
    g.setAttribute('iBirth', universe.attribute('birth', true));
    g.setAttribute('iId', universe.attribute('id', true));
    g.setAttribute('iCat', universe.attribute('cat', true));
    this.geometry = g;

    // Atlas of the curated images (built by pipeline/build.py).
    const blank = new THREE.DataTexture(new Uint8Array([20, 28, 44, 255]), 1, 1);
    blank.needsUpdate = true;
    this.atlas = blank;
    const at = universe.meta.atlas;
    if (at) {
      new THREE.TextureLoader().load(new URL(at.file, DATA_URL).href, (tex) => {
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        this.material.uniforms.uAtlas.value = tex;
        this.atlas = tex;
      });
    }

    // Atlas for images the user drops in. It is a canvas, re-uploaded when it changes.
    this.userCanvas = document.createElement('canvas');
    this.userCanvas.width = this.userCanvas.height = USER_ATLAS.size;
    this.userCtx = this.userCanvas.getContext('2d');
    this.userCtx.fillStyle = '#141c2c';
    this.userCtx.fillRect(0, 0, USER_ATLAS.size, USER_ATLAS.size);
    this.userTexture = new THREE.CanvasTexture(this.userCanvas);
    this.userTexture.colorSpace = THREE.SRGBColorSpace;
    this.userSlots = 0;

    this.material = new THREE.ShaderMaterial({
      vertexShader: imageVertex,
      fragmentShader: imageFragment,
      uniforms: {
        ...shared,
        uImgSize: { value: 3.4 },
        uAtlas: { value: this.atlas },
        uUserAtlas: { value: this.userTexture },
      },
    });

    this.mesh = new THREE.Mesh(g, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
  }

  get size() { return this.material.uniforms.uImgSize.value; }

  /** Paint an image (anything drawImage accepts) into the next free user tile. Returns its UV rect. */
  addUserImage(source) {
    const { tile, cols, size } = USER_ATLAS;
    const slot = this.userSlots % (cols * cols);
    this.userSlots++;
    const col = slot % cols, row = Math.floor(slot / cols);
    const w = source.videoWidth || source.naturalWidth || source.width;
    const h = source.videoHeight || source.naturalHeight || source.height;
    const s = Math.min(w, h);
    this.userCtx.drawImage(source, (w - s) / 2, (h - s) / 2, s, s, col * tile, row * tile, tile, tile);
    this.userTexture.needsUpdate = true;
    const n = size / tile;
    return [col / n, 1 - (row + 1) / n, 1 / n, 1 / n];
  }

  /** Small data-URL thumbnail of a user tile, for the side panel and persistence. */
  userThumb(tileRect) {
    const { tile, size } = USER_ATLAS;
    const n = size / tile;
    const col = Math.round(tileRect[0] * n), row = Math.round((1 - tileRect[1]) * n - 1);
    const c = document.createElement('canvas');
    c.width = c.height = tile;
    c.getContext('2d').drawImage(this.userCanvas, col * tile, row * tile, tile, tile, 0, 0, tile, tile);
    return c.toDataURL('image/jpeg', 0.8);
  }

  update() {
    this.geometry.instanceCount = this.u.count;
  }
}
