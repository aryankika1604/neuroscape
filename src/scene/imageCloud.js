// Textured billboards for image items. One instanced quad; the instance index is the
// item index, so it shares the universe's arrays (non-image instances are clipped away
// in the vertex shader). Uploaded images are painted into a second, canvas-backed atlas.

import * as THREE from 'three';
import { imageVertex, imageFragment } from '../shaders/image.glsl.js';
import { USER_ATLAS } from './universe.js';
import { DATA_URL } from '../data/loader.js';

const IMAGE_SIZE = 3.4;                        // side of a photo in world units
const BLANK_PIXEL = [20, 28, 44, 255];         // dark blue, shown until the atlas has loaded
const USER_ATLAS_BACKGROUND = '#141c2c';
const MAX_ANISOTROPY = 8;                      // keeps photos sharp when seen at a slant
const THUMB_QUALITY = 0.8;                     // JPEG quality of the small copies kept for the side panel

export class ImageCloud {
  /** `shared` holds the uniforms that every material of the universe uses (see app.js). */
  constructor(universe, shared, renderer) {
    this.u = universe;
    this.geometry = this._buildGeometry(universe);
    this._loadAtlas(universe, renderer);
    this._createUserAtlas();

    this.material = new THREE.ShaderMaterial({
      vertexShader: imageVertex,
      fragmentShader: imageFragment,
      uniforms: {
        ...shared,
        uImgSize: { value: IMAGE_SIZE },
        uAtlas: { value: this.atlas },
        uUserAtlas: { value: this.userTexture },
      },
    });

    this.mesh = new THREE.Mesh(this.geometry, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 1;
  }

  /** One square, drawn once per item ("instanced"), with the universe's arrays as per-item data. */
  _buildGeometry(universe) {
    const quad = new THREE.PlaneGeometry(1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = quad.index;
    geometry.setAttribute('position', quad.attributes.position);
    geometry.setAttribute('uv', quad.attributes.uv);
    geometry.setAttribute('iA', universe.attribute('a', true));
    geometry.setAttribute('iB', universe.attribute('b', true));
    geometry.setAttribute('iColor', universe.attribute('color', true));
    geometry.setAttribute('iTile', universe.attribute('tile', true));
    geometry.setAttribute('iKind', universe.attribute('kind', true));
    geometry.setAttribute('iState', universe.attribute('state', true));
    geometry.setAttribute('iBirth', universe.attribute('birth', true));
    geometry.setAttribute('iId', universe.attribute('id', true));
    geometry.setAttribute('iCat', universe.attribute('cat', true));
    return geometry;
  }

  /** Atlas of the curated images (built by pipeline/build.py): one big picture with every photo as a tile. */
  _loadAtlas(universe, renderer) {
    const blank = new THREE.DataTexture(new Uint8Array(BLANK_PIXEL), 1, 1);
    blank.needsUpdate = true;
    this.atlas = blank;
    const atlasInfo = universe.meta.atlas;
    if (!atlasInfo) return;
    // The picture arrives later; until then the blank texture is shown.
    new THREE.TextureLoader().load(new URL(atlasInfo.file, DATA_URL).href, (texture) => {
      texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = Math.min(MAX_ANISOTROPY, renderer.capabilities.getMaxAnisotropy());
      texture.minFilter = THREE.LinearMipmapLinearFilter;
      this.material.uniforms.uAtlas.value = texture;
      this.atlas = texture;
    });
  }

  /** Atlas for images the user drops in. It is a canvas, re-uploaded when it changes. */
  _createUserAtlas() {
    this.userCanvas = document.createElement('canvas');
    this.userCanvas.width = USER_ATLAS.size;
    this.userCanvas.height = USER_ATLAS.size;
    this.userCtx = this.userCanvas.getContext('2d');
    this.userCtx.fillStyle = USER_ATLAS_BACKGROUND;
    this.userCtx.fillRect(0, 0, USER_ATLAS.size, USER_ATLAS.size);
    this.userTexture = new THREE.CanvasTexture(this.userCanvas);
    this.userTexture.colorSpace = THREE.SRGBColorSpace;
    this.userSlots = 0;              // how many user images have been painted so far
  }

  /** Side of a photo in world units. */
  get size() { return this.material.uniforms.uImgSize.value; }

  /**
   * Paint an image (anything drawImage accepts) into the next free user tile.
   * Returns its rectangle in texture coordinates: [left, bottom, width, height], each from 0 to 1.
   */
  addUserImage(source) {
    const { tile, cols, size } = USER_ATLAS;
    // when all tiles are used, the oldest ones are painted over
    const slot = this.userSlots % (cols * cols);
    this.userSlots++;
    const column = slot % cols;
    const row = Math.floor(slot / cols);
    // take the largest centred square of the source, so the picture is not squashed
    const width = source.videoWidth || source.naturalWidth || source.width;
    const height = source.videoHeight || source.naturalHeight || source.height;
    const side = Math.min(width, height);
    this.userCtx.drawImage(source, (width - side) / 2, (height - side) / 2, side, side, column * tile, row * tile, tile, tile);
    this.userTexture.needsUpdate = true;
    // texture coordinates start at the bottom, canvas rows at the top: hence 1 - ...
    const tilesPerSide = size / tile;
    return [column / tilesPerSide, 1 - (row + 1) / tilesPerSide, 1 / tilesPerSide, 1 / tilesPerSide];
  }

  /** Small data-URL thumbnail of a user tile, for the side panel and persistence. */
  userThumb(tileRect) {
    const { tile, size } = USER_ATLAS;
    const tilesPerSide = size / tile;
    // the reverse of the last line of addUserImage: from texture coordinates back to column and row
    const column = Math.round(tileRect[0] * tilesPerSide);
    const row = Math.round((1 - tileRect[1]) * tilesPerSide - 1);
    const canvas = document.createElement('canvas');
    canvas.width = tile;
    canvas.height = tile;
    canvas.getContext('2d').drawImage(this.userCanvas, column * tile, row * tile, tile, tile, 0, 0, tile, tile);
    return canvas.toDataURL('image/jpeg', THUMB_QUALITY);
  }

  /** Called every frame: one instance per item. */
  update() {
    this.geometry.instanceCount = this.u.count;
  }
}
