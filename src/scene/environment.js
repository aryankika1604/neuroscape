// Skybox, category nebulae and birth shockwaves.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import {
  skyVertex, skyFragment, nebulaVertex, nebulaFragment, ringVertex, ringFragment,
} from '../shaders/env.glsl.js';

export class Environment {
  constructor(universe) {
    this.u = universe;
    this.group = new THREE.Group();

    // --- skybox: a cube drawn at infinite distance with a procedural shader
    this.skyMaterial = new THREE.ShaderMaterial({
      vertexShader: skyVertex,
      fragmentShader: skyFragment,
      uniforms: { uTime: { value: 0 } },
      side: THREE.BackSide,
      depthWrite: false,
    });
    this.sky = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), this.skyMaterial);
    this.sky.frustumCulled = false;
    this.sky.renderOrder = -10;
    this.group.add(this.sky);

    // --- nebulae: one soft billboard per category, at the category's centroid
    const nc = universe.categories.length;
    const quad = new THREE.PlaneGeometry(1, 1);
    const g = new THREE.InstancedBufferGeometry();
    g.index = quad.index;
    g.setAttribute('position', quad.attributes.position);
    this.centres = new Float32Array(nc * 3);
    this.sizeSeed = new Float32Array(nc * 2);
    const colors = new Float32Array(nc * 3);
    universe.categories.forEach((c, i) => { colors.set([c.rgb.r, c.rgb.g, c.rgb.b], i * 3); this.sizeSeed[i * 2 + 1] = i * 0.37 + 0.1; });
    this.attrCentre = new THREE.InstancedBufferAttribute(this.centres, 3).setUsage(THREE.DynamicDrawUsage);
    this.attrSize = new THREE.InstancedBufferAttribute(this.sizeSeed, 2).setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('aCentre', this.attrCentre);
    g.setAttribute('aSizeSeed', this.attrSize);
    g.setAttribute('aColor', new THREE.InstancedBufferAttribute(colors, 3));
    g.instanceCount = nc;
    this.nebulaMaterial = new THREE.ShaderMaterial({
      vertexShader: nebulaVertex,
      fragmentShader: nebulaFragment,
      uniforms: { uTime: { value: 0 }, uFade: { value: 1 } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });
    this.nebulae = new THREE.Mesh(g, this.nebulaMaterial);
    this.nebulae.frustumCulled = false;
    this.nebulae.renderOrder = -5;
    this.group.add(this.nebulae);

    // --- shockwave rings (a small pool)
    this.rings = [];
    for (let i = 0; i < 4; i++) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: ringVertex,
        fragmentShader: ringFragment,
        uniforms: { uCentre: { value: new THREE.Vector3() }, uRadius: { value: 1 }, uColor: { value: new THREE.Color() }, uLife: { value: 1 } },
        blending: THREE.AdditiveBlending, transparent: true, depthWrite: false,
      });
      const mesh = new THREE.Mesh(quad, mat);
      mesh.frustumCulled = false;
      mesh.visible = false;
      mesh.renderOrder = 4;
      this.group.add(mesh);
      this.rings.push({ mesh, mat, life: 1, index: -1 });
    }
    this.nebulaFade = 1;
    this.nebulaTarget = 1;
    this._stamp = -1;
  }

  /** Expanding ring at item `index` (follows it while the universe morphs). */
  shockwave(index, color) {
    const ring = this.rings.reduce((a, b) => (a.life > b.life ? a : b));
    ring.life = 0;
    ring.index = index;
    ring.mat.uniforms.uColor.value.copy(color);
    ring.mesh.visible = true;
  }

  update(dt, time) {
    const u = this.u;
    this.skyMaterial.uniforms.uTime.value = time;
    this.nebulaMaterial.uniforms.uTime.value = time;
    this.nebulaFade += (this.nebulaTarget - this.nebulaFade) * Math.min(1, dt * 3);
    this.nebulaMaterial.uniforms.uFade.value = this.nebulaFade;

    if (this._stamp !== u.stamp) {
      const { pos, spread } = u.centroids();
      this.centres.set(pos);
      for (let c = 0; c < spread.length; c++) this.sizeSeed[c * 2] = Math.max(30, spread[c] * 3.4);
      this.attrCentre.needsUpdate = true;
      this.attrSize.needsUpdate = true;
      this._stamp = u.stamp;
    }

    for (const ring of this.rings) {
      if (ring.life >= 1) { ring.mesh.visible = false; continue; }
      ring.life = Math.min(1, ring.life + dt / 1.8);
      u.position(ring.index, ring.mat.uniforms.uCentre.value);
      ring.mat.uniforms.uRadius.value = 2 + 26 * (1 - Math.pow(1 - ring.life, 3));
      ring.mat.uniforms.uLife.value = ring.life;
    }
  }
}
