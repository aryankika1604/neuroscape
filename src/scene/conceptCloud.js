// Every item in the universe as one THREE.Points draw call.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { pointVertex, pointFragment } from '../shaders/point.glsl.js';

export class ConceptCloud {
  constructor(universe, shared) {
    this.u = universe;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', universe.attribute('a'));
    g.setAttribute('posB', universe.attribute('b'));
    g.setAttribute('aColor', universe.attribute('color'));
    g.setAttribute('aKind', universe.attribute('kind'));
    g.setAttribute('aState', universe.attribute('state'));
    g.setAttribute('aSeed', universe.attribute('seed'));
    g.setAttribute('aBirth', universe.attribute('birth'));
    g.setAttribute('aId', universe.attribute('id'));
    g.setAttribute('aCat', universe.attribute('cat'));
    g.setAttribute('aTrust', universe.attribute('trust'));
    this.geometry = g;

    this.material = new THREE.ShaderMaterial({
      vertexShader: pointVertex,
      fragmentShader: pointFragment,
      uniforms: { ...shared, uSize: { value: 1.25 } },
      blending: THREE.AdditiveBlending,
      transparent: true,
      depthWrite: false,
    });

    this.mesh = new THREE.Points(g, this.material);
    this.mesh.frustumCulled = false;   // positions are computed in the shader
    this.mesh.renderOrder = 2;
  }

  update() {
    this.geometry.setDrawRange(0, this.u.count);
  }
}
