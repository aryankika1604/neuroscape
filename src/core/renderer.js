// WebGL renderer, camera and the bloom post-processing chain.
// Written with AI assistance (Claude Code).

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

export function createRenderer(canvas) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setClearColor(0x050810, 1);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 6000);
  camera.position.set(0, 45, 270);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.55, 0.5, 0.32);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const view = { width: 1, height: 1, dpr: 1, scale: 1 };

  function resize() {
    const w = canvas.clientWidth || window.innerWidth;
    const h = canvas.clientHeight || window.innerHeight;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    renderer.setPixelRatio(dpr);
    renderer.setSize(w, h, false);
    composer.setPixelRatio(dpr);
    composer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    view.width = w; view.height = h; view.dpr = dpr;
    updateScale();
  }

  // Pixels covered by one world unit at view depth 1. Point sizes and the picker both use it.
  function updateScale() {
    view.scale = (view.height * view.dpr) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
  }

  window.addEventListener('resize', resize);
  resize();

  return { renderer, scene, camera, composer, bloom, view, resize, updateScale };
}
