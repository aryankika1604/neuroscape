// Procedural environment: a skybox with hashed stars and a galactic band,
// noise nebulae marking each category, and the shockwave used when a concept is born.
// Written with AI assistance (Claude Code).

import { noise } from './noise.glsl.js';

export const skyVertex = /* glsl */ `
varying vec3 vDir;
void main() {
  vDir = position;
  // rotation only: the sky follows the camera, so it is infinitely far away
  vec4 p = projectionMatrix * vec4(mat3(viewMatrix) * position, 1.0);
  gl_Position = p.xyww;   // depth = 1.0, behind everything
}
`;

export const skyFragment = /* glsl */ `
uniform float uTime;
varying vec3 vDir;

${noise}

float starLayer(vec3 dir, float scale, float density) {
  vec3 p = dir * scale;
  vec3 cell = floor(p);
  vec3 f = fract(p) - 0.5;
  vec3 h = hash33(cell);
  if (h.x > density) return 0.0;
  vec3 offset = (h - 0.5) * 0.7;
  float d = length(f - offset);
  float tw = 0.75 + 0.25 * sin(uTime * (0.6 + h.y * 2.0) + h.z * 40.0);
  return smoothstep(0.09 * (0.4 + h.z), 0.0, d) * tw;
}

void main() {
  vec3 dir = normalize(vDir);
  vec3 col = vec3(0.012, 0.018, 0.035);

  // galactic band: a tilted great circle thickened with noise
  vec3 axis = normalize(vec3(0.35, 0.9, 0.25));
  float band = exp(-pow(dot(dir, axis) * 3.2, 2.0));
  float dust = fbm(dir * 3.5 + 4.0);
  col += band * (0.25 + 0.75 * dust) * vec3(0.035, 0.045, 0.09);
  col += band * pow(dust, 3.0) * vec3(0.12, 0.06, 0.15);

  float stars = starLayer(dir, 60.0, 0.12) + 0.7 * starLayer(dir, 120.0, 0.16) + 0.45 * starLayer(dir, 240.0, 0.22 + band * 0.25);
  col += stars * mix(vec3(0.7, 0.8, 1.0), vec3(1.0, 0.9, 0.75), hash13(floor(dir * 60.0)));

  gl_FragColor = vec4(col, 1.0);
}
`;

export const nebulaVertex = /* glsl */ `
attribute vec3 aCentre, aColor;
attribute vec2 aSizeSeed;
uniform float uFade;
varying vec2 vUv;
varying vec3 vColor;
varying float vSeed;
varying float vFade;
void main() {
  vec4 mv = modelViewMatrix * vec4(aCentre, 1.0);
  mv.xy += position.xy * aSizeSeed.x;
  gl_Position = projectionMatrix * mv;
  vUv = position.xy * 2.0;
  vColor = aColor;
  vSeed = aSizeSeed.y;
  // fade out when the camera is inside the cloud so it never whites out the view
  vFade = uFade * smoothstep(aSizeSeed.x * 0.25, aSizeSeed.x * 1.1, -mv.z);
}
`;

export const nebulaFragment = /* glsl */ `
uniform float uTime;
varying vec2 vUv;
varying vec3 vColor;
varying float vSeed;
varying float vFade;

${noise}

void main() {
  float r = length(vUv);
  if (r > 1.0) discard;
  vec3 p = vec3(vUv * 1.6, vSeed * 10.0 + uTime * 0.02);
  float n = fbm(p + fbm(p * 1.7 + 3.0));
  float a = pow(1.0 - r, 1.6) * smoothstep(0.25, 0.8, n);
  gl_FragColor = vec4(vColor, a * 0.085 * vFade);
}
`;

export const ringVertex = /* glsl */ `
uniform vec3 uCentre;
uniform float uRadius;
varying vec2 vUv;
void main() {
  vec4 mv = modelViewMatrix * vec4(uCentre, 1.0);
  mv.xy += position.xy * uRadius * 2.0;
  gl_Position = projectionMatrix * mv;
  vUv = position.xy * 2.0;
}
`;

export const ringFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uLife;    // 0 at birth, 1 when gone
varying vec2 vUv;
void main() {
  float r = length(vUv);
  float ring = smoothstep(0.12, 0.0, abs(r - 0.85)) + 0.35 * smoothstep(0.3, 0.0, abs(r - 0.6));
  float a = ring * (1.0 - uLife) * (1.0 - uLife);
  if (a < 0.002) discard;
  gl_FragColor = vec4(mix(uColor, vec3(1.0), 0.4), a);
}
`;
