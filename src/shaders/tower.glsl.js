// Shaders for the LLM Lab's tower view, written by hand.
//
//   floor   one translucent plane per layer: faint grid, brighter edge, the current floor
//           highlighted, far floors faded while the camera is parked at a floor
//   token   one lit sphere per token per floor. The lighting is the same Lambert +
//           Blinn-Phong + Fresnel-rim model as the planet shader, but without its noise
//           bands: here every visible difference between two spheres has to be data, so
//           the only thing that varies is emitted light, driven by one attribute
//   column  the tube joining a token's spheres on neighbouring floors
//   ring    a flat ring that marks the selected or hovered sphere
//
// uCut = (height, half-range): fragments further than half-range from that height are not
// drawn at all. When several towers are looked at close up, only the current floor and its
// neighbours are shown this way. Nothing is ever dimmed by distance: brightness is data.
//
// Written with AI assistance (Claude Code).

export const floorVertex = /* glsl */ `
attribute vec3 aColor;
attribute vec3 aInfo;        // x = floor number, y = width, z = depth (world units)

varying vec2 vPos;           // position on the floor in world units, from its corner
varying vec2 vSize;
varying float vFloor;
varying vec3 vColor;
varying float vY;

void main() {
  vSize = aInfo.yz;
  vPos = uv * vSize;
  vFloor = aInfo.x;
  vColor = aColor;
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vY = world.y;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const floorFragment = /* glsl */ `
uniform float uCurrent;      // the floor the viewer is on (fractional while travelling)
uniform float uFocus;        // 0 = overview (all floors equal), 1 = parked at a floor
uniform float uCell;         // grid spacing, world units
uniform float uOpacity;
uniform vec2 uCut;

varying vec2 vPos;
varying vec2 vSize;
varying float vFloor;
varying vec3 vColor;
varying float vY;

void main() {
  if (abs(vY - uCut.x) > uCut.y) discard;
  // anti-aliased grid lines: distance to the nearest line, measured in pixels
  vec2 cell = vPos / uCell;
  vec2 g = abs(fract(cell - 0.5) - 0.5) / max(fwidth(cell), vec2(1e-5));
  float grid = 1.0 - min(min(g.x, g.y), 1.0);

  // edge: distance to the border of the rectangle
  vec2 e = min(vPos, vSize - vPos);
  float edge = 1.0 - smoothstep(0.0, 0.3, min(e.x, e.y));

  float d = abs(vFloor - uCurrent);
  float here = 1.0 - smoothstep(0.0, 1.0, d);                    // 1 on the current floor
  float far = mix(1.0, 1.0 / (1.0 + 0.3 * d * d), uFocus);       // floors far from the viewer fade

  float a = (0.03 + 0.07 * grid + 0.4 * edge) * far;
  a += here * (0.07 + 0.14 * grid + 0.45 * edge);
  vec3 col = mix(vColor * 0.85, vec3(1.0), here * 0.3);
  gl_FragColor = vec4(col, a * uOpacity);
}
`;

export const tokenVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aGlow;       // 0..1, data: see tower.js

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vGlow;

void main() {
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  // instance matrices are translation * uniform scale, so the upper 3x3 is enough for normals
  vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vColor = aColor;
  vGlow = aGlow;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const tokenFragment = /* glsl */ `
uniform vec3 uLightDir;      // direction towards the light, world space
uniform float uAmbient;
uniform float uGlowGain;     // emitted light per unit of aGlow
uniform float uDim;          // 1 = normal, below 1 = a faint "ghost" copy
uniform vec2 uCut;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vColor;
varying float vGlow;

void main() {
  if (abs(vWorld.y - uCut.x) > uCut.y) discard;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 L = normalize(uLightDir);
  vec3 H = normalize(L + V);

  float diffuse = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 40.0) * step(0.0, dot(N, L));
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  // The surface is deliberately dark and identical for every sphere of a sentence ...
  vec3 base = vColor * 0.34;
  vec3 lit = base * (uAmbient + diffuse) + vec3(spec) * 0.1 + vColor * rim * 0.1;
  // ... so that emitted light, which is linear in the data value, is what the eye compares.
  vec3 glow = vColor * vGlow * uGlowGain;
  gl_FragColor = vec4((lit + glow) * uDim, 1.0);
}
`;

// Uses the vertex layout of TubeBatch (scene/tube.js): aColorA, aColorB, aParam.
export const columnVertex = /* glsl */ `
attribute vec3 aColorA, aColorB;
attribute vec2 aParam;       // x = strength (0..1, data), y = unused

varying vec2 vUv;
varying vec3 vColor;
varying float vStrength;
varying float vY;

void main() {
  vUv = uv;
  vColor = aColorB;
  vStrength = aParam.x;
  vec4 world = modelMatrix * vec4(position, 1.0);
  vY = world.y;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const columnFragment = /* glsl */ `
uniform float uBase;         // brightness of a column that carries no change at all
uniform float uGain;         // extra brightness per unit of strength
uniform float uDim;
uniform vec2 uCut;

varying vec2 vUv;
varying vec3 vColor;
varying float vStrength;
varying float vY;

void main() {
  if (abs(vY - uCut.x) > uCut.y) discard;
  float shade = 0.62 + 0.38 * sin(vUv.y * 6.28318);              // cheap cylindrical shading
  gl_FragColor = vec4(vColor * (uBase + uGain * vStrength) * shade * uDim, 1.0);
}
`;

export const ringVertex = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// A ring drawn on a camera-facing quad: uv is the distance from the centre.
export const ringFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uInner, uOuter, uOpacity;
varying vec2 vUv;
void main() {
  float r = length(vUv - 0.5) * 2.0;
  float w = fwidth(r);
  float a = smoothstep(uInner - w, uInner + w, r) * (1.0 - smoothstep(uOuter - w, uOuter + w, r));
  if (a < 0.01) discard;
  gl_FragColor = vec4(uColor, a * uOpacity);
}
`;
