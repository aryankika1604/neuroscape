// Planets and suns. Lighting is written out by hand rather than using a built-in
// material: ambient + Lambert diffuse + Blinn-Phong specular + Fresnel rim, lit by a
// point light at the selected concept.
// Written with AI assistance (Claude Code).

import { noise } from './noise.glsl.js';

export const planetVertex = /* glsl */ `
attribute vec3 aColor;
attribute float aSeed;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vObj;
varying vec3 vColor;
varying float vSeed;

void main() {
  vec4 world = modelMatrix * instanceMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  // instance matrices are rotation * uniform scale, so the upper 3x3 is enough for normals
  vNormal = normalize(mat3(modelMatrix) * mat3(instanceMatrix) * normal);
  vObj = position;
  vColor = aColor;
  vSeed = aSeed;
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const planetFragment = /* glsl */ `
uniform vec3 uLightPos;
uniform vec3 uLightColor;
uniform float uLightPower;
uniform float uAmbient;

varying vec3 vWorld;
varying vec3 vNormal;
varying vec3 vObj;
varying vec3 vColor;
varying float vSeed;

${noise}

void main() {
  vec3 N = normalize(vNormal);
  vec3 V = normalize(cameraPosition - vWorld);
  vec3 toLight = uLightPos - vWorld;
  float dist = length(toLight);
  vec3 L = toLight / max(dist, 1e-4);
  vec3 H = normalize(L + V);

  // procedural surface: latitude bands warped by noise, unique per planet
  vec3 sp = vObj * 2.2 + vSeed * 50.0;
  float warp = fbm(sp);
  float bands = 0.5 + 0.5 * sin(vObj.y * 7.0 + warp * 6.0 + vSeed * 20.0);
  vec3 albedo = mix(vColor * 0.45, mix(vColor, vec3(1.0), 0.25), bands);
  albedo *= 0.8 + 0.4 * fbm(sp * 2.7);

  float atten = uLightPower / (1.0 + 0.0009 * dist * dist);
  float diffuse = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 48.0) * step(0.0, dot(N, L));
  float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  vec3 col = albedo * (uAmbient + diffuse * atten * uLightColor)
           + uLightColor * spec * 0.45 * atten
           + vColor * rim * 0.55;
  gl_FragColor = vec4(col, 1.0);
}
`;

export const sunVertex = /* glsl */ `
varying vec3 vObj;
varying vec3 vNormal;
varying vec3 vWorld;
void main() {
  vObj = position;
  vec4 world = modelMatrix * vec4(position, 1.0);
  vWorld = world.xyz;
  vNormal = normalize(mat3(modelMatrix) * normal);
  gl_Position = projectionMatrix * viewMatrix * world;
}
`;

export const sunFragment = /* glsl */ `
uniform vec3 uColor;
uniform float uTime;
varying vec3 vObj;
varying vec3 vNormal;
varying vec3 vWorld;

${noise}

void main() {
  vec3 V = normalize(cameraPosition - vWorld);
  float n = fbm(vObj * 3.0 + vec3(0.0, uTime * 0.35, uTime * 0.2));
  float cells = fbm(vObj * 7.0 - vec3(uTime * 0.25));
  float heat = 0.55 + 0.9 * n * cells * 2.0;
  float limb = pow(max(dot(normalize(vNormal), V), 0.0), 0.6);   // limb darkening
  vec3 col = mix(uColor, vec3(1.0, 0.97, 0.9), 0.45) * heat * (0.55 + 0.75 * limb) * 1.05;
  gl_FragColor = vec4(col, 1.0);
}
`;
