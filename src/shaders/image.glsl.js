// Image billboards: one instanced quad per item, expanded in view space so it always
// faces the camera, textured from an atlas with a per-instance UV rectangle.
// Written with AI assistance (Claude Code).

export const imageVertex = /* glsl */ `
attribute vec3 iA, iB, iColor;
attribute vec4 iTile;
attribute float iKind, iState, iBirth, iId, iCat;

uniform float uMix, uTime, uImgSize, uFocus, uHoverId, uCat, uImageFade;

varying vec2 vUv;
varying vec2 vQuad;
varying vec3 vColor;
varying float vDim;
varying float vUser;
varying float vDepth;
varying float vHot;

void main() {
  bool isImage = iKind == 1.0 || iKind == 3.0;
  if (!isImage || uImageFade < 0.01) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }

  vec3 centre = mix(iA, iB, uMix);
  vec4 mv = modelViewMatrix * vec4(centre, 1.0);

  float s = uImgSize * uImageFade;
  float dim = 1.0;
  float hot = 0.0;
  if (iState < 0.5) dim = mix(1.0, 0.2, uFocus);
  if (uCat >= 0.0 && abs(iCat - uCat) > 0.5) dim *= 0.15;
  if (iState > 0.5 && iState < 1.5) { s *= 1.6; hot = 0.6; }
  if (iState > 1.5 && iState < 2.5) { s *= 2.0; hot = 1.0; }
  if (iState > 2.5) { s *= 1.8; hot = 0.8; }
  if (abs(iId - uHoverId) < 0.5) { s *= 1.35; dim = max(dim, 0.95); hot = max(hot, 0.7); }

  // pop in with a small overshoot
  float born = clamp((uTime - iBirth) / 1.0, 0.0, 1.0);
  s *= born * (1.0 + 0.6 * sin(born * 3.14159) * (1.0 - born));

  mv.xy += position.xy * s;     // billboard: offset in view space, so the quad faces the camera
  gl_Position = projectionMatrix * mv;

  vUv = iTile.xy + (uv * 0.97 + 0.015) * iTile.zw;
  vQuad = position.xy * 2.0;
  vColor = iColor;
  vDim = dim;
  vUser = iKind == 3.0 ? 1.0 : 0.0;
  vDepth = -mv.z;
  vHot = hot;
}
`;

export const imageFragment = /* glsl */ `
uniform sampler2D uAtlas;
uniform sampler2D uUserAtlas;

varying vec2 vUv;
varying vec2 vQuad;
varying vec3 vColor;
varying float vDim;
varying float vUser;
varying float vDepth;
varying float vHot;

void main() {
  // rounded rectangle (signed distance), discard outside
  float r = 0.22;
  vec2 q = abs(vQuad) - (1.0 - r);
  float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
  if (d > 0.0) discard;

  vec3 tex = vUser > 0.5 ? texture2D(uUserAtlas, vUv).rgb : texture2D(uAtlas, vUv).rgb;
  float frame = smoothstep(-0.11, -0.07, d);
  // Photos are kept under the bloom threshold so they stay readable (bright backgrounds
  // would otherwise glow white), and fade with distance so the stars carry the overview.
  vec3 photo = min(tex * 0.62, vec3(0.5));
  vec3 col = mix(photo, vColor * (0.75 + 0.55 * vHot), frame);
  col *= vDim * mix(1.0, 0.4, smoothstep(110.0, 420.0, vDepth));
  gl_FragColor = vec4(col, 1.0);
}
`;
