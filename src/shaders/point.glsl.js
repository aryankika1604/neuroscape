// Star shader: every concept is one GL point.
//  - position is a blend of two layouts (the morph mechanism)
//  - size is attenuated by perspective by hand: world size * (viewport px / 2 tan(fov/2)) / view depth
//  - state (selected / neighbour / search hit / dimmed) is a per-vertex attribute
// Written with AI assistance (Claude Code).

export const pointVertex = /* glsl */ `
attribute vec3 posB;
attribute vec3 aColor;
attribute float aKind, aState, aSeed, aBirth, aId, aCat, aTrust;

uniform float uMix, uTime, uScale, uSize, uFocus, uHonesty, uHoverId, uCat, uImageFade;

varying vec3 vColor;
varying float vAlpha;
varying float vCore;

vec3 trustColor(float t) {
  vec3 lo = vec3(1.0, 0.25, 0.25), mid = vec3(1.0, 0.75, 0.28), hi = vec3(0.2, 0.95, 0.72);
  return t < 0.5 ? mix(lo, mid, t * 2.0) : mix(mid, hi, t * 2.0 - 1.0);
}

void main() {
  vec3 p = mix(position, posB, uMix);
  // slow drift so the universe never looks frozen
  p += 0.35 * vec3(sin(uTime * 0.41 + aSeed * 40.0), cos(uTime * 0.37 + aSeed * 71.0), sin(uTime * 0.29 + aSeed * 113.0));

  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;

  bool isImage = aKind == 1.0 || aKind == 3.0;
  bool isUser = aKind >= 2.0;

  float size = uSize * (0.8 + 0.5 * aSeed);
  float alpha = 0.6;
  float core = 0.6;
  vec3 col = mix(aColor, trustColor(aTrust), uHonesty);

  if (isUser) { core = 1.0; size *= 1.3; }

  float dim = 1.0;
  if (aState < 0.5) dim = mix(1.0, 0.14, uFocus);
  if (uCat >= 0.0 && abs(aCat - uCat) > 0.5) dim *= 0.1;
  if (aState > 0.5 && aState < 1.5) { size *= 1.8; core = 1.0; alpha = 1.0; }
  if (aState > 1.5 && aState < 2.5) { size *= 3.6; core = 1.0; alpha = 1.0; }
  if (aState > 2.5) { size *= 2.2; core = 1.0; alpha = 1.0; col = mix(col, vec3(1.0), 0.3); }
  if (abs(aId - uHoverId) < 0.5) { size *= 1.9; core = 1.0; dim = max(dim, 0.9); alpha = max(alpha, 0.8); }

  float born = clamp((uTime - aBirth) / 1.6, 0.0, 1.0);
  size *= mix(5.0, 1.0, born);

  // An image is drawn by its billboard (imageCloud.js), so its point is switched off.
  if (isImage) { alpha = 0.0; core = 0.0; }

  float twinkle = 0.86 + 0.14 * sin(uTime * (1.3 + aSeed * 2.0) + aSeed * 90.0);
  float px = size * uScale / max(-mv.z, 0.1);
  gl_PointSize = clamp(px, 1.8, 260.0);

  vColor = col;
  vAlpha = alpha * dim * twinkle * clamp(px / 1.8, 0.3, 1.0);
  vCore = core * (0.4 + 0.6 * dim);
}
`;

export const pointFragment = /* glsl */ `
varying vec3 vColor;
varying float vAlpha;
varying float vCore;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float d = length(c);
  if (d > 1.0 || vAlpha < 0.004) discard;
  float halo = pow(1.0 - d, 3.0);
  float core = smoothstep(0.34, 0.0, d);
  vec3 col = vColor * halo + mix(vColor, vec3(1.0), 0.75) * core * vCore;
  gl_FragColor = vec4(col, vAlpha);
}
`;
