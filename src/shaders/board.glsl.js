// Shaders of the target board (src/scene/board.js): the faint rings that show how alike
// a word is to the word in the middle.

// Vertex shader: the board is one flat square. Nothing special happens here; the place
// inside the square (uv, from 0 to 1) is handed on to the fragment shader.
export const boardVertex = /* glsl */ `
varying vec2 vUv;

void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

// Fragment shader: draws thin rings at equal steps from the middle to the rim, and a very
// faint disc under them. uRingStep is the step as a share of the radius (0.2 = five rings).
export const boardFragment = /* glsl */ `
uniform float uRingStep;
uniform float uOpacity;
uniform vec3 uColor;

varying vec2 vUv;

void main() {
  vec2 fromCentre = vUv * 2.0 - 1.0;          // -1..1 across the square
  float radius = length(fromCentre);          // 0 in the middle, 1 at the rim
  // fwidth = how much the radius changes from one pixel to the next, so "onePixel" is the
  // width of a pixel in the same units as radius. The lines keep the same thickness on
  // screen however far away or tilted the board is.
  float onePixel = fwidth(radius);
  if (radius > 1.0 + onePixel) discard;

  // distance to the nearest ring: fract() repeats the pattern once per step
  float steps = radius / uRingStep;
  float toRing = abs(fract(steps + 0.5) - 0.5) * uRingStep;
  // 1 on the line, fading to 0 over one pixel on each side (this is the anti-aliasing)
  float line = 1.0 - smoothstep(onePixel * 0.6, onePixel * 1.6, toRing);
  if (steps < 0.5) line = 0.0;                // no ring in the very middle

  float disc = 0.05 * (1.0 - radius);         // faint fill, a little brighter towards the middle
  float alpha = (line * 0.2 + disc) * uOpacity;
  gl_FragColor = vec4(uColor, alpha);
}
`;
