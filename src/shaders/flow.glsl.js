// Energy-flow shader for generated tube geometry (connections, fusion path, lens axis).
// uv.x runs along the tube, uv.y around it. Pulses travel along uv.x.
// Written with AI assistance (Claude Code).

export const flowVertex = /* glsl */ `
attribute vec3 aColorA, aColorB;
attribute vec2 aParam;        // x = strength (0..1), y = phase

varying vec2 vUv;
varying vec3 vColorA, vColorB;
varying vec2 vParam;

void main() {
  vUv = uv;
  vColorA = aColorA;
  vColorB = aColorB;
  vParam = aParam;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

export const flowFragment = /* glsl */ `
uniform float uTime, uReveal, uOpacity, uPulses, uSpeed, uMarker;

varying vec2 vUv;
varying vec3 vColorA, vColorB;
varying vec2 vParam;

void main() {
  float u = vUv.x;
  if (u > uReveal) discard;                       // grows out from the source
  vec3 col = mix(vColorA, vColorB, smoothstep(0.0, 1.0, u));

  // travelling pulses
  float w = fract(u * uPulses - uTime * uSpeed + vParam.y);
  float pulse = smoothstep(0.0, 0.12, w) * smoothstep(0.5, 0.12, w);
  float shade = 0.65 + 0.35 * sin(vUv.y * 6.28318);  // cheap cylindrical shading
  float ends = smoothstep(0.0, 0.04, u) * smoothstep(1.0, 0.96, u);
  float head = smoothstep(0.06, 0.0, uReveal - u) * step(uReveal, 0.999);

  // optional bright marker at position uMarker along the tube (fusion probe)
  float mark = uMarker >= 0.0 ? smoothstep(0.02, 0.0, abs(u - uMarker)) : 0.0;

  float a = (0.28 + 0.9 * pulse + 1.5 * head + 2.0 * mark) * shade * ends * (0.35 + 0.65 * vParam.x) * uOpacity;
  gl_FragColor = vec4(col + vec3(pulse * 0.25 + mark), a);
}
`;
