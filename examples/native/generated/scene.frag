#version 330 core
in vec3 vPosition, vNormal, vLocal;
in vec4 vColor, vTangent;
in vec2 vUv;
uniform vec4 uColor;
uniform sampler2D uTexture, uNormalMap, uSurfaceMap;  // surface: occlusion, roughness, metalness
uniform vec4 uSurface;  // factors for these, then the normal map's strength
uniform highp sampler2DShadow uShadowMap;
uniform mat4 uShadow;
uniform vec3 uEye, uLight, uPaving;  // paving: centre x and z, half its width
uniform vec4 uBodies[16];
uniform float uCutoff;
uniform sampler2D uBehind;  // the picture without the glass, with mipmaps
uniform vec3 uScreen;       // the size of a pixel in it, and the pixels of something a metre large a metre away
uniform bool uFlat, uGround, uSky, uGlass;
out vec4 color;

const float BLUR = 0.032, EXTENT = 11.0;  // metres
const vec3 SUN = vec3(0.76, 0.745, 0.72), SKY = vec3(0.33, 0.337, 0.348), BOUNCE = vec3(0.2, 0.196, 0.19);

float noise(vec2 p) { return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }

float sunlight(vec3 n) {
  // Lifted off the surface by as much as the blur reaches into it, or tilted faces would shadow themselves.
  float tilt = sqrt(1.0 - min(dot(n, uLight) * dot(n, uLight), 1.0));
  vec3 p = (uShadow * vec4(vPosition + n * (0.004 + BLUR * tilt), 1)).xyz * 0.5 + 0.5;
  if (any(greaterThan(abs(p - 0.5), vec3(0.49)))) return 1.0;
  float lit = 0.0, turn = noise(gl_FragCoord.xy) * 6.2832;
  for (int i = 0; i < 16; i++) {
    float a = float(i) * 2.39996 + turn;
    vec2 offset = vec2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / 16.0) * BLUR / EXTENT * 0.5;
    lit += texture(uShadowMap, vec3(p.xy + offset, p.z));
  }
  return lit / 16.0;
}

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float smoothNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
// Noise that turns into its average where it is finer than the pixels
float detail(vec2 p, float scale) {
  float width = length(fwidth(p)) * scale;
  return mix(smoothNoise(p * scale), 0.5, smoothstep(0.3, 1.0, width));
}

vec3 sky(vec3 d) {
  float up = max(d.y, 0.0);
  vec3 c = mix(vec3(0.56, 0.70, 0.83), vec3(0.13, 0.31, 0.62), pow(up, 0.55));
  vec2 plane = d.xz / (up + 0.12);
  float cloud = smoothNoise(plane * 1.3) * 0.55 + smoothNoise(plane * 2.9 + 7.0) * 0.3 + smoothNoise(plane * 6.3 + 3.0) * 0.15;
  c = mix(c, vec3(0.93, 0.94, 0.95), smoothstep(0.52, 0.8, cloud) * smoothstep(0.02, 0.3, up) * 0.85);
  return c + vec3(1.0, 0.86, 0.62) * pow(max(dot(d, uLight), 0.0), 600.0) * 3.0;
}

// Lines every metre that keep their average brightness when they get thinner than a pixel.
float grid(vec2 p) {
  const float WIDTH = 0.012;
  vec2 w = max(fwidth(p), 1e-5), drawn = clamp(vec2(WIDTH), w, vec2(0.5));
  vec2 line = 1.0 - smoothstep(drawn - w, drawn + w, abs(fract(p - 0.5) - 0.5) * 2.0);
  line = mix(line * WIDTH / drawn, vec2(WIDTH), clamp(w * 2.0 - 1.0, 0.0, 1.0));
  return max(line.x, line.y);
}

// Paving stones of a metre on grass
vec3 groundColor(vec2 p) {
  float patches = detail(p, 0.11) * 0.6 + detail(p + 31.0, 0.45) * 0.4, blades = detail(p, 9.0) * 0.5 + detail(p + 5.0, 27.0) * 0.5;
  vec3 grass = mix(vec3(0.075, 0.155, 0.035), vec3(0.17, 0.25, 0.06), patches) * (0.65 + 0.7 * blades);
  vec2 away = abs(p - uPaving.xy) - uPaving.z;
  float outside = max(away.x, away.y);
  if (outside > 0.5) return grass;
  float stone = hash(floor(p)), grain = detail(p, 14.0) * 0.6 + detail(p + 9.0, 50.0) * 0.4;
  vec3 paving = mix(vec3(0.33, 0.315, 0.29), vec3(0.44, 0.425, 0.395), stone) * (0.86 + 0.28 * grain);
  paving = mix(paving, vec3(0.13, 0.125, 0.115), grid(p));
  float edge = max(fwidth(outside), 0.004);
  return mix(paving, grass, smoothstep(-edge, edge, outside));
}

// Sky light blocked by the character, taken as one ball per bone.
float openSky(vec3 n) {
  float open = 1.0;
  for (int i = 0; i < 16; i++) {
    vec3 d = uBodies[i].xyz - vPosition;
    float r = uBodies[i].w, l2 = max(dot(d, d), r * r);
    open *= 1.0 - 0.8 * max(dot(n, d) / sqrt(l2), 0.0) * r * r / l2;
  }
  return open;
}

vec3 toSrgb(vec3 c) {
  return mix(12.92 * c, 1.055 * pow(max(c, 1e-5), vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}

// A photo studio: a large soft box overhead, a strip on either side, a dim room.
vec3 studio(vec3 d, float rough) {
  float soft = 0.06 + rough * 0.7;
  vec3 room = mix(BOUNCE * 0.9, SKY * 1.15, smoothstep(-0.35 - soft, 0.35 + soft, d.y));
  float top = smoothstep(0.80 - soft, 0.80 + soft, dot(d, normalize(vec3(0.25, 1.0, 0.35))));
  float turn = atan(d.x, d.z);
  float strips = (1.0 - smoothstep(0.20 - soft * 0.5, 0.20 + soft, abs(turn - 1.15)) + 0.6 * (1.0 - smoothstep(0.16 - soft * 0.5, 0.16 + soft, abs(turn + 1.5))))
               * (1.0 - smoothstep(0.75 - soft, 0.75 + soft, abs(d.y - 0.15)));
  return room + (vec3(1.5) * top + vec3(1.15) * strips) / (1.0 + 2.2 * rough);
}

// The normal map in the frame of the mesh's tangents, or of the UVs where it has none.
vec3 bumped(vec3 n) {
  vec3 t = vTangent.xyz, b;
  if (dot(t, t) > 1e-8) {
    t = normalize(t - n * dot(n, t));
    b = cross(n, t) * vTangent.w;
  } else {
    vec3 px = dFdx(vPosition), py = dFdy(vPosition);
    vec2 ux = dFdx(vUv), uy = dFdy(vUv);
    vec3 a = cross(py, n), c = cross(n, px);
    t = a * ux.x + c * uy.x;
    b = -(a * ux.y + c * uy.y);
    float size = max(dot(t, t), dot(b, b));
    if (size < 1e-20) return n;
    t *= inversesqrt(size); b *= inversesqrt(size);
  }
  vec3 m = texture(uNormalMap, vUv).xyz * 2.0 - 1.0;
  return normalize(t * m.x * uSurface.w + b * m.y * uSurface.w + n * m.z);
}

// Frosted glass: a blurred, tinted view of what is behind it, and the light that it scatters
vec3 frosted(vec3 n) {
  vec3 v = normalize(uEye - vPosition), tint = mix(vec3(1), vColor.rgb / max(max(vColor.r, vColor.g), vColor.b), 0.42);
  float nv = abs(dot(n, v)), blur = clamp(0.10 * uScreen.z / length(uEye - vPosition), 2.0, 48.0), turn = noise(gl_FragCoord.xy) * 6.2832;
  vec3 behind = vec3(0);
  for (int i = 0; i < 12; i++) {
    float a = float(i) * 2.39996 + turn;
    vec2 at = gl_FragCoord.xy + vec2(cos(a), sin(a)) * sqrt((float(i) + 0.5) / 12.0) * blur;
    behind += pow(textureLod(uBehind, at * uScreen.xy, max(log2(blur) - 1.6, 0.0)).rgb, vec3(2.2));
  }
  float grain = smoothNoise(vPosition.xy * 90.0 + vPosition.z * 70.0) * 0.6 + smoothNoise(vPosition.zy * 210.0 + vPosition.x * 190.0) * 0.4;
  grain = mix(grain, 0.5, smoothstep(4.0, 14.0, length(uEye - vPosition)));
  float through = 0.5 + 0.5 * dot(n, uLight);  // light from either side
  vec3 milk = (SUN * 0.55 * (0.35 + 0.65 * through) + SKY * 1.1) * mix(vec3(0.85), vColor.rgb, 0.45);
  float edge = pow(1.0 - nv, 3.0), shine = pow(max(dot(n, normalize(v + uLight)), 0.0), 40.0);
  vec3 c = mix(behind / 12.0 * tint * 0.86, milk, 0.24 + 0.1 * (grain - 0.5));
  return mix(c, vec3(0.72, 0.80, 0.88), edge * 0.45) + SUN * shine * 0.35;
}

void main() {
  if (uSky) { color = vec4(toSrgb(min(sky(normalize(vPosition - uEye)), 1.0)), 1); return; }
  vec3 facing = normalize(cross(dFdx(vPosition), dFdy(vPosition)));  // always towards the eye
  vec3 n = uFlat ? facing : normalize(vNormal);
  // Seen from behind. Not by the triangle alone, as those between two levels of detail may be turned away a little.
  if (dot(n, facing) < 0.0 && dot(n, uEye - vPosition) < 0.0) n = -n;
  if (uGlass) { color = vec4(toSrgb(frosted(n)) + (noise(gl_FragCoord.xy + 7.0) - 0.5) / 255.0, 1); return; }
  float shadow = dot(n, uLight) > 0.0 ? sunlight(n) : 0.0;
  vec3 even = n;
  if (uSurface.w > 0.0 && !uGround) n = bumped(n);
  float sun = max(dot(n, uLight), 0.0) * shadow;

  vec3 c;
  if (uGround) {
    c = groundColor(vLocal.xz) * (SUN * sun + SKY * 1.12 * openSky(n));
  } else {
    vec4 albedo = uColor * vColor * texture(uTexture, vUv);
    if (albedo.a < uCutoff) discard;
    vec3 surface = texture(uSurfaceMap, vUv).rgb;
    float open = mix(1.0, surface.r, uSurface.x), rough = clamp(surface.g * uSurface.y, 0.045, 1.0), metal = surface.b * uSurface.z;
    // Detail smaller than a pixel turns into roughness instead of sparkle.
    vec3 dx = dFdx(n), dy = dFdy(n);
    float a = sqrt(min(pow(rough, 4.0) + min(0.5 * (dot(dx, dx) + dot(dy, dy)), 0.18), 1.0)), a2 = a * a;
    rough = sqrt(a);
    vec3 v = normalize(uEye - vPosition), h = normalize(v + uLight), f0 = mix(vec3(0.04), albedo.rgb, metal);
    float nv = max(dot(n, v), 1e-3), nh = max(dot(n, h), 0.0), q = nh * nh * (a2 - 1.0) + 1.0;
    float spread = a2 / (3.14159 * q * q);                                              // GGX
    float mask = 0.5 / (sun * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(sun * sun * (1.0 - a2) + a2) + 1e-4);
    vec3 fresnel = f0 + (1.0 - f0) * pow(1.0 - max(dot(v, h), 0.0), 5.0);
    vec3 mirror = f0 + (max(vec3(1.0 - rough), f0) - f0) * pow(1.0 - nv, 5.0);
    vec3 ambient = mix(BOUNCE, SKY, n.y * 0.5 + 0.5) * 1.12 * open;
    vec3 r = reflect(-v, n);
    c = albedo.rgb * (1.0 - metal) * (SUN * sun + ambient) + SUN * 3.14159 * sun * min(spread * mask, 40.0) * fresnel
      + studio(r, rough) * mirror * open * clamp(1.0 + dot(r, even) * 1.5, 0.0, 1.0);
  }
  color = vec4(toSrgb(c) + (noise(gl_FragCoord.xy + 7.0) - 0.5) / 255.0, uColor.a);
}
