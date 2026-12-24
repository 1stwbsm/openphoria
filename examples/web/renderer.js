// A small WebGL2 renderer: skinned glTF meshes and simple shapes on paving and grass, under one shadowed light and a sky.
// Every matrix, skin joints and plain objects alike, goes into one float texture, so there is no joint limit
// and a single vertex shader.
import { readAccessor } from '../../src/runtime/js/index.js';
import { coarser, figurePiece, inView, patch, pieces, prepare, sides, TOLERANCE } from './detail.js';
import { add, cross, dot, mad, mident, minv, mmul, mul, norm, sub } from '../../src/gp/math.js';

export const LIGHT = norm([0.45, 1, 0.55]);     // towards the light
export const SHADOW_SIZE = 4096, SHADOW_EXTENT = 11;  // pixels at most, metres to each side of the character
const FOV = 0.6;
const ATTRIBUTES = ['POSITION', 'NORMAL', 'COLOR_0', 'JOINTS_0', 'WEIGHTS_0', 'TANGENT'];  // by location, then the UVs

export const VERTEX = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPosition;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec4 aColor;
layout(location = 3) in vec4 aJoints;
layout(location = 4) in vec4 aWeights;
layout(location = 5) in vec4 aTangent;
layout(location = 6) in vec2 aUv;
uniform highp sampler2D uMatrices;
uniform int uBase;
uniform mat4 uViewProj;
// For splitting triangles, see detail.js: into how many parts, the first triangle, and the pixels of a metre one metre away
// by the pixels that an edge may be off
uniform int uLevel, uFirst, uStride;
uniform float uDetail;
uniform vec3 uEye;
uniform highp sampler2D uVertices;
uniform highp usampler2D uTriangles;
out vec3 vPosition, vNormal, vLocal;
out vec4 vColor, vTangent;
out vec2 vUv;

struct Point { vec3 position, normal, local; vec4 color, tangent; vec2 uv; };

mat4 matrixAt(float joint) {
  int i = uBase + int(joint + 0.5);
  ivec2 p = ivec2((i & 63) * 4, i >> 6);
  return mat4(texelFetch(uMatrices, p, 0), texelFetch(uMatrices, p + ivec2(1, 0), 0),
              texelFetch(uMatrices, p + ivec2(2, 0), 0), texelFetch(uMatrices, p + ivec2(3, 0), 0));
}
Point place(vec3 position, vec3 normal, vec4 color, vec4 joints, vec4 weights, vec4 tangent, vec2 uv) {
  vec4 w = weights / max(dot(weights, vec4(1)), 1e-6);
  mat4 m = matrixAt(joints.x) * w.x;
  if (w.y > 0.0) m += matrixAt(joints.y) * w.y;
  if (w.z > 0.0) m += matrixAt(joints.z) * w.z;
  if (w.w > 0.0) m += matrixAt(joints.w) * w.w;
  // The cofactor matrix: right for non-uniform scale too.
  vec3 n = mat3(cross(m[1].xyz, m[2].xyz), cross(m[2].xyz, m[0].xyz), cross(m[0].xyz, m[1].xyz)) * normal;
  return Point((m * vec4(position, 1)).xyz, n, position, color, vec4(mat3(m) * tangent.xyz, tangent.w), uv);
}

vec4 texel(int i) { return texelFetch(uVertices, ivec2(i & 1023, i >> 10), 0); }
uvec4 triangle(int i) { return texelFetch(uTriangles, ivec2(i & 1023, i >> 10), 0); }
Point corner(uint vertex) {
  int i = int(vertex) * uStride;
  vec4 p = texel(i), n = texel(i + 1);
  bool all = uStride > 3;
  Point c = place(p.xyz, n.xyz, texel(i + 2), all ? texel(i + 4) : vec4(0), all ? texel(i + 5) : vec4(1, 0, 0, 0), all ? texel(i + 3) : vec4(0, 0, 0, 1), vec2(p.w, n.w));
  c.normal /= max(length(c.normal), 1e-20);
  return c;
}

// The way from one end of an edge back to the planes at its other end, with the normals n and m: the same for (m, n)
vec3 pull(vec3 v, vec3 n, vec3 m) {
  float c = dot(n, m), h = dot(v, n), k = dot(v, m);
  if (c > 0.94) { vec3 both = normalize(n + m); return both * dot(v, both); }
  if (c < -0.9) return (n * h + m * k) * 0.5;
  return (n * (h - c * k) + m * (k - c * h)) / (1.0 - c * c);
}

// A point with the barycentric coordinates b moves by b[k] * b[l] * curve[k] for each edge from k to l. On an edge that
// depends on nothing but the edge, so that there are no gaps to the triangle on its other side.
Point split() {
  ivec3 c = ivec3(uLevel - int(aPosition.x) - int(aPosition.y), int(aPosition.x), int(aPosition.y));
  int at = (uFirst + gl_InstanceID) * 3;
  uvec3 own = triangle(at).xyz;
  Point q[3] = Point[3](corner(own.x), corner(own.y), corner(own.z));
  vec3 b = vec3(c) / float(uLevel), curve[3], position;
  bool shared = false;
  for (int k = 0; k < 3; k++) {
    int l = (k + 1) % 3;
    curve[k] = vec3(0);
    if (c[k] == 0 || c[l] == 0) continue;
    uvec4 near = triangle(at + 1 + k / 2);
    uvec2 other = k == 1 ? near.zw : near.xy;
    vec3 m = q[k].normal, n = q[l].normal, v = q[k].position - q[l].position;
    if (other.x != own[k]) m = corner(other.x).normal;
    if (other.y != own[l]) n = corner(other.y).normal;
    curve[k] = 0.5 * (pull(v, q[k].normal, m) + pull(-v, q[l].normal, n));
    if (c[3 - k - l] > 0) continue;
    // On this edge: into as many parts as show, counted from the same end by both sides
    int from = k, to = l;
    if (v.x != 0.0 ? v.x > 0.0 : v.y != 0.0 ? v.y > 0.0 : v.z > 0.0) { from = l; to = k; }
    float far = max(distance((q[from].position + q[to].position) * 0.5, uEye), 0.05);
    float parts = clamp(ceil(sqrt(length(curve[k]) * 0.25 * uDetail / far)), 1.0, float(uLevel));
    b[to] = floor(float(c[to]) * parts / float(uLevel) + 0.5) / parts;
    b[from] = 1.0 - b[to];
    position = q[from].position * b[from] + q[to].position * b[to] + curve[k] * (b[from] * b[to]);  // rounded the same on both sides
    shared = true;
  }
  if (!shared) position = q[0].position * b.x + q[1].position * b.y + q[2].position * b.z + curve[0] * (b.x * b.y) + curve[1] * (b.y * b.z) + curve[2] * (b.z * b.x);
  return Point(position, q[0].normal * b.x + q[1].normal * b.y + q[2].normal * b.z, q[0].local * b.x + q[1].local * b.y + q[2].local * b.z,
    q[0].color * b.x + q[1].color * b.y + q[2].color * b.z, vec4(q[0].tangent.xyz * b.x + q[1].tangent.xyz * b.y + q[2].tangent.xyz * b.z, q[0].tangent.w),
    q[0].uv * b.x + q[1].uv * b.y + q[2].uv * b.z);
}

void main() {
  Point p;
  if (uLevel > 1) p = split();
  else p = place(aPosition, aNormal, aColor, aJoints, aWeights, aTangent, aUv);
  vPosition = p.position;
  vNormal = p.normal;
  vTangent = p.tangent;
  vLocal = p.local;
  vColor = p.color;
  vUv = p.uv;
  gl_Position = uViewProj * vec4(p.position, 1);
}`;

export const FRAGMENT = `#version 300 es
precision highp float;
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

const float BLUR = 0.032, EXTENT = ${SHADOW_EXTENT}.0;  // metres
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
}`;

const DEPTH_ONLY = `#version 300 es
void main() {}`;

export class Renderer {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { antialias: false, alpha: false });
    if (!gl) throw new Error('This demo needs WebGL2, which this browser or its graphics driver does not provide.');
    this.canvas = canvas;
    this.largest = Math.min(gl.getParameter(gl.MAX_RENDERBUFFER_SIZE), gl.getParameter(gl.MAX_TEXTURE_SIZE), ...gl.getParameter(gl.MAX_VIEWPORT_DIMS));
    this.main = this.#program(VERTEX, FRAGMENT);
    this.depth = this.#program(VERTEX, DEPTH_ONLY);
    // Constant values for attributes that a mesh lacks: white, and fully on the first matrix.
    gl.vertexAttrib4f(2, 1, 1, 1, 1);
    gl.vertexAttrib4f(4, 1, 0, 0, 0);
    gl.vertexAttrib4f(5, 0, 0, 0, 1);
    this.sharpen = gl.getExtension('EXT_texture_filter_anisotropic');
    gl.enable(gl.DEPTH_TEST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);

    this.white = this.#texture(new Uint8Array([255, 255, 255, 255]));
    this.plain = { normal: this.white, surfaceMap: this.white, surface: [0, 0.55, 0, 0] };
    this.matrices = gl.createTexture();
    this.shadowMap = gl.createTexture();
    const size = this.shadowSize = Math.min(SHADOW_SIZE, gl.getParameter(gl.MAX_TEXTURE_SIZE));
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, size, size);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE);
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    this.shadowTarget = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.shadowMap, 0);
    gl.drawBuffers([gl.NONE]);

    this.patches = [];         // by level, made when first used
    this.triangles = 0;        // that the last picture took, without its shadows
    this.nothing = this.#data(new Float32Array(4), new Uint32Array(4));
    this.ball = this.#refined(...sphere(36, 18));
    this.box = this.#mesh([new Float32Array([-1, -1, -1, 1, -1, -1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1])],
      [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5]);
    this.cylinder = this.#refined(...cylinder(24));
    this.ground = this.#mesh([new Float32Array([-1500, 0, -1500, -1500, 0, 1500, 1500, 0, 1500, 1500, 0, -1500])], [0, 1, 2, 0, 2, 3]);
    this.model = { draws: [], skins: [], nodes: [], owned: [] };
    // Pictures are made here: with smooth edges, then without for the glass and the canvas
    this.smooth = { target: gl.createFramebuffer(), color: gl.createRenderbuffer(), depth: gl.createRenderbuffer() };
    this.flat = { target: gl.createFramebuffer(), texture: null, width: 0, height: 0 };
  }

  // Starts a picture. Its buffers only ever grow, except to a new size of the canvas.
  #begin(width, height) {
    const { gl, smooth, flat, canvas } = this;
    if (flat.width !== canvas.width || flat.height !== canvas.height) {
      Object.assign(flat, { width: canvas.width, height: canvas.height });
      const samples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES));
      gl.bindFramebuffer(gl.FRAMEBUFFER, smooth.target);
      for (const [buffer, format, use] of [[smooth.color, gl.RGBA8, gl.COLOR_ATTACHMENT0], [smooth.depth, gl.DEPTH_COMPONENT24, gl.DEPTH_ATTACHMENT]]) {
        gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
        gl.renderbufferStorageMultisample(gl.RENDERBUFFER, samples, format, flat.width, flat.height);
        gl.framebufferRenderbuffer(gl.FRAMEBUFFER, use, gl.RENDERBUFFER, buffer);
      }
      gl.deleteTexture(flat.texture);
      flat.texture = gl.createTexture();
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, flat.texture);
      gl.texStorage2D(gl.TEXTURE_2D, 1 + Math.floor(Math.log2(Math.max(flat.width, flat.height))), gl.RGBA8, flat.width, flat.height);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, flat.target);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, flat.texture, 0);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, smooth.target);
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  }

  // From one framebuffer to another
  #copy(from, to, width, height) {
    const { gl } = this;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, from);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, to);
    gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
  }

  #finish(width, height) {
    this.#copy(this.smooth.target, this.flat.target, width, height);
    this.#copy(this.flat.target, null, width, height);
    this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
  }

  // Replaces the character. If this throws, the previous one stays.
  async setModel(glb) {
    const { json } = glb;
    const unsupported = (json.extensionsRequired ?? []).filter((name) => /draco|meshopt|basisu/i.test(name));
    if (unsupported.length) {
      throw new Error(`This file needs ${unsupported.join(', ')}. Export it again without mesh or texture compression.`);
    }
    const model = { draws: [], skins: [], nodes: [], owned: [] };
    try {
      await this.#readModel(glb, model);
    } catch (error) {
      this.#free(model);
      throw error;
    }
    this.#free(this.model);
    this.model = model;
  }

  async #readModel(glb, model) {
    const { json } = glb;
    let matrix = 0;
    const skinBase = (json.skins ?? []).map((skin) => {
      const inverse = skin.inverseBindMatrices === undefined ? null : readAccessor(glb, skin.inverseBindMatrices).array;
      model.skins.push({ joints: skin.joints, inverse });
      return (matrix += skin.joints.length) - skin.joints.length;
    });
    const textures = new Map();
    const read = async (info, srgb) => {
      if (!info) return this.white;
      const key = `${info.index} ${srgb}`;
      if (!textures.has(key)) textures.set(key, await this.#readTexture(glb, info.index, model, srgb));
      return textures.get(key);
    };
    const materials = [];
    for (const { pbrMetallicRoughness: pbr = {}, normalTexture, occlusionTexture, alphaMode, alphaCutoff = 0.5 } of json.materials ?? []) {
      const { baseColorTexture, metallicRoughnessTexture: surface, metallicFactor = 1, roughnessFactor = 1 } = pbr;
      // One set of UVs for all maps, and occlusion only where it shares the roughness map, as is usual.
      const uv = baseColorTexture?.texCoord ?? 0, usable = (info) => info && (info.texCoord ?? 0) === uv ? info : null;
      const normal = await read(usable(normalTexture), false), surfaceMap = await read(usable(surface), false);
      const occlusion = surface && occlusionTexture?.index === surface.index ? occlusionTexture.strength ?? 1 : 0;
      materials.push({
        color: pbr.baseColorFactor ?? [1, 1, 1, 1], uv: `TEXCOORD_${uv}`, texture: await read(baseColorTexture, true), normal, surfaceMap,
        surface: [occlusion, roughnessFactor, metallicFactor, normal === this.white ? 0 : normalTexture.scale ?? 1],
        cutoff: !alphaMode || alphaMode === 'OPAQUE' ? -1 : alphaCutoff,
      });
    }
    const plain = { ...this.plain, color: [1, 1, 1, 1], uv: 'TEXCOORD_0', texture: this.white, cutoff: -1 };
    const meshes = (json.meshes ?? []).map((mesh) => mesh.primitives
      .filter(({ mode = 4, attributes }) => mode >= 4 && attributes.POSITION !== undefined)
      .map(({ mode = 4, attributes, indices, material }) => {
        const { uv, ...look } = materials[material] ?? plain;
        const arrays = [...ATTRIBUTES, uv].map((name) =>
          attributes[name] === undefined ? null : new Float32Array(readAccessor(glb, attributes[name]).array));
        const colorSize = arrays[2] ? readAccessor(glb, attributes.COLOR_0).size : 4;
        const order = indices === undefined ? null : readAccessor(glb, indices).array;
        const geometry = order && arrays[1] && mode === 4 ? this.#refined(arrays, order, [0], colorSize, true) : this.#mesh(arrays, order, mode, colorSize);
        model.owned.push(geometry);
        return { mesh: geometry, ...look };
      }));
    json.nodes.forEach((node, index) => {
      if (node.mesh === undefined) return;
      let base = skinBase[node.skin];
      if (base === undefined) {
        model.nodes.push(index);
        base = matrix + model.nodes.length - 1;
      }
      for (const primitive of meshes[node.mesh]) model.draws.push({ ...primitive, base });
    });
    if (!model.draws.length) throw new Error('This file has no triangle meshes to draw.');
  }

  async #readTexture(glb, index, model, srgb) {
    const { json, bin } = glb, { gl } = this, { source, sampler } = json.textures[index];
    const image = json.images?.[source], view = json.bufferViews?.[image?.bufferView];
    let blob = null;
    if (view) {
      const bytes = ArrayBuffer.isView(bin) ? bin : new Uint8Array(bin), start = view.byteOffset ?? 0;
      blob = new Blob([bytes.subarray(start, start + view.byteLength)], { type: image.mimeType });
    } else if (image?.uri?.startsWith('data:')) {
      blob = await (await fetch(image.uri)).blob();
    }
    if (!blob) return this.white;  // an external file: a dropped .glb comes without it
    const plain = { premultiplyAlpha: 'none', colorSpaceConversion: 'none' };
    let bitmap = await createImageBitmap(blob, plain);
    // Browsers that resist fingerprinting allow only 2048 pixels, and a texture that is too large would be black.
    const max = gl.getParameter(gl.MAX_TEXTURE_SIZE), shrink = max / Math.max(bitmap.width, bitmap.height);
    if (shrink < 1) {
      const large = bitmap, size = (n) => Math.max(1, Math.floor(n * shrink));
      bitmap = await createImageBitmap(large, { ...plain, resizeWidth: size(large.width), resizeHeight: size(large.height), resizeQuality: 'high' });
      large.close();
    }
    const texture = this.#texture(bitmap, json.samplers?.[sampler], srgb);
    bitmap.close();
    model.owned.push({ texture });
    return texture;
  }

  #free({ owned }) {
    const { gl } = this;
    for (const { texture, array, detail, buffers = [] } of owned) {
      if (detail) for (const data of detail.data) gl.deleteTexture(data);
      gl.deleteTexture(texture ?? null);
      gl.deleteVertexArray(array ?? null);
      buffers.forEach((buffer) => gl.deleteBuffer(buffer));
    }
  }

  // The camera's position, axes and viewing ray for a point of the canvas in CSS pixels.
  camera({ target, yaw, pitch, distance, room = Infinity }) {
    const { clientWidth: width, clientHeight: height } = this.canvas, aspect = width / Math.max(height, 1);
    const back = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)];
    const eye = mad(target, back, Math.min(distance * Math.max(1, 0.72 / aspect), room));
    const right = norm(cross([0, 1, 0], back)), up = cross(back, right), tan = Math.tan(FOV / 2);
    const ray = (x, y) => norm(add(mul(back, -1),
      add(mul(right, (2 * x / width - 1) * tan * aspect), mul(up, (1 - 2 * y / height) * tan))));
    return { eye, target, right, up, back, aspect, tan, ray };
  }

  // nodeWorld is in the model's own units and axes, modelToWorld (rig.fromModel) takes it to metres with Y up.
  // The things that never move, as one mesh so that thousands cost as much as one: objects like those of render()
  // tubes: { points on the axis, radius, thick, colors }, water: { x, z, w, d, level }
  setMap(objects, tubes, water) {
    const shapes = { box: cube(), cylinder: cylinder(8), ball: sphere(24, 12), leaves: sphere(10, 5) };
    const part = () => ({ positions: [], normals: [], colors: [], indices: [], starts: [] }), flat = part(), round = part();
    for (const { mesh, matrix: m, color } of objects) {
      const { positions, normals, colors, indices, starts } = mesh === 'box' ? flat : round;
      const [[p, n], order] = shapes[mesh], first = positions.length / 3;
      starts.push(indices.length);
      const size = [0, 4, 8].map((c) => m[c] * m[c] + m[c + 1] * m[c + 1] + m[c + 2] * m[c + 2]);
      for (let i = 0; i < p.length; i += 3) {
        const at = [0, 1, 2].map((r) => m[r] * p[i] + m[r + 4] * p[i + 1] + m[r + 8] * p[i + 2] + m[r + 12]);
        const way = [0, 1, 2].map((r) => m[r] * n[i] / size[0] + m[r + 4] * n[i + 1] / size[1] + m[r + 8] * n[i + 2] / size[2]);
        positions.push(...at);
        normals.push(...norm(way));
        colors.push(...color);
      }
      for (const i of order) indices.push(first + i);
    }
    this.tubes = tubes.map((tube) => this.#refined(...tubeMesh(tube)));
    const { x, z, w, d, level } = water;
    this.water = [w, 0, 0, 0, 0, 0.001, 0, 0, 0, 0, d, 0, x, level, z, 1];
    const arrays = ({ positions, normals, colors }) => [positions, normals, colors].map((list) => new Float32Array(list));
    this.map = [this.#mesh(arrays(flat), flat.indices), this.#refined(arrays(round), round.indices, round.starts)];
  }

  // paving: [x, z, half its width].
  // figures: [{ nodeWorld, tint }], the characters, all with the same model.
  // objects: [{ mesh: 'ball' | 'box' | 'cylinder', matrix, color }], bodies: [x, y, z, radius] of each bone of one of them.
  render(camera, figures, modelToWorld, objects, bodies, paving) {
    const { gl, canvas } = this;
    // Some browsers allow only small pictures, such as 2048 pixels with protection against fingerprinting
    const scale = Math.min(window.devicePixelRatio || 1, 2, this.largest / Math.max(canvas.clientWidth, canvas.clientHeight, 1));
    const width = Math.max(1, Math.round(canvas.clientWidth * scale)), height = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });

    const { matrices, draws } = this.#pose(figures, modelToWorld);
    for (const { mesh, matrix, color } of objects) {
      draws.push({ ...this.plain, mesh: this[mesh], color, texture: this.white, cutoff: -1, base: matrices.push(matrix) - 1 });
    }
    const ground = { ...this.plain, mesh: this.ground, color: [1, 1, 1, 1], texture: this.white, cutoff: -1, ground: true,
      base: matrices.push(mident()) - 1 };
    for (const mesh of this.map ?? []) draws.push({ ...this.plain, mesh, color: [1, 1, 1, 1], texture: this.white, cutoff: -1, base: ground.base });
    const sky = { ...ground, mesh: this.box, ground: false, sky: true,
      base: matrices.push([900, 0, 0, 0, 0, 900, 0, 0, 0, 0, 900, 0, ...camera.eye, 1]) - 1 };

    const water = { ...ground, mesh: this.ground, ground: false, color: [0.05, 0.32, 0.42, 0.62], surface: [0, 0.34, 0, 0] };
    if (this.water) Object.assign(water, { mesh: this.box, base: matrices.push(this.water) - 1 });

    const pixels = height / 2 / camera.tan;
    this.#shade(camera, matrices, draws, pixels);
    this.#begin(width, height);
    gl.uniform3fv(this.main.uniforms.uPaving, paving);
    gl.uniform4fv(this.main.uniforms.uBodies, bodies.flat());
    const view = viewProjection(camera);
    this.#draw(this.main, view, [...draws, ground, sky]);
    if (this.water) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      this.#draw(this.main, view, [water]);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    if (this.tubes) {  // last, as they show a blurred picture of everything else
      this.#copy(this.smooth.target, this.flat.target, width, height);
      gl.activeTexture(gl.TEXTURE5);
      gl.bindTexture(gl.TEXTURE_2D, this.flat.texture);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.smooth.target);
      gl.uniform3f(this.main.uniforms.uScreen, 1 / width, 1 / height, pixels);
      this.#draw(this.main, view, this.tubes.map((mesh) => ({ ...ground, mesh, ground: false, glass: true })));
    }
    this.#finish(width, height);
  }

  // Head and shoulders of a figure, `size` pixels square, copied into a canvas of its own. top and bottom: points on the
  // body to fit in, yaw: where it looks. The next render() has to follow before the browser shows the page.
  portrait(figure, modelToWorld, { top, bottom, yaw }, size) {
    const { gl, canvas } = this;
    if (canvas.width < size || canvas.height < size) Object.assign(canvas, { width: Math.max(canvas.width, size), height: Math.max(canvas.height, size) });
    const camera = this.camera({ target: mad(bottom, sub(top, bottom), 0.52), yaw: yaw + 0.35, pitch: 0.06, distance: 1 });
    const distance = 0.62 * Math.hypot(...sub(top, bottom)) / camera.tan;
    Object.assign(camera, { aspect: 1, eye: mad(camera.target, camera.back, distance) });
    const { matrices, draws } = this.#pose([figure], modelToWorld);
    this.#shade(camera, matrices, draws, size / 2 / camera.tan);
    gl.clearColor(0.62, 0.68, 0.74, 1);
    this.#begin(size, size);
    this.#draw(this.main, viewProjection(camera), draws);
    this.#finish(size, size);
    const picture = Object.assign(document.createElement('canvas'), { width: size, height: size });
    picture.getContext('2d').drawImage(canvas, 0, canvas.height - size, size, size, 0, 0, size, size);
    return picture;
  }

  // The matrices and draws of the characters: per figure in the order of the bases handed out in #readModel.
  #pose(figures, modelToWorld) {
    const { model } = this, matrices = [], draws = [];
    for (const { nodeWorld, tint } of figures) {
      const first = matrices.length, world = (node) => mmul(modelToWorld, nodeWorld.subarray(node * 16, node * 16 + 16));
      for (const { joints, inverse } of model.skins) {
        joints.forEach((node, i) => matrices.push(inverse ? mmul(world(node), inverse.subarray(i * 16, i * 16 + 16)) : world(node)));
      }
      for (const node of model.nodes) matrices.push(world(node));
      // about where it is: the joints, without how far they are from the skin
      const places = model.skins.flatMap(({ joints }) => joints).concat(model.nodes).map((node) => world(node).slice(12, 15));
      for (const draw of model.draws) draws.push({ ...draw, places, base: first + draw.base, color: draw.color.map((v, i) => v * (tint[i] ?? 1)) });
    }
    return { matrices, draws };
  }

  // Uploads the matrices, draws the shadow map and gets the main program ready.
  #shade(camera, matrices, draws, pixels) {
    this.sight = { eye: camera.eye, pixels, matrices };
    this.triangles = 0;
    const { gl } = this, rows = Math.ceil(matrices.length / 64), data = new Float32Array(rows * 1024);
    matrices.forEach((matrix, i) => data.set(matrix, i * 16));
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.matrices);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 256, rows, 0, gl.RGBA, gl.FLOAT, data);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

    const shadow = shadowMatrix(camera.target, this.shadowSize);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowTarget);
    gl.viewport(0, 0, this.shadowSize, this.shadowSize);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(2, 4);
    this.#draw(this.depth, shadow, draws, true);
    this.triangles = 0;
    gl.disable(gl.POLYGON_OFFSET_FILL);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.shadowMap);
    const { program, uniforms: u } = this.main;
    gl.useProgram(program);
    gl.uniform1i(u.uShadowMap, 1);
    gl.uniform1i(u.uTexture, 2);
    gl.uniform1i(u.uNormalMap, 3);
    gl.uniform1i(u.uSurfaceMap, 4);
    gl.uniform1i(u.uBehind, 5);
    gl.uniformMatrix4fv(u.uShadow, false, shadow);
    gl.uniform3fv(u.uEye, camera.eye);
    gl.uniform3fv(u.uLight, LIGHT);
  }

  // What to draw of a mesh, for the distance that it is seen from
  #pieces({ mesh, base, places }, planes, shadow) {
    const { eye, pixels, matrices } = this.sight, whole = [{ level: 1, first: 0, count: mesh.count }];
    if (!mesh.detail) return whole;
    const matrix = matrices[base];
    if (!places) return pieces(mesh, matrix, eye, pixels, planes);  // the same shape as in the picture, or it would shade itself
    let far = Infinity;
    for (const [x, y, z] of places) far = Math.min(far, Math.hypot(x - eye[0], y - eye[1], z - eye[2]));
    if (!shadow && !places.some(([x, y, z]) => inView(planes, x, y, z, 0.5))) return [];
    return [figurePiece(mesh, Math.max(far - 0.3, 0.2), pixels, Math.hypot(matrix[0], matrix[1], matrix[2]), shadow)];
  }

  #draw({ program, uniforms: u }, viewProj, draws, shadow = false) {
    const { gl } = this, planes = sides(viewProj);
    gl.useProgram(program);
    gl.uniform1i(u.uMatrices, 0);
    gl.uniform1i(u.uVertices, 6);
    gl.uniform1i(u.uTriangles, 7);
    gl.uniform3fv(u.uEye, this.sight.eye);
    gl.uniform1f(u.uDetail, this.sight.pixels / TOLERANCE);
    this.#bind(this.nothing);
    gl.uniformMatrix4fv(u.uViewProj, false, viewProj);
    for (const draw of draws) {
      const { mesh, color, texture, normal, surfaceMap, surface, cutoff, base, ground = false, sky = false, glass = false } = draw;
      gl.uniform1i(u.uBase, base);
      if (u.uColor) {
        gl.uniform4fv(u.uColor, color);
        gl.uniform1f(u.uCutoff, cutoff);
        gl.uniform1i(u.uFlat, mesh.flat);
        gl.uniform1i(u.uGround, ground);
        gl.uniform1i(u.uSky, sky);
        gl.uniform1i(u.uGlass, glass);
        gl.uniform4fv(u.uSurface, surface);
        [texture, normal, surfaceMap].forEach((map, i) => {
          gl.activeTexture(gl.TEXTURE2 + i);
          gl.bindTexture(gl.TEXTURE_2D, map);
        });
      }
      let bound = false;
      for (const { level, first, count } of this.#pieces(draw, planes, shadow)) {
        this.triangles += count / 3 * level * level;
        gl.uniform1i(u.uLevel, level);
        if (level > 1) {  // the same patch for each triangle
          if (!bound) this.#bind(mesh.detail.data);
          bound = true;
          gl.uniform1i(u.uStride, mesh.detail.stride);
          gl.uniform1i(u.uFirst, first / 3);
          const grid = this.patches[level] ??= this.#mesh(...patch(level));
          gl.bindVertexArray(grid.array);
          gl.drawElementsInstanced(gl.TRIANGLES, grid.count, gl.UNSIGNED_INT, 0, count / 3);
          continue;
        }
        gl.bindVertexArray(mesh.array);
        if (mesh.indexed) gl.drawElements(mesh.mode, count, gl.UNSIGNED_INT, first * 4);
        else gl.drawArrays(mesh.mode, first, count);
      }
    }
    gl.bindVertexArray(null);
  }

  // Numbers for the vertex shader, four in a texel
  #data(vertices, triangles) {
    const { gl } = this;
    gl.activeTexture(gl.TEXTURE6);
    return [[vertices, gl.RGBA32F, gl.RGBA, gl.FLOAT], [triangles, gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT]].map(([list, format, order, type]) => {
      const texture = gl.createTexture(), rows = Math.ceil(list.length / 4096), whole = new list.constructor(rows * 4096);
      whole.set(list);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, format, 1024, rows, 0, order, type, whole);
      for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.NEAREST);
      return texture;
    });
  }

  #bind(data) {
    data.forEach((texture, i) => {
      this.gl.activeTexture(this.gl.TEXTURE6 + i);
      this.gl.bindTexture(this.gl.TEXTURE_2D, texture);
    });
  }

  // A mesh of triangles whose level of detail follows the distance. starts: see prepare(); dense: also with fewer triangles
  #refined(arrays, order, starts = [0], colorSize = 4, dense = false) {
    const { vertices, triangles, stride, chunks, bulge } = prepare(arrays, order, colorSize, starts), all = Array.from(order);
    const coarse = !dense ? [] : coarser(arrays, order).map(({ order: fewer, size }) => {
      const first = all.length;
      for (const i of fewer) all.push(i);
      return { first, count: fewer.length, size };
    });
    const mesh = { ...this.#mesh(arrays, all, 4, colorSize), count: order.length };
    if (Math.max(vertices.length, triangles.length) / 4096 <= this.gl.getParameter(this.gl.MAX_TEXTURE_SIZE)) {
      mesh.detail = { data: this.#data(vertices, triangles), stride, chunks, coarse, bulge };
    }
    return mesh;
  }

  // arrays: Float32Arrays by attribute location, null where the mesh lacks one.
  #mesh(arrays, indices, mode = 4, colorSize = 4) {
    const { gl } = this, sizes = [3, 3, colorSize, 4, 4, 4, 2], buffers = [];
    const upload = (target, data) => {
      buffers.push(gl.createBuffer());
      gl.bindBuffer(target, buffers.at(-1));
      gl.bufferData(target, data, gl.STATIC_DRAW);
    };
    const array = gl.createVertexArray();
    gl.bindVertexArray(array);
    arrays.forEach((data, location) => {
      if (!data) return;
      upload(gl.ARRAY_BUFFER, data);
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, sizes[location], gl.FLOAT, false, 0, 0);
    });
    if (indices) upload(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(indices));
    gl.bindVertexArray(null);
    return { array, buffers, mode, indexed: !!indices, count: indices ? indices.length : arrays[0].length / 3, flat: !arrays[1] };
  }

  // source: an image, or the four bytes of a single pixel.
  #texture(source, { wrapS, wrapT } = {}, srgb = true) {
    const { gl } = this, texture = gl.createTexture(), format = srgb ? gl.SRGB8_ALPHA8 : gl.RGBA8;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    if (source instanceof Uint8Array) {
      gl.texImage2D(gl.TEXTURE_2D, 0, format, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, source);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, format, gl.RGBA, gl.UNSIGNED_BYTE, source);
    }
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    const sharp = this.sharpen;
    if (sharp) gl.texParameteri(gl.TEXTURE_2D, sharp.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, gl.getParameter(sharp.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, wrapS ?? gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, wrapT ?? gl.REPEAT);
    return texture;
  }

  #program(...sources) {
    const { gl } = this, program = gl.createProgram();
    sources.forEach((source, i) => {
      const shader = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      gl.attachShader(program, shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(`Shader: ${gl.getShaderInfoLog(shader)}`);
    });
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`Shader: ${gl.getProgramInfoLog(program)}`);
    const uniforms = {};
    for (let i = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS) - 1; i >= 0; i--) {
      const name = gl.getActiveUniform(program, i).name.replace('[0]', '');
      uniforms[name] = gl.getUniformLocation(program, name);
    }
    return { program, uniforms };
  }
}

// Radius 1 around the Y axis, from -1 to 1
export function cylinder(sides) {
  const positions = [], normals = [], indices = [];
  for (const y of [-1, 1]) {
    for (const flat of [0, 1]) {
      for (let i = 0; i <= sides; i++) {
        const a = 2 * Math.PI * (i % sides) / sides, x = Math.sin(a), z = Math.cos(a);
        positions.push(x, y, z);
        normals.push(...(flat ? [0, y, 0] : [x, 0, z]));
      }
    }
  }
  const row = sides + 1;  // rows: lower side, lower cap, upper side, upper cap
  for (let i = 0; i < sides; i++) {
    indices.push(i, i + 1, 2 * row + i, i + 1, 2 * row + i + 1, 2 * row + i);
    if (i > 0 && i < sides - 1) indices.push(row, row + i + 1, row + i, 3 * row, 3 * row + i, 3 * row + i + 1);
  }
  return [[new Float32Array(positions), new Float32Array(normals)], indices];
}

function viewProjection({ eye, right, up, back, aspect, tan }) {
  const near = 0.1, far = 1600;
  const view = minv([...right, 0, ...up, 0, ...back, 0, ...eye, 1]);
  return mmul([1 / (tan * aspect), 0, 0, 0, 0, 1 / tan, 0, 0,
    0, 0, (near + far) / (near - far), -1, 0, 0, 2 * near * far / (near - far), 0], view);
}

function shadowMatrix(center, size) {
  const x = norm(cross([0, 1, 0], LIGHT)), y = cross(LIGHT, x), texel = 2 * SHADOW_EXTENT / size;
  // Moving in whole texels keeps the shadow edges still while the camera follows.
  const snap = (axis) => Math.round(dot(axis, center) / texel) * texel;
  const origin = add(add(mul(x, snap(x)), mul(y, snap(y))), mul(LIGHT, dot(LIGHT, center)));
  const scale = mident();
  scale[0] = scale[5] = 1 / SHADOW_EXTENT;
  scale[10] = -1 / 60;
  return mmul(scale, minv([...x, 0, ...y, 0, ...LIGHT, 0, ...origin, 1]));
}

// From -1 to 1, with a normal for each side
function cube() {
  const positions = [], normals = [], indices = [];
  for (let axis = 0; axis < 3; axis++) {
    for (const side of [-1, 1]) {
      const first = positions.length / 3, at = (a, b) => { const v = []; v[axis] = side; v[(axis + 1) % 3] = a; v[(axis + 2) % 3] = b; return v; };
      for (const v of [at(-1, -1), at(side, -side), at(1, 1), at(-side, side)]) {
        positions.push(...v);
        normals.push(...[0, 1, 2].map((i) => (i === axis ? side : 0)));
      }
      indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
    }
  }
  return [[new Float32Array(positions), new Float32Array(normals)], indices];
}

// Rings around the axis, the outside, the inside and the rims, in bands of colour
export function tubeMesh({ points, radius, thick, colors }) {
  const sides = 24, band = 6, every = 2, long = 8, starts = [], positions = [], normals = [], shades = [], indices = [], last = points.length - 1, frames = [];
  let side = null;
  points.forEach((p, i) => {  // turned along without twisting
    const way = norm(sub(points[Math.min(i + 1, last)], points[Math.max(i - 1, 0)]));
    side = norm(side ? mad(side, way, -dot(side, way)) : cross([0, 1, 0], way));
    frames.push([p, side, cross(way, side), way]);
  });
  const ring = ([p, u, v], r, normal, color) => {
    for (let k = 0; k <= sides; k++) {
      const a = 2 * Math.PI * (k % sides) / sides, out = add(mul(u, Math.cos(a)), mul(v, Math.sin(a)));
      positions.push(...mad(p, out, r));
      normals.push(...normal(out));
      shades.push(...color);
    }
  };
  const join = (first) => {
    for (let k = first; k < first + sides; k++) indices.push(k, k + 1, k + sides + 1, k + 1, k + sides + 2, k + sides + 1);
  };
  for (const [r, sign] of [[radius + thick, 1], [radius, -1]]) {
    for (let i = 0; i < last; i += every) {
      const first = positions.length / 3;
      if (i / every % long === 0) starts.push(indices.length);
      for (const k of [i, Math.min(i + every, last)]) {
        ring(frames[k], r, (out) => mul(out, sign), colors[Math.floor(i / band) % colors.length]);
      }
      join(first);
    }
  }
  for (const [frame, sign] of [[frames[0], -1], [frames[last], 1]]) {
    const first = positions.length / 3;
    starts.push(indices.length);
    for (const r of [radius, radius + thick]) ring(frame, r, () => mul(frame[3], sign), colors[0]);
    join(first);
  }
  return [[positions, normals, shades].map((list) => new Float32Array(list)), indices, starts];
}

export function sphere(columns, rows) {
  const points = [], indices = [];
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= columns; c++) {
      const a = Math.PI * r / rows, b = 2 * Math.PI * (c % columns) / columns;
      points.push(Math.sin(a) * Math.sin(b), Math.cos(a), Math.sin(a) * Math.cos(b));
      const i = r * (columns + 1) + c;
      if (c === columns) continue;
      if (r > 0 && r < rows) indices.push(i, i + columns + 1, i + 1);
      if (r < rows - 1) indices.push(i + 1, i + columns + 1, i + columns + 2);
    }
  }
  const array = new Float32Array(points);
  return [[array, array], indices];
}
