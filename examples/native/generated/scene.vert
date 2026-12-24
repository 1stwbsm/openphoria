#version 330 core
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
}
