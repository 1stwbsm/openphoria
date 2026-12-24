// Level of detail. Near the camera the vertex shader in renderer.js splits the triangles of a coarse mesh and rounds them
// along their normals (Phong tessellation), as finely as shows on the screen. Far away a dense mesh gets fewer triangles.
import { add, dot, mul, norm, sub } from '../../src/gp/math.js';

export const TOLERANCE = 0.5;   // pixels that an edge may be off its curve
export const FINEST = 12;       // the most parts that an edge is split into
const FINEST_FIGURE = 2;        // the same for characters, which have many triangles already
const CELLS = [1 / 300, 1 / 150, 1 / 50, 1 / 25];  // by the size of a mesh, how far its vertices move in the coarse versions of it
const FIGURE = 1.8;             // metres, about the size of a character

// How far the middle of an edge moves, for the normals of the faces on both sides of it: like bulge() in the shader
function pull(q, n, m, p) {
  const v = sub(q, p), c = dot(n, m), h = dot(v, n), k = dot(v, m);
  if (c > 0.94) { const both = norm(add(n, m)); return mul(both, dot(v, both)); }
  if (c < -0.9) return mul(add(mul(n, h), mul(m, k)), 0.5);
  return mul(add(mul(n, h - c * k), mul(m, k - c * h)), 1 / (1 - c * c));
}
function bulge(a, b, na, nb, ma, mb) {
  const p = mul(add(a, b), 0.5), d = add(pull(a, na, ma, p), pull(b, nb, mb, p));
  return Math.hypot(d[0], d[1], d[2]) / 4;
}

// What the shader needs to split the triangles of `order`: the vertices as `stride` texels each, and three texels for
// each triangle: its vertices, then for each edge the vertices of the triangle on its other side.
// arrays: by attribute location like in renderer.js. starts: the first index of each chunk, which gets a level of its own.
export function prepare(arrays, order, colorSize, starts) {
  const [positions, normals, colors, joints, weights, tangents, uvs] = arrays, count = positions.length / 3;
  const at = (list, i) => [list[i * 3], list[i * 3 + 1], list[i * 3 + 2]];
  const stride = joints || tangents ? 6 : 3, vertices = new Float32Array(count * stride * 4);
  for (let i = 0; i < count; i++) {
    const to = i * stride * 4, copy = (texel, list, size, missing) => {
      for (let k = 0; k < 4; k++) vertices[to + texel * 4 + k] = list && k < size ? list[i * size + k] : missing[k];
    };
    copy(0, positions, 3, [0, 0, 0, uvs ? uvs[i * 2] : 0]);
    copy(1, normals, 3, [0, 0, 0, uvs ? uvs[i * 2 + 1] : 0]);
    copy(2, colors, colorSize, [1, 1, 1, 1]);
    if (stride < 6) continue;
    copy(3, tangents, 4, [0, 0, 0, 1]);
    copy(4, joints, 4, [0, 0, 0, 0]);
    copy(5, weights, 4, [1, 0, 0, 0]);
  }

  // vertices at the same place are one corner
  let size = 0;
  for (const v of positions) size = Math.max(size, Math.abs(v));
  const corners = new Map(), corner = new Uint32Array(count), grid = 1e5 / (size || 1);
  for (let i = 0; i < count; i++) {
    let key = 0;
    for (let k = 0; k < 3; k++) key = key * 200001 + Math.floor(positions[i * 3 + k] * grid + 0.5) + 100000;
    if (!corners.has(key)) corners.set(key, corners.size);
    corner[i] = corners.get(key);
  }
  // an edge belongs to two triangles, whichever way round they are: the sum of their places in `order`
  const edges = new Map(), next = (i) => (i % 3 === 2 ? i - 2 : i + 1);
  const edge = (i) => { const a = corner[order[i]], b = corner[order[next(i)]]; return a < b ? a * count + b : b * count + a; };
  for (let i = 0; i < order.length; i++) {
    const key = edge(i), known = edges.get(key);
    if (known) { known.sum += i; known.uses++; } else edges.set(key, { sum: i, uses: 1 });
  }
  const triangles = new Uint32Array(order.length * 4), bulges = [];
  for (let t = 0; t < order.length; t += 3) {
    triangles.set([order[t], order[t + 1], order[t + 2]], t * 4);
    for (let k = 0; k < 3; k++) {
      const a = order[t + k], b = order[next(t + k)], { sum, uses } = edges.get(edge(t + k)), other = uses === 2 ? sum - t - k : t + k;
      let c = order[other], d = order[next(other)];
      if (corner[c] !== corner[a]) [c, d] = [d, c];
      triangles.set([c, d], t * 4 + 4 + k * 2);
      bulges.push(bulge(at(positions, a), at(positions, b), ...[a, b, c, d].map((v) => norm(at(normals, v)))));
    }
  }

  const chunks = starts.map((first, i) => {
    const end = starts[i + 1] ?? order.length;
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], most = 0;
    for (let k = first; k < end; k++) {
      const p = at(positions, order[k]);
      lo = lo.map((v, j) => Math.min(v, p[j]));
      hi = hi.map((v, j) => Math.max(v, p[j]));
      most = Math.max(most, bulges[k]);
    }
    return { first, count: end - first, center: mul(add(lo, hi), 0.5), radius: Math.hypot(...sub(hi, lo)) / 2, bulge: most };
  });
  // the worst edges of a character do not count: there are few, and they are short
  return { vertices, triangles, stride, chunks, bulge: Float64Array.from(bulges).sort()[Math.floor(bulges.length * 0.98)] ?? 0 };
}

// Versions of a dense mesh with fewer triangles and the same vertices: [{ order, size }]. In each, the vertices in a
// cell of a grid of that size become one, if they are close to each other on the textures too.
export function coarser([positions, , , , , , uvs], order) {
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], count = positions.length / 3;
  for (let i = 0; i < positions.length; i++) { lo[i % 3] = Math.min(lo[i % 3], positions[i]); hi[i % 3] = Math.max(hi[i % 3], positions[i]); }
  const whole = Math.max(...sub(hi, lo)) || 1;
  return CELLS.map((size) => {
    const cells = new Map(), one = new Uint32Array(count), out = [];
    for (let i = 0; i < count; i++) {
      let key = 0;
      for (let k = 0; k < 3; k++) key = key * 512 + Math.floor((positions[i * 3 + k] - lo[k]) / (whole * size));
      if (uvs) for (let k = 0; k < 2; k++) key = key * 64 + (Math.floor(uvs[i * 2 + k] * 16) & 63);
      if (!cells.has(key)) cells.set(key, i);
      one[i] = cells.get(key);
    }
    for (let t = 0; t < order.length; t += 3) {
      const a = one[order[t]], b = one[order[t + 1]], c = one[order[t + 2]];
      if (a !== b && b !== c && c !== a) out.push(a, b, c);
    }
    return { order: out, size };
  });
}

// The triangles of a patch: one that is split into `level` parts along each edge. Its vertices are [i, j, 0], steps from the
// first corner towards the other two.
export function patch(level) {
  const points = [], indices = [], at = (i, j) => j * (level + 1) - j * (j - 1) / 2 + i;
  for (let j = 0; j <= level; j++) {
    for (let i = 0; i <= level - j; i++) {
      points.push(i, j, 0);
      if (i + j < level) indices.push(at(i, j), at(i + 1, j), at(i, j + 1));
      if (i + j < level - 1) indices.push(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
    }
  }
  return [[new Float32Array(points)], indices];
}

const split = (size, far, most) => Math.min(Math.max(Math.ceil(Math.sqrt(size / Math.max(far, 0.05))), 1), most);

// What to draw of a character that is `far` metres away: { level, first, count }. pixels: of a metre one metre away;
// scale: metres in a unit of the mesh
export function figurePiece({ count, detail }, far, pixels, scale, shadow) {
  const { coarse, bulge: most } = detail;
  let k = shadow ? 0 : -1;  // a shadow is never sharper than that
  while (k + 1 < coarse.length && coarse[k + 1].size * FIGURE * pixels < far) k++;
  if (k >= 0) return { level: 1, first: coarse[k].first, count: coarse[k].count };
  return { level: split(most * scale * pixels / TOLERANCE, far, FINEST_FIGURE), first: 0, count };
}

// The sides of what the camera sees, as [x, y, z, w]: a point is inside where x * px + y * py + z * pz + w > 0
export function sides(m) {
  return [[0, 1], [0, -1], [1, 1], [1, -1]].map(([row, sign]) => {
    const plane = [0, 4, 8, 12].map((c) => m[c + 3] + sign * m[c + row]), size = Math.hypot(plane[0], plane[1], plane[2]);
    return plane.map((v) => v / size);
  });
}
export const inView = (planes, x, y, z, radius) => planes.every((p) => p[0] * x + p[1] * y + p[2] * z + p[3] > -radius);

// The same for anything else, with a level for each chunk in view: a list, as chunks next to each other are drawn together
export function pieces({ detail: { chunks } }, matrix, eye, pixels, planes) {
  const list = [], scale = Math.max(...[0, 4, 8].map((c) => Math.hypot(matrix[c], matrix[c + 1], matrix[c + 2])));
  for (const { first, count, center: [x, y, z], radius, bulge: most } of chunks) {
    const [px, py, pz] = [0, 1, 2].map((r) => matrix[r] * x + matrix[r + 4] * y + matrix[r + 8] * z + matrix[r + 12]);
    if (!inView(planes, px, py, pz, radius * scale * 1.1)) continue;  // a little more, as it is rounded
    const far = Math.hypot(px - eye[0], py - eye[1], pz - eye[2]) - radius * scale;
    const level = split(1.02 * most * scale * pixels / TOLERANCE, far, FINEST), last = list.at(-1);
    if (last?.level === level && last.first + last.count === first) last.count += count;
    else list.push({ level, first, count });
  }
  return list;
}
