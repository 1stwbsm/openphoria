// Reads binary glTF 2.0 files. The node part is a port of glb.hpp. The input is not trusted.
import { mmul, mtrs, qnorm } from './math.js';

const fail = (what) => { throw new Error(`glb: ${what}`); };
const isIndex = (v, count) => Number.isInteger(v) && v >= 0 && v < count;

function numbers(a, n) {
  if (!Array.isArray(a) || a.length !== n || !a.every(Number.isFinite)) fail('bad node transform');
  return a;
}

/** Parses an ArrayBuffer (or a view of one). */
export function parseGlb(data) {
  const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u32 = (at) => view.getUint32(at, true);
  if (bytes.length < 20 || u32(0) !== 0x46546C67) fail('not a GLB file');
  if (u32(4) !== 2) fail('unsupported version');
  const length = u32(8);
  if (length < 20 || length > bytes.length) fail('truncated file');
  const chunk = u32(12);
  if (u32(16) !== 0x4E4F534A) fail('the first chunk is not JSON');
  if (chunk > length - 20) fail('truncated chunk');
  let text = chunk;
  while (text > 0 && bytes[20 + text - 1] === 0) text--;  // some exporters pad with zeros
  const json = JSON.parse(new TextDecoder().decode(bytes.subarray(20, 20 + text)));
  if (json === null || typeof json !== 'object') fail('bad document');

  let bin = new Uint8Array(0);
  const next = 20 + chunk;
  if (next + 8 <= length && u32(next + 4) === 0x004E4942) {
    if (u32(next) > length - next - 8) fail('truncated chunk');
    bin = bytes.subarray(next + 8, next + 8 + u32(next));
  }

  const list = json.nodes ?? [];
  if (!Array.isArray(list)) fail('bad nodes');
  const nodes = list.map((node) => {
    if (node === null || typeof node !== 'object') fail('bad node');
    const { name = '', matrix, translation = [0, 0, 0], rotation = [0, 0, 0, 1], scale = [1, 1, 1], children = [] } = node;
    if (typeof name !== 'string' || !Array.isArray(children)) fail('bad node');
    const local = matrix !== undefined ? numbers(matrix, 16).slice()
      : mtrs(numbers(translation, 3), qnorm(numbers(rotation, 4)), numbers(scale, 3));
    return { name, parent: -1, children: children.slice(), local, world: null };
  });
  nodes.forEach((node, i) => {
    for (const c of node.children) {
      if (!isIndex(c, nodes.length)) fail('child index out of range');
      if (nodes[c].parent >= 0) fail('node has two parents');
      nodes[c].parent = i;
    }
  });
  const order = [];
  nodes.forEach((node, i) => { if (node.parent < 0) order.push(i); });
  for (let i = 0; i < order.length; i++) {  // grows while it runs
    const node = nodes[order[i]];
    node.world = node.parent < 0 ? node.local.slice() : mmul(nodes[node.parent].world, node.local);
    if (!node.world.every(Number.isFinite)) fail('node transform is not finite');
    for (const c of node.children) order.push(c);
  }
  if (order.length !== nodes.length) fail('cyclic node hierarchy');  // a cycle has no root

  let joints = [];
  if (json.skins !== undefined && !Array.isArray(json.skins)) fail('bad skins');
  if (json.skins?.length) {
    joints = json.skins[0]?.joints;
    if (!Array.isArray(joints) || !joints.every((j) => isIndex(j, nodes.length))) fail('bad skin joints');
  }
  return { nodes, joints: joints.slice(), json, bin };
}

const COMPONENT = {  // getter, bytes, array type, divisor when normalised
  5120: ['getInt8', 1, Int8Array, 127], 5121: ['getUint8', 1, Uint8Array, 255],
  5122: ['getInt16', 2, Int16Array, 32767], 5123: ['getUint16', 2, Uint16Array, 65535],
  5125: ['getUint32', 4, Uint32Array, 4294967295], 5126: ['getFloat32', 4, Float32Array, 1],
};
const SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };

/** Accessor data, tightly packed. Normalised integers become floats. No sparse accessors. */
export function readAccessor(glb, index) {
  const acc = glb.json.accessors?.[index] ?? fail('no such accessor');
  const component = Object.hasOwn(COMPONENT, acc.componentType) ? COMPONENT[acc.componentType] : fail('bad component type');
  const [getter, bytes, Type, divisor] = component;
  const size = Object.hasOwn(SIZE, acc.type) ? SIZE[acc.type] : fail('bad accessor type');
  if (acc.sparse) fail('sparse accessors are not supported');
  if (acc.type.startsWith('MAT') && acc.type !== 'MAT4' && bytes < 4) fail('padded matrices are not supported');
  const bv = glb.json.bufferViews?.[acc.bufferView] ?? fail('no such buffer view');
  if (bv.buffer !== 0 || glb.json.buffers?.[0]?.uri !== undefined) fail('external buffers are not supported');
  const count = acc.count, from = bv.byteOffset ?? 0, at = acc.byteOffset ?? 0, stride = bv.byteStride ?? size * bytes;
  if (![count, from, at, stride, bv.byteLength].every((v) => Number.isSafeInteger(v) && v >= 0)) fail('bad accessor');
  if (stride < size * bytes || from + bv.byteLength > glb.bin.length) fail('buffer view out of bounds');
  if (count > 0 && at + (count - 1) * stride + size * bytes > bv.byteLength) fail('accessor out of bounds');

  const normalized = acc.normalized && divisor > 1;
  const view = new DataView(glb.bin.buffer, glb.bin.byteOffset, glb.bin.byteLength);
  const array = new (normalized ? Float32Array : Type)(count * size);
  for (let i = 0, o = 0; i < count; i++)
    for (let c = 0; c < size; c++) {
      const v = view[getter](from + at + i * stride + c * bytes, true);
      array[o++] = normalized ? Math.max(v / divisor, -1) : v;
    }
  return { array, count, size };
}
