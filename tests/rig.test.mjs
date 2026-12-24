// usage: node rig.test.mjs <assets directory> <directory written by make_test_rigs.py> <file with the output of rig_test>
// The JS rig code must give the same bits as the native code. Also checks glb.js on its own.
import { readFileSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { len, qexp, Rng, sub } from '../src/gp/math.js';
import { parseGlb, readAccessor } from '../src/gp/glb.js';
import { BONES, parseRigMap, Rig } from '../src/runtime/js/rig.js';

const [assets, dir, nativeOutput] = process.argv.slice(2);
let failures = 0;
const check = (ok, what) => { if (!ok) { console.error('FAILED:', what); failures++; } };
const errorOf = (f) => { try { f(); } catch (e) { return e.message; } return ''; };
const load = (file) => parseGlb(readFileSync(file));

function hasher() {
  let h = 14695981039346656037n;
  const f64 = new Float64Array(1), b8 = new Uint8Array(f64.buffer);
  const put = (v) => {
    if (typeof v !== 'number') { for (const x of v) put(x); return; }
    f64[0] = v;
    for (const b of b8) h = BigInt.asUintN(64, (h ^ BigInt(b)) * 1099511628211n);
  };
  return { put, get: () => h.toString(16).padStart(16, '0') };
}

const native = new Map(readFileSync(nativeOutput, 'utf8').split(/\r?\n/).filter((l) => l.startsWith('hash ')).map((l) => l.split(' ').slice(1)));

function compare(file, glb, map) {  // the same sequence as testRig in rig_test.cpp
  const r = Rig.fromGlb(glb, map), { put, get } = hasher();
  put([r.skel.height, r.skel.mass]);
  r.skel.bones.forEach((d, b) => put([d.pos, d.tip, d.radius, d.mass, d.min, d.max, d.rest, d.stiffness, d.torque, r.align[b], r.restPivot[b]]));
  const rng = new Rng(7), random = () => [rng.range(-2, 2), rng.range(-2, 2), rng.range(-2, 2)];
  for (let k = 0; k < 5; k++) {
    const pivot = [], rot = [];
    for (let b = 0; b < BONES.length; b++) { pivot.push(random()); rot.push(qexp(random())); }
    const world = r.toNodes(pivot, rot), back = r.fromNodes(world);
    back.pivot.forEach((p, b) => { put(p); put(back.rot[b]); });
    world.forEach(put);
  }
  check(native.get(file) === get(), `${file}: js ${get()}, native ${native.get(file)}`);
  native.delete(file);
  return r;
}

const text = readFileSync(join(assets, 'RIGMAP.JSON'), 'utf8');
const map = parseRigMap(text);
check(parseRigMap(JSON.parse(text)).skel.bones.every((b, i) => b.name === BONES[i]), 'parseRigMap takes an object');
check(Rig.fromMap(map).fromNodes([]).pivot.every((p, b) => len(sub(p, map.skel.bones[b].pos)) < 1e-12), 'fromMap');

const glb = load(join(assets, 'DEFAULT.GLB'));
compare('DEFAULT.GLB', glb, map);
for (const want of JSON.parse(readFileSync(join(dir, 'expected.json'), 'utf8'))) {
  const custom = { ...map, nodes: new Map(Object.entries(want.override)) }, model = load(join(dir, want.file));
  const r = compare(want.file, model, custom);
  BONES.forEach((b, i) => check((model.nodes[r.nodeOf[i]]?.name ?? null) === want.bones[b], `${want.file}: ${b}`));
}
check(native.size === 0, `rigs only native has tested: ${[...native.keys()]}`);

// errors
check(/upper_arm_l, forearm_l, upper_arm_r, forearm_r.*"nodes"/.test(errorOf(() => Rig.fromGlb(load(join(dir, 'no_arms.glb')), map))), 'missing arms are named');
for (const f of readdirSync(dir).filter((n) => n.startsWith('bad_'))) check(errorOf(() => load(join(dir, f))), `${f} is accepted`);
for (const edit of [{ format: 'x' }, { height: 0 }, { nodes: { tail: 'x' } }, { nodes: { head: 1 } }, { bones: [] }])
  check(errorOf(() => parseRigMap({ ...JSON.parse(text), ...edit })), `RIGMAP accepts ${JSON.stringify(edit)}`);

// accessors
const { attributes, indices } = glb.json.meshes[0].primitives[0];
const position = readAccessor(glb, attributes.POSITION), index = readAccessor(glb, indices), { array: w } = readAccessor(glb, attributes.WEIGHTS_0);
check(position.array instanceof Float32Array && position.size === 3 && position.array.length === 3 * position.count, 'POSITION');
check(index.array.every((i) => i < position.count), 'indices');
check(w.every((_, i) => i % 4 || Math.abs(w[i] + w[i + 1] + w[i + 2] + w[i + 3] - 1) < 1e-5), 'WEIGHTS_0');

const bin = new Uint8Array(33).subarray(1), view = new DataView(bin.buffer, 1);  // deliberately unaligned
view.setInt8(4, -128); view.setInt8(5, 127); view.setInt8(12, 64); view.setInt8(13, -2);
view.setUint16(20, 65535, true); view.setUint32(24, 4000000000, true); view.setFloat32(28, 1.5, true);
const read = (accessor, bufferView = {}) => {
  const json = { buffers: [{ byteLength: 32 }], bufferViews: [{ buffer: 0, byteLength: 32, ...bufferView }], accessors: [{ bufferView: 0, count: 1, type: 'SCALAR', ...accessor }] };
  return readAccessor({ json, bin }, 0).array;
};
const strided = [{ componentType: 5120, type: 'VEC2', count: 2, byteOffset: 4 }, { byteStride: 8 }];
check(read(...strided).join() === '-128,127,64,-2', 'byteStride');
check(read({ ...strided[0], normalized: true }, strided[1]).join() === [-1, 1, Math.fround(64 / 127), Math.fround(-2 / 127)].join(), 'normalised bytes');
check(read({ componentType: 5123, byteOffset: 20 })[0] === 65535 && read({ componentType: 5123, byteOffset: 20, normalized: true })[0] === 1, 'uint16');
check(read({ componentType: 5122, byteOffset: 20 })[0] === -1 && read({ componentType: 5121, byteOffset: 20 })[0] === 255, 'int16, uint8');
check(read({ componentType: 5125, byteOffset: 24 })[0] === 4000000000 && read({ componentType: 5126, byteOffset: 28 })[0] === 1.5, 'uint32, float');
check(read({ componentType: 5126, count: 8 }).length === 8, 'whole buffer');
for (const [a, v] of [
  [{ componentType: 5126, count: 9 }], [{ componentType: 5126, byteOffset: 29 }], [{ componentType: 5126, count: 1e15 }], [{ componentType: 5126, count: -1 }],
  [{ componentType: 5126, count: .5 }], [{ componentType: 1 }], [{ componentType: 5126, type: 'VEC9' }], [{ componentType: 5126, bufferView: 1 }], [{ componentType: 5126, sparse: {} }],
  [{ componentType: 5126 }, { byteLength: 33 }], [{ componentType: 5126 }, { byteOffset: 4 }], [{ componentType: 5126 }, { byteStride: 2 }], [{ componentType: 5126 }, { buffer: 1 }],
]) check(errorOf(() => read(a, v)).startsWith('glb: '), `accessor accepts ${JSON.stringify([a, v])}`);
check(errorOf(() => readAccessor(glb, 99)), 'accessor index');

if (failures) { console.error(`rig: ${failures} failures`); process.exit(1); }
console.log('rig: JS and native are bit-identical');
