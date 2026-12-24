// usage: node model.test.mjs <file written by model_test> <hash printed by model_test>
import { readFileSync } from 'node:fs';
import { Rng } from '../src/gp/math.js';
import { parseModel } from '../src/runtime/js/model.js';

const file = readFileSync(process.argv[2]);
const assert = (ok, what) => { if (!ok) { console.error('FAILED:', what); process.exit(1); } };
const f64 = new Float64Array(1), b8 = new Uint8Array(f64.buffer);

function hashForward(net, seed) {
  let h = 2166136261;
  const r = new Rng(seed), input = new Float64Array(net.sizes[0]), out = new Float64Array(net.sizes.at(-1));
  for (let k = 0; k < 200; k++) {
    for (let i = 0; i < input.length; i++) input[i] = r.range(-3, 3);
    net.forward(input, out);
    for (const v of out) { f64[0] = v; for (let i = 0; i < 8; i++) h = Math.imul(h ^ b8[i], 16777619) >>> 0; }
  }
  return h;
}

const model = parseModel(file);
assert(model.nets.length === 3 && model.find('nope') === null, 'net list');
parseModel(new Uint8Array(file).buffer);  // a plain ArrayBuffer works too

const rejected = (bytes) => { try { parseModel(bytes); } catch (e) { return e.message.startsWith('model: '); } return false; };
function fixCrc(f) {
  let c = -1;
  for (let i = 0; i < f.length - 4; i++) { c ^= f[i]; for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (c & 1 ? 0xEDB88320 : 0); }
  new DataView(f.buffer).setUint32(f.length - 4, ~c >>> 0, true);
  return f;
}
const patched = (at, bytes) => { const f = new Uint8Array(file); f.set(bytes, at); return fixCrc(f); };
for (let n = 0; n < 200; n++) assert(rejected(new Uint8Array(file).slice(0, n)), 'truncated file');
for (let i = 0; i < file.length; i += i < 200 ? 1 : 9973) { const f = new Uint8Array(file); f[i] ^= 16; assert(rejected(f), 'flipped bit'); }
assert(!rejected(patched(0, [79])), 'the CRC helper of this test');
const S = 19;  // the layer count of the first net
for (const [what, at, bytes] of [
  ['bad magic', 0, [88]], ['bad version', 4, [2]], ['one net too many', 8, [4]], ['trailing data', 8, [2]],
  ['too few layers', S, [1]], ['huge layer count', S, [255, 255, 255, 255]], ['zero width', S + 4, [0, 0, 0, 0]],
  ['sizes beyond the file', S + 4, [0, 32, 0, 0, 0, 32, 0, 0]], ['NaN', S + 20, [0, 0, 192, 127]], ['infinity', S + 20, [0, 0, 128, 255]],
]) assert(rejected(patched(at, bytes)), what);

const h = (hashForward(model.find('policy'), 99) ^ hashForward(model.find('small'), 5) ^ hashForward(model.find('linear'), 6)) >>> 0;
const got = h.toString(16).padStart(8, '0');
assert(got === process.argv[3], `forward mismatch: js ${got}, native ${process.argv[3]}`);

const net = model.find('policy'), x = new Float64Array(130).fill(.1), y = new Float64Array(32);
const t0 = performance.now();
for (let i = 0; i < 2000; i++) net.forward(x, y);
console.log(`model: bit-identical ${got}, ${((performance.now() - t0) / 2).toFixed(0)} us per forward`);
