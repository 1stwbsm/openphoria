// MODEL.BIN reader and network evaluation: the twin of model.hpp, which documents the format.
// Keep operation order in sync, results must be bit-identical.
const VERSION = 1, MAX_NETS = 64, MAX_LAYERS = 16, MAX_WIDTH = 8192;

const limit = (v, a) => (v < -a ? -a : v > a ? a : v);
const act = (x) => (x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x * x) / (27 + 9 * x * x));
const fail = (why) => { throw new Error(`model: ${why}`); };

export class Net {
  constructor({ sizes, mean, invStd, outScale, weights }) {
    Object.assign(this, { sizes, mean, invStd, outScale, weights });
    const widest = Math.max(...sizes);
    this._x = new Float64Array(widest);
    this._y = new Float64Array(widest);
  }

  forward(input, out) {
    const { sizes, mean, invStd, outScale, weights: w } = this;
    let x = this._x, y = this._y, at = 0;
    for (let i = 0; i < sizes[0]; i++) x[i] = limit((input[i] - mean[i]) * invStd[i], 5);
    for (let l = 1; l < sizes.length; l++) {
      const n = sizes[l - 1], m = sizes[l], b = at + n * m;
      let o = 0;
      for (; o + 4 <= m; o += 4) {
        const w0 = at + o * n, w1 = w0 + n, w2 = w1 + n, w3 = w2 + n;
        let s0 = w[b + o], s1 = w[b + o + 1], s2 = w[b + o + 2], s3 = w[b + o + 3];
        for (let i = 0; i < n; i++) {
          const v = x[i];
          s0 += w[w0 + i] * v; s1 += w[w1 + i] * v; s2 += w[w2 + i] * v; s3 += w[w3 + i] * v;
        }
        y[o] = s0; y[o + 1] = s1; y[o + 2] = s2; y[o + 3] = s3;
      }
      for (; o < m; o++) {
        const wo = at + o * n;
        let s = w[b + o];
        for (let i = 0; i < n; i++) s += w[wo + i] * x[i];
        y[o] = s;
      }
      if (l + 1 < sizes.length) for (o = 0; o < m; o++) y[o] = act(y[o]);
      const t = x; x = y; y = t;
      at = b + m;
    }
    for (let o = 0; o < sizes[sizes.length - 1]; o++) out[o] = limit(x[o], 1) * outScale[o];
    return out;
  }
}

export class Model {
  constructor(nets) { this.nets = nets; }  // [[name, Net], ...]
  find(name) { const e = this.nets.find(([n]) => n === name); return e ? e[1] : null; }
}

function crc32(bytes) {
  let c = -1;
  for (let i = 0; i < bytes.length; i++) {
    c ^= bytes[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xEDB88320 & -(c & 1));
  }
  return ~c >>> 0;
}

// Takes an ArrayBuffer or any view of one (such as a Node Buffer)
export function parseModel(data) {
  const bytes = ArrayBuffer.isView(data) ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength) : new Uint8Array(data);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (bytes.length < 16 || view.getUint32(0, true) !== 0x4D48504F) fail('not a model file');
  if (view.getUint32(4, true) !== VERSION) fail('unsupported version');
  const end = bytes.length - 4;
  if (view.getUint32(end, true) !== crc32(bytes.subarray(0, end))) fail('checksum mismatch');

  let pos = 8;
  const take = (n) => { if (n > end - pos) fail('truncated'); pos += n; return pos - n; };
  const u32 = () => view.getUint32(take(4), true);
  const floats = (n) => {
    const at = take(4 * n), v = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      v[i] = view.getFloat32(at + 4 * i, true);
      if (!Number.isFinite(v[i])) fail('value is not finite');
    }
    return v;
  };
  const count = u32(), nets = [];
  if (count > MAX_NETS) fail('too many networks');
  for (let k = 0; k < count; k++) {
    const len = bytes[take(1)], at = take(len);
    const name = new TextDecoder().decode(bytes.subarray(at, at + len));
    if (nets.some(([n]) => n === name)) fail('duplicate network');
    const layers = u32(), sizes = [];
    if (layers < 2 || layers > MAX_LAYERS) fail('bad layer count');
    let weights = 0;
    for (let i = 0; i < layers; i++) {
      const v = u32();
      if (v < 1 || v > MAX_WIDTH) fail('bad layer size');
      if (i) weights += (sizes[i - 1] + 1) * v;
      sizes.push(v);
    }
    const nIn = sizes[0], nOut = sizes[layers - 1];
    nets.push([name, new Net({ sizes, mean: floats(nIn), invStd: floats(nIn), outScale: floats(nOut), weights: floats(weights) })]);
  }
  if (pos !== end) fail('trailing data');
  return new Model(nets);
}
