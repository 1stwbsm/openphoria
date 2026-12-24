// Deterministic double-precision math: a line-for-line port of math.hpp.
// Vectors are [x,y,z], quaternions [x,y,z,w], matrices 16 numbers, column-major.
export const PI = 3.141592653589793;

export const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

export const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
export const mad = (a, b, s) => [a[0] + b[0] * s, a[1] + b[1] * s, a[2] + b[2] * s];
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = (a) => Math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
export const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
export const norm = (a) => { const l = len(a); return l > 1e-12 ? mul(a, 1 / l) : [0, 0, 0]; };

export const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
export const qconj = (q) => [-q[0], -q[1], -q[2], q[3]];
export function qnorm(q) {
  const l = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (l < 1e-12) return [0, 0, 0, 1];
  const s = 1 / l;
  return [q[0] * s, q[1] * s, q[2] * s, q[3] * s];
}
export function qrot(q, v) {
  const tx = 2 * (q[1] * v[2] - q[2] * v[1]), ty = 2 * (q[2] * v[0] - q[0] * v[2]), tz = 2 * (q[0] * v[1] - q[1] * v[0]);
  return [v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
          v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
          v[2] + q[3] * tz + (q[0] * ty - q[1] * tx)];
}
export const qrotInv = (q, v) => qrot(qconj(q), v);

export function sincos(a) {  // returns [sin, cos]
  const k = Math.floor(a * 0.6366197723675814 + 0.5);
  const r = a - k * 1.5707963267948966, r2 = r * r;
  const sn = r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 + r2 * (-1.0 / 39916800 + r2 * (1.0 / 6227020800.0)))))));
  const cs = 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 + r2 * (-1.0 / 3628800 + r2 * (1.0 / 479001600.0 + r2 * (-1.0 / 87178291200.0)))))));
  const m = k - 4 * Math.floor(k / 4);
  if (m === 0) return [sn, cs];
  if (m === 1) return [cs, -sn];
  if (m === 2) return [-sn, -cs];
  return [-cs, sn];
}

export function atan01(t) {
  let base = 0;
  if (t > 0.4142135623730951) { base = 0.7853981633974483; t = (t - 1) / (t + 1); }
  const z = t * t;
  let sum = 0;
  for (let i = 14; i >= 0; i--) sum = 1.0 / (2 * i + 1) - z * sum;
  return base + t * sum;
}
export function atan2d(y, x) {
  const ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
  if (ax + ay < 1e-300) return 0;
  let a = ax >= ay ? atan01(ay / ax) : 1.5707963267948966 - atan01(ax / ay);
  if (x < 0) a = PI - a;
  return y < 0 ? -a : a;
}
export function acosd(c) {
  c = clamp(c, -1, 1);
  return atan2d(Math.sqrt((1 - c) * (1 + c)), c);
}

export function qlog(q) {
  if (q[3] < 0) q = [-q[0], -q[1], -q[2], -q[3]];
  const s = Math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
  const k = s < 1e-9 ? 2 : 2 * atan2d(s, q[3]) / s;
  return [q[0] * k, q[1] * k, q[2] * k];
}
export function qexp(r) {
  const a = len(r);
  if (a < 1e-9) return qnorm([r[0] * 0.5, r[1] * 0.5, r[2] * 0.5, 1]);
  const [s, c] = sincos(a * 0.5);
  const k = s / a;
  return [r[0] * k, r[1] * k, r[2] * k, c];
}
export function qarc(a, b) {
  const d = dot(a, b);
  if (d < -0.999999) {
    let p = (a[0] < 0.6 && a[0] > -0.6) ? cross(a, [1, 0, 0]) : cross(a, [0, 1, 0]);
    p = norm(p);
    return [p[0], p[1], p[2], 0];
  }
  const c = cross(a, b);
  return qnorm([c[0], c[1], c[2], 1 + d]);
}
export function qyaw(q) {
  const l = Math.sqrt(q[1] * q[1] + q[3] * q[3]);
  if (l < 1e-6) return [0, 0, 0, 1];
  return [0, q[1] / l, 0, q[3] / l];
}
export function qbasis(x, y, z) {
  const t = x[0] + y[1] + z[2];
  let q;
  if (t > 0) q = [y[2] - z[1], z[0] - x[2], x[1] - y[0], 1 + t];
  else if (x[0] > y[1] && x[0] > z[2]) q = [1 + x[0] - y[1] - z[2], x[1] + y[0], z[0] + x[2], y[2] - z[1]];
  else if (y[1] > z[2]) q = [x[1] + y[0], 1 + y[1] - x[0] - z[2], y[2] + z[1], z[0] - x[2]];
  else q = [z[0] + x[2], y[2] + z[1], 1 + z[2] - x[0] - y[1], x[1] - y[0]];
  return qnorm(q);
}

export const mident = () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
export function mmul(a, b) {
  const r = new Array(16);
  for (let c = 0; c < 4; c++)
    for (let i = 0; i < 4; i++)
      r[c * 4 + i] = a[i] * b[c * 4] + a[4 + i] * b[c * 4 + 1] + a[8 + i] * b[c * 4 + 2] + a[12 + i] * b[c * 4 + 3];
  return r;
}
export function mrigid(q, t) {
  const x = qrot(q, [1, 0, 0]), y = qrot(q, [0, 1, 0]), z = qrot(q, [0, 0, 1]);
  return [x[0], x[1], x[2], 0, y[0], y[1], y[2], 0, z[0], z[1], z[2], 0, t[0], t[1], t[2], 1];
}
export function mtrs(t, q, s) {
  const r = mrigid(q, t);
  for (let i = 0; i < 3; i++) { r[i] *= s[0]; r[4 + i] *= s[1]; r[8 + i] *= s[2]; }
  return r;
}
export const mpoint = (a, p) => [
  a[0] * p[0] + a[4] * p[1] + a[8] * p[2] + a[12],
  a[1] * p[0] + a[5] * p[1] + a[9] * p[2] + a[13],
  a[2] * p[0] + a[6] * p[1] + a[10] * p[2] + a[14]];
export const mpos = (a) => [a[12], a[13], a[14]];
export const mrot = (a) => qbasis(norm([a[0], a[1], a[2]]), norm([a[4], a[5], a[6]]), norm([a[8], a[9], a[10]]));
export function minv(a) {
  const x = [a[0], a[1], a[2]], y = [a[4], a[5], a[6]], z = [a[8], a[9], a[10]], t = mpos(a);
  let r0 = cross(y, z), r1 = cross(z, x), r2 = cross(x, y);
  const det = dot(x, r0), k = (det < 1e-300 && det > -1e-300) ? 0 : 1 / det;
  r0 = mul(r0, k); r1 = mul(r1, k); r2 = mul(r2, k);
  return [r0[0], r1[0], r2[0], 0, r0[1], r1[1], r2[1], 0, r0[2], r1[2], r2[2], 0, -dot(r0, t), -dot(r1, t), -dot(r2, t), 1];
}

export class Rng {
  constructor(seed = 1) { this.s = (seed >>> 0) || 1; }
  uni() {
    let s = this.s;
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    this.s = s >>> 0;
    return this.s / 4294967296.0;
  }
  range(a, b) { return a + (b - a) * this.uni(); }
}
