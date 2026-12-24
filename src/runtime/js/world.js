// Rigid bodies, joints with torque-limited motors, and contacts. world.hpp describes the solver.
// Keep in step with world.cpp: same operations in the same order. Vectors are written out on typed
// arrays because this runs hundreds of times per frame and must not feed the garbage collector.
import { PI, add, atan2d, clamp, dot, len, mad, mul, norm, qconj, qexp, qnorm, qrot, qrotInv, sincos, sub } from '../../gp/math.js';

const MARGIN = 0.02;      // contacts start this far apart, or as far as the two come closer in a substep
const SLOP = 0.002;
const MAX_PUSH = 3;       // m/s, limits how fast overlaps separate
const MAX_SPEED = 60, MAX_SPIN = 60;
const CORNER = 0.02;       // the corners of a box are balls of this radius
const STIR = 0.3;          // m/s, what wakes a sleeping body
const ABOVE = 0.02;        // m, a sleeping body whose centre is this much higher than one that wakes may rest on it
const STILL = 0.0064;      // (m/s)^2, slower than this is at rest
const SLEEP = 0.5;         // seconds
const GRAB_K = 4000, GRAB_D = 300, GRAB_FORCE = 1500;
const SUBSTEPS = 4;

function soft(hertz, zeta, h) {
  const o = 2 * PI * hertz, a1 = 2 * zeta + h * o, a2 = h * o * a1, a3 = 1 / (1 + a2);
  return { rate: o / a1, mass: a2 * a3, impulse: a3 };
}
const JOINT_SOFT = soft(120, 2, 1.0 / 240), CONTACT_SOFT = soft(60, 5, 1.0 / 240);

// Offsets into Joint.s
const RA = 0, RB = 3, ERR = 6, MERR = 9, KINV = 12, MINV = 18, GAMMA = 24, BETA = 25, AX = 26, AK = 35, AC = 38;
const JP = 41, JM = 44, JL = 47, SIDE = 50, JOINT_SIZE = 53;
// Offsets into Contact.s. The normal points towards a.
const N = 0, T = 3, U = 6, CA = 9, CB = 12, POINT = 15, SEP = 18, MU = 19, KN = 20, KT = 21, KU = 22;
const JN = 23, JT = 24, JU = 25, CONTACT_SIZE = 26;

const vec = (a) => Float64Array.from(a);

export class Joint {
  constructor(a, b, la, lb, frame, lo, hi) {
    this.a = a; this.b = b;                    // parent and child body
    this.la = vec(la); this.lb = vec(lb);      // anchors relative to each centre of mass, body space
    this.frame = vec(frame);                   // joint frame in body space
    this.frameInv = vec(qconj(frame));
    this.lo = vec(lo); this.hi = vec(hi);
    this.target = [0, 0, 0];                   // rotation vector, joint frame
    this.targetQ = vec([0, 0, 0, 1]);
    this.kp = 0.5; this.kd = 0.5; this.maxTorque = 0.5;  // fractions make V8 store doubles from the start
    this.kp = 0; this.kd = 0; this.maxTorque = 0;
    this.s = new Float64Array(JOINT_SIZE);     // solver state
  }
}

class Contact {
  constructor() {
    this.a = 0; this.b = 0; this.slot = 0;     // b is -1 for static geometry
    this.s = new Float64Array(CONTACT_SIZE);
  }
}

// ---- maths on typed arrays: (out, offset, in, offset...) ----

// Symmetric 3x3 matrices are xx, xy, xz, yy, yz, zz.
function invSym(r, o, k) {
  const k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3], k4 = k[4], k5 = k[5];
  const a = k3 * k5 - k4 * k4, b = k2 * k4 - k1 * k5, c = k1 * k4 - k2 * k3;
  const det = k0 * a + k1 * b + k2 * c, d = det > 1e-300 ? 1 / det : 0;
  r[o] = a * d; r[o + 1] = b * d; r[o + 2] = c * d;
  r[o + 3] = (k0 * k5 - k2 * k2) * d;
  r[o + 4] = (k1 * k2 - k0 * k4) * d;
  r[o + 5] = (k0 * k3 - k1 * k1) * d;
}

// 1 / (n . K n)
function massAlong(k, n, i) {
  const x = n[i], y = n[i + 1], z = n[i + 2];
  return 1 / (x * (k[0] * x + k[1] * y + k[2] * z) + y * (k[1] * x + k[3] * y + k[4] * z) + z * (k[2] * x + k[4] * y + k[5] * z));
}

// k += the inverse mass of body b seen by an impulse at r
function addPointK(k, im, iw, b, r, i) {
  const m = im[b], o = b * 9, x = r[i], y = r[i + 1], z = r[i + 2];
  const i0 = iw[o], i1 = iw[o + 1], i2 = iw[o + 2], i3 = iw[o + 3], i4 = iw[o + 4], i5 = iw[o + 5], i6 = iw[o + 6], i7 = iw[o + 7], i8 = iw[o + 8];
  const t0 = -z * i3 + y * i6, t1 = -z * i4 + y * i7, t2 = -z * i5 + y * i8;
  const t3 = z * i0 - x * i6, t4 = z * i1 - x * i7, t5 = z * i2 - x * i8;
  const t6 = -y * i0 + x * i3, t7 = -y * i1 + x * i4;
  k[0] += m - t1 * z + t2 * y;
  k[1] += t0 * z - t2 * x;
  k[2] += -t0 * y + t1 * x;
  k[3] += m + t3 * z - t5 * x;
  k[4] += -t3 * y + t4 * x;
  k[5] += m - t6 * y + t7 * x;
}

function qmulTo(o, a, i, b, j) {
  const ax = a[i], ay = a[i + 1], az = a[i + 2], aw = a[i + 3], bx = b[j], by = b[j + 1], bz = b[j + 2], bw = b[j + 3];
  o[0] = aw * bx + ax * bw + ay * bz - az * by;
  o[1] = aw * by - ax * bz + ay * bw + az * bx;
  o[2] = aw * bz + ax * by - ay * bx + az * bw;
  o[3] = aw * bw - ax * bx - ay * by - az * bz;
}

function qconjTo(o, q, i) { o[0] = -q[i]; o[1] = -q[i + 1]; o[2] = -q[i + 2]; o[3] = q[i + 3]; }

function qrotTo(o, k, q, i, v, j) {
  const qx = q[i], qy = q[i + 1], qz = q[i + 2], qw = q[i + 3], x = v[j], y = v[j + 1], z = v[j + 2];
  const tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x);
  o[k] = x + qw * tx + (qy * tz - qz * ty);
  o[k + 1] = y + qw * ty + (qz * tx - qx * tz);
  o[k + 2] = z + qw * tz + (qx * ty - qy * tx);
}

function qlogTo(o, k, q) {
  let x = q[0], y = q[1], z = q[2], w = q[3];
  if (w < 0) { x = -x; y = -y; z = -z; w = -w; }
  const s = Math.sqrt(x * x + y * y + z * z);
  const f = s < 1e-9 ? 2 : 2 * atan2d(s, w) / s;
  o[k] = x * f; o[k + 1] = y * f; o[k + 2] = z * f;
}

// qexp(r / 2)
function qexpHalfTo(o, r) {
  const x = r[0] * 0.5, y = r[1] * 0.5, z = r[2] * 0.5, a = Math.sqrt(x * x + y * y + z * z);
  if (a < 1e-9) { o.set(qnorm([x * 0.5, y * 0.5, z * 0.5, 1])); return; }
  const [s, c] = sincos(a * 0.5), k = s / a;
  o[0] = x * k; o[1] = y * k; o[2] = z * k; o[3] = c;
}

// Scratch space
const Q1 = new Float64Array(4), Q2 = new Float64Array(4), V = new Float64Array(3), W = new Float64Array(3), ALONG = new Float64Array(3);
const K = new Float64Array(6), S = new Float64Array(6);
const AXES = vec([1, 0, 0, 0, 1, 0, 0, 0, 1]);

// From a ball at V, in the box's frame, to a box: false if they are farther apart than `room`, else leaves the normal
// in V and the gap in GAP[0]. `was` is the normal in the last substep, or null: what sank in goes back out the same way.
const GAP = new Float64Array(1), WAS = new Float64Array(3);
function ballOnBox(pr, ex, ey, ez, room, was) {
  const lx = V[0], ly = V[1], lz = V[2];
  const dx = lx - clamp(lx, -ex, ex), dy = ly - clamp(ly, -ey, ey), dz = lz - clamp(lz, -ez, ez);
  const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
  if (dist > pr + room) return false;
  if (dist > 1e-6 && (was === null || dx * was[0] + dy * was[1] + dz * was[2] > -0.5 * dist)) {
    const f = 1 / dist;
    V[0] = dx * f; V[1] = dy * f; V[2] = dz * f; GAP[0] = dist - pr;
    return true;
  }
  if (was !== null) {  // the centre is inside, or came out on the far side
    const ax = was[0] < 0 ? -was[0] : was[0], ay = was[1] < 0 ? -was[1] : was[1], az = was[2] < 0 ? -was[2] : was[2];
    V[0] = 0; V[1] = 0; V[2] = 0;
    if (ax > ay && ax > az) { const s = was[0] < 0 ? -1.0 : 1.0; V[0] = s; GAP[0] = s * lx - ex - pr; }
    else if (ay > az) { const s = was[1] < 0 ? -1.0 : 1.0; V[1] = s; GAP[0] = s * ly - ey - pr; }
    else { const s = was[2] < 0 ? -1.0 : 1.0; V[2] = s; GAP[0] = s * lz - ez - pr; }
    return true;
  }
  // the centre is inside: leave through the nearest face
  const fx = ex - (lx < 0 ? -lx : lx), fy = ey - (ly < 0 ? -ly : ly), fz = ez - (lz < 0 ? -lz : lz);
  V[0] = 0; V[1] = 0; V[2] = 0;
  if (fx < fy && fx < fz) { V[0] = lx < 0 ? -1.0 : 1.0; GAP[0] = -fx - pr; }
  else if (fy < fz) { V[1] = ly < 0 ? -1.0 : 1.0; GAP[0] = -fy - pr; }
  else { V[2] = lz < 0 ? -1.0 : 1.0; GAP[0] = -fz - pr; }
  return true;
}

// Where between V - W and V + W, in the box's frame, a box is nearest: -1 .. 1
function nearestToBox(ex, ey, ez) {
  const x = V[0], y = V[1], z = V[2], wx = W[0], wy = W[1], wz = W[2], l = wx * wx + wy * wy + wz * wz;
  let u = 0;
  for (let round = 0; round < 4; round++) {
    const qx = clamp(x + wx * u, -ex, ex), qy = clamp(y + wy * u, -ey, ey), qz = clamp(z + wz * u, -ez, ez);
    u = clamp(((qx - x) * wx + (qy - y) * wy + (qz - z) * wz) / l, -1, 1);
  }
  return u;
}

// A smooth round tube along a curve, hollow and open at both ends: evenly spaced points on its axis, and the
// curve's derivative there
class Tube {
  constructor(points, radius, thick) {
    const last = points.length - 1;
    this.at = points.map((p) => [...p]);
    this.along = points.map((p, i) => (i === 0 ? sub(points[1], p) : i === last ? sub(p, points[last - 1]) : mul(sub(points[i + 1], points[i - 1]), 0.5)));
    this.radius = radius; this.thick = thick;
  }

  // The nearest point of the axis and its direction; null beyond the ends
  nearest(p) {
    const { at, along } = this, count = at.length;
    let best = 0, least = 1e300;
    const look = (i) => { const q = at[i], x = p[0] - q[0], y = p[1] - q[1], z = p[2] - q[2], l = x * x + y * y + z * z; if (l < least) { least = l; best = i; } };
    for (let i = 0; i < count; i += 4) look(i);
    const from = best - 3 < 0 ? 0 : best - 3, to = best + 3 > count - 1 ? count - 1 : best + 3;
    for (let i = from; i <= to; i++) look(i);
    let u = dot(sub(p, at[best]), along[best]) / dot(along[best], along[best]);
    if ((best === 0 && u < 0) || (best === count - 1 && u >= 0)) return null;
    let i = best;
    if (u < 0) { i--; u += 1; }
    const a = at[i], b = at[i + 1], ta = along[i], tb = along[i + 1];
    let center, way;
    for (let round = 0; round < 3; round++) {  // Newton's method on the cubic between the two points
      const u2 = u * u, u3 = u2 * u;
      center = add(add(mul(a, 2 * u3 - 3 * u2 + 1), mul(ta, u3 - 2 * u2 + u)), add(mul(b, 3 * u2 - 2 * u3), mul(tb, u3 - u2)));
      way = add(add(mul(a, 6 * u2 - 6 * u), mul(ta, 3 * u2 - 4 * u + 1)), add(mul(b, 6 * u - 6 * u2), mul(tb, 3 * u2 - 2 * u)));
      if (round < 2) u = clamp(u + dot(sub(p, center), way) / dot(way, way), 0, 1);
    }
    return { center, way: norm(way) };
  }
}

// The gap between a ball and the wall of a tube, from inside or outside, and the normal towards the ball. It stays on
// the side where it was in the last substep, however hard it is pushed; `was` is the normal then, or null.
function ballOnTube(tube, c, r, room, was) {
  const found = tube.nearest(c), middle = tube.radius + tube.thick * 0.5;
  if (!found) {  // beyond an end, whose rim is round
    const { at, along } = tube, last = at.length - 1, p = sub(c, at[0]), q = sub(c, at[last]), first = dot(p, p) < dot(q, q);
    const from = first ? p : q, way = norm(along[first ? 0 : last]), out = mad(from, way, -dot(from, way)), size = len(out);
    if (size < 1e-6) return null;
    const v = mad(from, out, -middle / size), far = len(v), sep = far - tube.thick * 0.5 - r;
    return sep < room && far > 1e-6 ? { n: mul(v, 1 / far), sep } : null;
  }
  const d = sub(c, found.center), dist = len(d);
  if (dist < 1e-6) return null;
  const before = was !== null ? was[N] * d[0] + was[N + 1] * d[1] + was[N + 2] * d[2] : 0;
  const inside = before < -0.5 * dist ? true : before > 0.5 * dist ? false : dist < middle;
  const sep = inside ? tube.radius - dist - r : dist - tube.radius - tube.thick - r;
  return sep < room ? { n: mul(d, (inside ? -1 : 1) / dist), sep } : null;
}

const isPlane = (s) => !s.box && !s.tube;

const grown = (old, ...more) => { const a = new Float64Array(old.length + more.length); a.set(old); a.set(more, old.length); return a; };

export class World {
  constructor() {
    this.gravity = 9.81;

    // bodies, structure of arrays
    this.count = 0;
    this.x = new Float64Array(0); this.q = new Float64Array(0);    // position (3), rotation (4)
    this.v = new Float64Array(0); this.w = new Float64Array(0);    // velocities (3)
    this.im = new Float64Array(0);                                 // inverse mass
    this.il = new Float64Array(0); this.iw = new Float64Array(0);  // inverse inertia (9), body and world space
    this.impulse = new Float64Array(0);   // normal contact impulse in the last tick, N s
    this.touching = new Uint8Array(0);    // contact with static geometry in the last tick
    this.cap = new Float64Array(0);       // collision capsule: two end points and a radius (7)
    this.mu = new Float64Array(0);
    this.half = new Float64Array(0);      // half sizes (3) of a body that is a box for other bodies; 0 for a capsule
    this.rest = new Float64Array(0);      // seconds without motion, or -1 for a body that never sleeps

    this.joints = [];
    this.statics = [];
    // { body, p, r }: a sphere tested against static geometry. With `along`, against a box it is wherever between
    // p - along and p + along the box is nearest, so that no edge fits in between the spheres of a limb.
    this.probes = [];
    this.pairs = [];                      // { a, b, own, on, slack }, see world.hpp
    this.contacts = []; this.contactCount = 0;  // a pool, of which the first contactCount are in use

    this.grabBody = -1;
    this.grabLocal = new Float64Array(3); this.grabTarget = new Float64Array(3);

    this._ends = new Float64Array(0);     // the capsules' end points in world space (6)
    // the contacts of the substep before, both in the order of their slots
    this._previous = []; this._previousCount = 0; this._cursor = 0;
    this._reach = new Float64Array(0); this._bound = new Float64Array(0); this._awakeIm = new Float64Array(0);
    this._near = new Int32Array(0);       // what a body could touch now
    this._roomy = []; this._roomyTick = [];  // and what each could touch during this tick
    this._tick = 0; this._h = 0;
    this._spin = new Float64Array(0);     // how fast the farthest point of each body turns, m/s
    this._pairA = new Int32Array(0); this._pairB = new Int32Array(0); this._close = [];  // the pairs' bodies, and the pairs near each other
    this._grabJ = new Float64Array(3); this._grabK = new Float64Array(6);
    this._grabR = new Float64Array(3); this._grabE = new Float64Array(3);
  }

  addBody(p, mass, inertia, capA, capB, radius, friction) {
    const b = this.count++, inv = new Float64Array(6);
    invSym(inv, 0, inertia);
    const full = [inv[0], inv[1], inv[2], inv[1], inv[3], inv[4], inv[2], inv[4], inv[5]];
    this.x = grown(this.x, ...p);
    this.q = grown(this.q, 0, 0, 0, 1);
    this.v = grown(this.v, 0, 0, 0);
    this.w = grown(this.w, 0, 0, 0);
    this.im = grown(this.im, 1 / mass);
    this.il = grown(this.il, ...full);
    this.iw = grown(this.iw, ...full);
    this.impulse = grown(this.impulse, 0);
    this.touching = new Uint8Array([...this.touching, 0]);
    this.cap = grown(this.cap, ...capA, ...capB, radius);
    this.mu = grown(this.mu, friction);
    this.half = grown(this.half, 0, 0, 0);
    this.rest = grown(this.rest, -1);
    this._awakeIm = grown(this._awakeIm, 1 / mass);
    this._ends = new Float64Array(this.count * 6);
    this.resetContacts();
    return b;
  }

  addPlane(normal, d, friction) {
    this.statics.push({ box: false, n: vec(norm(normal)), d, c: null, q: null, qi: null, half: null, mu: friction, lo: null, hi: null, tube: null });
    this.resetContacts();
    return this.statics.length - 1;
  }

  addBox(center, rotation, half, friction) {
    const q = qnorm(rotation);
    this.statics.push({ box: true, n: null, d: 0, c: vec(center), q: vec(q), qi: vec(qconj(q)), half: vec(half), mu: friction, lo: new Float64Array(3), hi: new Float64Array(3), tube: null });
    const s = this.statics[this.statics.length - 1], x = qrot(q, [half[0], 0, 0]), y = qrot(q, [0, half[1], 0]), z = qrot(q, [0, 0, half[2]]);
    for (let i = 0; i < 3; i++) {  // the box around it, for rejecting it quickly
      const e = Math.abs(x[i]) + Math.abs(y[i]) + Math.abs(z[i]) + 1e-6;
      s.lo[i] = center[i] - e; s.hi[i] = center[i] + e;
    }
    this.resetContacts();
    return this.statics.length - 1;
  }

  // points: evenly spaced on the axis
  addTube(points, radius, thick, friction) {
    const e = radius + thick + 0.1, tube = new Tube(points, radius, thick);
    const lo = vec([0, 1, 2].map((i) => points.reduce((m, p) => (p[i] < m ? p[i] : m), points[0][i]) - e));
    const hi = vec([0, 1, 2].map((i) => points.reduce((m, p) => (p[i] > m ? p[i] : m), points[0][i]) + e));
    this.statics.push({ box: false, n: null, d: 0, c: null, q: null, qi: null, half: null, mu: friction, lo, hi, tube });
    this.resetContacts();
    return this.statics.length - 1;
  }

  setBox(b, size) { this.half.set(size, b * 3); this.resetContacts(); }

  // A sleeping body stays where it is, like static geometry, until something that moves touches it.
  // Whatever rests on it then wakes too, so that a pile does not hang in the air.
  asleep(b) { return this.rest[b] >= SLEEP; }

  // Now, and from here on whenever it comes to rest
  sleep(b) {
    if (!this.asleep(b)) this._awakeIm[b] = this.im[b];
    this.rest[b] = SLEEP;
    this.im[b] = 0;
    this.iw.fill(0, b * 9, b * 9 + 9);
    this.v.fill(0, b * 3, b * 3 + 3); this.w.fill(0, b * 3, b * 3 + 3);
  }

  wake(b) {
    if (this.rest[b] < 0) return;
    if (this.asleep(b)) this.im[b] = this._awakeIm[b];
    this.rest[b] = 0;
    this._updateInertia(b);
  }

  mass(b) { return 1 / (this.asleep(b) ? this._awakeIm[b] : this.im[b]); }

  clearStatics() { this.statics.length = 0; this.resetContacts(); }

  // Removes everything added after a mark
  truncate(bodies, numProbes, numPairs) {
    this.count = bodies;
    this.x = this.x.slice(0, bodies * 3); this.q = this.q.slice(0, bodies * 4);
    this.v = this.v.slice(0, bodies * 3); this.w = this.w.slice(0, bodies * 3);
    this.im = this.im.slice(0, bodies); this.il = this.il.slice(0, bodies * 9); this.iw = this.iw.slice(0, bodies * 9);
    this.impulse = this.impulse.slice(0, bodies); this.touching = this.touching.slice(0, bodies);
    this.cap = this.cap.slice(0, bodies * 7); this.mu = this.mu.slice(0, bodies);
    this.half = this.half.slice(0, bodies * 3); this.rest = this.rest.slice(0, bodies); this._awakeIm = this._awakeIm.slice(0, bodies);
    this.probes.length = numProbes; this.pairs.length = numPairs;
    this.resetContacts();
  }

  resetContacts() {
    // how far the probes of each body reach from its centre
    this._reach = new Float64Array(this.count);
    for (const { body, p, r, along } of this.probes) {
      this._reach[body] = Math.max(this._reach[body], len(p) + r);
      if (along) this._reach[body] = Math.max(this._reach[body], len(add(p, along)) + r, len(sub(p, along)) + r);
    }
    // and its shape for other bodies
    const { cap, half } = this;
    this._bound = new Float64Array(this.count);
    this._spin = new Float64Array(this.count);
    for (let b = 0; b < this.count; b++) {
      const c = b * 7, h = b * 3;
      this._bound[b] = half[h] > 0 ? len([half[h], half[h + 1], half[h + 2]])
        : Math.max(len([cap[c], cap[c + 1], cap[c + 2]]), len([cap[c + 3], cap[c + 4], cap[c + 5]])) + cap[c + 6];
    }
    if (this._near.length < this.statics.length) this._near = new Int32Array(this.statics.length * 2);
    while (this._roomy.length < this.count) this._roomy.push([]);
    this._roomyTick = new Array(this.count).fill(-1);
    this._pairA = new Int32Array(0);
    this.contactCount = 0;
    this._previousCount = 0;
  }

  resetJoints() {
    for (const j of this.joints) j.s.fill(0, JP, JOINT_SIZE);  // impulses and sides
    this.resetGrab();
  }

  resetGrab() { this._grabJ.fill(0); }

  pos(b) { const { x } = this; return [x[b * 3], x[b * 3 + 1], x[b * 3 + 2]]; }
  rot(b) { const { q } = this; return [q[b * 4], q[b * 4 + 1], q[b * 4 + 2], q[b * 4 + 3]]; }
  vel(b) { const { v } = this; return [v[b * 3], v[b * 3 + 1], v[b * 3 + 2]]; }
  ang(b) { const { w } = this; return [w[b * 3], w[b * 3 + 1], w[b * 3 + 2]]; }
  setPos(b, p) { this.x.set(p, b * 3); }
  setRot(b, r) { this.q.set(r, b * 4); }
  setVel(b, p) { this.v.set(p, b * 3); }
  setAng(b, p) { this.w.set(p, b * 3); }

  applyImpulse(b, point, j) {
    this.wake(b);
    this._updateInertia(b);
    this._push(b, sub(point, this.pos(b)), j);
  }

  // The highest static surface straight below a point
  groundAt(from) {
    let g = { y: 0, n: [0, 1, 0], hit: false };
    for (const s of this.statics) {
      let y, n;
      if (s.tube) {
        // where a vertical line meets the wall, as if the tube went on straight
        if (from[0] < s.lo[0] || from[0] > s.hi[0] || from[2] < s.lo[2] || from[2] > s.hi[2]) continue;
        const found = s.tube.nearest(from);
        if (!found) continue;
        const r = sub(from, found.center), fall = mad([0, -1, 0], found.way, found.way[1]);
        const a = dot(fall, fall), b = dot(r, fall), rr = dot(r, r), inner = s.tube.radius + s.tube.thick * 0.5, inside = rr < inner * inner;
        const size = inside ? s.tube.radius : s.tube.radius + s.tube.thick, disc = b * b - a * (rr - size * size);
        if (a < 1e-6 || disc < 0 || (!inside && rr > (size + 1) * (size + 1))) continue;
        const t = inside ? (Math.sqrt(disc) - b) / a : (-b - Math.sqrt(disc)) / a;
        if (t < 0 && !inside) continue;
        y = from[1] - t;
        n = mul(mad(r, fall, t), (inside ? -1 : 1) / size);
      } else if (!s.box) {
        if (s.n[1] < 0.3) continue;
        y = (s.d - s.n[0] * from[0] - s.n[2] * from[2]) / s.n[1];
        n = [s.n[0], s.n[1], s.n[2]];
      } else {
        if (from[0] < s.lo[0] || from[0] > s.hi[0] || from[2] < s.lo[2] || from[2] > s.hi[2]) continue;
        const o = qrotInv(s.q, sub(from, s.c)), dir = qrotInv(s.q, [0, -1, 0]), half = s.half;
        let t0 = -1e9, t1 = 1e9, axis = 0, miss = false;
        for (let i = 0; i < 3; i++) {
          if (dir[i] < 1e-9 && dir[i] > -1e-9) { if (o[i] < -half[i] || o[i] > half[i]) miss = true; continue; }
          const inv = 1 / dir[i];
          let a = (-half[i] - o[i]) * inv, b = (half[i] - o[i]) * inv;
          if (a > b) { const t = a; a = b; b = t; }
          if (a > t0) { t0 = a; axis = i; }
          if (b < t1) t1 = b;
        }
        if (miss || t0 > t1 || t0 < 0) continue;
        y = from[1] - t0;
        const sg = dir[axis] > 0 ? -1.0 : 1.0;
        n = qrot(s.q, [axis === 0 ? sg : 0, axis === 1 ? sg : 0, axis === 2 ? sg : 0]);
      }
      if (!g.hit || y > g.y) g = { y, n, hit: true };
    }
    return g;
  }

  tick(dt) {
    const { count, rest, v, w } = this;
    for (let b = 0; b < count; b++) { this.impulse[b] = 0; this.touching[b] = 0; }
    this._tick++;
    if (this.grabBody >= 0) this.wake(this.grabBody);
    this._findPairs(dt);
    for (const j of this.joints) j.targetQ.set(qexp(qrot(j.frame, j.target)));
    const h = dt / SUBSTEPS;
    for (let i = 0; i < SUBSTEPS; i++) this._substep(h);
    for (let b = 0; b < count; b++) {
      if (rest[b] < 0 || rest[b] >= SLEEP) continue;
      const o = b * 3;
      const motion = v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2] + 0.04 * (w[o] * w[o] + w[o + 1] * w[o + 1] + w[o + 2] * w[o + 2]);
      rest[b] = motion < STILL && b !== this.grabBody ? rest[b] + dt : 0;
      if (rest[b] >= SLEEP) { rest[b] = 0; this.sleep(b); }
    }
  }

  _updateInertia(b) {
    const { q, il, iw } = this, o = b * 9;
    const qx = q[b * 4], qy = q[b * 4 + 1], qz = q[b * 4 + 2], qw = q[b * 4 + 3];
    const r0 = 1 - 2 * (qy * qy + qz * qz), r1 = 2 * (qx * qy - qw * qz), r2 = 2 * (qx * qz + qw * qy);
    const r3 = 2 * (qx * qy + qw * qz), r4 = 1 - 2 * (qx * qx + qz * qz), r5 = 2 * (qy * qz - qw * qx);
    const r6 = 2 * (qx * qz - qw * qy), r7 = 2 * (qy * qz + qw * qx), r8 = 1 - 2 * (qx * qx + qy * qy);
    const i0 = il[o], i1 = il[o + 1], i2 = il[o + 2], i3 = il[o + 3], i4 = il[o + 4], i5 = il[o + 5], i6 = il[o + 6], i7 = il[o + 7], i8 = il[o + 8];
    const t0 = r0 * i0 + r1 * i3 + r2 * i6, t1 = r0 * i1 + r1 * i4 + r2 * i7, t2 = r0 * i2 + r1 * i5 + r2 * i8;
    const t3 = r3 * i0 + r4 * i3 + r5 * i6, t4 = r3 * i1 + r4 * i4 + r5 * i7, t5 = r3 * i2 + r4 * i5 + r5 * i8;
    const t6 = r6 * i0 + r7 * i3 + r8 * i6, t7 = r6 * i1 + r7 * i4 + r8 * i7, t8 = r6 * i2 + r7 * i5 + r8 * i8;
    iw[o] = t0 * r0 + t1 * r1 + t2 * r2; iw[o + 1] = t0 * r3 + t1 * r4 + t2 * r5; iw[o + 2] = t0 * r6 + t1 * r7 + t2 * r8;
    iw[o + 3] = t3 * r0 + t4 * r1 + t5 * r2; iw[o + 4] = t3 * r3 + t4 * r4 + t5 * r5; iw[o + 5] = t3 * r6 + t4 * r7 + t5 * r8;
    iw[o + 6] = t6 * r0 + t7 * r1 + t8 * r2; iw[o + 7] = t6 * r3 + t7 * r4 + t8 * r5; iw[o + 8] = t6 * r6 + t7 * r7 + t8 * r8;
  }

  // Applies the impulse j at r from the centre of mass
  _push(b, r, j) {
    const { v, w, iw } = this, m = this.im[b], a = b * 3, i = b * 9, jx = j[0], jy = j[1], jz = j[2];
    v[a] += jx * m; v[a + 1] += jy * m; v[a + 2] += jz * m;
    const cx = r[1] * jz - r[2] * jy, cy = r[2] * jx - r[0] * jz, cz = r[0] * jy - r[1] * jx;
    w[a] += iw[i] * cx + iw[i + 1] * cy + iw[i + 2] * cz;
    w[a + 1] += iw[i + 3] * cx + iw[i + 4] * cy + iw[i + 5] * cz;
    w[a + 2] += iw[i + 6] * cx + iw[i + 7] * cy + iw[i + 8] * cz;
  }

  // The caller fills in N, POINT, SEP and MU of the result, then calls _prepareContact.
  _addContact(a, b, slot) {
    if (this.contactCount === this.contacts.length) this.contacts.push(new Contact());
    const c = this.contacts[this.contactCount++];
    c.a = a; c.b = b; c.slot = slot;
    return c;
  }

  _prepareContact(c) {
    const { x, im, iw } = this, { s, a, b, slot } = c;
    const nx = s[N], ny = s[N + 1], nz = s[N + 2];
    let tx, ty, tz;
    if (nx < 0.6 && nx > -0.6) { tx = 0; ty = nz; tz = -ny; }
    else { tx = -nz; ty = 0; tz = nx; }
    const l = Math.sqrt(tx * tx + ty * ty + tz * tz);
    if (l > 1e-12) { const f = 1 / l; tx *= f; ty *= f; tz *= f; }
    else { tx = 0; ty = 0; tz = 0; }
    s[T] = tx; s[T + 1] = ty; s[T + 2] = tz;
    s[U] = ny * tz - nz * ty; s[U + 1] = nz * tx - nx * tz; s[U + 2] = nx * ty - ny * tx;
    K.fill(0);
    for (let i = 0; i < 3; i++) s[CA + i] = s[POINT + i] - x[a * 3 + i];
    addPointK(K, im, iw, a, s, CA);
    if (b >= 0) {
      for (let i = 0; i < 3; i++) s[CB + i] = s[POINT + i] - x[b * 3 + i];
      addPointK(K, im, iw, b, s, CB);
    }
    s[KN] = massAlong(K, s, N);
    s[KT] = massAlong(K, s, T);
    s[KU] = massAlong(K, s, U);
    // go on from its impulses in the last substep
    const p = this._before(slot);
    if (p !== null) { s[JN] = p[JN]; s[JT] = p[JT]; s[JU] = p[JU]; }
    else { s[JN] = 0; s[JT] = 0; s[JU] = 0; }
  }

  // The state of the same contact in the last substep, or null. Ask in the order of the slots.
  _before(slot) {
    const { _previous: previous, _previousCount: count } = this;
    while (this._cursor < count && previous[this._cursor].slot < slot) this._cursor++;
    return this._cursor < count && previous[this._cursor].slot === slot ? previous[this._cursor].s : null;
  }

  // The same for a box: its normal in the frame that q turns into
  _boxBefore(slot, q, i) {
    const p = this._before(slot);
    if (p === null) return null;
    qrotTo(WAS, 0, q, i, p, N);
    return WAS;
  }

  // How far apart two bodies may be and still meet in this substep
  _room(a, b) {
    const { v, _spin: spin } = this, i = a * 3, j = b * 3, x = v[i] - v[j], y = v[i + 1] - v[j + 1], z = v[i + 2] - v[j + 2];
    const way = (Math.sqrt(x * x + y * y + z * z) + spin[a] + spin[b]) * this._h;
    return way > MARGIN ? way : MARGIN;
  }

  _collide() {
    const { w, count, _bound: bound, _spin: spin } = this;
    for (let b = 0; b < count; b++) spin[b] = Math.sqrt(w[b * 3] * w[b * 3] + w[b * 3 + 1] * w[b * 3 + 1] + w[b * 3 + 2] * w[b * 3 + 2]) * bound[b];
    this._rouse();
    [this.contacts, this._previous] = [this._previous, this.contacts];
    this._previousCount = this.contactCount;
    this.contactCount = 0;
    this._cursor = 0;
    this._collideStatics();
    this._collidePairs();
  }

  // The static geometry that a body could touch, in order
  _findNear(b) {
    const { x, v, w, statics, _near: near } = this, o = b * 3;
    const way = (Math.sqrt(v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2]) + Math.sqrt(w[o] * w[o] + w[o + 1] * w[o + 1] + w[o + 2] * w[o + 2]) * this._reach[b]) * this._h;
    const reach = this._reach[b] + (way > MARGIN ? way : MARGIN) + 1e-6, px = x[b * 3], py = x[b * 3 + 1], pz = x[b * 3 + 2];
    const far = ({ lo, hi }, r) => lo !== null &&
      (px + r < lo[0] || px - r > hi[0] || pz + r < lo[2] || pz - r > hi[2] || py + r < lo[1] || py - r > hi[1]);
    const roomy = this._roomy[b];
    if (this._roomyTick[b] !== this._tick) {  // once per tick, with room for the farthest it moves in one
      this._roomyTick[b] = this._tick;
      roomy.length = 0;
      for (let k = 0; k < statics.length; k++) if (!far(statics[k], reach + 1.5)) roomy.push(k);
    }
    let count = 0;
    for (let i = 0; i < roomy.length; i++) if (!far(statics[roomy[i]], reach)) near[count++] = roomy[i];
    return count;
  }

  _collideStatics() {
    const { x, q, v, w, mu, rest, touching, probes, statics, _h: h } = this, ns = statics.length, near = this._near;
    let last = -1, count = 0;
    for (let i = 0; i < probes.length; i++) {
      const p = probes[i], b = p.body, pr = p.r;
      if (rest[b] >= SLEEP) continue;
      if (b !== last) { count = this._findNear(b); last = b; }
      qrotTo(V, 0, q, b * 4, p.p, 0);
      const o = b * 3, mx = x[o] + V[0], my = x[o + 1] + V[1], mz = x[o + 2] + V[2];
      // as far as it moves in this substep
      const sx = v[o] + (w[o + 1] * V[2] - w[o + 2] * V[1]), sy = v[o + 1] + (w[o + 2] * V[0] - w[o] * V[2]), sz = v[o + 2] + (w[o] * V[1] - w[o + 1] * V[0]);
      const way = Math.sqrt(sx * sx + sy * sy + sz * sz) * h, room = way > MARGIN ? way : MARGIN;
      if (p.along) qrotTo(ALONG, 0, q, b * 4, p.along, 0);
      for (let e = 0; e < count; e++) {
        const k = near[e], st = statics[k], slot = i * ns + k;
        let nx, ny, nz, sep, cx = mx, cy = my, cz = mz;
        if (st.tube) {
          const wall = ballOnTube(st.tube, [cx, cy, cz], pr, room, this._before(slot));
          if (!wall) continue;
          [nx, ny, nz] = wall.n;
          sep = wall.sep;
        } else if (!st.box) {
          const n = st.n;
          nx = n[0]; ny = n[1]; nz = n[2];
          sep = nx * cx + ny * cy + nz * cz - st.d - pr;
          if (!(sep < room)) continue;
        } else {
          const c = st.c, half = st.half, ex = half[0], ey = half[1], ez = half[2];
          V[0] = cx - c[0]; V[1] = cy - c[1]; V[2] = cz - c[2];
          qrotTo(V, 0, st.qi, 0, V, 0);
          if (p.along) {
            qrotTo(W, 0, st.qi, 0, ALONG, 0);
            const u = nearestToBox(ex, ey, ez);
            cx += ALONG[0] * u; cy += ALONG[1] * u; cz += ALONG[2] * u;
            V[0] += W[0] * u; V[1] += W[1] * u; V[2] += W[2] * u;
          }
          if (!ballOnBox(pr, ex, ey, ez, room, this._boxBefore(slot, st.qi, 0))) continue;
          sep = GAP[0];
          qrotTo(V, 0, st.q, 0, V, 0);
          nx = V[0]; ny = V[1]; nz = V[2];
        }
        const contact = this._addContact(b, -1, slot), s = contact.s;
        s[N] = nx; s[N + 1] = ny; s[N + 2] = nz;
        s[POINT] = cx + nx * -pr; s[POINT + 1] = cy + ny * -pr; s[POINT + 2] = cz + nz * -pr;
        s[SEP] = sep;
        s[MU] = mu[b] * st.mu;
        this._prepareContact(contact);
        if (sep < SLOP + 0.003) touching[b] = 1;
      }
    }
  }

  // The pairs that could touch during this tick, in order
  _findPairs(dt) {
    const { x, pairs, _bound: bound, _close: close } = this, room = 2 * MAX_SPEED * dt + MARGIN + 1e-6;
    let { _pairA: first, _pairB: second } = this;
    if (first.length !== pairs.length) {
      first = this._pairA = Int32Array.from(pairs, (p) => p.a);
      second = this._pairB = Int32Array.from(pairs, (p) => p.b);
    }
    close.length = 0;
    for (let i = 0; i < first.length; i++) {
      const a = first[i], b = second[i], k = a * 3, l = b * 3, dx = x[k] - x[l], dy = x[k + 1] - x[l + 1], dz = x[k + 2] - x[l + 2], r = bound[a] + bound[b] + room;
      if (dx * dx + dy * dy + dz * dz <= r * r && pairs[i].on) close.push(i);
    }
  }

  // Whether the shapes of two bodies may be as close as `room`
  _within(a, b, room) {
    const { x, _bound: bound } = this, i = a * 3, j = b * 3, dx = x[i] - x[j], dy = x[i + 1] - x[j + 1], dz = x[i + 2] - x[j + 2];
    const r = bound[a] + bound[b] + room + 1e-6;
    return dx * dx + dy * dy + dz * dz <= r * r;
  }

  // A ball of one body against the box of another; returns the gap
  _ballOnBody(from, onto, cx, cy, cz, r, slot, room, dry) {
    const { x, q, half, mu } = this, o = onto * 3;
    qconjTo(Q1, q, onto * 4);
    V[0] = cx - x[o]; V[1] = cy - x[o + 1]; V[2] = cz - x[o + 2];
    qrotTo(V, 0, Q1, 0, V, 0);
    if (!ballOnBox(r, half[o], half[o + 1], half[o + 2], room, dry ? null : this._boxBefore(slot, Q1, 0))) return 1e9;
    const sep = GAP[0];
    if (dry) return sep;
    qrotTo(V, 0, q, onto * 4, V, 0);
    const contact = this._addContact(from, onto, slot), s = contact.s, nx = V[0], ny = V[1], nz = V[2];
    s[N] = nx; s[N + 1] = ny; s[N + 2] = nz;
    s[POINT] = cx + nx * -r; s[POINT + 1] = cy + ny * -r; s[POINT + 2] = cz + nz * -r;
    s[SEP] = sep;
    s[MU] = mu[from] * mu[onto];
    this._prepareContact(contact);
    return sep;
  }

  _cornersOnBody(from, onto, slot, room, dry) {
    const { x, q, half } = this, o = from * 3, hx = half[o], hy = half[o + 1], hz = half[o + 2];
    let least = 1e9;
    for (let k = 0; k < 8; k++) {
      V[0] = k & 1 ? hx - CORNER : CORNER - hx; V[1] = k & 2 ? hy - CORNER : CORNER - hy; V[2] = k & 4 ? hz - CORNER : CORNER - hz;
      qrotTo(V, 0, q, from * 4, V, 0);
      const sep = this._ballOnBody(from, onto, x[o] + V[0], x[o + 1] + V[1], x[o + 2] + V[2], CORNER, slot + k, room, dry);
      if (sep < least) least = sep;
    }
    return least;
  }

  // Contacts of two bodies of which at least one is a box: the corners of boxes, and three balls for a capsule.
  // Returns the smallest gap. With `dry`, makes no contacts.
  _collideBox(a, b, slot, room, dry) {
    const { x, q, cap, half } = this, boxA = half[a * 3] > 0, boxB = half[b * 3] > 0;
    if (boxA && boxB) {
      const least = this._cornersOnBody(a, b, slot, room, dry), other = this._cornersOnBody(b, a, slot + 8, room, dry);
      return other < least ? other : least;
    }
    const from = boxA ? b : a, onto = boxA ? a : b, i = from * 3, j = onto * 3, c = from * 7, r = cap[c + 6];
    qrotTo(W, 0, q, from * 4, cap, c);
    const px = x[i] + W[0], py = x[i + 1] + W[1], pz = x[i + 2] + W[2];
    qrotTo(W, 0, q, from * 4, cap, c + 3);
    const ex = x[i] + W[0], ey = x[i + 1] + W[1], ez = x[i + 2] + W[2], dx = ex - px, dy = ey - py, dz = ez - pz;
    const dd = dx * dx + dy * dy + dz * dz;
    let least = this._ballOnBody(from, onto, px, py, pz, r, slot, room, dry);
    if (dd < 1e-10) return least;
    least = Math.min(least, this._ballOnBody(from, onto, ex, ey, ez, r, slot + 1, room, dry));
    // the middle one is where the box is nearest
    qconjTo(Q1, q, onto * 4);
    V[0] = px + dx * 0.5 - x[j]; V[1] = py + dy * 0.5 - x[j + 1]; V[2] = pz + dz * 0.5 - x[j + 2];
    W[0] = dx * 0.5; W[1] = dy * 0.5; W[2] = dz * 0.5;
    qrotTo(V, 0, Q1, 0, V, 0); qrotTo(W, 0, Q1, 0, W, 0);
    const t = 0.5 + 0.5 * nearestToBox(half[j], half[j + 1], half[j + 2]);
    if (t > 0.1 && t < 0.9) least = Math.min(least, this._ballOnBody(from, onto, px + dx * t, py + dy * t, pz + dz * t, r, slot + 2, room, dry));
    return least;
  }

  // Wakes the sleeping bodies that something moving touches, and all that rests on them
  _rouse() {
    const { x, rest, pairs, half, v, count, _close: close } = this;
    let any = false, more = false;
    for (let b = 0; b < count && !any; b++) any = rest[b] >= SLEEP;
    if (!any) return;
    const woken = new Uint8Array(count);
    for (let i = 0; i < close.length; i++) {
      const { a, b } = pairs[close[i]], first = rest[a] >= SLEEP;
      if (first === rest[b] >= SLEEP) continue;
      const room = this._room(a, b);
      if (!this._within(a, b, room)) continue;
      const sleeper = first ? a : b, m = (first ? b : a) * 3;
      if (v[m] * v[m] + v[m + 1] * v[m + 1] + v[m + 2] * v[m + 2] < STIR * STIR) continue;
      if ((half[a * 3] > 0 || half[b * 3] > 0) && this._collideBox(a, b, 0, room, true) > room) continue;
      this.wake(sleeper);
      woken[sleeper] = 1;
      more = true;
    }
    while (more) {
      more = false;
      for (let i = 0; i < close.length; i++) {
        const { a, b } = pairs[close[i]], first = rest[a] >= SLEEP;
        if (first === rest[b] >= SLEEP) continue;
        const sleeper = first ? a : b, other = first ? b : a;
        if (!woken[other] || x[sleeper * 3 + 1] <= x[other * 3 + 1] + ABOVE || !this._within(a, b, MARGIN)) continue;
        this.wake(sleeper);
        woken[sleeper] = 1;
        more = true;
      }
    }
  }

  // With `resting`, makes no contacts but gives every pair the slack to stay as it is.
  _collidePairs(resting = false) {
    const { x, q, cap, mu, half, rest, pairs, count, _ends: ends, _close: close } = this, base = this.probes.length * this.statics.length;
    for (let b = 0; b < count; b++)
      for (let e = 0; e < 2; e++) {
        const o = b * 6 + e * 3;
        qrotTo(ends, o, q, b * 4, cap, b * 7 + e * 3);
        for (let i = 0; i < 3; i++) ends[o + i] = x[b * 3 + i] + ends[o + i];
      }
    for (let n = 0; n < (resting ? pairs.length : close.length); n++) {
      const i = resting ? n : close[n], pair = pairs[i];
      if (!pair.on) continue;
      const a = pair.a, b = pair.b, ai = a * 6, bi = b * 6, slot = base + i * 16;
      let room = MARGIN;
      if (!resting) {
        if (rest[a] >= SLEEP && rest[b] >= SLEEP) continue;
        room = this._room(a, b);
        if (!this._within(a, b, room)) continue;
        if (half[a * 3] > 0 || half[b * 3] > 0) { this._collideBox(a, b, slot, room, false); continue; }
      }
      const a0x = ends[ai], a0y = ends[ai + 1], a0z = ends[ai + 2], b0x = ends[bi], b0y = ends[bi + 1], b0z = ends[bi + 2];
      // closest points of two segments
      const dax = ends[ai + 3] - a0x, day = ends[ai + 4] - a0y, daz = ends[ai + 5] - a0z;
      const dbx = ends[bi + 3] - b0x, dby = ends[bi + 4] - b0y, dbz = ends[bi + 5] - b0z;
      const rx = a0x - b0x, ry = a0y - b0y, rz = a0z - b0z;
      const aa = dax * dax + day * day + daz * daz, ee = dbx * dbx + dby * dby + dbz * dbz, f = dbx * rx + dby * ry + dbz * rz;
      let s, t;
      if (aa < 1e-10 && ee < 1e-10) { s = 0; t = 0; }
      else if (aa < 1e-10) { s = 0; t = clamp(f / ee, 0, 1); }
      else {
        const c = dax * rx + day * ry + daz * rz;
        if (ee < 1e-10) { t = 0; s = clamp(-c / aa, 0, 1); }
        else {
          const bb = dax * dbx + day * dby + daz * dbz, den = aa * ee - bb * bb;
          s = den > 1e-10 ? clamp((bb * f - c * ee) / den, 0, 1) : 0.5;
          t = (bb * s + f) / ee;
          if (t < 0) { t = 0; s = clamp(-c / aa, 0, 1); }
          else if (t > 1) { t = 1; s = clamp((bb - c) / aa, 0, 1); }
        }
      }
      const qx = b0x + dbx * t, qy = b0y + dby * t, qz = b0z + dbz * t;
      const dx = a0x + dax * s - qx, dy = a0y + day * s - qy, dz = a0z + daz * s - qz;
      const ra = cap[a * 7 + 6], rb = cap[b * 7 + 6];
      const dist = Math.sqrt(dx * dx + dy * dy + dz * dz);
      let sep = dist - ra - rb;
      if (resting) { pair.slack = sep < MARGIN ? MARGIN - sep : 0; continue; }
      if (dist < 1e-6) continue;
      let g = 1 / dist;
      // two axes that crossed since the last substep go back the way they came
      if (sep < 0 && s > 0 && s < 1 && t > 0 && t < 1) {
        const p = this._before(slot);
        if (p !== null && p[N] * dx + p[N + 1] * dy + p[N + 2] * dz < 0) { g = -g; sep = -dist - ra - rb; }
      }
      sep += pair.slack;
      if (sep > room) continue;
      const nx = dx * g, ny = dy * g, nz = dz * g, k = rb + sep * 0.5;
      const contact = this._addContact(a, b, slot), cs = contact.s;
      cs[N] = nx; cs[N + 1] = ny; cs[N + 2] = nz;
      cs[POINT] = qx + nx * k; cs[POINT + 1] = qy + ny * k; cs[POINT + 2] = qz + nz * k;
      cs[SEP] = sep;
      cs[MU] = pair.own ? 0 : mu[a] * mu[b];
      this._prepareContact(contact);
    }
  }

  _prepareJoint(j, h) {
    const { x, q, im, iw } = this, { a, b, s, lo, hi } = j;
    qrotTo(s, RA, q, a * 4, j.la, 0);
    qrotTo(s, RB, q, b * 4, j.lb, 0);
    for (let i = 0; i < 3; i++) s[ERR + i] = x[b * 3 + i] + s[RB + i] - (x[a * 3 + i] + s[RA + i]);
    K.fill(0);
    addPointK(K, im, iw, a, s, RA);
    addPointK(K, im, iw, b, s, RB);
    invSym(s, KINV, K);

    const g = h * (j.kd + h * j.kp), gamma = g > 0 ? 1 / g : 0;
    s[GAMMA] = gamma;
    s[BETA] = h * j.kp * gamma;
    qmulTo(Q1, q, a * 4, j.targetQ, 0);
    qconjTo(Q1, Q1, 0);
    qmulTo(Q2, q, b * 4, Q1, 0);
    qlogTo(s, MERR, Q2);
    const ia = a * 9, ib = b * 9;
    S[0] = iw[ia] + iw[ib]; S[1] = iw[ia + 1] + iw[ib + 1]; S[2] = iw[ia + 2] + iw[ib + 2];
    S[3] = iw[ia + 4] + iw[ib + 4]; S[4] = iw[ia + 5] + iw[ib + 5]; S[5] = iw[ia + 8] + iw[ib + 8];
    K.set(S);
    K[0] += gamma; K[3] += gamma; K[5] += gamma;
    invSym(s, MINV, K);

    qconjTo(Q1, q, a * 4);
    qmulTo(Q2, Q1, 0, q, b * 4);
    qlogTo(V, 0, Q2);
    qexpHalfTo(Q2, V);
    qmulTo(Q1, q, a * 4, Q2, 0);
    qmulTo(Q1, Q1, 0, j.frame, 0);
    qrotTo(V, 0, j.frameInv, 0, V, 0);
    for (let i = 0; i < 3; i++) {
      qrotTo(W, 0, Q1, 0, AXES, i * 3);
      const l = lo[i], u = hi[i], r = V[i];
      let side, sg, ac;
      if (u - l < 1e-6) { side = 2; sg = 1; ac = r - l; }
      else if (r - l < u - r) { side = 1; sg = 1; ac = r - l; }
      else { side = -1; sg = -1; ac = u - r; }
      if (side !== 2 && ac > 0.5) side = 0;
      if (side !== s[SIDE + i]) { s[SIDE + i] = side; s[JL + i] = 0; }
      s[AC + i] = ac;
      for (let k = 0; k < 3; k++) s[AX + i * 3 + k] = W[k] * sg;
      s[AK + i] = massAlong(S, s, AX + i * 3);
    }
  }

  _warmStart() {
    const { v, w, im, iw, joints, contacts, contactCount } = this;
    for (const j of joints) {
      const s = j.s, a = j.a * 3, b = j.b * 3, ia = j.a * 9, ib = j.b * 9, ma = im[j.a], mb = im[j.b];
      const px = s[JP], py = s[JP + 1], pz = s[JP + 2];
      v[a] -= px * ma; v[a + 1] -= py * ma; v[a + 2] -= pz * ma;
      v[b] += px * mb; v[b + 1] += py * mb; v[b + 2] += pz * mb;
      const ax = s[RA + 1] * pz - s[RA + 2] * py, ay = s[RA + 2] * px - s[RA] * pz, az = s[RA] * py - s[RA + 1] * px;
      const bx = s[RB + 1] * pz - s[RB + 2] * py, by = s[RB + 2] * px - s[RB] * pz, bz = s[RB] * py - s[RB + 1] * px;
      const l0 = s[JL], l1 = s[JL + 1], l2 = s[JL + 2];
      const tx = s[JM] + s[AX] * l0 + s[AX + 3] * l1 + s[AX + 6] * l2;
      const ty = s[JM + 1] + s[AX + 1] * l0 + s[AX + 4] * l1 + s[AX + 7] * l2;
      const tz = s[JM + 2] + s[AX + 2] * l0 + s[AX + 5] * l1 + s[AX + 8] * l2;
      for (let i = 0; i < 3; i++) {
        const o = ia + i * 3, p = ib + i * 3;
        w[a + i] = w[a + i] - (iw[o] * ax + iw[o + 1] * ay + iw[o + 2] * az) - (iw[o] * tx + iw[o + 1] * ty + iw[o + 2] * tz);
        w[b + i] = w[b + i] + (iw[p] * bx + iw[p + 1] * by + iw[p + 2] * bz) + (iw[p] * tx + iw[p + 1] * ty + iw[p + 2] * tz);
      }
    }
    if (this.grabBody >= 0) this._push(this.grabBody, this._grabR, this._grabJ);
    for (let n = 0; n < contactCount; n++) {
      const c = contacts[n], s = c.s, jn = s[JN], jt = s[JT], ju = s[JU];
      const px = s[N] * jn + s[T] * jt + s[U] * ju;
      const py = s[N + 1] * jn + s[T + 1] * jt + s[U + 1] * ju;
      const pz = s[N + 2] * jn + s[T + 2] * jt + s[U + 2] * ju;
      let b = c.a, r = CA, sg = 1;
      for (let e = 0; e < 2; e++) {
        const m = im[b] * sg, o = b * 3, i = b * 9;
        v[o] += px * m; v[o + 1] += py * m; v[o + 2] += pz * m;
        const cx = s[r + 1] * pz - s[r + 2] * py, cy = s[r + 2] * px - s[r] * pz, cz = s[r] * py - s[r + 1] * px;
        w[o] += (iw[i] * cx + iw[i + 1] * cy + iw[i + 2] * cz) * sg;
        w[o + 1] += (iw[i + 3] * cx + iw[i + 4] * cy + iw[i + 5] * cz) * sg;
        w[o + 2] += (iw[i + 6] * cx + iw[i + 7] * cy + iw[i + 8] * cz) * sg;
        if (c.b < 0) break;
        b = c.b; r = CB; sg = -1;
      }
    }
  }

  _solveJoints(h, bias) {
    const { v, w, im, iw, joints } = this;
    for (let n = 0; n < joints.length; n++) {
      const j = joints[n], s = j.s, a = j.a * 3, b = j.b * 3, ia = j.a * 9, ib = j.b * 9;
      const a0 = iw[ia], a1 = iw[ia + 1], a2 = iw[ia + 2], a3 = iw[ia + 3], a4 = iw[ia + 4], a5 = iw[ia + 5], a6 = iw[ia + 6], a7 = iw[ia + 7], a8 = iw[ia + 8];
      const b0 = iw[ib], b1 = iw[ib + 1], b2 = iw[ib + 2], b3 = iw[ib + 3], b4 = iw[ib + 4], b5 = iw[ib + 5], b6 = iw[ib + 6], b7 = iw[ib + 7], b8 = iw[ib + 8];
      let wax = w[a], way = w[a + 1], waz = w[a + 2], wbx = w[b], wby = w[b + 1], wbz = w[b + 2];

      // motor
      const gamma = s[GAMMA];
      if (gamma > 0) {
        const beta = s[BETA], mx = s[JM], my = s[JM + 1], mz = s[JM + 2];
        const rx = -(wbx - wax + beta * s[MERR] + gamma * mx);
        const ry = -(wby - way + beta * s[MERR + 1] + gamma * my);
        const rz = -(wbz - waz + beta * s[MERR + 2] + gamma * mz);
        let nx = mx + (s[MINV] * rx + s[MINV + 1] * ry + s[MINV + 2] * rz);
        let ny = my + (s[MINV + 1] * rx + s[MINV + 3] * ry + s[MINV + 4] * rz);
        let nz = mz + (s[MINV + 2] * rx + s[MINV + 4] * ry + s[MINV + 5] * rz);
        const l = Math.sqrt(nx * nx + ny * ny + nz * nz), cap = j.maxTorque * h;
        if (l > cap) { const f = cap / l; nx *= f; ny *= f; nz *= f; }
        s[JM] = nx; s[JM + 1] = ny; s[JM + 2] = nz;
        const tx = nx - mx, ty = ny - my, tz = nz - mz;
        wax -= a0 * tx + a1 * ty + a2 * tz; way -= a3 * tx + a4 * ty + a5 * tz; waz -= a6 * tx + a7 * ty + a8 * tz;
        wbx += b0 * tx + b1 * ty + b2 * tz; wby += b3 * tx + b4 * ty + b5 * tz; wbz += b6 * tx + b7 * ty + b8 * tz;
      }

      // limits
      for (let i = 0; i < 3; i++) {
        const side = s[SIDE + i];
        if (side === 0) continue;
        const x = s[AX + i * 3], y = s[AX + i * 3 + 1], z = s[AX + i * 3 + 2], ac = s[AC + i], jl = s[JL + i];
        const cd = x * (wbx - wax) + y * (wby - way) + z * (wbz - waz);
        let bi = 0, ms = 1, is = 0;
        if (side !== 2 && ac > 0) bi = ac / h;
        else if (bias) { bi = clamp(JOINT_SOFT.rate * ac, -8, 8); ms = JOINT_SOFT.mass; is = JOINT_SOFT.impulse; }
        let l = jl + (-s[AK + i] * ms * (cd + bi) - is * jl);
        if (side !== 2 && l < 0) l = 0;
        const d = l - jl;
        s[JL + i] = l;
        const tx = x * d, ty = y * d, tz = z * d;
        wax -= a0 * tx + a1 * ty + a2 * tz; way -= a3 * tx + a4 * ty + a5 * tz; waz -= a6 * tx + a7 * ty + a8 * tz;
        wbx += b0 * tx + b1 * ty + b2 * tz; wby += b3 * tx + b4 * ty + b5 * tz; wbz += b6 * tx + b7 * ty + b8 * tz;
      }

      // anchor
      const rax = s[RA], ray = s[RA + 1], raz = s[RA + 2], rbx = s[RB], rby = s[RB + 1], rbz = s[RB + 2];
      let dx = v[b] + (wby * rbz - wbz * rby) - (v[a] + (way * raz - waz * ray));
      let dy = v[b + 1] + (wbz * rbx - wbx * rbz) - (v[a + 1] + (waz * rax - wax * raz));
      let dz = v[b + 2] + (wbx * rby - wby * rbx) - (v[a + 2] + (wax * ray - way * rax));
      let ms = 1, is = 0;
      if (bias) {
        const rate = JOINT_SOFT.rate;
        dx += s[ERR] * rate; dy += s[ERR + 1] * rate; dz += s[ERR + 2] * rate;
        ms = JOINT_SOFT.mass; is = JOINT_SOFT.impulse;
      }
      const jx = s[JP], jy = s[JP + 1], jz = s[JP + 2];
      const px = -(s[KINV] * dx + s[KINV + 1] * dy + s[KINV + 2] * dz) * ms - is * jx;
      const py = -(s[KINV + 1] * dx + s[KINV + 3] * dy + s[KINV + 4] * dz) * ms - is * jy;
      const pz = -(s[KINV + 2] * dx + s[KINV + 4] * dy + s[KINV + 5] * dz) * ms - is * jz;
      s[JP] = jx + px; s[JP + 1] = jy + py; s[JP + 2] = jz + pz;
      const ma = im[j.a], mb = im[j.b];
      v[a] -= px * ma; v[a + 1] -= py * ma; v[a + 2] -= pz * ma;
      v[b] += px * mb; v[b + 1] += py * mb; v[b + 2] += pz * mb;
      const ax = ray * pz - raz * py, ay = raz * px - rax * pz, az = rax * py - ray * px;
      const bx = rby * pz - rbz * py, by = rbz * px - rbx * pz, bz = rbx * py - rby * px;
      w[a] = wax - (a0 * ax + a1 * ay + a2 * az); w[a + 1] = way - (a3 * ax + a4 * ay + a5 * az); w[a + 2] = waz - (a6 * ax + a7 * ay + a8 * az);
      w[b] = wbx + (b0 * bx + b1 * by + b2 * bz); w[b + 1] = wby + (b3 * bx + b4 * by + b5 * bz); w[b + 2] = wbz + (b6 * bx + b7 * by + b8 * bz);
    }
  }

  _solveContacts(h, bias) {
    const { v, w, im, iw, contacts, contactCount } = this;
    for (let n = 0; n < contactCount; n++) {
      const c = contacts[n], s = c.s, a = c.a * 3, ia = c.a * 9, ma = im[c.a], both = c.b >= 0;
      const nx = s[N], ny = s[N + 1], nz = s[N + 2], tx = s[T], ty = s[T + 1], tz = s[T + 2], ux = s[U], uy = s[U + 1], uz = s[U + 2];
      const rax = s[CA], ray = s[CA + 1], raz = s[CA + 2], jn = s[JN];
      const a0 = iw[ia], a1 = iw[ia + 1], a2 = iw[ia + 2], a3 = iw[ia + 3], a4 = iw[ia + 4], a5 = iw[ia + 5], a6 = iw[ia + 6], a7 = iw[ia + 7], a8 = iw[ia + 8];
      let vax = v[a], vay = v[a + 1], vaz = v[a + 2], wax = w[a], way = w[a + 1], waz = w[a + 2];
      // static geometry is a body b that never moves: subtracting its zero velocity changes no bit
      let b = 0, mb = 0, rbx = 0, rby = 0, rbz = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0, b7 = 0, b8 = 0;
      let vbx = 0, vby = 0, vbz = 0, wbx = 0, wby = 0, wbz = 0;
      if (both) {
        const ib = c.b * 9;
        b = c.b * 3; mb = im[c.b];
        rbx = s[CB]; rby = s[CB + 1]; rbz = s[CB + 2];
        b0 = iw[ib]; b1 = iw[ib + 1]; b2 = iw[ib + 2]; b3 = iw[ib + 3]; b4 = iw[ib + 4]; b5 = iw[ib + 5]; b6 = iw[ib + 6]; b7 = iw[ib + 7]; b8 = iw[ib + 8];
        vbx = v[b]; vby = v[b + 1]; vbz = v[b + 2]; wbx = w[b]; wby = w[b + 1]; wbz = w[b + 2];
      }

      // friction, limited by the last known normal impulse
      let dx = vax + (way * raz - waz * ray), dy = vay + (waz * rax - wax * raz), dz = vaz + (wax * ray - way * rax);
      if (both) { dx -= vbx + (wby * rbz - wbz * rby); dy -= vby + (wbz * rbx - wbx * rbz); dz -= vbz + (wbx * rby - wby * rbx); }
      const jt = s[JT], ju = s[JU];
      let nt = jt - s[KT] * (dx * tx + dy * ty + dz * tz), nu = ju - s[KU] * (dx * ux + dy * uy + dz * uz);
      const l = Math.sqrt(nt * nt + nu * nu), cap = s[MU] * jn;
      if (l > cap) { const f = cap / l; nt *= f; nu *= f; }
      s[JT] = nt; s[JU] = nu;
      const et = nt - jt, eu = nu - ju;
      let px = tx * et + ux * eu, py = ty * et + uy * eu, pz = tz * et + uz * eu;
      vax += px * ma; vay += py * ma; vaz += pz * ma;
      let cx = ray * pz - raz * py, cy = raz * px - rax * pz, cz = rax * py - ray * px;
      wax += a0 * cx + a1 * cy + a2 * cz; way += a3 * cx + a4 * cy + a5 * cz; waz += a6 * cx + a7 * cy + a8 * cz;
      if (both) {
        vbx -= px * mb; vby -= py * mb; vbz -= pz * mb;
        cx = rby * pz - rbz * py; cy = rbz * px - rbx * pz; cz = rbx * py - rby * px;
        wbx -= b0 * cx + b1 * cy + b2 * cz; wby -= b3 * cx + b4 * cy + b5 * cz; wbz -= b6 * cx + b7 * cy + b8 * cz;
      }

      // normal
      dx = vax + (way * raz - waz * ray); dy = vay + (waz * rax - wax * raz); dz = vaz + (wax * ray - way * rax);
      if (both) { dx -= vbx + (wby * rbz - wbz * rby); dy -= vby + (wbz * rbx - wbx * rbz); dz -= vbz + (wbx * rby - wby * rbx); }
      const sep = s[SEP];
      let bi = 0, ms = 1, is = 0;
      if (sep > 0) bi = sep / h;
      else if (bias) {
        bi = CONTACT_SOFT.rate * (sep + SLOP < 0 ? sep + SLOP : 0);
        if (bi < -MAX_PUSH) bi = -MAX_PUSH;
        ms = CONTACT_SOFT.mass; is = CONTACT_SOFT.impulse;
      }
      let i = jn - s[KN] * ms * (dx * nx + dy * ny + dz * nz + bi) - is * jn;
      if (i < 0) i = 0;
      s[JN] = i;
      const d = i - jn;
      px = nx * d; py = ny * d; pz = nz * d;
      v[a] = vax + px * ma; v[a + 1] = vay + py * ma; v[a + 2] = vaz + pz * ma;
      cx = ray * pz - raz * py; cy = raz * px - rax * pz; cz = rax * py - ray * px;
      w[a] = wax + (a0 * cx + a1 * cy + a2 * cz); w[a + 1] = way + (a3 * cx + a4 * cy + a5 * cz); w[a + 2] = waz + (a6 * cx + a7 * cy + a8 * cz);
      if (both) {
        v[b] = vbx - px * mb; v[b + 1] = vby - py * mb; v[b + 2] = vbz - pz * mb;
        cx = rby * pz - rbz * py; cy = rbz * px - rbx * pz; cz = rbx * py - rby * px;
        w[b] = wbx - (b0 * cx + b1 * cy + b2 * cz); w[b + 1] = wby - (b3 * cx + b4 * cy + b5 * cz); w[b + 2] = wbz - (b6 * cx + b7 * cy + b8 * cz);
      }
    }
  }

  _prepareGrab(h) {
    const { x, q, _grabR: r, _grabE: e } = this, b = this.grabBody;
    qrotTo(r, 0, q, b * 4, this.grabLocal, 0);
    for (let i = 0; i < 3; i++) e[i] = x[b * 3 + i] + r[i] - this.grabTarget[i];
    const g = 1 / (h * (GRAB_D + h * GRAB_K));
    K.fill(0);
    K[0] = g; K[3] = g; K[5] = g;
    addPointK(K, this.im, this.iw, b, r, 0);
    invSym(this._grabK, 0, K);
  }

  _solveGrab(h) {
    if (this.grabBody < 0) return;
    const { v, w, _grabJ: j, _grabK: k, _grabR: r, _grabE: e } = this, b = this.grabBody * 3;
    const g = 1 / (h * (GRAB_D + h * GRAB_K)), beta = h * GRAB_K * g;
    const wx = w[b], wy = w[b + 1], wz = w[b + 2];
    const x = -(v[b] + (wy * r[2] - wz * r[1]) + beta * e[0] + g * j[0]);
    const y = -(v[b + 1] + (wz * r[0] - wx * r[2]) + beta * e[1] + g * j[1]);
    const z = -(v[b + 2] + (wx * r[1] - wy * r[0]) + beta * e[2] + g * j[2]);
    let nx = j[0] + (k[0] * x + k[1] * y + k[2] * z);
    let ny = j[1] + (k[1] * x + k[3] * y + k[4] * z);
    let nz = j[2] + (k[2] * x + k[4] * y + k[5] * z);
    const l = Math.sqrt(nx * nx + ny * ny + nz * nz), cap = GRAB_FORCE * h;
    if (l > cap) { const s = cap / l; nx *= s; ny *= s; nz *= s; }
    V[0] = nx - j[0]; V[1] = ny - j[1]; V[2] = nz - j[2];
    j[0] = nx; j[1] = ny; j[2] = nz;
    this._push(this.grabBody, r, V);
  }

  _integrate(h) {
    const { x, q, v, w, rest, count } = this, k = 0.5 * h;
    for (let b = 0; b < count; b++) {
      if (rest[b] >= SLEEP) continue;
      const o = b * 3, p = b * 4;
      let s = Math.sqrt(v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2]);
      if (s > MAX_SPEED) { s = MAX_SPEED / s; v[o] *= s; v[o + 1] *= s; v[o + 2] *= s; }
      s = Math.sqrt(w[o] * w[o] + w[o + 1] * w[o + 1] + w[o + 2] * w[o + 2]);
      if (s > MAX_SPIN) { s = MAX_SPIN / s; w[o] *= s; w[o + 1] *= s; w[o + 2] *= s; }
      x[o] += v[o] * h; x[o + 1] += v[o + 1] * h; x[o + 2] += v[o + 2] * h;
      // qnorm(q + (w k, 0) q); the terms with 0 decide the sign of zeros
      const ax = w[o] * k, ay = w[o + 1] * k, az = w[o + 2] * k, qx = q[p], qy = q[p + 1], qz = q[p + 2], qw = q[p + 3];
      const nx = qx + (0 * qx + ax * qw + ay * qz - az * qy);
      const ny = qy + (0 * qy - ax * qz + ay * qw + az * qx);
      const nz = qz + (0 * qz + ax * qy - ay * qx + az * qw);
      const nw = qw + (0 * qw - ax * qx - ay * qy - az * qz);
      const l = Math.sqrt(nx * nx + ny * ny + nz * nz + nw * nw);
      if (l < 1e-12) { q[p] = 0; q[p + 1] = 0; q[p + 2] = 0; q[p + 3] = 1; continue; }
      const f = 1 / l;
      q[p] = nx * f; q[p + 1] = ny * f; q[p + 2] = nz * f; q[p + 3] = nw * f;
    }
  }

  _substep(h) {
    this._h = h;
    const { v, w, count, joints, impulse } = this;
    const dl = 1 - 0.05 * h, da = 1 - 0.2 * h;
    for (let b = 0; b < count; b++) {
      if (this.rest[b] >= SLEEP) continue;
      v[b * 3 + 1] -= this.gravity * h;
      for (let i = 0; i < 3; i++) { v[b * 3 + i] *= dl; w[b * 3 + i] *= da; }
      this._updateInertia(b);
    }
    this._collide();
    for (let i = 0; i < joints.length; i++) this._prepareJoint(joints[i], h);
    if (this.grabBody >= 0) this._prepareGrab(h);
    this._warmStart();
    for (let it = 0; it < 2; it++) {
      this._solveJoints(h, true);
      this._solveGrab(h);
      this._solveContacts(h, true);
    }
    this._integrate(h);
    this._solveJoints(h, false);
    this._solveGrab(h);
    this._solveContacts(h, false);

    for (let i = 0; i < this.contactCount; i++) {
      const c = this.contacts[i], s = c.s;
      impulse[c.a] += s[JN];
      if (c.b >= 0) impulse[c.b] += s[JN];
    }
  }
}
