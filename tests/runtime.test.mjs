// usage: node runtime.test.mjs <repo root> <file with the stdout of runtime_test>
// Runs the scenarios of runtime_test.cpp in JS and compares the hashes. Keep the two in step.
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Rng, add, mul, sincos, sub } from '../src/gp/math.js';
import { BONES, Ragdoll, Rig, parseGlb, parseModel, parseRigMap } from '../src/runtime/js/index.js';
import { Model, Net } from '../src/runtime/js/model.js';

const [root, nativeFile] = process.argv.slice(2);
const check = (ok, what) => { if (!ok) { console.error('FAILED:', what); process.exit(1); } };
const DT = 1.0 / 60, MODES = ['balance', 'fall', 'down', 'rise'];
const [PELVIS, , CHEST, HEAD, , FOREARM_L, HAND_L, , , , , , FOOT_L, THIGH_R] = BONES.keys();
const f64 = new Float64Array(1), b8 = new Uint8Array(f64.buffer);

const native = new Map(readFileSync(nativeFile, 'utf8').trim().split('\n').map((line) => line.trim().split(' ')));
const verbose = [...native.keys()].some((name) => name.includes(':'));
const hex = (h) => h.toString(16).padStart(8, '0');

class Run {
  constructor(name, rig, model) { this.name = name; this.r = new Ragdoll(rig, model); this.hash = 2166136261; this.steps = 0; }

  bytes(b) {
    let h = this.hash;
    for (let i = 0; i < b.length; i++) h = Math.imul(h ^ b[i], 16777619);
    this.hash = h >>> 0;
  }
  number(v) { f64[0] = v; this.bytes(b8); }

  record() {
    const { world, nodeWorld, mode, balls } = this.r;
    for (const a of [world.x, world.q, world.v, world.w, nodeWorld]) this.bytes(new Uint8Array(a.buffer, a.byteOffset, a.byteLength));
    this.number(MODES.indexOf(mode));
    for (const { pos } of balls) pos.forEach((v) => this.number(v));
    const expected = native.get(`${this.name}:${this.steps}`);
    check(!expected || expected === hex(this.hash), `${this.name}: step ${this.steps} is the first that differs from native`);
    this.steps++;
  }

  go(n, dt = DT) { for (let i = 0; i < n; i++) { this.r.step(dt); this.record(); } }
  hit(bone, offset, impulse) { this.r.hit(bone, add(this.r.bonePosition(bone), offset), impulse); }
  ray(from, dir) {
    const h = this.r.raycast(from, dir);
    this.number(h ? h.bone : -1);
    if (h) { h.point.forEach((v) => this.number(v)); this.number(h.distance); }
  }
}

const ground = (t) => t.r.world.addPlane([0, 1, 0], 0, 0.9);

const SCENARIOS = {
  stand(t) { t.record(); ground(t); t.go(240); },
  shoves(t) {
    const bones = [CHEST, PELVIS, HEAD, FOREARM_L, THIGH_R, FOOT_L];
    ground(t);
    for (let i = 0; i < 6; i++) {
      t.r.reset([0, 0, 0], 0.3 * i);
      t.go(20);
      const [s, c] = sincos(i * 1.1);
      t.hit(bones[i], [0.05 * s, 0.05, 0.05 * c], [-40 * s, 5, -40 * c]);
      t.go(70);
      t.hit(CHEST, [0, 0.1, 0], [25 * c, 0, -25 * s]);
      t.go(20);
    }
  },
  slope(t) { t.r.world.addPlane([0.25, 1, 0.12], 0, 0.8); t.go(300); },
  boxes(t) {
    ground(t);
    const [s, c] = sincos(0.35);
    t.r.world.addBox([0, 0.1, -0.6], [0, 0, 0, 1], [0.8, 0.1, 0.2], 0.8);
    t.r.world.addBox([0.4, 0.2, -1.1], [s, 0, 0, c], [0.3, 0.2, 0.3], 0.5);
    t.r.world.addBox([-0.5, 0.15, 0.7], [0, s, 0.1, c], [0.4, 0.15, 0.2], 1);
    t.r.world.addBox([30, 0, 0], [0, 0, 0, 1], [1, 1, 1], 1);
    t.go(30);
    t.hit(CHEST, [0, 0.1, 0], [0, 0, -60]);
    t.go(150);
    t.r.reset([0, 0, 0.1], 0.5);
    t.go(20);
    t.hit(HEAD, [0, 0.1, 0], [-10, 0, 45]);
    t.go(150);
    t.r.world.clearStatics();
    ground(t);
    t.go(30);
  },
  inside_box(t) {
    ground(t);
    t.r.world.addBox([0.1, 0, 0.05], [0, 0, 0, 1], [0.4, 0.15, 0.3], 0.8);
    t.r.world.addBox([0.5, 1, 0], [0, 0, 0, 1], [0.2, 0.3, 0.5], 0.8);
    t.go(180);
  },
  balls(t) {
    ground(t);
    t.go(10);
    t.r.addBall([0.1, 1.2, 3], [0, 1, -11], 0.11, 3);
    t.go(5, DT * 0.7);
    t.r.addBall([-2, 1.4, 0.1], [9, 1, 0], 0.15, 6);
    t.r.addBall([-2.5, 1.4, 0.1], [12, 1, 0], 0.05, 0.4);
    t.go(200);
    t.r.reset([0, 0, 0], 1);
    t.go(40);
    t.r.removeBalls();
    t.go(20, DT * 0.6);
    t.r.addBall([0, 3, 0], [0, 0, 0], 0.2, 5);
    t.go(120);
  },
  grab(t) {
    ground(t);
    t.go(15);
    let p = add(t.r.bonePosition(HAND_L), [0, -0.05, 0.02]);
    t.r.grab(HAND_L, p);
    for (let i = 0; i < 150; i++) {
      const [s, c] = sincos(i * 0.05);
      t.r.moveGrab(add(p, [0.5 * s, 0.006 * i, 0.5 - 0.5 * c]));
      t.go(1);
    }
    t.r.release();
    t.go(60);
    p = t.r.bonePosition(CHEST);
    t.r.grab(CHEST, p);
    t.r.moveGrab(add(p, [0, 1.5, 0]));
    t.go(120);
    t.r.release();
    t.go(60);
  },
  limp(t) { ground(t); t.r.strength = 0; t.go(600); },
  weak(t) { ground(t); t.r.strength = 0.5; t.go(100); t.hit(CHEST, [0, 0, 0], [30, 0, 10]); t.go(200); },
  reset(t) {
    ground(t);
    t.go(30);
    t.hit(HEAD, [0, 0.1, 0.05], [0, 0, 80]);
    t.go(200, DT * 1.3);
    t.r.reset([2, 0, -1], 2.2);
    t.record();
    t.go(60);
  },
  pose(t) {
    ground(t);
    const o = new Run('', t.r.rig, null);
    ground(o);
    o.hit(CHEST, [0, 0, 0], [30, 0, 60]);
    o.go(25);
    const before = o.r.nodeWorld.slice();
    o.go(3);
    t.r.setPoseFromNodes(o.r.nodeWorld, before, 3 * DT);
    t.record();
    t.go(100);
    t.r.setPoseFromNodes(o.r.nodeWorld, null, 0);
    t.record();
    t.go(100);
  },
  variable_dt(t) {
    ground(t);
    const rng = new Rng(5);
    for (let i = 0; i < 300; i++) t.go(1, i % 50 === 49 ? 0.4 : i % 17 === 0 ? 0 : rng.range(0.001, 0.045));
  },
  rays(t) {
    ground(t);
    const rng = new Rng(9);
    for (let i = 0; i < 60; i++) {
      for (let k = 0; k < 10; k++) {
        const v = Array.from({ length: 6 }, () => rng.uni());
        const from = [v[0] * 6 - 3, v[1] * 3, v[2] * 6 - 3], to = [v[3] * 0.6 - 0.3, v[4] * 1.8, v[5] * 0.6 - 0.3];
        t.ray(from, sub(to, from));
      }
      t.go(2);
    }
    check(t.r.raycast([0, 5, 0], [0, 1, 0]) === null, 'a ray away from the body hit it');
  },
  drop(t) { ground(t); t.r.reset([0, 4, 0], 0); t.hit(HEAD, [0, 0.1, 0], [0, 0, 40]); t.go(300); },
  // out of a bent tube into a sleeping wall of loose bricks
  bricks(t) {
    ground(t);
    const { world } = t.r, points = [];
    for (let i = 0; i < 16; i++) points.push([0.02 * i * i, 5.2 - 0.6 * i + 0.02 * i * i, -8 + 0.5 * i]);
    world.addTube(points, 0.9, 0.2, 0);
    const wall = [], inertia = [0.05, 0, 0, 0.1, 0, 0.1];
    for (let i = 0; i < 12; i++) {
      const row = Math.floor(i / 3), at = [4 + (i % 3) * 0.52 + (row % 2) * 0.25, 0.125 + row * 0.25, 2.5], body = world.addBody(at, 4, inertia, [0, 0, 0], [0, 0, 0], 0.2, 0.7);
      for (let k = 0; k < 8; k++) world.probes.push({ body, p: Float64Array.of(k & 1 ? 0.23 : -0.23, k & 2 ? 0.105 : -0.105, k & 4 ? 0.105 : -0.105), r: 0.02 });
      for (let b = 0; b < body; b++) world.pairs.push({ a: body, b, own: false, on: true, slack: 0 });
      world.setBox(body, [0.25, 0.125, 0.125]);
      world.sleep(body);
      wall.push(body);
    }
    t.r.reset([0.1, 4.6, -7.6], 0.2);
    for (let b = 0; b < BONES.length; b++) world.setVel(b, [1, -3, 5]);
    t.go(120);
    check(world.asleep(wall[0]), 'the wall woke up by itself');
    t.r.addBall([4.6, 1, -1], [0, 1, 11], 0.15, 9);
    t.go(300);
    check(world.pos(wall[10])[1] < 0.8, 'the ball did not knock the wall down');
    check(wall.every((b) => world.pos(b)[1] > 0.05 && world.asleep(b)), 'the bricks did not come to rest on the ground');
  },
  // nothing gets through a thin wall, a tube, or in between the spheres of a limb
  walls(t) {
    ground(t);
    const { world } = t.r, fling = (v) => { for (let b = 0; b < BONES.length; b++) world.setVel(b, v); };
    world.addBox([0, 3, 3], [0, 0, 0, 1], [6, 3, 0.03], 0.6);
    for (let i = 0; i < 4; i++) {
      t.r.reset([0, 1, 0], 1.5 * i);
      fling([0, 2, 15 * (i + 1)]);
      t.go(60);
      for (let b = 0; b < BONES.length; b++) check(world.pos(b)[2] < 3, 'a part went through the wall');
    }
    const points = [];
    for (let i = 0; i < 60; i++) { const [s, c] = sincos(0.1 * i); points.push([20 + 5 * c, 12 - 0.18 * i, 5 * s]); }
    world.addTube(points, 1.2, 0.08, 0);
    t.r.reset([25, 10.92, 0.3], 0);
    fling([0, -4, 25]);
    for (let i = 0; i < 90; i++) {
      t.go(1);
      if (i === 20) for (let k = 0; k < 3; k++) t.r.addBall(add(points[1], [0, 0, 0.1 * k]), [0, -5, 30], 0.3, 60);
    }
    t.r.removeBalls();
    t.r.strength = 0;
    for (let i = -4; i < 5; i++) world.addBox([-20, 0.8, 0.3 * i], [0, 0, 0, 1], [3, 0.02, 0.02], 0.7);
    t.r.reset([-20, 1.2, 0], 0.4);
    t.go(120);
    t.r.strength = 1;
  },
  abuse(t) {
    ground(t);
    t.r.world.addBox([1, 0.3, 0], [0, 0.2, 0, 1], [0.3, 0.3, 0.6], 0.7);
    const rng = new Rng(77);
    for (let i = 0; i < 150; i++) {
      const v = Array.from({ length: 8 }, () => rng.uni());
      const a = [v[0] * 2 - 1, v[1] * 1.3 - 0.3, v[2] * 2 - 1];
      const bone = Math.floor(v[3] * BONES.length), what = v[4], size = v[5];
      if (what < 0.4) t.hit(bone, mul(a, 0.05), mul(a, 90 * size * size));
      else if (what < 0.5) t.hit(bone, mul(a, 0.1), mul(a, 500));
      else if (what < 0.6) { if (t.r.balls.length < 5) t.r.addBall(add(t.r.bonePosition(CHEST), mul(a, 3)), mul(a, -12), 0.05 + 0.15 * size, 0.5 + 8 * size); }
      else if (what < 0.63) t.r.removeBalls();
      else if (what < 0.75) t.r.grab(bone, t.r.bonePosition(bone));
      else if (what < 0.85) t.r.moveGrab(add(t.r.bonePosition(bone), a));
      else if (what < 0.92) t.r.release();
      else if (what < 0.96) t.r.reset([a[0], 0, a[2]], 6 * size);
      else t.r.strength = size;
      t.go(1 + Math.floor(v[6] * 25), 0.004 + 0.026 * v[7]);
    }
    t.r.release();
    t.go(120);
  },
};

function randomNet(rng) {
  const fill = (size, lo, hi) => { const v = new Float32Array(size); for (let i = 0; i < size; i++) v[i] = rng.range(lo, hi); return v; };
  const mean = fill(138, -0.3, 0.3), invStd = fill(138, 0.5, 2), outScale = fill(32, 0.1, 0.6);
  return new Net({ sizes: [138, 40, 24, 32], mean, invStd, outScale, weights: fill(139 * 40 + 41 * 24 + 25 * 32, -0.35, 0.35) });
}

const map = parseRigMap(readFileSync(join(root, 'assets/RIGMAP.JSON'), 'utf8'));
const rig = Rig.fromGlb(parseGlb(readFileSync(join(root, 'assets/DEFAULT.GLB'))), map);
const rng = new Rng(1234);
const models = { none: null, random: new Model([['balance', randomNet(rng)], ['fall', randomNet(rng)], ['rise', randomNet(rng)]]) };
const modelFile = join(root, 'build/MODEL.BIN');
if (existsSync(modelFile)) models.trained = parseModel(readFileSync(modelFile));

// ---- parity ----

const wrong = [], seen = new Set();
for (const [prefix, model] of Object.entries(models))
  for (const [name, run] of Object.entries(SCENARIOS)) {
    const t = new Run(`${prefix}/${name}`, rig, model);
    run(t);
    seen.add(t.name);
    if (native.get(t.name) !== hex(t.hash)) wrong.push(t.name);
  }
for (const [prefix, model] of Object.entries(models)) {
  const t = new Run(`${prefix}/two`, rig, model), other = new Ragdoll(rig, model, t.r);
  const go = (n) => {
    for (let i = 0; i < n; i++) {
      (i % 2 ? t.r : other).step(DT);
      t.record();
      t.number(MODES.indexOf(other.mode));
      t.bytes(new Uint8Array(other.nodeWorld.buffer));
    }
  };
  ground(t);
  t.r.reset([0, 0, -1], 0);
  other.reset([0.1, 0, 1], 3);
  go(20);
  for (let b = 0; b < BONES.length; b++) t.r.hit(b, t.r.bonePosition(b), [0, 1 / t.r.world.im[b], 9 / t.r.world.im[b]]);
  go(40);
  other.hit(HEAD, other.bonePosition(HEAD), [10, 0, 0]);
  t.number(other.raycast([0, 5, 1.5], sub(other.bonePosition(CHEST), [0, 5, 1.5]))?.distance ?? 0);
  t.r.addBall([0, 2, 0], [0, 0, 3], 0.1, 2);
  go(60);
  t.r.removeBalls();
  other.reset([1, 0, 1], 1);
  go(60);
  seen.add(t.name);
  if (native.get(t.name) !== hex(t.hash)) wrong.push(t.name);
}
check(!wrong.length, `these differ from native: ${wrong.join(', ')}${verbose ? '' : '\nTo find the first step that differs, give this test the output of: runtime_test <repo root> -v'}`);
const missing = [...native.keys()].filter((name) => !name.includes(':') && !seen.has(name));
check(!missing.length, `only native ran ${missing.join(', ')}`);

// ---- what only JS has ----

const throws = (f) => { try { f(); } catch { return true; } return false; };
const net = (sizes) => new Net({ sizes, mean: [], invStd: [], outScale: [], weights: [] });
check(throws(() => new Ragdoll(rig, new Model([['balance', net([137, 32])]]))), 'accepted a network with a wrong input size');
check(throws(() => new Ragdoll(rig, new Model([['fall', net([138, 31])]]))), 'accepted a network with a wrong output size');

const rd = new Ragdoll(rig, null);
check(rd.nodeWorld instanceof Float32Array && rd.nodeWorld.length === 16 * rig.bodyOf.length, 'nodeWorld');
const standing = rd.nodeWorld.slice();
rd.reset([5, 0, 0], 0);
check(rd.nodeWorld.some((v, i) => v !== standing[i]), 'reset does not update nodeWorld');

const posed = [rd.nodeWorld, new Float64Array(rd.nodeWorld), Array.from(rd.nodeWorld)].map((nodes) => {
  const r = new Ragdoll(rig, null);
  r.setPoseFromNodes(nodes, null, 0);
  return r.nodeWorld;
});
check(posed.every((p) => p.every((v, i) => v === posed[0][i])), 'setPoseFromNodes depends on the type of array');
check(posed[0].every((v, i) => Math.abs(v - rd.nodeWorld[i]) < 1e-4), 'setPoseFromNodes does not give back the pose');

const bare = new Ragdoll(Rig.fromMap(map), null);
bare.step(DT);
check(bare.nodeWorld.length === 0 && bare.bonePosition(PELVIS).every(Number.isFinite), 'a rig without a GLB');

// ---- speed, for information ----

const timed = new Ragdoll(rig, models.trained ?? models.random);
timed.world.addPlane([0, 1, 0], 0, 0.9);
let best = Infinity;
for (let k = 0; k < 20; k++) {
  timed.reset([0, 0, 0], 0);
  const start = performance.now();
  for (let i = 0; i < 60; i++) timed.step(DT);
  best = Math.min(best, (performance.now() - start) / 60);
}
console.log(`${seen.size} scenarios match native, ${best.toFixed(3)} ms per step`);
