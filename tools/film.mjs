// usage: node tools/film.mjs <scene> <out.json>
// Simulates one of the scenes below with the JS runtime and writes, per frame, the node matrices of
// every ragdoll and the positions of the balls. film.py renders the result. Nothing is animated by
// hand: the scenes only choose where things start, the shoves and the throws.
import { readFileSync, writeFileSync } from 'node:fs';
import { BONES, Ragdoll, Rig, parseGlb, parseModel, parseRigMap } from '../src/runtime/js/index.js';

const file = (path) => readFileSync(new URL(`../${path}`, import.meta.url));
const rig = Rig.fromGlb(parseGlb(file('assets/DEFAULT.GLB')), parseRigMap(file('assets/RIGMAP.JSON').toString()));
const model = parseModel(process.env.MODEL ? readFileSync(process.env.MODEL) : file('build/MODEL.BIN'));
const [CHEST, HEAD] = [BONES.indexOf('chest'), BONES.indexOf('head')];
const FPS = 60;

const make = (other) => new Ragdoll(rig, model, other);
const ground = (r) => r.world.addPlane([0, 1, 0], 0, 0.9);

// Gives the whole body a speed, m/s, and optionally a spin about the X axis, rad/s
function launch(r, v, spin = 0) {
  const c = r.bonePosition(CHEST);
  for (let b = 0; b < BONES.length; b++) {
    const i = r._first + b, p = r.world.pos(i), m = 1 / r.world.im[i];
    r.world.applyImpulse(i, p, [m * v[0], m * (v[1] - spin * (p[2] - c[2])), m * (v[2] + spin * (p[1] - c[1]))]);
  }
}

const SCENES = {
  stand() {
    const r = make();
    ground(r);
    return { cast: [r], seconds: 8 };
  },
  ball() {
    const r = make();
    ground(r);
    return {
      cast: [r], seconds: 8,
      at(t) {
        if (t !== 90) return;
        const h = r.world.pos(r._first + HEAD), T = 0.32, z = 4.2;  // aimed at the visor, allowing for the drop
        r.addBall([h[0], h[1] - 0.15, h[2] + z], [0, (0.17 + 0.5 * 9.81 * T * T) / T, -z / T], 0.11, 3.5);
      },
    };
  },
  stairs() {
    const r = make(), steps = [];
    ground(r);
    const n = 28, rise = 0.18, run = 0.27, wide = 2.5, push = +(process.env.PUSH ?? 45), side = +(process.env.SIDE ?? 0);
    for (let i = 0; i < n; i++) {  // the top step is a landing
      const h = rise * (n - i), z0 = i === 0 ? -3 : run * (i - 1), z1 = run * i;
      steps.push([[0, h / 2, (z0 + z1) / 2], [wide, h / 2, (z1 - z0) / 2]]);
    }
    for (const [c, h] of steps) r.world.addBox(c, [0, 0, 0, 1], h, 0.35);  // smooth stone
    r.reset([0, rise * n, -0.45], 0);
    return {
      cast: [r], boxes: steps, seconds: 11,
      at(t) { if (t >= 60 && t < 66) r.hit(CHEST, r.world.pos(r._first + CHEST), [side, 0, push]); },
    };
  },
  crash() {
    const target = make(), thrown = make(target);
    ground(target);
    target.reset([0, 0, 0.6], 0);
    thrown.reset([0.05, 0.35, 9], Math.PI);
    return {
      cast: [target, thrown], seconds: 12,
      at(t) { if (t === 60) { thrown.reset([0.05, 0.25, 9], Math.PI); launch(thrown, [0, +(process.env.UP ?? 2.2), -(process.env.SPEED ?? 20)], 1.5); } },
    };
  },
};

const [name, out] = process.argv.slice(2);
if (!SCENES[name] || !out) { console.error(`usage: node tools/film.mjs ${Object.keys(SCENES).join('|')} <out.json>`); process.exit(2); }
const { cast, boxes = [], seconds, at } = SCENES[name](), frames = [], events = [];
let last = [];
for (let t = 0; t < seconds * FPS; t++) {
  at?.(t);
  cast[0].step(1 / FPS);
  const modes = cast.map((r) => r.mode);
  modes.forEach((m, i) => { if (m !== last[i]) events.push(`${(t / FPS).toFixed(2)}s ${cast.length > 1 ? `#${i} ` : ''}${m}`); });
  last = modes;
  frames.push({
    nodes: cast.map((r) => Array.from(r.nodeWorld, (v) => +v.toFixed(5))),
    balls: cast.flatMap((r) => r.balls.map((b) => [...b.pos, b.radius, ...r.world.rot(b.body)])),
    centre: cast.map((r) => r.bonePosition(0).map((v) => +v.toFixed(4))),
  });
}
writeFileSync(out, JSON.stringify({ name, fps: FPS, boxes, fromModel: Array.from(rig.fromModel), frames }));
console.log(`${name}: ${frames.length} frames; ${events.join(', ')}`);
