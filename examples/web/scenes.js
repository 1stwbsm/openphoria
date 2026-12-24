// The demo's map, and the things in it that can be knocked over.
import { Rng, clamp, cross, dot, len, lerp, mad, mtrs, norm, qexp, qnorm, qrot, qrotInv, sub } from '../../src/gp/math.js';

const LEVEL = [0, 0, 0, 1], qyaw = (a) => [0, Math.sin(a / 2), 0, Math.cos(a / 2)], TICK = 1 / 60;
const HILL = [15, 6];  // where its slope starts
const STONE = [0.56, 0.565, 0.57, 1], DARK = [0.16, 0.17, 0.18, 1], ORANGE = [0.80, 0.21, 0.035, 1];
const WOOD = [0.50, 0.29, 0.12, 1], BLUE = [0.05, 0.20, 0.42, 1], WHITE = [0.78, 0.77, 0.74, 1], YELLOW = [0.80, 0.50, 0.04, 1], CYAN = [0.03, 0.42, 0.50, 1];

// ---- what does not move: { center, half, turn, color }, with solid: false only to look at, with grip: its own friction ----

const box = (center, half, color = STONE, turn = LEVEL) => ({ center, half, color, turn });
const standing = (x, z, width, height, depth, color) => box([x, height / 2, z], [width / 2, height / 2, depth / 2], color);

// `count` steps from z towards -Z, each with an orange edge
function stairs(x, z, width, count, rise, run) {
  return Array.from({ length: count }, (_, i) => [
    standing(x, z - run * (i + 0.5), width, rise * (i + 1), run, STONE),
    { ...box([x, rise * (i + 1) - 0.012, z - run * i - 0.018], [width / 2, 0.0135, 0.02], ORANGE), solid: false },
  ]).flat();
}

// A slab from height 0 at `from` to `height` after `length` metres along the direction `along` (+1 or -1) of X or Z
function ramp(axis, along, [x, z], length, height, width, color = STONE, thick = 0.06) {
  const angle = Math.atan2(height, length), slab = Math.hypot(length, height) / 2;
  const turn = qexp(axis === 'x' ? [0, 0, along * angle] : [-along * angle, 0, 0]);
  const middle = axis === 'x' ? [x + along * length / 2, height / 2, z] : [x, height / 2, z + along * length / 2];
  return box(sub(middle, qrot(turn, [0, thick, 0])), axis === 'x' ? [slab, thick, width / 2] : [width / 2, thick, slab], color, turn);
}

// ---- what does: { kind, at, size, mass, color, lift, group }, with half sizes, how well it floats (the water's push by its weight),
// and the group of things that one button puts back ----

const block = (at, size, mass, color, lift, group) => ({ kind: 'box', at, size, mass, color, lift, group });
const crate = (x, z, size = 0.44, mass = 9, y = 0) => block([x, y + size / 2, z], [size / 2, size / 2, size / 2], mass, WOOD, 1.7, 'playground');
const barrel = (x, z, color = BLUE, y = 0) => ({ kind: 'barrel', at: [x, y + 0.42, z], size: [0.27, 0.42, 0.27], mass: 14, color, lift: 1.5, group: 'playground' });
const pin = (x, z) => ({ kind: 'barrel', at: [x, 0.3, z], size: [0.075, 0.3, 0.075], mass: 1.6, color: WHITE, lift: 1.5, group: 'pins' });
const ball = (x, z, radius, mass, color, y = 0, group = 'playground') => ({ kind: 'ball', at: [x, y + radius, z], size: [radius, radius, radius], mass, color, lift: 2.5, group });

// A wall across Z of loose bricks in a running bond
function brickWall([x, z], columns, rows, [w, h, d], mass) {
  const out = [];
  for (let row = 0; row < rows; row++) {
    const odd = row % 2;
    for (let i = 0; i < columns - odd; i++) {
      const tone = 0.8 + 0.12 * ((i * 7 + row * 5) % 4);
      out.push(block([x + (i + odd / 2 - (columns - 1) / 2) * w, h * (row + 0.5), z], [w / 2 - 0.004, h / 2, d / 2], mass, [0.42 * tone, 0.12 * tone, 0.07 * tone, 1], 0.6, 'bricks'));
    }
  }
  return out;
}

// ---- the towers and the slide ----

const RISE = 0.2, RUN = 0.22, STEPS = 110, STEP_GRIP = 0.9;
const GIANT = { at: [18, -22], width: 7, steps: 16, rise: 0.9, run: 0.8 };
const rainbow = (t, i) => [...[0, 0.33, 0.67].map((shift) => (0.27 + 0.23 * Math.cos(2 * Math.PI * (t - shift))) * (i % 2 ? 1 : 0.72)), 1];

// A flight of `count` solid steps from `at` along +X or -Z, with a platform at the top
function flight(axis, [x, z], width, count, rise, run, platform) {
  const put = (from, length, height, color) => {
    const middle = from + length / 2, size = axis === 'x' ? [length, width] : [width, length];
    return { ...standing(axis === 'x' ? x + middle : x, axis === 'x' ? z : z - middle, size[0], height, size[1], color), grip: STEP_GRIP };
  };
  const steps = Array.from({ length: count }, (_, i) => put(run * i, run, rise * (i + 1), rainbow(i / count, i)));
  return [...steps, put(run * count, platform, rise * count, STONE), put(run * count + platform, 0.3, rise * count + 1, DARK)];
}

// A round staircase: every step is turned a little further around a column, between the column and an outer wall
const SPIRAL = { at: [-28, -35], inner: 1.2, outer: 4.6, rise: 0.22, turn: 4.5 * Math.PI / 180, steps: 120, landing: 16, start: Math.PI / 2 };
const SPIRAL_TOP = (SPIRAL.steps + 1) * SPIRAL.rise;
function spiral() {
  const { at: [cx, cz], inner, outer, rise, turn, steps, landing, start } = SPIRAL, out = [], thick = 0.2;
  // around the axis: at an angle and a distance, `wide` across the way and `long` along it
  const put = (angle, distance, y, long, tall, wide, color, grip) =>
    out.push({ ...box([cx + distance * Math.sin(angle), y, cz + distance * Math.cos(angle)], [long / 2, tall / 2, wide / 2], color, qyaw(angle)), grip });
  for (let i = 0; i < steps + landing; i++) {
    const top = rise * (Math.min(i, steps) + 1), angle = start + turn * i;
    put(angle, (inner + outer) / 2, top - thick, 2 * outer * Math.tan(turn / 2) + 0.02, 2 * thick, outer - inner, i < steps ? rainbow(i / steps, i) : STONE, STEP_GRIP);
    if (i % 2) put(angle - turn / 2, outer + 0.1, top + 0.3, 2 * (outer + 0.2) * Math.tan(turn) + 0.02, 1.8, 0.2, WHITE, 0.2);
  }
  put(start + turn * (steps + landing), (inner + outer) / 2, SPIRAL_TOP + 0.3, 0.3, 1.8, outer - inner + 0.4, WHITE, 0.2);
  const sides = 7, height = SPIRAL_TOP + 1.2;  // slabs through the axis make a column of 14 sides
  for (let i = 0; i < sides; i++) out.push({ ...box([cx, height / 2, cz], [inner * Math.tan(Math.PI / sides / 2), height / 2, inner], DARK, qyaw(i * Math.PI / sides)), grip: 0.2 });
  return out;
}
const spiralEnd = SPIRAL.start + SPIRAL.turn * (SPIRAL.steps + 5);  // on the landing

// The axis of a tube, as points half a metre apart: `pieces` are [length, turn, slope at the end] in metres and degrees,
// from `at` in the direction `yaw`, sloping by `slope` there. Pieces with a full turn or more are coils: `coils` has the
// points where each starts and ends.
const TUBE_STEP = 0.5;
function tubePath(at, yaw, pieces, slope = -4) {
  const points = [], coils = [], fine = 10, rad = Math.PI / 180;
  let p = at, heading = yaw, n = 0;
  for (const [length, turn, to] of pieces) {
    const from = slope, steps = Math.round(length / TUBE_STEP) * fine;
    if (Math.abs(turn) >= 360) coils.push([n / fine, (n + steps) / fine, Math.round(length / TUBE_STEP * 360 / Math.abs(turn))]);
    for (let i = 0; i < steps; i++, n++) {
      if (n % fine === 0) points.push(p);
      const t = (i + 0.5) / steps, smooth = t * t * (3 - 2 * t);
      slope = from + (to - from) * smooth;
      heading += turn * rad / steps;
      const flat = Math.cos(slope * rad) * TUBE_STEP / fine;
      p = [p[0] + Math.sin(heading) * flat, p[1] + Math.sin(slope * rad) * TUBE_STEP / fine, p[2] + Math.cos(heading) * flat];
    }
    slope = to;
  }
  points.push(p);
  return { points, coils };
}
const end = ({ points }) => points.at(-1);

// Where something is `t` seconds after it left `from` along +Z at a slope in degrees, and its slope there. Moving bodies
// lose the part DRAG of their speed per second, as in World.
const G = 9.81, DRAG = 0.05;
function flightOf([x, y, z], slope, speed, t) {
  const a = slope * Math.PI / 180, left = Math.exp(-DRAG * t), far = (1 - left) / DRAG, sink = G / DRAG;
  const up = (speed * Math.sin(a) + sink) * left - sink, ahead = speed * Math.cos(a) * left;
  return { at: [x, y + (speed * Math.sin(a) + sink) * far - sink * t, z + speed * Math.cos(a) * far], slope: Math.atan2(up, ahead) * 180 / Math.PI };
}

// Closed slides of frosted glass without any friction. `calm`: how quickly the air in it stops a body from moving sideways, per
// second. From the point `jetFrom` on, jets take everyone to the speed `jet`, m/s, and calm them more.
const TUBE = { radius: 2.2, thick: 0.15, calm: 1.5, jet: 0, jetFrom: 0 };
// The first one winds down twice and throws you across the map.
const LONG = { ...TUBE, colors: [YELLOW, ORANGE], ...tubePath([-168, 118, 52], Math.PI / 2,
  [[4, 0, -30], [32, 0, -58], [22, 0, -12], [150, -720, -16], [30, -60, -12], [60, 120, -12], [30, -60, -14], [18, 0, -20], [14, 0, 22], [3, 0, 22]]) };
// The other drops from a tower, winds down a coil, dives and swings up into a ramp. You fly over the map and come down in the
// mouth of a floating tube, which swings up in turn and throws you into the wall. The jets make every flight the same.
const DROP_AT = [92, 350, -270], RAMP = 45, SWING = 40, THROW = 16, LAST = 54;  // degrees and m/s at the ends of the two tubes
const PLUNGE_PATH = tubePath(DROP_AT, Math.PI,
  [[4, 0, -35], [14, 0, -82], [55, 0, -82], [40, 0, -20], [380, -1620, -14], [20, 0, -72], [44, 0, -72], [110, 0, RAMP], [12, 0, RAMP]]);
const PLUNGE = { ...TUBE, colors: [BLUE, WHITE], jet: SWING, jetFrom: PLUNGE_PATH.points.length - 230, ...PLUNGE_PATH };
// everyone slides along the bottom of a tube, a little below its axis
const under = ({ points, radius }, slope) => { const a = slope * Math.PI / 180, [x, y, z] = end({ points }); return [x, y - (radius - 0.5) * Math.cos(a), z + (radius - 0.5) * Math.sin(a)]; };
const CATCH = flightOf(under(PLUNGE, RAMP), RAMP, SWING, 5.6);
const FLOATING = { ...TUBE, radius: 6, thick: 0.25, jet: LAST, floats: true, colors: [CYAN, WHITE],
  ...tubePath(CATCH.at, 0, [[16, 0, CATCH.slope], [80, 0, THROW], [20, 0, THROW]], CATCH.slope) };
export const TUBES = [LONG, PLUNGE, FLOATING];
const HIT = (() => { let t = 0; const from = under(FLOATING, THROW); while (flightOf(from, THROW, LAST, t).at[1] > 6) t += 0.01; return flightOf(from, THROW, LAST, t).at; })();
const WALL = [HIT[0], Math.round(HIT[2])], BRICK = [2.2, 1.1, 1.1], LANDING = [end(LONG)[0] + 51, end(LONG)[2] + 4];

// What holds a tube up: a tower at the start, then posts where nothing is in the way. All of it ends in the wall of the glass.
const DECK_SIZE = 5;
// The metres between a box and the middle of the wall of the nearest tube, negative inside. Only for boxes that are upright.
const AXES = TUBES.map(({ points, radius, thick }) => ({ points: points.flatMap((p, i) => (i ? [lerp(points[i - 1], p, 0.5), p] : [p])), reach: radius + thick / 2 }));
export function glassGap({ center: [x, y, z], half: [hx, hy, hz], turn }) {
  const angle = 2 * Math.atan2(turn[1], turn[3]), sin = Math.sin(angle), cos = Math.cos(angle);
  let least = Infinity;
  for (const { points, reach } of AXES) {
    for (const [px, py, pz] of points) {
      const dx = px - x, dz = pz - z, a = Math.max(Math.abs(dx * cos - dz * sin) - hx, 0), b = Math.max(Math.abs(dx * sin + dz * cos) - hz, 0), c = Math.max(Math.abs(py - y) - hy, 0);
      const gap = Math.sqrt(a * a + b * b + c * c) - reach;
      if (gap < least) least = gap;
    }
  }
  return least;
}
// The longest one that fits: make(length) gives a box
function fit(make, most) {
  let low = 0, high = most;
  if (glassGap(make(most)) >= 0) return most;
  for (let i = 0; i < 14; i++) { const middle = (low + high) / 2; if (glassGap(make(middle)) >= 0) low = middle; else high = middle; }
  return low;
}

function tubeSupports({ points, coils, radius, floats }) {
  if (floats) return [];
  const [x, y, z] = points[0], step = sub(points[1], points[0]), way = norm([step[0], 0, step[2]]), floor = y - radius, half = DECK_SIZE / 2;
  // a tower level with the inside of the tube, with a rail on the three other sides
  const middle = [x - way[0] * half, z - way[2] * half], out = [standing(...middle, DECK_SIZE, floor, DECK_SIZE, STONE)];
  for (const [ahead, side] of [[-1, 0], [0, 1], [0, -1]]) {
    const dx = (way[0] * ahead + way[2] * side) * (half - 0.06), dz = (way[2] * ahead - way[0] * side) * (half - 0.06);
    out.push(box([middle[0] + dx, floor + 0.45, middle[1] + dz], [Math.abs(dx) > 1 ? 0.06 : half, 0.45, Math.abs(dz) > 1 ? 0.06 : half], DARK));
  }
  // and walls that lead to where its floor is level with the tower, so that nobody steps under the edge of the tube
  for (const side of [-1, 1]) {
    const a = [-1.7, half * side], b = [-0.1, 0.8 * side], ahead = (a[0] + b[0]) / 2, aside = (a[1] + b[1]) / 2, dx = b[0] - a[0], dy = b[1] - a[1];
    out.push(box([x + way[0] * ahead + way[2] * aside, floor + 0.45, z + way[2] * ahead - way[0] * aside], [0.05, 0.45, Math.hypot(dx, dy) / 2], DARK, qyaw(Math.atan2(way[0] * dx + way[2] * dy, way[2] * dx - way[0] * dy))));
  }
  // a mast in the middle of each coil, with an arm to the tube every quarter turn
  for (const [from, to, turn] of coils) {
    const whole = points.slice(from, from + Math.floor((to - from) / turn) * turn), [cx, cz] = [0, 2].map((k) => whole.reduce((sum, p) => sum + p[k], 0) / whole.length);
    const mast = (height) => standing(cx, cz, 2, height, 2, DARK), height = fit(mast, points[from][1] + 3);
    out.push(mast(height));
    for (let i = from; i <= to; i += turn / 4) {
      const [px, py, pz] = points[Math.round(i)], angle = Math.atan2(px - cx, pz - cz);
      const arm = (far) => box([cx + Math.sin(angle) * far / 2, py, cz + Math.cos(angle) * far / 2], [0.25, 0.25, far / 2], DARK, qyaw(angle));
      const far = Math.hypot(px - cx, pz - cz), long = fit(arm, far);
      if (py < height && long > far - radius - 1) out.push(arm(long));
    }
  }
  for (let i = 16; i < points.length - 2; i += 16) {
    if (coils.some(([from, to]) => i > from && i < to)) continue;
    const [px, py, pz] = points[i], wide = py > 60 ? 1.4 : 0.6, post = (height) => standing(px, pz, wide, height, wide, DARK), height = fit(post, py);
    const slope = sub(points[i + 1], points[i - 1]), below = radius * len(slope) / Math.hypot(slope[0], slope[2]);
    if (height > 0.8 && height > py - 2 * below - 2 && below < 4 * radius) out.push(post(height));  // else another part is in the way
  }
  return out;
}

// A tower to jump off: into a pool on one side, onto concrete on the other
const DROP = { at: [-47.6, -10], height: 24, size: 5 };
export const POOL = { x: -37.9, z: -10, w: 6, d: 4, level: 1.95 };  // the middle, half sizes, the height of the water
function dropTower() {
  const { at: [x, z], height, size } = DROP, { x: px, z: pz, w, d } = POOL, rim = 2.16, wall = 0.4, rise = 0.18, run = 0.3, count = 12;
  const side = (s) => standing(px, pz + s * (d + wall / 2), 2 * (w + wall), rim, wall, WHITE);
  const out = [
    standing(x, z, size, height, size, STONE), standing(x + size / 2 + 0.5, z, 1, 0.2, 1.4, CYAN), standing(x, z - size / 2 - 0.5, 1.4, 0.2, 1, ORANGE),
    side(-1), side(1), standing(px - w - wall / 2, pz, wall, rim, 2 * d, WHITE), standing(px + w + wall / 2, pz, wall, rim, 2 * d, WHITE),
    { ...box([px, 0.02, pz], [w, 0.02, d], [0.12, 0.42, 0.55, 1]), solid: false },
    { ...box([x, 0.02, z - 7], [3.4, 0.02, 4], [0.30, 0.30, 0.31, 1]), solid: false },
  ];
  out[1].center[1] = out[2].center[1] = height - 0.1;
  // steps out of the water and a slope down on the other side
  out.push(ramp('x', -1, [px + w + wall + 7, pz], 7, rim, 3, STONE, 0.3));
  for (let i = 0; i < count; i++) {
    out.push(standing(px + w - run * (i + 0.5), pz, run, rise * (count - i), 2 * d, i % 2 ? WHITE : STONE));
  }
  return out;
}

// Where the gates and buttons lead: a spot to stand on in front of the thing, and the direction to look in
const start = ({ points, radius }) => {
  const [x, y, z] = points[0], step = sub(points[1], points[0]), way = norm([step[0], 0, step[2]]);
  return { feet: [x - way[0] * 2.6, y - radius, z - way[2] * 2.6], yaw: Math.atan2(way[0], way[2]) };
};
const PURPLE = [0.30, 0.08, 0.42, 1], GREY = [0.30, 0.30, 0.31, 1], RED = [0.55, 0.03, 0.03, 1];
export const PLACES = [
  { id: 'slide', name: 'Tube slide', key: 't', color: YELLOW, ...start(LONG) },
  { id: 'bricks', name: 'Brick slide', key: '1', color: BLUE, ...start(PLUNGE) },
  { id: 'stairs', name: 'Long stairs', key: '2', color: ORANGE, feet: [0, STEPS * RISE, -18 - STEPS * RUN - 0.8], yaw: 0 },
  { id: 'giant', name: 'Giant steps', key: '3', color: WHITE,
    feet: [GIANT.at[0] + GIANT.steps * GIANT.run + 0.9, GIANT.steps * GIANT.rise, GIANT.at[1]], yaw: -Math.PI / 2 },
  { id: 'spiral', name: 'Spiral stairs', key: '4', color: PURPLE,
    feet: [SPIRAL.at[0] + 2.9 * Math.sin(spiralEnd), SPIRAL_TOP, SPIRAL.at[1] + 2.9 * Math.cos(spiralEnd)], yaw: Math.atan2(-Math.cos(spiralEnd), Math.sin(spiralEnd)) },
  { id: 'drop', name: 'Concrete drop', key: '5', color: GREY, feet: [DROP.at[0], DROP.height, DROP.at[1] - 0.6], yaw: Math.PI },
  { id: 'pool', name: 'Pool drop', key: '6', color: CYAN, feet: [DROP.at[0] + 0.6, DROP.height, DROP.at[1]], yaw: Math.PI / 2 },
].map((place, i) => ({ ...place, gate: [-5.4 - 2.5 * i, -11] }));
export const START = { id: 'start', name: 'Playground', key: '0', feet: [0, 0, 0], yaw: 0 };

function gate({ gate: [x, z], color }) {
  return [standing(x - 0.95, z, 0.18, 2.4, 0.18, color), standing(x + 0.95, z, 0.18, 2.4, 0.18, color), box([x, 2.49, z], [1.04, 0.09, 0.09], color),
    { ...box([x, 0.012, z], [0.86, 0.012, 0.6], color), solid: false }];
}

// ---- buttons to press with E: { at, label, act }, with `place` for where 'go' leads and `group` for what 'restore' puts back ----

const go = (at, place, label) => ({ at, label, act: 'go', place }), restore = (at, group, label) => ({ at, label, act: 'restore', group });
export const CANNON = [9.5, 0.9, 13.5];
export const PAD = [-9, 5];  // the launch pad
export const BUTTONS = [
  // at the playground
  restore([5.6, 0, 3.6], 'playground', 'Reset the crates, barrels and balls'),
  restore([2.9, 0, 4.2], 'pins', 'Reset the bowling pins'),
  { at: [-1.6, 0, 3.8], label: 'Make it rain balls', act: 'rain' },
  { at: [-3.2, 0, 5.6], label: 'Switch the gravity to the moon’s and back', act: 'gravity' },
  { at: [PAD[0] + 1.3, 0, PAD[1]], label: 'Launch', act: 'launch' },
  { at: [3.4, 0, 11.6], label: 'Fire the cannon at yourself', act: 'cannon' },
  restore([HILL[0] + 13.4, 1.85, HILL[1] + 2.6], 'hill', 'Reset the ball on the hill'),
  // where the slides and drops end, and at the foot of each staircase
  restore([LANDING[0] - 3, 0, LANDING[1] - 9], 'landing', 'Reset the crates and barrels'), go([LANDING[0] - 1.4, 0, LANDING[1] - 9], 'slide', 'To the top of the tube slide'),
  restore([WALL[0] - 4, 0, WALL[1] - 12], 'bricks', 'Rebuild the brick wall'), go([WALL[0] - 2.4, 0, WALL[1] - 12], 'bricks', 'To the top of the brick slide'),
  go([4.2, 0, -17], 'stairs', 'To the top of the stairs'), go([17, 0, -17.6], 'giant', 'To the top of the giant steps'), go([-21.5, 0, -33.5], 'spiral', 'To the top of the spiral'),
  go([-43.4, 0, -17.4], 'drop', 'To the top of the tower'), go([-26.6, 0, -7.6], 'pool', 'To the top of the tower'),
];
const BUTTON_COLOR = { go: BLUE, restore: YELLOW };
const pedestal = ({ at: [x, y, z], act }) => [
  box([x, y + 0.42, z], [0.14, 0.42, 0.14], DARK), box([x, y + 0.86, z], [0.2, 0.03, 0.2], WHITE),
  { ...box([x, y + 0.92, z], [0.11, 0.035, 0.11], BUTTON_COLOR[act] ?? RED), solid: false },
];

// ---- the map: one big square, x to the right and z towards the camera at the start ----

const TOP = 0.6, DECK = -6.9;  // the platform behind the character
export const PAVING = [0, -12, 296];  // centre and half its width
export const BOXES = [
  // a platform with stairs in front, a ramp on the right and another at the back
  ...stairs(0, -4, 2.4, 5, TOP / 5, 0.38),
  standing(0, DECK - 0.4, 3.4, TOP, 2.8, STONE),
  ramp('x', -1, [5.3, DECK - 0.4], 3.6, TOP, 1.8),
  ramp('z', 1, [0, DECK - 5.4], 3.6, TOP, 1.8),
  // an arch
  standing(-4.9, -2.6, 0.3, 2.3, 0.3, DARK), standing(-3.1, -2.6, 0.3, 2.3, 0.3, DARK),
  box([-4, 2.42, -2.6], [1.15, 0.12, 0.17], ORANGE),
  // pillars to walk around
  ...[0, 1, 2, 3].map((i) => standing(4.2 + (i % 2) * 1.1, -2.6 + i * 1.5, 0.32, 1.5 - 0.2 * i, 0.32, i % 2 ? DARK : ORANGE)),
  // low bumps, a block and a wall
  ...[0, 1, 2].map((i) => standing(-3.9, 1.2 + i * 1.1, 1.8, 0.05 + 0.02 * i, 0.34, i % 2 ? STONE : YELLOW)),
  standing(-6.6, 0.4, 0.8, 0.8, 0.8, STONE), standing(-7, -5.2, 0.25, 1.2, 3, DARK),
  // a hill with a long gentle slope on both sides
  ramp('x', 1, HILL, 12, 1.85, 9, STONE, 0.9), standing(HILL[0] + 15, HILL[1], 6, 1.85, 9, STONE), ramp('x', -1, [HILL[0] + 30, HILL[1]], 12, 1.85, 9, STONE, 0.9),
  ...flight('z', [0, -18], 6, STEPS, RISE, RUN, 5),
  ...flight('x', GIANT.at, GIANT.width, GIANT.steps, GIANT.rise, GIANT.run, 5),
  ...spiral(), ...TUBES.flatMap(tubeSupports), ...dropTower(), ...PLACES.flatMap(gate), ...BUTTONS.flatMap(pedestal),
  // the launch pad, and the cannon
  { ...box([PAD[0], 0.02, PAD[1]], [0.9, 0.02, 0.9], RED), solid: false },
  standing(CANNON[0], CANNON[2] + 0.2, 0.7, 0.7, 0.9, DARK), box([CANNON[0], CANNON[1], CANNON[2]], [0.17, 0.17, 0.75], DARK, qyaw(Math.atan2(3.4 - CANNON[0], 11.6 - CANNON[2]))),
  // the edge, open where nothing leads out
  ...[-1, 1].flatMap((s) => [standing(PAVING[0] + s * PAVING[2], PAVING[1], 0.4, 0.6, 2 * PAVING[2], DARK), standing(PAVING[0], PAVING[1] + s * PAVING[2], 2 * PAVING[2], 0.6, 0.4, DARK)]),
];
export const STAIRS = [
  { x: 0, z: -18 - STEPS * RUN / 2, w: 3, d: STEPS * RUN / 2 }, { x: GIANT.at[0] + GIANT.steps * GIANT.run / 2, z: GIANT.at[1], w: GIANT.steps * GIANT.run / 2, d: GIANT.width / 2 },
  { x: SPIRAL.at[0], z: SPIRAL.at[1], r: SPIRAL.outer },
];
export const PROPS = [
  crate(2.2, -1.6), crate(2.75, -1.75), crate(2.5, -2.4, 0.5, 12), crate(-1.9, -2.9, 0.36, 5), crate(-6.6, 0.4, 0.4, 7, 0.8),
  barrel(-2.2, -0.9), barrel(-2.8, -1.4, ORANGE), barrel(0.9, DECK - 1.1, BLUE, TOP),
  // bowling
  ...[[0, 0], [-0.2, 0.36], [0.2, 0.36], [-0.4, 0.72], [0, 0.72], [0.4, 0.72]].map(([x, z]) => pin(1.5 + x, 5.2 + z)),
  ball(1.5, 2.7, 0.2, 7, DARK, 0, 'pins'), ball(-1.4, 2.2, 0.32, 0.9, ORANGE), ball(7.4, 1.6, 0.42, 1.4, YELLOW), ball(-0.8, DECK - 0.6, 0.24, 1.2, WHITE, TOP),
  // where the tube slide throws you, and the brick wall
  ...[[0, 0], [1, -0.7], [1, 0.7], [2, -1.4], [2, 0], [2, 1.4]].map(([x, z]) => ({ ...barrel(LANDING[0] + x * 0.8, LANDING[1] + z, x === 1 ? ORANGE : BLUE), group: 'landing' })),
  ...[[-0.6, 0], [0.6, 0], [0, 0.6]].map(([z, y]) => ({ ...crate(LANDING[0] + 3.5, LANDING[1] + z, 0.6, 14, y), group: 'landing' })),
  ...brickWall(WALL, 21, 14, BRICK, 5),
  ball(HILL[0] + 15, HILL[1], 0.45, 1.6, ORANGE, 1.85, 'hill'),
];

// The props in a ragdoll's world. Make them after the ragdoll and before any ball it throws.
export class Props {
  constructor(ragdoll, list) {
    this.ragdoll = ragdoll;
    this.list = list.map((prop) => ({ ...prop, body: this.#add(prop) }));
    // so that removeBalls() leaves them
    const { world, _shared: shared } = ragdoll;
    Object.assign(shared, { bodies: world.count, probes: world.probes.length, pairs: world.pairs.length, props: this });
    world.resetContacts();
  }

  // Against the ground a prop is a set of small balls at its corners; against other things a box or a capsule.
  #add({ kind, at, size: [x, y, z], mass }) {
    const { world } = this.ragdoll, corners = [], small = 0.02;
    let inertia;
    if (kind === 'ball') inertia = [0.4, 0.4, 0.4].map((k) => k * mass * x * x);
    else if (kind === 'box') inertia = [y * y + z * z, x * x + z * z, x * x + y * y].map((k) => k * mass / 3);
    else inertia = [mass * (3 * x * x + 4 * y * y) / 12, mass * x * x / 2, mass * (3 * x * x + 4 * y * y) / 12];
    const end = kind === 'barrel' ? Math.max(y - x, 0) : 0;
    const body = world.addBody(at, mass, [inertia[0], 0, 0, inertia[1], 0, inertia[2]], [0, -end, 0], [0, end, 0], x, 0.6);
    if (kind === 'ball') corners.push([[0, 0, 0], x]);
    else if (kind === 'box') {
      for (let k = 0; k < 8; k++) corners.push([[k & 1 ? x - small : small - x, k & 2 ? y - small : small - y, k & 4 ? z - small : small - z], small]);
      world.setBox(body, [x, y, z]);
    } else {
      for (const h of [small - y, y - small]) {
        for (let i = 0; i < 8; i++) {
          const a = (i + 0.5) * 2 * Math.PI / 8;
          corners.push([[(x - small) * Math.cos(a), h, (x - small) * Math.sin(a)], small]);
        }
      }
    }
    for (const [p, r] of corners) world.probes.push({ body, p: Float64Array.from(p), r });
    for (let b = 0; b < body; b++) world.pairs.push({ a: body, b, own: false, on: true, slack: 0 });
    return body;
  }

  // Puts the things of a group, or all, back where they were
  reset(which = null) {
    const { world } = this.ragdoll;
    for (const { body, at, group } of this.list) {
      if (which && group !== which) continue;
      world.setPos(body, at); world.setRot(body, LEVEL); world.sleep(body);
    }
  }

  // For the renderer, between the last two ticks like the character
  objects() {
    const { world, _shared: shared, _prevX: x, _prevQ: q } = this.ragdoll, t = shared.time / TICK;
    return this.list.map(({ kind, body, size, color }) => {
      const at = lerp(x.subarray(body * 3, body * 3 + 3), world.pos(body), t);
      const now = world.rot(body), before = q.subarray(body * 4, body * 4 + 4), sign = now.reduce((s, v, i) => s + v * before[i], 0) < 0 ? -1 : 1;
      const turn = qnorm(now.map((v, i) => before[i] * (1 - t) + sign * v * t));
      return { mesh: kind === 'barrel' ? 'cylinder' : kind, matrix: mtrs(at, turn, size), color };
    });
  }

  // null, or { body, point, distance }; the capsules are close enough to the shapes
  raycast(origin, direction) {
    const { world } = this.ragdoll;
    let best = null;
    for (const { kind, body, size } of this.list) {
      const [radius, half] = size;
      if (kind === 'box') {
        const distance = rayBox(origin, direction, world.pos(body), world.rot(body), size);
        if (distance !== null && (!best || distance < best.distance)) best = { body, point: mad(origin, direction, distance), distance };
        continue;
      }
      const center = world.pos(body), end = qrot(world.rot(body), [0, kind === 'barrel' ? Math.max(half - radius, 0) : 0, 0]), l2 = dot(end, end);
      for (let i = 0, t = 0; i < 48 && t < 60; i++) {
        const p = mad(origin, direction, t), way = sub(p, center), u = l2 > 1e-9 ? clamp(dot(way, end) / l2, -1, 1) : 0;
        const d = len(mad(way, end, -u)) - radius;
        if (d < 2e-3) { if (!best || t < best.distance) best = { body, point: p, distance: t }; break; }
        t += d;
      }
    }
    return best;
  }
}

// The distance along a ray at which it enters a box, or null
function rayBox(origin, direction, center, turn, half) {
  const o = qrotInv(turn, sub(origin, center)), d = qrotInv(turn, direction);
  let enter = -Infinity, leave = Infinity;
  for (let i = 0; i < 3; i++) {
    if (Math.abs(d[i]) < 1e-9) { if (Math.abs(o[i]) > half[i]) return null; continue; }
    const a = (-half[i] - o[i]) / d[i], b = (half[i] - o[i]) / d[i];
    enter = Math.max(enter, Math.min(a, b));
    leave = Math.min(leave, Math.max(a, b));
  }
  return enter <= leave && enter > 0 ? enter : null;
}

export function addMap(world, friction) {
  world.addPlane([0, 1, 0], 0, friction);
  for (const { center, half, turn, solid = true, grip = friction } of BOXES) if (solid) world.addBox(center, turn, half, grip);
  for (const { points, radius, thick } of TUBES) world.addTube(points, radius, thick, 0);
}

// Trees and hills around it all, only to look at
function surroundings() {
  const rng = new Rng(11), objects = [], [px, pz, half] = PAVING;
  const put = (mesh, at, size, color) => objects.push({ mesh, matrix: mtrs(at, LEVEL, size), color });
  for (let i = 0; objects.length < 5 * 230; i++) {
    const a = i * 2.39996, far = half + 110 * rng.uni(), x = px + far * Math.sin(a), z = pz + far * Math.cos(a), size = 1 + 1.2 * rng.uni();
    if (Math.max(Math.abs(x - px), Math.abs(z - pz)) < half + 4) continue;
    const green = [0.05 + 0.05 * rng.uni(), 0.15 + 0.07 * rng.uni(), 0.035, 1];
    put('cylinder', [x, 1.1 * size, z], [0.14 * size, 1.2 * size, 0.14 * size], [0.16, 0.10, 0.06, 1]);
    for (const [dx, y, dz, r] of [[0, 3.1, 0, 1.25], [0.75, 2.6, 0.3, 0.85], [-0.6, 2.7, -0.5, 0.9], [0.1, 4, 0.1, 0.8]]) {
      put('leaves', [x + dx * size, y * size, z + dz * size], [r * size, 0.85 * r * size, r * size], green);
    }
  }
  for (let i = 0; i < 24; i++) {
    const a = (i + 0.6 * rng.uni()) * Math.PI / 12, far = half + 260 + 90 * rng.uni(), height = 45 + 60 * rng.uni();
    put('ball', [px + far * Math.sin(a), -6, pz + far * Math.cos(a)], [140, height, 140], [0.07 + 0.03 * rng.uni(), 0.15 + 0.04 * rng.uni(), 0.06, 1]);
  }
  return objects;
}

// Everything that stays where it is, for the renderer
export const mapObjects = () => [
  ...BOXES.map(({ center, half, turn, color }) => ({ mesh: 'box', matrix: mtrs(center, turn, half), color })), ...surroundings()];

// How far one can see from a point along a direction before something large is in the way
const LARGE = BOXES.filter(({ half, solid = true }) => solid && [...half].sort((a, b) => a - b)[1] > 0.45)
  .map(({ center, half, turn }) => ({ center, half, axes: [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((v) => qrot(turn, v)) }));
export function clearance(from, way, most) {
  let best = way[1] < 0 ? Math.min(most, (from[1] - 0.15) / -way[1]) : most;
  for (const { center, half, axes } of LARGE) {
    let enter = -Infinity, leave = Infinity;
    for (let i = 0; i < 3 && enter <= leave; i++) {
      const [x, y, z] = axes[i], reach = half[i] + 0.15;
      const o = (from[0] - center[0]) * x + (from[1] - center[1]) * y + (from[2] - center[2]) * z, d = way[0] * x + way[1] * y + way[2] * z;
      if (Math.abs(d) < 1e-9) { if (Math.abs(o) > reach) leave = -Infinity; continue; }
      const a = (-reach - o) / d, b = (reach - o) / d;
      enter = Math.max(enter, Math.min(a, b));
      leave = Math.min(leave, Math.max(a, b));
    }
    if (enter <= leave && enter > 0 && enter < best) best = enter;
  }
  // a tube as balls along it, except those that one is in
  for (const { points, radius, thick } of TUBES) {
    const reach = (radius + thick + 0.15) ** 2;
    for (let i = 0; i < points.length; i += 2) {  // without making arrays, there are thousands
      const p = points[i], x = p[0] - from[0], y = p[1] - from[1], z = p[2] - from[2];
      const along = x * way[0] + y * way[1] + z * way[2], far = x * x + y * y + z * z, off = far - along * along;
      if (along > 0 && off < reach && far >= reach) best = Math.min(best, Math.max(along - Math.sqrt(reach - off), 0));
    }
  }
  return best;
}

// For someone inside a tube: a point behind them on its axis to look from; else null
export function tubeView(from, away = 5) {
  const [x, y, z] = from;
  for (const { points, radius } of TUBES) {
    let best = 0, least = Infinity;
    for (let i = 0; i < points.length; i++) { const p = points[i], d = (p[0] - x) ** 2 + (p[1] - y) ** 2 + (p[2] - z) ** 2; if (d < least) { least = d; best = i; } }
    if (least > (radius + 0.2) ** 2) continue;
    const last = points.length - 1, i = Math.min(best, last - 1), step = sub(points[i + 1], points[i]);
    const at = i + dot(sub(from, points[i]), step) / dot(step, step), back = at - away / TUBE_STEP;
    if (at > last || at < 0) continue;
    return back < 0 ? mad(points[0], sub(points[0], points[1]), -back) : lerp(points[Math.floor(back)], points[Math.floor(back) + 1], back - Math.floor(back));
  }
  return null;
}

// The nearest button within reach of someone's hips, else null
export function buttonNear([x, y, z]) {
  let best = null, least = 1.5;
  for (const button of BUTTONS) {
    const [bx, by, bz] = button.at, d = Math.hypot(bx - x, bz - z);
    if (d < least && Math.abs(y - by - 0.8) < 1.3) { least = d; best = button; }
  }
  return best;
}
