// The openphoria browser demo. URL parameters, mostly for tests:
//   at=<id of a place in scenes.js> start there    t=<seconds> simulate that long at once, then set the title to 'ready'
//   walk=<x>,<z> walk that way, in m/s, for the simulated time
//   spawn=<count> that many more characters    still=1 do not animate    hit=<bone>,<x>,<y>,<z> an impulse in N s at the bone's centre at t = 0.5 s
import { parseGlb, parseModel, parseRigMap, Rig } from '../../src/runtime/js/index.js';
import { add, clamp, dot, lerp, mad, mtrs, mul, norm, sub } from '../../src/gp/math.js';
import { Brain } from './brain.js';
import { bustOf, Crew, headOf, MOST } from './crew.js';
import { Renderer } from './renderer.js';
import { buttonNear, clearance, mapObjects, PAVING, PLACES, POOL, START, TUBES, tubeView } from './scenes.js';

const TICK = 1 / 60, CLICK_PIXELS = 6, CARD = 144;  // card: pixels of a portrait
const WALK = 1.4, RUN = 2.4;  // m/s, for legs of a metre
const FLY = 8, HURRY = 5;     // m/s for the free camera, and how much faster with Shift
const LEVEL = [0, 0, 0, 1];
const ORANGE = [0.80, 0.21, 0.035, 1], CHARCOAL = [0.055, 0.06, 0.066, 1];

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const canvas = $('canvas');
const view = { target: [0, 1.6, 0], yaw: 0.5, pitch: 0.16, distance: 5.6, lift: 0, room: 60 };  // lift, room: to see past obstacles

let renderer, brain, model, rigMap, bones, rig, crew;
let ragdoll;  // the one of the crew that the camera follows and the controls are for
let paused = false, slow = false, failed = false;
let free = null;  // where the camera flies while it is detached from the ragdoll, else null
let mark = null;  // where the last shove landed: { point, age }

async function fetchAsset(path, type) {
  let reason;
  try {
    const response = await fetch(new URL(`../../${path}`, import.meta.url));
    if (response.ok) return await response[type]();
    reason = `HTTP ${response.status}`;
  } catch (error) {
    reason = error.message;
  }
  throw new Error(`Could not load ${path} (${reason}). Start the demo with: node examples/web/serve.mjs`);
}

// Swaps the character once every step that can fail has worked.
async function setCharacter(buffer) {
  const newGlb = parseGlb(buffer), newRig = Rig.fromGlb(newGlb, rigMap);
  await renderer.setModel(newGlb);
  rig = newRig;
  build();
}

// As many characters as before, all at the start
function build() {
  release();
  const count = crew?.list.length ?? 1;
  crew = new Crew(rig, model);
  while (crew.list.length < count) crew.spawn(crew.list[0]);
  crew.reset();
  for (const walker of crew.list) takePortrait(walker);
  select(crew.list[0]);
}

function reset() {
  release();
  crew.reset();
  mark = null;
  showCrew();
}

// To the top of a tower or slide; what happens there is up to the user
function teleport(place) {
  release();
  crew.place(ragdoll, place);
  mark = null;
  if (!free) Object.assign(view, { yaw: place.yaw + Math.PI, pitch: 0.3, lift: 0, distance: Math.max(view.distance, 5.6) });
  follow(1);
}

// ---- several characters ----

function takePortrait(walker) {
  const { nodeWorld, tint, heading } = walker;
  walker.portrait = renderer.portrait({ nodeWorld, tint }, rig.fromModel, { ...bustOf(walker), yaw: heading }, CARD);
}

// Follows and controls another one
function select(walker) {
  release();
  ragdoll?.command.fill(0);
  ragdoll = walker;
  $('strength').value = ragdoll.power;
  setFree(false);
  follow(1);
  showCrew();
}

function spawn() {
  release();
  const walker = crew.spawn(ragdoll);
  if (!walker) return;
  takePortrait(walker);
  showCrew();
}

function remove(walker) {
  release();
  crew.remove(walker);
  if (walker === ragdoll) select(crew.list[0]);
  else showCrew();
}

// A card for each as soon as there are two
function showCrew() {
  const several = crew.list.length > 1;
  $('crew').hidden = !several;
  $('spawn').disabled = crew.list.length >= MOST;
  $('cards').replaceChildren(...(several ? crew.list : []).map((walker) => {
    const card = document.createElement('div'), choose = document.createElement('button'), away = document.createElement('button'), { id } = walker;
    card.className = 'card';
    choose.append(walker.portrait, `${id}`);
    choose.setAttribute('aria-label', `Follow ragdoll ${id}`);
    choose.setAttribute('aria-pressed', walker === ragdoll);
    choose.onclick = () => { select(walker); canvas.focus({ preventScroll: true }); };
    away.className = 'away';
    away.textContent = '×';
    away.title = `Remove ragdoll ${id}`;
    away.setAttribute('aria-label', away.title);
    away.onclick = () => { remove(walker); canvas.focus({ preventScroll: true }); };
    card.append(choose, away);
    return card;
  }));
  showSettings();
}

// Walking into a coloured gate
function enterGate() {
  if (ragdoll.mode !== 'balance') return;
  const [x, y, z] = ragdoll.bonePosition(0);
  const place = PLACES.find(({ gate }) => Math.abs(x - gate[0]) < 0.8 && Math.abs(z - gate[1]) < 0.35);
  if (place && y < 2) teleport(place);
}

// ---- buttons in the world ----

let near = null;  // the one within reach

function findButton() {
  const found = buttonNear(ragdoll.bonePosition(0));
  if (found === near) return;
  near = found;
  $('prompt').hidden = !near || !!free;
  if (near) $('promptText').textContent = near.label;
}

function use() {
  if (!near || free) return;
  release();
  if (near.act === 'go') teleport(PLACES.find(({ id }) => id === near.place));
  else crew.press(near, ragdoll);
}

// ---- actions ----

function camera() {
  if (!free) return renderer.camera({ ...view, pitch: view.pitch + view.lift });
  const eyes = renderer.camera({ ...view, target: free, distance: 0 });
  return { ...eyes, target: headOf(ragdoll) };  // the shadows stay with the ragdoll
}

function shove(walker, bone, point, direction) {
  walker.hit(bone, point, mul(direction, $('impulse').valueAsNumber));
  mark = { point, age: 0 };
}

function shoveChest() {
  const chest = bones.findIndex(({ name }) => name === 'chest'), point = ragdoll.bonePosition(chest);
  const { back } = camera();
  shove(ragdoll, chest, point, norm([-back[0], 0, -back[2]]));
}

function throwBall() {
  const { eye, up, back } = camera(), speed = 12;
  if (free) { crew.throwBall(mad(eye, back, -0.5), mul(back, -2 * speed), 0.11, 3); return; }  // where one looks
  const from = mad(eye, up, -0.35), way = sub(lerp(ragdoll.bonePosition(0), ragdoll.bonePosition(2), 0.7), from);
  const time = Math.sqrt(dot(way, way)) / speed;
  crew.throwBall(from, add(mul(way, 1 / time), [0, crew.world.gravity * time / 2, 0]), 0.11, 3);
}

function showSettings() {
  $('impulseText').textContent = `${$('impulse').value} N s`;
  $('limp').setAttribute('aria-pressed', ragdoll.limp);
  $('strengthText').textContent = ragdoll.limp ? 'limp' : `${Math.round($('strength').value * 100)}%`;
}

function setPaused(value) {
  paused = value;
  $('pause').setAttribute('aria-pressed', value);
}

function setSlow(value) {
  slow = value;
  $('slow').setAttribute('aria-pressed', value);
}

// Lets go of the ragdoll, from where the camera is, or goes back to it
function setFree(value) {
  if (value && !free) {
    free = camera().eye;
    view.pitch += view.lift;
  } else if (!value && free) {
    free = null;
    view.pitch = clamp(view.pitch, -0.05, 1.5);
  }
  view.lift = 0;
  $('free').setAttribute('aria-pressed', !!free);
  $('prompt').hidden = !near || !!free;
  if (!free) follow(1);
}

function setLimp(value) {
  crew.limp(ragdoll, value);
  showSettings();
}

async function loadFile(file) {
  if (!file) return;
  try {
    if (!/\.glb$/i.test(file.name)) throw new Error('Only binary glTF (.glb) files work here.');
    await setCharacter(await file.arrayBuffer());
    showMessage('');
  } catch (error) {
    showMessage(`${file.name}: ${error.message}`);
  }
}

// ---- walking ----

const held = new Set(), WAYS = { KeyW: [0, 1], KeyS: [0, -1], KeyA: [-1, 0], KeyD: [1, 0] }, RISE = { KeyE: 1, KeyQ: -1 };
let running = false, haste = 1;  // haste: of the free camera, from the wheel

// The held keys as a velocity, away from the camera for W
function steer() {
  if (free) { ragdoll.command = [0, 0]; return; }
  let x = 0, z = 0;
  const away = [-Math.sin(view.yaw), -Math.cos(view.yaw)];
  for (const code of held) {
    const [side, ahead] = WAYS[code] ?? [0, 0];
    x += away[0] * ahead - away[1] * side;
    z += away[1] * ahead + away[0] * side;
  }
  const size = Math.hypot(x, z), speed = (running ? RUN : WALK) * Math.sqrt(ragdoll.rig.skel.bones[0].pos[1]);
  ragdoll.command = size > 0.1 ? [x / size * speed, z / size * speed] : [0, 0];
}

// The held keys move the free camera: ahead is where it looks
function fly(seconds) {
  if (!free) return;
  const { right, back } = camera();
  let way = [0, 0, 0];
  for (const code of held) {
    const [side, ahead] = WAYS[code] ?? [0, 0];
    way = add(mad(mad(way, right, side), back, -ahead), [0, RISE[code] ?? 0, 0]);
  }
  if (dot(way, way) > 0.01) free = mad(free, norm(way), FLY * haste * (running ? HURRY : 1) * seconds);
  free[1] = Math.max(free[1], 0.1);
}

// ---- pointer: click punches, drag on a character or thing pulls, everything else orbits ----

const pointers = new Map();
let gesture = null, press = null;  // press: { hit, x, y, depth }, hit is null for the background
let click = false;                 // whether it may still become one

function orbit(dx, dy) {
  view.yaw -= dx * 0.006;
  view.pitch = clamp(view.pitch + dy * 0.006, free ? -1.5 : -0.05, 1.5);
}

function zoom(factor) {
  if (free) { haste = clamp(haste / factor, 0.1, 10); return; }
  view.distance = clamp(view.distance * factor, 1.2, 60);
}

function release() {
  if (gesture === 'grab') crew.list[0].release();
  if (gesture !== 'orbit') gesture = null;
}

// Two fingers as one: their middle and their distance.
function span() {
  const [a, b] = [...pointers.values()];
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, size: Math.hypot(a.x - b.x, a.y - b.y) };
}

canvas.addEventListener('pointerdown', (event) => {
  if (!ragdoll) return;
  canvas.setPointerCapture(event.pointerId);
  const { offsetX: x, offsetY: y } = event;
  pointers.set(event.pointerId, { x, y });
  const first = pointers.size === 1;
  release();
  gesture = 'orbit';
  click = first && event.button === 0;
  if (!click) return;
  const { eye, ray, back } = camera(), hit = crew.pick(eye, ray(x, y));
  press = { hit, x, y, depth: hit ? -dot(sub(hit.point, eye), back) : 0 };
  if (hit) gesture = 'press';
});

canvas.addEventListener('pointermove', (event) => {
  const pointer = pointers.get(event.pointerId);
  if (!pointer) return;
  const { offsetX: x, offsetY: y } = event;
  if (pointers.size === 2) {
    const before = span();
    Object.assign(pointer, { x, y });
    const after = span();
    orbit(after.x - before.x, after.y - before.y);
    zoom(before.size / Math.max(after.size, 1));
    return;
  }
  if (click && Math.hypot(x - press.x, y - press.y) > CLICK_PIXELS) click = false;
  if (gesture === 'orbit' && !click) orbit(x - pointer.x, y - pointer.y);
  Object.assign(pointer, { x, y });
  if (gesture === 'press' && !click) {
    gesture = 'grab';
    ragdoll.grab(press.hit.body - ragdoll._first, press.hit.point);  // anything in the world, counted from its own bones
  }
});

function endPointer(event) {
  if (!pointers.delete(event.pointerId)) return;
  if (click && event.type === 'pointerup') {
    const { eye, ray } = camera();
    crew.punch(ragdoll, eye, ray(press.x, press.y), $('impulse').valueAsNumber);
  }
  click = false;
  release();
  gesture = null;
}
canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);
// The browser's own menu, selecting and dragging would get in the way of the camera
for (const type of ['contextmenu', 'selectstart', 'dragstart']) addEventListener(type, (event) => event.preventDefault());
canvas.addEventListener('wheel', (event) => {
  event.preventDefault();
  zoom(Math.exp(event.deltaY * (event.deltaMode ? 16 : 1) * (event.ctrlKey ? 0.01 : 0.0012)));
}, { passive: false });

// Where the pointer drags to: on the plane through the grabbed point that faces the camera.
function grabTarget({ eye, ray, back }) {
  const { x, y } = pointers.values().next().value, direction = ray(x, y);
  return mad(eye, direction, press.depth / -dot(direction, back));
}

// ---- controls ----

function bindControls() {
  $('impulse').oninput = showSettings;
  $('strength').oninput = () => { ragdoll.power = $('strength').valueAsNumber; setLimp(false); };
  const buttons = {
    jump: () => ragdoll.jump(), ball: throwBall, reset, shove: shoveChest, prompt: use, spawn, free: () => setFree(!free),
    limp: () => setLimp(!ragdoll.limp), slow: () => setSlow(!slow), pause: () => setPaused(!paused), load: () => $('file').click(),
  };
  const places = [...PLACES, START];
  for (const place of places) {
    const button = document.createElement('button'), key = document.createElement('kbd');
    key.textContent = place.key.toUpperCase();
    button.append(`${place.name} `, key);
    button.id = place.id;
    $('places').append(button);
    buttons[place.id] = () => teleport(place);
  }
  for (const [id, action] of Object.entries(buttons)) {
    $(id).onclick = (event) => {
      action();
      if (event.detail) canvas.focus({ preventScroll: true });  // clicked, so Space goes on making it jump
    };
  }
  $('file').onchange = async () => { await loadFile($('file').files[0]); $('file').value = ''; };

  const keys = {
    ' ': buttons.jump, b: throwBall, r: buttons.limp, e: use, Backspace: reset, g: buttons.slow, p: buttons.pause, f: shoveChest, n: spawn, v: buttons.free,
    ...Object.fromEntries(places.map((place) => [place.key, () => teleport(place)])),
  };
  const canvasKeys = {
    ArrowLeft: () => orbit(-15, 0), ArrowRight: () => orbit(15, 0), ArrowUp: () => orbit(0, 15), ArrowDown: () => orbit(0, -15),
    '+': () => zoom(0.9), '=': () => zoom(0.9), '-': () => zoom(1 / 0.9),
  };
  addEventListener('keyup', (event) => { held.delete(event.code); running = event.shiftKey; });
  addEventListener('blur', () => held.clear());
  addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.altKey || event.metaKey) return;
    running = event.shiftKey;
    if ((WAYS[event.code] || (free && RISE[event.code])) && !event.target.matches?.('select')) {
      held.add(event.code);
      event.preventDefault();
      return;
    }
    const { target } = event, key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    if (target.matches('select') || (key === ' ' && target.matches('button, summary, input'))) return;
    const action = keys[key];
    if (action && !event.repeat) action();
    else if (target === canvas) canvasKeys[key]?.();
    if (action || (target === canvas && canvasKeys[key])) event.preventDefault();
  });

  addEventListener('dragover', (event) => { event.preventDefault(); document.body.classList.add('dropping'); });
  addEventListener('dragleave', (event) => { if (!event.relatedTarget) document.body.classList.remove('dropping'); });
  addEventListener('drop', (event) => {
    event.preventDefault();
    document.body.classList.remove('dropping');
    loadFile(event.dataTransfer.files[0]);
  });
}

// ---- frames ----

function follow(blend) {
  if (free) return;
  const head = headOf(ragdoll), inside = tubeView(head);
  if (inside) {  // nothing to see from outside a tube
    view.target = lerp(view.target, head, Math.max(blend, 0.5));
    const way = sub(inside, view.target), distance = Math.hypot(...way), turn = Math.atan2(way[0], way[2]) - view.yaw;
    view.yaw += Math.atan2(Math.sin(turn), Math.cos(turn));
    Object.assign(view, { pitch: Math.asin(way[1] / distance), lift: 0, room: distance });
    return;
  }
  view.target = lerp(view.target, head, blend);
  // Look ahead in a long flight, unless the user looks around
  const [vx, vy, vz] = ragdoll._comVelocity(), ahead = Math.hypot(vx, vz);
  if (ahead > 14 && gesture !== 'orbit') {
    const turn = Math.atan2(-vx, -vz) - view.yaw;
    view.yaw += Math.atan2(Math.sin(turn), Math.cos(turn)) * blend * 0.4;
    view.pitch += (clamp(Math.atan2(-vy, ahead) + 0.12, 0.12, 1.2) - view.pitch) * blend * 0.4;
  }
  // Look over what is in the way, from closer by where that does not help.
  const room = (lift) => {
    const pitch = Math.min(view.pitch + lift, 1.5);
    return clearance(view.target, [Math.sin(view.yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(view.yaw) * Math.cos(pitch)], view.distance);
  };
  let lift = 0;
  while (lift < 0.9 && room(lift) < view.distance) lift += 0.1;
  if (room(lift) < view.distance) lift = 0;
  view.lift += (Math.min(lift, 1.5 - view.pitch) - view.lift) * blend;
  const clear = room(view.lift);
  view.room = Math.max(clear < view.room ? clear : view.room + (clear - view.room) * blend, 0.8);
}

function draw() {
  const objects = crew.props.objects();
  const ball = (center, radius, color) =>
    objects.push({ mesh: 'ball', matrix: mtrs(center, LEVEL, [radius, radius, radius]), color });
  for (const { pos, radius } of crew.balls()) ball(pos, radius, CHARCOAL);
  const eyes = camera();
  if (gesture === 'grab') ball(grabTarget(eyes), 0.03, ORANGE);
  if (mark) ball(mark.point, 0.04 * (1 - mark.age / 0.35), ORANGE);
  const bodies = bones.map(({ radius }, i) => [...ragdoll.bonePosition(i), radius]);
  renderer.render(eyes, crew.list, rig.fromModel, objects, bodies, PAVING);
}

const meter = { frames: 0, seconds: 0, stepMs: 0, ticks: 0 };

function showStatus(elapsed) {
  meter.frames++;
  meter.seconds += elapsed;
  if (meter.seconds < 0.5) return;
  const step = meter.ticks > 0 ? `${(meter.stepMs / meter.ticks).toFixed(2)} ms/step` : 'paused';
  $('status').textContent = `${ragdoll.walking ? 'walk' : ragdoll.mode} · ${Math.round(meter.frames / meter.seconds)} fps · ${step}`;
  Object.assign(meter, { frames: 0, seconds: 0, stepMs: 0, ticks: 0 });
}

let last = null;

function frame(now) {
  if (failed) return;
  requestAnimationFrame(frame);
  const elapsed = last === null ? 0 : (now - last) / 1000;
  last = now;
  const real = Math.min(elapsed, 0.1);  // after a hidden tab or a hitch, go on from where it was
  const dt = paused ? 0 : real * (slow ? 0.25 : 1);
  if (gesture === 'grab') ragdoll.moveGrab(grabTarget(camera()));
  steer();
  fly(real);
  if (dt > 0) {
    const start = performance.now();
    crew.step(dt, $('autoReset').checked, gesture === 'grab' ? press.hit.walker : null);
    meter.stepMs += performance.now() - start;
    meter.ticks += dt / TICK;
  }
  enterGate();
  findButton();
  if (mark && (mark.age += real) >= 0.35) mark = null;
  for (const walker of crew.list) {
    if (walker.landed) mark = { point: walker.landed, age: 0 };
    walker.landed = null;
  }
  const [vx, vy, vz] = ragdoll.world.vel(ragdoll._first);
  follow(1 - Math.exp(-(4 + 2 * Math.hypot(vx, vy, vz)) * real));  // keeps up with a fall
  draw();
  brain.draw(ragdoll, elapsed);
  showStatus(elapsed);
}

// Runs the t= and hit= parameters.
function simulate(seconds) {
  const [name, ...impulse] = (params.get('hit') ?? '').split(',');
  const bone = bones.findIndex((b) => b.name === name);
  if (name && (bone < 0 || impulse.length !== 3 || !impulse.every((v) => Number.isFinite(parseFloat(v))))) {
    throw new Error(`Bad parameter hit=${params.get('hit')}: expected <bone>,<x>,<y>,<z>`);
  }
  const walk = (params.get('walk') ?? '0,0').split(',').map(Number);
  if (walk.length !== 2 || !walk.every(Number.isFinite)) throw new Error(`Bad parameter walk=${params.get('walk')}: expected <x>,<z>`);
  ragdoll.command = walk;
  for (let tick = 0; tick < Math.round(seconds / TICK); tick++) {
    if (name && tick === 30) ragdoll.hit(bone, ragdoll.bonePosition(bone), impulse.map(Number));
    crew.step(TICK);
  }
}

// Holds back the page's load event until the returned function is called: a child document that stays open
// does that. `firefox --screenshot` then waits for the simulated frame.
function holdLoadEvent() {
  const gate = document.body.appendChild(document.createElement('iframe'));
  gate.hidden = true;
  gate.contentDocument.open();
  return () => { gate.contentDocument.close(); gate.remove(); };
}

// Puts the frame in a 2D canvas: headless Firefox leaves WebGL canvases out of its --screenshot.
function showStill() {
  const still = document.createElement('canvas');
  Object.assign(still, { width: canvas.width, height: canvas.height });
  still.getContext('2d').drawImage(canvas, 0, 0);
  canvas.replaceWith(still);
}

function fatal(error) {
  failed = true;
  console.error(error);
  showMessage(error.message, true);
}

async function start() {
  renderer = new Renderer(canvas);
  brain = new Brain($('brainPicture'), $('brainState'));
  renderer.setMap(mapObjects(), TUBES, POOL);
  const [modelFile, mapText, glbFile] = await Promise.all([
    fetchAsset('build/MODEL.BIN', 'arrayBuffer').catch((error) => error),
    fetchAsset('assets/RIGMAP.JSON', 'text'), fetchAsset('assets/DEFAULT.GLB', 'arrayBuffer'),
  ]);
  if (modelFile instanceof Error) showMessage(`${modelFile.message}\nRunning without it: the ragdoll only holds its pose.`);
  model = modelFile instanceof Error ? null : parseModel(modelFile);
  rigMap = parseRigMap(mapText);
  bones = JSON.parse(mapText).bones;
  if (matchMedia('(min-width: 601px)').matches) $('settings').open = true;
  await setCharacter(glbFile);
  bindControls();
  for (let i = 0; i < Number(params.get('spawn') ?? 0); i++) spawn();
  const place = PLACES.find(({ id }) => id === params.get('at'));
  if (place) teleport(place);
  if (params.has('t')) simulate(Number(params.get('t')) || 0);
  follow(1);
  draw();
  brain.draw(ragdoll, 1);
  $('status').textContent = ragdoll.mode;
  if (params.has('t')) document.title = 'ready';
  if (params.get('still') === '1') showStill();
  else requestAnimationFrame(frame);
}

canvas.addEventListener('webglcontextlost', (event) => {
  event.preventDefault();
  failed = true;
  canvas.addEventListener('webglcontextrestored', () => location.reload());
});
addEventListener('error', ({ error }) => { if (error) fatal(error); });
const loaded = params.has('t') ? holdLoadEvent() : () => {};
start().catch(fatal).finally(loaded);
