// usage: node tools/make_native_data.mjs [--check]
// Writes the map and the shaders of the web demo as files for the native one, or checks that they are current.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { BOXES, BUTTONS, CANNON, mapObjects, PAVING, PLACES, POOL, PROPS, STAIRS, TUBES } from '../examples/web/scenes.js';
import { FRAGMENT, LIGHT, VERTEX } from '../examples/web/renderer.js';

const folder = new URL('../examples/native/generated/', import.meta.url);
const short = (list) => Array.from(list, (v) => Math.round(v * 1e5) / 1e5);
const map = {
  paving: PAVING, light: LIGHT, stairs: STAIRS, pool: POOL, cannon: CANNON,
  places: PLACES.map(({ id, name, key, gate, feet, yaw }) => ({ id, name, key, gate, feet, yaw })),
  buttons: BUTTONS.map(({ at, label, act, place = '', group = '' }) => ({ at, label, act, place, group })),
  props: PROPS.map(({ kind, at, size, mass, color, lift, group = '' }) => ({ kind, at, size, mass, color, lift, group })),
  tubes: TUBES,
  boxes: BOXES.map(({ center, half, turn, solid = true, grip = -1 }) => ({ center, half, turn, solid, grip })),
  objects: mapObjects().map(({ mesh, matrix, color }) => ({ mesh, matrix: short(matrix), color: short(color) })),
};
const desktop = (shader) => shader.replace('#version 300 es', '#version 330 core').replace(/precision highp float;\n/, '');
const lines = (list) => `[\n${list.map((v) => JSON.stringify(v)).join(',\n')}\n]`;
const files = {
  'map.json': `{\n${Object.entries(map).map(([k, v]) => `"${k}": ${Array.isArray(v) && typeof v[0] === 'object' ? lines(v) : JSON.stringify(v)}`).join(',\n')}\n}\n`,
  'scene.vert': `${desktop(VERTEX)}\n`, 'scene.frag': `${desktop(FRAGMENT)}\n`,
};
mkdirSync(folder, { recursive: true });
for (const [name, text] of Object.entries(files)) {
  const file = new URL(name, folder);
  if (!process.argv.includes('--check')) writeFileSync(file, text);
  else if (readFileSync(file, 'utf8') !== text) throw new Error(`${name} is out of date: run node tools/make_native_data.mjs`);
}
