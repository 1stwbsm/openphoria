// A drawing of the network that is in control: what it sees, what its layers make of it, and what it decides.
import { NUM_OBS } from '../../src/runtime/js/ragdoll.js';

// What the inputs and outputs are, in the order of Ragdoll._observe() and Ragdoll._act()
export const SEES = [['Tilt, height, slope', 7], ['Speed, spin, chest', 9], ['Feet', 14], ['Hands', 8], ['Joint angles', 29], ['Joint speeds', 29],
  ['Last decision', 32], ['Strength, hits, build', 10]];
export const DECIDES = [['Torso', 6], ['Head', 3], ['Left arm', 4], ['Right arm', 4], ['Left leg', 6], ['Right leg', 6], ['Muscle tone', 3]];
const WIDTH = 452, HEIGHT = 190, TOP = 20, CELL = 5, EDGES = 26;  // CSS pixels; lines drawn between two layers
const PERIOD = 1 / 15;  // seconds between drawings

const limit = (v, a) => Math.max(-a, Math.min(a, v));
const act = (x) => (x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x * x) / (27 + 9 * x * x));

// Runs a network like Net.forward(), but keeps every layer (the last one from -1 to 1), and finds the strongest
// contributions between each two: [from, to, contribution], strongest first
export function trace({ sizes, mean, invStd, weights }, input, edges = EDGES) {
  const layers = [Array.from({ length: sizes[0] }, (_, i) => limit((input[i] - mean[i]) * invStd[i], 5))], strongest = [];
  let at = 0;
  for (let l = 1; l < sizes.length; l++) {
    const x = layers[l - 1], n = sizes[l - 1], m = sizes[l], y = new Array(m), best = [];
    for (let o = 0; o < m; o++) {
      let sum = weights[at + n * m + o];
      for (let i = 0; i < n; i++) {
        const part = weights[at + o * n + i] * x[i], size = Math.abs(part);
        sum += part;
        if (best.length === edges && size <= Math.abs(best[edges - 1][2])) continue;
        let k = best.length;
        while (k > 0 && Math.abs(best[k - 1][2]) < size) k--;
        best.splice(k, 0, [i, o, part]);
        if (best.length > edges) best.pop();
      }
      y[o] = l + 1 < sizes.length ? act(sum) : limit(sum, 1);
    }
    layers.push(y);
    strongest.push(best);
    at += (n + 1) * m;
  }
  return { layers, strongest };
}

// Where the cells of each layer are
function places(sizes) {
  const inputs = [], labels = [];
  let y = TOP;
  for (const [name, count] of SEES) {
    labels.push([name, y]);
    for (let i = 0; i < count; i++) inputs.push([106 + (i % 16) * CELL, y + Math.floor(i / 16) * CELL]);
    y += Math.ceil(count / 16) * CELL + 8;
  }
  const grid = (x, count) => Array.from({ length: count }, (_, i) => [x + Math.floor(i / 32) * CELL, TOP + (i % 32) * CELL]);
  const hidden = sizes.slice(1, -1).map((count, i, all) => grid(216 + i * 90 / Math.max(all.length - 1, 1), count));
  const outputs = [], groups = [];
  DECIDES.forEach(([name, count], row) => {
    groups.push([name, TOP + 10 + row * 23]);
    for (let i = 0; i < count; i++) outputs.push([348 + i * 6, TOP + 10 + row * 23]);
  });
  return { layers: [inputs, ...hidden, outputs], labels, groups };
}

export class Brain {
  #age = Infinity; #obs = new Float64Array(NUM_OBS); #shown = null;

  // state: an element for a line about what goes on
  constructor(canvas, state) { this.canvas = canvas; this.state = state; }

  draw(ragdoll, elapsed) {
    this.#age += elapsed;
    if (this.#age < PERIOD || !this.canvas.clientWidth) return;
    this.#age = 0;
    const { mode, model } = ragdoll, net = mode === 'down' ? null : model?.find(mode);
    const text = !model ? 'no networks' : ragdoll.walking ? 'balance, with planned footsteps' : { balance: 'balance', fall: 'fall', rise: 'get up', down: 'none, it rests' }[mode];
    if (this.state.textContent !== text) this.state.textContent = text;
    if (net) {
      ragdoll._observe(this.#obs);
      this.#shown = { ...trace(net, this.#obs), places: places(net.sizes) };
    }
    if (this.#shown) this.#paint(this.#shown, net ? 1 : 0.25);
  }

  #paint({ layers, strongest, places: { layers: at, labels, groups } }, strength) {
    const { canvas } = this, scale = Math.min(devicePixelRatio || 1, 2) * canvas.clientWidth / WIDTH, g = canvas.getContext('2d');
    const width = Math.round(WIDTH * scale), height = Math.round(HEIGHT * scale);
    if (canvas.width !== width || canvas.height !== height) Object.assign(canvas, { width, height });
    const style = getComputedStyle(canvas), color = (name) => style.getPropertyValue(name).trim();
    const plus = color('--accent'), minus = color('--minus'), muted = color('--muted'), empty = color('--line');
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.clearRect(0, 0, WIDTH, HEIGHT);
    g.font = '10px system-ui, sans-serif';
    g.textBaseline = 'top';
    g.fillStyle = muted;
    g.fillText('Sees', 106, 3);
    g.fillText('Thinks', 216, 3);
    g.fillText('Decides', 348, 3);
    g.textAlign = 'right';
    for (const [name, y] of labels) g.fillText(name, 101, y - 3);
    g.textAlign = 'left';
    for (const [name, y] of groups) g.fillText(name, 386, y - 5);

    const middle = ([x, y]) => [x + CELL / 2, y + (CELL - 1) / 2];
    strongest.forEach((edges, l) => {
      const most = Math.abs(edges[0]?.[2] ?? 1) || 1, last = l === strongest.length - 1;
      for (const [from, to, part] of edges) {
        const [x0, y0] = middle(at[l][from]), [x1, y1] = last ? at[l + 1][to] : middle(at[l + 1][to]), bend = (x1 - x0) / 2;
        g.strokeStyle = part > 0 ? plus : minus;
        g.globalAlpha = strength * (0.12 + 0.55 * Math.abs(part) / most);
        g.beginPath();
        g.moveTo(x0, y0);
        g.bezierCurveTo(x0 + bend, y0, x1 - bend, y1, x1, y1);
        g.stroke();
      }
    });
    layers.forEach((values, l) => {
      const last = l === layers.length - 1;
      values.forEach((v, i) => {
        const [x, y] = at[l][i];
        g.globalAlpha = strength;
        g.fillStyle = empty;
        if (last) g.fillRect(x, y - 0.5, 5, 1);
        else g.fillRect(x, y, CELL - 1, CELL - 1);
        g.fillStyle = v > 0 ? plus : minus;
        if (last) { g.fillRect(x, y, 5, -v * 10); return; }  // bars up and down
        g.globalAlpha = strength * Math.min(Math.abs(v) / (l ? 1 : 2.5), 1);
        g.fillRect(x, y, CELL - 1, CELL - 1);
      });
    });
    g.globalAlpha = 1;
  }
}
