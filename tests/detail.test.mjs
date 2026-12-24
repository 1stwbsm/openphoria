// The meshes of the demo, split for many viewpoints: no gaps between triangles, and no edge that misses its level.
import assert from 'node:assert/strict';
import { coarser, patch, pieces, prepare, TOLERANCE } from '../examples/web/detail.js';
import { cylinder, sphere, tubeMesh } from '../examples/web/renderer.js';
import { TUBES } from '../examples/web/scenes.js';
import { mident, Rng } from '../src/gp/math.js';

const rng = new Rng(5), everywhere = [[0, 0, 0, 1]];
const meshes = { cylinder: cylinder(12), ball: sphere(20, 10), leaves: sphere(10, 5), ...Object.fromEntries(TUBES.map((tube, i) => [`tube ${i}`, tubeMesh(tube)])) };
for (const [name, [arrays, order, starts = [0]]] of Object.entries(meshes)) {
  const [positions] = arrays, { triangles, chunks } = prepare(arrays, order, 4, starts), at = (i) => positions.subarray(i * 3, i * 3 + 3);
  const edges = new Map(), key = (v) => Array.from(v, (x) => Math.round(x * 1e3) + 0).join();
  for (let t = 0; t < order.length / 3; t++) {
    const own = triangles.subarray(t * 12, t * 12 + 3);
    for (let k = 0; k < 3; k++) {
      const a = own[k], b = own[(k + 1) % 3], c = triangles[t * 12 + 4 + k * 2], d = triangles[t * 12 + 5 + k * 2];
      assert.deepEqual([key(at(a)), key(at(b))], [key(at(c)), key(at(d))], `${name}: a neighbour is somewhere else`);
      const id = [key(at(a)), key(at(b))].sort().join(' ');
      if (!edges.has(id)) edges.set(id, []);
      edges.get(id).push({ t, a, b, c, d });
    }
  }
  for (const sharing of edges.values()) {
    assert.equal(sharing.length, 2, `${name}: an open edge`);
    const [e, f] = sharing;
    assert.deepEqual([e.a, e.b].sort(), [f.c, f.d].sort(), `${name}: the sides of an edge do not know each other`);
    assert.deepEqual([e.c, e.d].sort(), [f.a, f.b].sort());
  }

  // Each chunk has a level that all of its edges fit into, or the two sides of one would be split differently
  let split = 0;
  for (let round = 0; round < 40; round++) {
    const near = at(order[Math.floor(rng.uni() * order.length)]), eye = Array.from(near, (v) => v + (rng.uni() - 0.5) * 8 * (1 + round)), pixels = 1400;
    const list = pieces({ detail: { chunks } }, mident(), eye, pixels, everywhere);
    assert.equal(list.reduce((sum, p) => sum + p.count, 0), order.length);
    for (const { level, first, count } of list) {
      if (level > 1) split += count;
      const chunk = chunks.filter((c) => c.first >= first && c.first < first + count);
      for (const { center, radius, bulge } of chunk) {
        const far = Math.max(Math.hypot(...center.map((v, i) => v - eye[i])) - radius, 0.05);
        assert.ok(level === 12 || level >= Math.ceil(Math.sqrt(bulge * pixels / TOLERANCE / far)), `${name}: level ${level} is too low`);
      }
    }
  }
  assert.ok(split > 0, `${name}: never split`);
}

for (const level of [2, 3, 12]) {
  const [[points], indices] = patch(level);
  assert.equal(indices.length / 3, level * level);
  assert.equal(points.length / 3, (level + 1) * (level + 2) / 2);
  let area = 0;
  for (let i = 0; i < indices.length; i += 3) {
    const [a, b, c] = [0, 1, 2].map((k) => points.subarray(indices[i + k] * 3, indices[i + k] * 3 + 2));
    const one = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    assert.equal(one, 1);
    area += one;
  }
  assert.equal(area, level * level);
}

const [dense, order] = sphere(200, 100), versions = coarser(dense, order);
for (const [i, { order: fewer }] of versions.entries()) {
  assert.ok(fewer.length > 0 && fewer.length < (versions[i - 1]?.order ?? order).length);
  assert.ok(fewer.every((v) => v < dense[0].length / 3));
}
console.log('detail ok');
