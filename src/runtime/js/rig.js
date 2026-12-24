// Fits the canonical skeleton to any rigged humanoid, and converts poses between the two.
// A line-for-line port of rig.cpp. Keep the operation order in sync.
import {
  add, clamp, cross, dot, len, lerp, mad, minv, mmul, mpos, mrigid, mrot, mtrs, mul, norm, qarc, qbasis, qconj, qmul, qrot, qrotInv, sub,
} from '../../gp/math.js';

/** Canonical bone names, in body order. */
export const BONES = [
  'pelvis', 'abdomen', 'chest', 'head',
  'upper_arm_l', 'forearm_l', 'hand_l', 'upper_arm_r', 'forearm_r', 'hand_r',
  'thigh_l', 'shin_l', 'foot_l', 'thigh_r', 'shin_r', 'foot_r'];
const NUM_BONES = BONES.length;
const [PELVIS, ABDOMEN, CHEST, HEAD, UPPER_ARM_L, FOREARM_L, HAND_L, UPPER_ARM_R, FOREARM_R, HAND_R,
  THIGH_L, SHIN_L, FOOT_L, THIGH_R, SHIN_R, FOOT_R] = BONES.keys();

const PARENT = [-1, PELVIS, ABDOMEN, CHEST, CHEST, UPPER_ARM_L, FOREARM_L, CHEST, UPPER_ARM_R, FOREARM_R,
  PELVIS, THIGH_L, SHIN_L, PELVIS, THIGH_R, SHIN_R];
const NEXT = [ABDOMEN, CHEST, HEAD, -1, FOREARM_L, HAND_L, -1, FOREARM_R, HAND_R, -1,
  SHIN_L, FOOT_L, -1, SHIN_R, FOOT_R, -1];
const LIMB = [UPPER_ARM_L, UPPER_ARM_R, THIGH_L, THIGH_R];  // first of three consecutive bones

const fail = (what) => { throw new Error(`rig: ${what}`); };

// ---------------------------------------------------------------- names

const NOISE = new Set(['def', 'org', 'armature', 'cc', 'base', 'j', 'bip', 'biped', 'valve', 'mixamorig', 'mixamo', 'rig',
  'quick', 'character', 'char', 'skeleton', 'skel', 'joint', 'jnt', 'jt', 'bone', 'bn', 'bnd', 'bind',
  'bend', 'b', 'c', 'm', 'sk']);

const SEPARATOR = 0, DIGIT = 1, UPPER = 2, LOWER = 3;
const kindOf = (c) => (c >= '0' && c <= '9' ? DIGIT : c >= 'A' && c <= 'Z' ? UPPER : c >= 'a' && c <= 'z' ? LOWER : SEPARATOR);

// Lower case words and numbers: "Bip01 L UpperArm" -> bip 01 l upper arm. Drops namespaces.
function split(s) {
  const out = [];
  let prev = SEPARATOR;
  for (let i = Math.max(s.lastIndexOf(':'), s.lastIndexOf('|')) + 1; i < s.length; i++) {
    const kind = kindOf(s[i]), next = i + 1 < s.length ? kindOf(s[i + 1]) : SEPARATOR;
    if (kind !== SEPARATOR) {
      if (prev === SEPARATOR || (kind === DIGIT) !== (prev === DIGIT) || (kind === UPPER && (prev === LOWER || next === LOWER))) out.push('');
      out[out.length - 1] += s[i].toLowerCase();
    }
    prev = kind;
  }
  return out;
}

// side: 0 centre, 1 left, 2 right
// key:  "mixamorig:LeftUpLeg" -> "upleg", "spine_01" -> "spine1"
// base: key without a trailing number, as in "Hips_07"; empty if it has none
function parseName(s) {
  const name = { side: 0, key: '', base: '' };
  let last = '', noise = false;  // was the previous word noise? Then a number belongs to it.
  for (let t of split(s)) {
    if (kindOf(t[0]) === DIGIT) {
      if (noise) continue;
      let zeros = 0;
      while (zeros + 1 < t.length && t[zeros] === '0') zeros++;
      last = t.slice(zeros);
      name.key += last;
      continue;
    }
    if (!name.side) {
      if (t === 'l' || t === 'lt' || t === 'left') { name.side = 1; continue; }
      if (t === 'r' || t === 'rt' || t === 'right') { name.side = 2; continue; }
      if (t.startsWith('left')) { name.side = 1; t = t.slice(4); }
      else if (t.startsWith('right')) { name.side = 2; t = t.slice(5); }
    }
    noise = NOISE.has(t);
    if (noise) continue;
    last = '';
    name.key += t;
  }
  if (last && name.key.length > last.length) name.base = name.key.slice(0, name.key.length - last.length);
  return name;
}

// ---------------------------------------------------------------- finding the bones

const MANY = 2 ** 30;
const AXES = [[0, 1, 0], [0, 0, 1], [1, 0, 0], [0, -1, 0], [0, 0, -1], [-1, 0, 0]];

class Matcher {
  constructor(g, map) {
    const n = g.nodes.length;
    this.g = g; this.map = map; this.n = n;
    this.first = new Array(n).fill(0); this.last = new Array(n).fill(0);  // preorder interval of each subtree
    this.skinned = new Array(n).fill(g.joints.length === 0);  // joints and their ancestors, or everything when there is no skin
    const stack = [];
    let time = 0;
    for (let i = n - 1; i >= 0; i--) if (g.nodes[i].parent < 0) stack.push(i);
    while (stack.length) {
      const i = stack.pop();
      if (i < 0) { this.last[~i] = time; continue; }  // leaving the node
      this.first[i] = time++;
      stack.push(~i);
      const { children } = g.nodes[i];
      for (let c = children.length - 1; c >= 0; c--) stack.push(children[c]);
    }
    for (const j of g.joints) for (let i = j; i >= 0 && !this.skinned[i]; i = this.parent(i)) this.skinned[i] = true;
    this.names = g.nodes.map((node) => parseName(node.name));

    this.cand = []; this.forced = []; this.found = [];
    for (let b = 0; b < NUM_BONES; b++) {
      const cand = [];
      this.cand.push(cand); this.forced.push(-1); this.found.push(-1);
      if (map.nodes.has(BONES[b])) {
        const wanted = map.nodes.get(BONES[b]);
        this.forced[b] = g.nodes.findIndex((node) => node.name === wanted);
        if (this.forced[b] < 0) fail(`RIGMAP "nodes" maps ${BONES[b]} to "${wanted}", but the model has no such node`);
        cand.push({ node: this.forced[b], cost: 0 });
        continue;
      }
      const side = b < UPPER_ARM_L ? 0 : (b >= UPPER_ARM_R && b <= HAND_R) || b >= THIGH_R ? 2 : 1;
      const aliases = map.skel.bones[b].aliases.map((a) => parseName(a).key);
      for (let i = 0; i < n && cand.length < 256; i++) {
        const name = this.names[i];
        if (name.side !== side || !name.key) continue;
        let best = MANY;
        aliases.forEach((alias, a) => {
          const exact = name.key === alias;
          if (exact || name.base === alias) best = Math.min(best, a + (exact ? 0 : 30) + (this.skinned[i] ? 0 : 100));
        });
        if (best < MANY) cand.push({ node: i, cost: best });
      }
    }
  }

  parent(i) { return this.g.nodes[i].parent; }
  pos(i) { return mpos(this.g.nodes[i].world); }
  under(top, i) { return this.first[top] <= this.first[i] && this.first[i] < this.last[top]; }  // or the same node
  below(top, i) { return top !== i && this.under(top, i); }
  common(a, b) {  // lowest common ancestor, or -1
    if (b < 0) return -1;
    while (a >= 0 && !this.under(a, b)) a = this.parent(a);
    return a;
  }
  branch(top, i) {  // the child of top that leads to i
    while (this.parent(i) !== top) i = this.parent(i);
    return i;
  }

  // The best upper / lower / end triple by name that is also a chain in the hierarchy.
  limbByName(b) {
    const { cand, found } = this;
    let best = MANY;
    for (const mid of cand[b + 1]) {
      let top = { node: -1, cost: 0 }, end = { node: -1, cost: 1000 };
      for (const c of cand[b]) if (this.below(c.node, mid.node) && (top.node < 0 || c.cost < top.cost)) top = c;
      for (const c of cand[b + 2]) if (this.below(mid.node, c.node) && c.cost < end.cost) end = c;
      const cost = top.cost + mid.cost + end.cost;
      if (top.node < 0 || cost >= best) continue;
      best = cost;
      found[b] = top.node; found[b + 1] = mid.node; found[b + 2] = end.node;
    }
    return best < MANY;
  }

  // Picks the joints of a limb out of a path of nodes: the triple whose two long
  // segments best match the reference proportions. The end may be missing.
  fitLimb(top, leaf, b, size) {
    const path = [];
    for (let i = leaf; i !== top; i = this.parent(i)) path.push(i);
    path.reverse();
    if (path.length > 64) return null;
    const ref = this.map.skel.bones, k = size / this.map.skel.height;
    let best = 1e300, out = null;
    const upper = len(sub(ref[b].tip, ref[b].pos)) * k, lower = len(sub(ref[b + 1].tip, ref[b + 1].pos)) * k;
    for (let i = 0; i < path.length; i++)
      for (let j = i + 1; j < path.length; j++) {
        let d = len(sub(this.pos(path[j]), this.pos(path[i]))) - upper;
        const e1 = d < 0 ? -d : d;
        for (let e = j + 1; e <= path.length; e++) {
          let e2 = 0.07 * size;  // no end
          if (e < path.length) { d = len(sub(this.pos(path[e]), this.pos(path[j]))) - lower; e2 = d < 0 ? -d : d; }
          if (e1 + e2 >= best) continue;
          best = e1 + e2;
          out = [path[i], path[j], e < path.length ? path[e] : -1];
        }
      }
    return out;
  }

  // Finds the limbs from the shape of the hierarchy alone, for one guess of the up axis.
  // score: how upright the result is, 2 for a perfect stance, 0 for no result.
  limbsByShape(use, up) {
    const none = { score: 0, limbs: null }, pos = (i) => this.pos(i), height = (i) => dot(pos(i), up);
    const leaves = [];
    let low = 1e300, high = -1e300;
    for (let i = 0; i < this.n; i++) {
      if (!use[i]) continue;
      const h = height(i);
      if (h < low) low = h;
      if (h > high) high = h;
      if (!this.g.nodes[i].children.some((c) => use[c])) leaves.push(i);
    }
    const size = high - low;
    if (!(size > 1e-9) || leaves.length > 4096) return none;  // no character, and slow to search

    // legs: the lowest leaf, and the next one that is not on the same leg
    let a = leaves[0], b = -1, hips = -1;
    for (const i of leaves) if (height(i) < height(a)) a = i;
    for (const i of leaves) {
      if (b >= 0 && height(i) >= height(b)) continue;
      const j = this.common(i, a);
      if (j < 0 || i === a || height(j) < height(a) + 0.25 * size) continue;
      b = i; hips = j;
    }
    if (b < 0) return none;
    let legL = this.fitLimb(hips, a, THIGH_L, size), legR = this.fitLimb(hips, b, THIGH_R, size);
    if (!legL || !legR) return none;

    // arms: the widest leaves
    let side = sub(pos(legL[0]), pos(legR[0]));
    side = norm(mad(side, up, -dot(side, up)));
    const legA = this.branch(hips, a), legB = this.branch(hips, b);
    let c = -1, d = -1;
    for (const i of leaves) {
      if (this.under(legA, i) || this.under(legB, i)) continue;
      if (c < 0 || dot(pos(i), side) > dot(pos(c), side)) c = i;
      if (d < 0 || dot(pos(i), side) < dot(pos(d), side)) d = i;
    }
    if (c < 0 || c === d) return none;
    const chest = this.common(c, d);
    if (chest < 0) return none;
    let armL = this.fitLimb(chest, c, UPPER_ARM_L, size), armR = this.fitLimb(chest, d, UPPER_ARM_R, size);
    if (!armL || !armR) return none;

    // which side is left: feet point forward, else the glTF (+Z) or Blender (-Y) convention
    let forward = [0, 0, 0];
    if (legL[2] >= 0) forward = add(forward, sub(pos(a), pos(legL[2])));
    if (legR[2] >= 0) forward = add(forward, sub(pos(b), pos(legR[2])));
    forward = mad(forward, up, -dot(forward, up));
    if (len(forward) < 0.04 * size) forward = up[2] !== 0 ? [0, -1, 0] : [0, 0, 1];
    if (dot(side, cross(up, forward)) < 0) { [armL, armR] = [armR, armL]; [legL, legR] = [legR, legL]; }

    const hip = add(pos(legL[0]), pos(legR[0])), shoulder = add(pos(armL[0]), pos(armR[0]));
    const legs = Math.min(dot(norm(sub(pos(legL[0]), pos(legL[1]))), up), dot(norm(sub(pos(legR[0]), pos(legR[1]))), up));
    const trunk = dot(norm(sub(shoulder, hip)), up);
    return legs > 0.7 && trunk > 0.7 ? { score: legs + trunk, limbs: [armL, armR, legL, legR] } : none;
  }

  completeLimbs(named) {
    const { found, forced } = this;
    let best = { score: 0, limbs: null };
    for (let pass = 0; pass < 2 && best.score === 0; pass++) {  // the first skin may be just the eyes: then use all nodes
      const use = pass ? new Array(this.n).fill(true) : this.skinned;
      for (const up of AXES) {
        if (best.score > 1.6) break;  // glTF is +Y up, so an earlier axis wins if it looks right
        const trial = this.limbsByShape(use, up);
        if (trial.score > best.score) best = trial;
      }
    }
    if (best.score === 0) return;
    // the bones that are known by name decide which side is left
    let swap = false;
    for (let l = 0; l < 4; l++)
      for (let i = 0; i < 3; i++) if (found[LIMB[l] + i] >= 0 && found[LIMB[l] + i] === best.limbs[l ^ 1][i]) swap = true;
    for (let l = 0; l < 4; l++)
      for (let i = 0; i < 3; i++) {
        const b = LIMB[l] + i;
        if (!named[l]) found[b] = forced[b] >= 0 ? forced[b] : best.limbs[swap ? l ^ 1 : l][i];
      }
  }

  onLimb(i) { return LIMB.some((b) => this.under(this.found[b], i)); }

  findTrunk() {
    const { cand, forced, found, n } = this, pos = (i) => this.pos(i);
    let chest = this.common(found[UPPER_ARM_L], found[UPPER_ARM_R]);
    const hips = this.common(found[THIGH_L], found[THIGH_R]);
    const hip = mul(add(pos(found[THIGH_L]), pos(found[THIGH_R])), 0.5);

    let head = forced[HEAD], best = MANY;
    let skull = false;  // matched the head itself, not the neck
    if (head < 0)
      for (const c of cand[HEAD])
        if (c.cost < best && !this.onLimb(c.node)) { head = c.node; best = c.cost; skull = this.isSkull(head); }
    if (head < 0 && chest >= 0) {  // the highest thing above the chest that is not an arm
      const up = norm(sub(mul(add(pos(found[UPPER_ARM_L]), pos(found[UPPER_ARM_R])), 0.5), hip));
      const armL = this.branch(chest, found[UPPER_ARM_L]), armR = this.branch(chest, found[UPPER_ARM_R]);
      let top = -1;
      for (let i = 0; i < n; i++)
        if (this.skinned[i] && this.below(chest, i) && !this.under(armL, i) && !this.under(armR, i) && !this.onLimb(i) && (top < 0 || dot(pos(i), up) > dot(pos(top), up))) top = i;
      if (top >= 0) head = this.branch(chest, top);
    }
    if (head < 0) { found[PELVIS] = hips; found[CHEST] = chest; return; }  // reports just the head
    found[HEAD] = head;

    // The pelvis is an ancestor of everything, but close to the hip joints: a "root" node may lie on the floor.
    const reach = len(sub(pos(found[THIGH_L]), pos(found[SHIN_L])));
    const near = (i) => i >= 0 && len(sub(pos(i), hip)) < reach;
    const named = (below) => {
      let node = -1, cost = MANY;
      for (const c of cand[PELVIS]) if (below >= 0 && c.cost < cost && this.under(c.node, below) && near(c.node)) { node = c.node; cost = c.cost; }
      return node;
    };
    const all = this.common(this.common(hips, chest), head);
    let pelvis = forced[PELVIS];
    if (pelvis < 0) pelvis = named(all);
    if (pelvis < 0 && near(all)) pelvis = all;
    if (pelvis < 0) pelvis = named(hips);
    if (pelvis < 0) pelvis = near(hips) ? hips : all;
    if (pelvis < 0) return;
    found[PELVIS] = pelvis;

    // The chest is where the arms join, unless that is the neck (3ds Max Biped).
    if (forced[CHEST] >= 0) chest = forced[CHEST];
    else if (chest < 0 || this.under(chest, pelvis) || this.under(head, chest)) {
      chest = this.parent(head);
      if (chest < 0 || this.under(chest, pelvis)) return;
    }
    found[CHEST] = chest;
    if (skull && this.below(chest, head)) found[HEAD] = this.branch(chest, head);  // an unnamed neck

    found[ABDOMEN] = forced[ABDOMEN];
    if (forced[ABDOMEN] < 0 && this.under(pelvis, chest)) {
      best = MANY;
      for (let i = this.parent(chest); i >= 0 && this.below(pelvis, i); i = this.parent(i)) {
        const cost = cand[ABDOMEN].find((c) => c.node === i)?.cost ?? 2 ** 29;
        if (cost <= best) { found[ABDOMEN] = i; best = cost; }
      }
    }
  }

  isSkull(i) { return this.names[i].key === 'head' || this.names[i].base === 'head'; }

  run() {
    const { cand, forced, found, g } = this;
    const named = LIMB.map((l) => {
      const ok = this.limbByName(l);
      if (!ok) for (let i = 0; i < 3; i++) found[l + i] = forced[l + i];
      return ok;
    });
    if (!named.every(Boolean)) this.completeLimbs(named);
    if (LIMB.every((b) => found[b] >= 0 && found[b + 1] >= 0)) this.findTrunk();
    else for (const b of [PELVIS, CHEST, HEAD]) found[b] = cand[b].length ? cand[b][0].node : -1;  // for the message

    const optional = [ABDOMEN, HAND_L, HAND_R, FOOT_L, FOOT_R];
    const missing = BONES.filter((_, b) => found[b] < 0 && !optional.includes(b));
    if (missing.length)
      fail(`could not find ${missing.join(', ')}. Name the nodes in RIGMAP, like "nodes": {"${missing[0]}": "<node name>"}`);
    for (let b = 0; b < NUM_BONES; b++) {
      if (found[b] < 0) continue;
      for (let o = 0; o < b; o++)
        if (found[o] === found[b]) fail(`${BONES[o]} and ${BONES[b]} are the same node "${g.nodes[found[b]].name}"; correct it in RIGMAP "nodes"`);
      const limb = b >= UPPER_ARM_L && PARENT[b] >= UPPER_ARM_L;
      if (limb && !this.under(found[PARENT[b]], found[b])) fail(`${BONES[b]} is not below ${BONES[PARENT[b]]}; correct it in RIGMAP "nodes"`);
    }
  }
}

// ---------------------------------------------------------------- geometry

function snap(v) {  // to the nearest axis if that is within 15 degrees, else null
  for (let i = 0; i < 3; i++) {
    const s = v[i] < 0 ? -1 : 1;
    if (v[i] * s < 0.9659258262890683) continue;
    return [i === 0 ? s : 0, i === 1 ? s : 0, i === 2 ? s : 0];
  }
  return null;
}

const refLength = (b) => len(sub(b.tip, b.pos));
const within = (v, lo, hi) => v >= lo && v <= hi;

// ---------------------------------------------------------------- RigMap

/** Parses RIGMAP.JSON (text or an already parsed object) into { skel, nodes }. */
export function parseRigMap(source) {
  const doc = typeof source === 'string' ? JSON.parse(source) : source;
  const number = (v) => (Number.isFinite(v) ? v : fail('RIGMAP: expected a number'));
  const string = (v) => (typeof v === 'string' ? v : fail('RIGMAP: expected a string'));
  const array = (v) => (Array.isArray(v) ? v : fail('RIGMAP: expected an array'));
  const vec = (v) => (array(v).length === 3 ? v.map(number) : fail('RIGMAP: expected three numbers'));
  if (doc?.format !== 'openphoria.rigmap' || doc.version !== 1) fail('not a version 1 RIGMAP');
  const height = number(doc.height), mass = number(doc.mass);
  if (!(height > 0 && mass > 0)) fail('RIGMAP: height and mass must be positive');
  const nodes = new Map();
  if (doc.nodes !== undefined) {
    if (doc.nodes === null || typeof doc.nodes !== 'object' || Array.isArray(doc.nodes)) fail('RIGMAP: "nodes" must be an object');
    for (const [bone, node] of Object.entries(doc.nodes)) {
      if (!BONES.includes(bone)) fail(`RIGMAP "nodes": unknown bone "${bone}"`);
      nodes.set(bone, string(node));
    }
  }
  const bones = new Array(NUM_BONES).fill(null);
  for (const j of array(doc.bones)) {
    const name = string(j?.name), b = BONES.indexOf(name);
    if (b < 0 || bones[b]) fail(`RIGMAP: unknown or repeated bone "${name}"`);
    if (j.parent !== (PARENT[b] < 0 ? null : BONES[PARENT[b]])) fail(`RIGMAP: wrong parent for ${name}`);
    const d = bones[b] = {
      name, parent: PARENT[b], pos: vec(j.position), tip: vec(j.tip), radius: number(j.radius), mass: number(j.mass),
      min: vec(j.min), max: vec(j.max), rest: vec(j.rest), stiffness: number(j.stiffness), torque: number(j.torque),
      aliases: array(j.aliases).map(string),
    };
    if (!(refLength(d) > 1e-6 && d.radius > 0 && d.mass > 0)) fail(`RIGMAP: ${name} needs a length, radius and mass`);
  }
  for (let b = 0; b < NUM_BONES; b++) {
    if (!bones[b]) fail(`RIGMAP: missing bone ${BONES[b]}`);
    if (PARENT[b] >= 0 && !(len(sub(bones[b].pos, bones[PARENT[b]].pos)) > 1e-6)) fail(`RIGMAP: ${BONES[b]} coincides with its parent`);
  }
  return { skel: { bones, height, mass }, nodes };
}

// ---------------------------------------------------------------- Rig

const copyBone = (b) => ({ ...b, pos: [...b.pos], tip: [...b.tip], min: [...b.min], max: [...b.max], rest: [...b.rest], aliases: [...b.aliases] });

export class Rig {
  /**
   * skel:   proportions of this character in the reference pose, metres
   * nodeOf: per body, -1 when the rig has no such bone and it was synthesised
   * bodyOf: per node, the body that carries it, -1 for nodes above the pelvis
   * align, restPivot: body rotations and joint positions of the model's own rest pose, in canonical axes and metres
   */
  constructor(map) {
    this.skel = { bones: map.skel.bones.map(copyBone), height: map.skel.height, mass: map.skel.mass };
    this.nodeOf = new Array(NUM_BONES).fill(-1);
    this.bodyOf = [];
    this.align = this.skel.bones.map(() => [0, 0, 0, 1]);
    this.restPivot = this.skel.bones.map((b) => [...b.pos]);
    this.toModel = mtrs([0, 0, 0], [0, 0, 0, 1], [1, 1, 1]);  // canonical metres <-> model units and axes
    this.fromModel = minv(this.toModel);
    this.rest = [];    // node world matrices in the rest pose
    this.offset = [];  // per carried node: its rest matrix relative to its body
  }

  /** No model: just the default skeleton. */
  static fromMap(map) { return new Rig(map); }

  /** Throws, naming the bones it could not find. */
  static fromGlb(glb, map) {
    const r = new Rig(map);
    r.#build(glb, map);
    return r;
  }

  #build(g, map) {
    const match = new Matcher(g, map);
    match.run();
    const n = g.nodes.length, nodeOf = this.nodeOf = match.found, { align } = this;
    const bodyOf = this.bodyOf = new Array(n).fill(-1);
    const order = new Array(n);
    for (let i = 0; i < n; i++) order[match.first[i]] = i;
    for (const i of order) {
      if (g.nodes[i].parent >= 0) bodyOf[i] = bodyOf[g.nodes[i].parent];
      const b = nodeOf.indexOf(i);
      if (b >= 0) bodyOf[i] = b;
    }

    // Canonical axes: up along the spine, left across the hips and shoulders.
    const at = (b) => mpos(g.nodes[nodeOf[b]].world);
    let up = norm(sub(at(HEAD), at(PELVIS)));
    const axis = snap(up);
    if (axis) up = axis;
    let left = add(sub(at(THIGH_L), at(THIGH_R)), sub(at(UPPER_ARM_L), at(UPPER_ARM_R)));
    left = norm(mad(left, up, -dot(left, up)));
    if (axis) left = snap(left) ?? left;
    if (dot(up, up) < 0.5 || dot(left, left) < 0.5) fail('the skeleton has no height or width');
    const axes = qbasis(left, up, cross(left, up));

    // Rest positions in canonical axes but still in model units, for all 16 bodies.
    const ref = map.skel.bones;
    const p = nodeOf.map((node, b) => (node >= 0 ? qrotInv(axes, at(b)) : [0, 0, 0]));
    if (nodeOf[ABDOMEN] < 0)
      p[ABDOMEN] = lerp(p[PELVIS], p[CHEST], len(sub(ref[ABDOMEN].pos, ref[PELVIS].pos)) / len(sub(ref[CHEST].pos, ref[PELVIS].pos)));
    let size = len(sub(p[HEAD], p[PELVIS])), refSize = len(sub(ref[HEAD].pos, ref[PELVIS].pos));
    for (const b of LIMB) {
      const d = sub(p[b + 1], p[b]);
      const upper = len(d);
      if (!(upper > 0.01 * size)) fail(`${BONES[b]} has no length`);
      align[b] = qarc(norm(sub(ref[b].tip, ref[b].pos)), norm(d));
      if (nodeOf[b + 2] < 0)  // the limb is straight
        p[b + 2] = mad(p[b + 1], qrot(align[b], sub(ref[b + 1].tip, ref[b + 1].pos)), upper / refLength(ref[b]));
      if (!(len(sub(p[b + 2], p[b + 1])) > 0.01 * size)) fail(`${BONES[b + 1]} has no length`);
    }
    for (const b of [THIGH_L, SHIN_L, THIGH_R, SHIN_R]) {
      size += len(sub(p[b + 1], p[b])) * 0.5;
      refSize += len(sub(ref[b + 1].pos, ref[b].pos)) * 0.5;
    }
    const k = size / refSize;  // model units per reference metre

    // Tips and rest directions. Torso and head keep the identity, limbs follow their child.
    const length = ref.map((b) => refLength(b) * k);
    for (const l of LIMB) {
      const d = sub(p[l + 2], p[l + 1]);
      length[l] = len(sub(p[l + 1], p[l]));
      length[l + 1] = len(d);
      align[l + 1] = nodeOf[l + 2] < 0 ? align[l] : qarc(norm(sub(ref[l + 1].tip, ref[l + 1].pos)), norm(d));
    }
    let skull = 0, top = 0;  // heights above the neck
    let hasSkull = false;
    const hand = [[0, 0, 0], [0, 0, 0]], toe = [[0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < n; i++) {
      const b = bodyOf[i];
      if (b < 0 || i === nodeOf[b] || !match.skinned[i]) continue;
      const d = sub(qrotInv(axes, mpos(g.nodes[i].world)), p[b]);
      if (b === HEAD) {
        if (d[1] > top) top = d[1];
        if (!hasSkull && match.isSkull(i)) { hasSkull = true; skull = d[1]; }
      } else if (b === HAND_L || b === HAND_R) {
        const s = b === HAND_R ? 1 : 0;
        if (len(d) > len(hand[s])) hand[s] = d;  // the middle finger
      } else if (b === FOOT_L || b === FOOT_R) {
        const s = b === FOOT_R ? 1 : 0;
        d[1] = 0;
        if (len(d) > len(toe[s])) toe[s] = d;
      }
    }
    if (hasSkull) length[HEAD] = skull + (top - skull > 0.1 * k ? Math.min(top - skull, 0.6 * k) : length[HEAD] * 0.65);
    else if (top > 0.7 * length[HEAD]) length[HEAD] = Math.min(top, 0.8 * k);
    for (let s = 0; s < 2; s++) {
      let b = s ? HAND_R : HAND_L;
      align[b] = align[b - 1];
      if (len(hand[s]) > 0.5 * length[b]) {
        align[b] = qarc(norm(sub(ref[b].tip, ref[b].pos)), norm(hand[s]));
        length[b] = Math.min(len(hand[s]), 1.6 * length[b]);
      }
      b = s ? FOOT_R : FOOT_L;
      const flat = sub(ref[b].tip, ref[b].pos);
      flat[1] = 0;
      length[b] = len(flat) * k;
      if (len(toe[s]) > 0.3 * length[b] && dot(toe[s], flat) > 0) {
        align[b] = qarc(norm(flat), norm(toe[s]));
        length[b] = clamp(len(toe[s]), 0.8 * length[b], 1.5 * length[b]);
      }
    }

    // Put the bones in the reference pose, then the soles on the ground.
    const pos = [[0, 0, 0]], tip = [];
    for (let b = 1; b < NUM_BONES; b++) {
      const { parent } = ref[b];
      pos[b] = add(pos[parent], qrotInv(align[parent], sub(p[b], p[parent])));
    }
    const refAnkle = ref[FOOT_L].pos[1] * k;
    let ankle = Math.min(p[FOOT_L][1], p[FOOT_R][1]);
    if (!within(ankle, 0.5 * refAnkle, 2 * refAnkle)) ankle = refAnkle;
    const lift = ankle - Math.min(pos[FOOT_L][1], pos[FOOT_R][1]);
    for (const v of pos) v[1] += lift;

    // Sizes: half by the bone's own proportion, half by the body's.
    const width = (l, r) => len(sub(p[l], p[r])) / len(sub(ref[l].pos, ref[r].pos));
    const hips = width(THIGH_L, THIGH_R), shoulders = width(UPPER_ARM_L, UPPER_ARM_R), radius = [];
    for (let b = 0; b < NUM_BONES; b++) {
      const dir = sub(ref[b].tip, ref[b].pos);
      const own = b === PELVIS ? hips : b === ABDOMEN || b === CHEST ? shoulders : length[b] / refLength(ref[b]);
      radius[b] = ref[b].radius * 0.5 * (clamp(own, 0.6 * k, 1.6 * k) + k);
      if (b === HEAD) radius[b] = ref[b].radius * clamp(own, 0.6 * k, 2.5 * k);
      if (b === FOOT_L || b === FOOT_R) {
        radius[b] = ref[b].radius * k;
        dir[1] = 0;
        tip[b] = mad(pos[b], norm(dir), length[b]);
        tip[b][1] = radius[b];
      } else if (NEXT[b] >= 0) {
        const d = sub(pos[NEXT[b]], pos[b]);
        const part = refLength(ref[b]) / len(sub(ref[NEXT[b]].pos, ref[b].pos));
        tip[b] = len(d) * part > 0.3 * length[b] ? mad(pos[b], d, part) : mad(pos[b], norm(dir), 0.3 * length[b]);
      } else tip[b] = mad(pos[b], norm(dir), length[b]);
    }

    // To metres.
    const height = tip[HEAD][1];
    const scale = within(height, 0.5, 3) ? 1 : map.skel.height / height;
    const { skel } = this;
    skel.height = height * scale;
    const tall = skel.height / map.skel.height;
    skel.mass = clamp(map.skel.mass * tall * tall * tall, 20, 200);
    const strength = skel.mass / map.skel.mass * tall;
    let check = strength;
    for (let b = 0; b < NUM_BONES; b++) {
      const d = skel.bones[b];
      d.pos = mul(pos[b], scale);
      d.tip = mul(tip[b], scale);
      d.radius = radius[b] * scale;
      d.stiffness = ref[b].stiffness * strength;
      d.torque = ref[b].torque * strength;
      this.restPivot[b] = mul(p[b], scale);
      check += dot(d.pos, d.tip) + d.radius + align[b][3];
    }
    if (!Number.isFinite(check)) fail('degenerate skeleton');

    this.toModel = mtrs([0, 0, 0], axes, [1 / scale, 1 / scale, 1 / scale]);
    this.fromModel = minv(this.toModel);
    const fromBody = align.map((q, b) => mmul(minv(mrigid(q, this.restPivot[b])), this.fromModel));
    this.rest = g.nodes.map((node) => node.world.slice());
    this.offset = this.rest.map((m, i) => (bodyOf[i] < 0 ? null : mmul(fromBody[bodyOf[i]], m)));
    for (const node of nodeOf) {
      if (node < 0) continue;
      const m = this.offset[node];
      const volume = dot(norm(m.slice(0, 3)), cross(norm(m.slice(4, 7)), norm(m.slice(8, 11))));
      if (volume < 1e-6 && volume > -1e-6) fail(`node "${g.nodes[node].name}" is scaled to nothing`);
    }
  }

  /**
   * Fills nodeWorld[i] with the world matrix (16 numbers) of every node, in the model's own units and axes.
   * pivot[b] is the world position of the joint at the bone's head (not the centre of mass), rot[b] a quaternion.
   */
  toNodes(pivot, rot, nodeWorld = []) {
    const body = pivot.map((p, b) => mmul(this.toModel, mrigid(rot[b], p)));
    for (let i = 0; i < this.rest.length; i++) nodeWorld[i] = this.bodyOf[i] < 0 ? this.rest[i].slice() : mmul(body[this.bodyOf[i]], this.offset[i]);
    return nodeWorld;
  }

  /** Inverse of toNodes, for animation -> ragdoll. Fills and returns { pivot, rot }. */
  fromNodes(nodeWorld, pivot = [], rot = []) {
    const { align, restPivot } = this;
    for (let b = 0; b < NUM_BONES; b++) {
      const node = this.nodeOf[b], { parent } = this.skel.bones[b];
      if (node >= 0) {
        const body = mmul(mmul(this.fromModel, nodeWorld[node]), minv(this.offset[node]));
        pivot[b] = mpos(body);
        rot[b] = mrot(body);
      } else if (parent < 0) {
        pivot[b] = [...restPivot[b]];
        rot[b] = [...align[b]];
      } else {  // synthesised: rigid with its parent
        const turn = qmul(rot[parent], qconj(align[parent]));
        pivot[b] = add(pivot[parent], qrot(turn, sub(restPivot[b], restPivot[parent])));
        rot[b] = qmul(turn, align[b]);
      }
    }
    return { pivot, rot };
  }
}
