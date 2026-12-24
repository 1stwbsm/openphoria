// An active ragdoll: a Rig simulated in a World and driven by the networks of a Model.
// Keep in step with ragdoll.cpp: same operations in the same order.
import { PI, acosd, add, clamp, cross, dot, len, lerp, mad, mul, norm, qarc, qconj, qexp, qlog, qmul, qnorm, qrot, qrotInv, qyaw, sincos, sub } from '../../gp/math.js';
import { BONES } from './rig.js';
import { Joint, World } from './world.js';

const [
  PELVIS, ABDOMEN, CHEST, HEAD,
  UPPER_ARM_L, FOREARM_L, HAND_L, UPPER_ARM_R, FOREARM_R, HAND_R,
  THIGH_L, SHIN_L, FOOT_L, THIGH_R, SHIN_R, FOOT_R,
] = BONES.keys();
const NUM_BONES = BONES.length;

export const NUM_DOFS = 29;               // joint axes the policy drives
export const NUM_ACTIONS = NUM_DOFS + 3;  // plus muscle tone of torso, arms, legs
export const NUM_OBS = 138;
const DOF_BONE = [
  ABDOMEN, ABDOMEN, ABDOMEN, CHEST, CHEST, CHEST, HEAD, HEAD, HEAD,
  UPPER_ARM_L, UPPER_ARM_L, UPPER_ARM_L, FOREARM_L, UPPER_ARM_R, UPPER_ARM_R, UPPER_ARM_R, FOREARM_R,
  THIGH_L, THIGH_L, THIGH_L, SHIN_L, FOOT_L, FOOT_L, THIGH_R, THIGH_R, THIGH_R, SHIN_R, FOOT_R, FOOT_R];
const DOF_AXIS = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 2, 0, 1, 2, 0, 0, 2];

const DT = 1.0 / 60;

const isArm = (b) => b >= UPPER_ARM_L && b <= HAND_R;
const group = (b) => (b <= HEAD ? 0 : b <= HAND_R ? 1 : 2);

// The capsules that meet other bodies are this much thicker than the bones, for clothes and armour.
const COVER = { [PELVIS]: 1.25, [ABDOMEN]: 1.0, [CHEST]: 1.08, [HEAD]: 1.1, [HAND_L]: 1.1, [HAND_R]: 1.1, [FOOT_L]: 2.2, [FOOT_R]: 2.2 };
const cover = (b) => COVER[b] ?? 1.18;

const vectors = () => BONES.map(() => [0, 0, 0]);
// Splits flat matrices, 16 numbers per node
const matrices = (flat, count) => Array.from({ length: count }, (_, i) => Array.from(flat.subarray ? flat.subarray(i * 16, i * 16 + 16) : flat.slice(i * 16, i * 16 + 16)));

export class Ragdoll {
  // With `other`, joins the world of that ragdoll: the two collide, and step() of either advances
  // both. Add balls only after the last ragdoll.
  constructor(rig, model = null, other = null) {
    for (const [name, { sizes }] of model ? model.nets : [])
      if (sizes[0] !== NUM_OBS || sizes[sizes.length - 1] !== NUM_ACTIONS)
        throw new Error(`network '${name}' was trained for a different version of the runtime`);
    this.rig = rig;
    this.model = model;             // may be null: joint springs only
    // what the ragdolls in one world share; the counts are without balls
    this._shared = other ? other._shared : { world: new World(), crew: [], bodies: 0, probes: 0, pairs: 0, time: 0, ticks: 0 };
    this.world = this._shared.world;  // the bones come first, balls follow
    if (this.world.count !== this._shared.bodies) throw new Error('add balls after the last ragdoll');
    this._first = this.world.count; this._joint0 = this.world.joints.length;  // where this one's bodies and joints start
    this.strength = 1;              // 0 limp .. 1 full
    this.mode = 'balance';
    this.balls = [];                // { pos, radius, body }
    this.nodeWorld = new Float32Array(rig.bodyOf.length * 16);

    this._mass = 0;
    this._stand = 1; this._headStand = 1.5; this._leg = 1; this._vscale = 1; this._tscale = 1;
    this._com = vectors();          // centre of mass from the pivot, body space
    this._tone = 1; this._calm = 0; this._wait = 0;  // wait: seconds spent down or rising
    this._action = new Float64Array(NUM_ACTIONS);
    this._obs = new Float64Array(NUM_OBS); this._out = new Float64Array(NUM_ACTIONS);
    this._goal = vectors(); this._target = vectors();
    this._hitDir = [0, 0, 0];
    this._guardBone = -1; this._guardArm = 0;  // arm 0 left, 1 right
    this._guardPoint = [0, 0, 0];
    this._guardTime = 0; this._guardWeight = 0;
    this._prevX = new Float64Array(0); this._prevQ = new Float64Array(0);
    this._build();
  }

  _build() {
    const { _first: first, _shared: shared } = this;
    const { world } = this, s = this.rig.skel;
    for (let b = 0; b < NUM_BONES; b++) {
      const d = s.bones[b];
      const tip = sub(d.tip, d.pos);
      const length = len(tip), rad = d.radius, m = d.mass * s.mass;
      const foot = b === FOOT_L || b === FOOT_R;
      const c = this._com[b] = mul(tip, foot ? 0.35 : 0.5);
      let ca, cb, wide = 0;
      if (b === PELVIS || b === CHEST) wide = rad * 0.55;
      if (b === ABDOMEN) wide = rad * 0.35;
      if (wide > 0) { ca = [-wide, 0, 0]; cb = [wide, 0, 0]; }
      else if (b === HEAD) { ca = sub(mul(tip, 0.5), c); cb = sub(mul(tip, 1 - rad / length), c); }
      else if (foot) { const y = tip[1] + rad * cover(b); ca = sub([0, y, -0.25 * length], c); cb = sub([tip[0], y, tip[2] - rad], c); }
      else { const e = rad < length * 0.5 ? rad / length : 0.5; ca = sub(mul(tip, e * 0.5), c); cb = sub(mul(tip, 1 - e), c); }

      // a solid cylinder along the bone; the floor on the thin axis keeps the solver well conditioned
      let perp = m * (3 * rad * rad + length * length) / 12, axial = 0.5 * m * rad * rad;
      if (wide > 0) { axial = m * ((rad + wide) * (rad + wide) + rad * rad) / 4; perp = axial * 0.9; }
      if (axial < perp * 0.4) axial = perp * 0.4;
      const [ux, uy, uz] = norm(tip);
      const e = axial - perp;
      const inertia = [perp + e * ux * ux, e * ux * uy, e * ux * uz, perp + e * uy * uy, e * uy * uz, perp + e * uz * uz];
      world.addBody(add(d.pos, c), m, inertia, ca, cb, rad * cover(b), b === HAND_L || b === HAND_R || foot ? 1.0 : 0.7);
      this._mass += m;

      const probe = (p, r, along = null) => world.probes.push({ body: first + b, p: Float64Array.from(p), r, along: along && Float64Array.from(along) });
      if (foot) {
        const sr = 0.02, z0 = -0.3 * length, z1 = tip[2] - sr, y = -d.pos[1] + sr, hw = 0.24 * length;
        probe(sub([-hw * 0.7, y, z0], c), sr);
        probe(sub([hw * 0.7, y, z0], c), sr);
        probe(sub([tip[0] - hw, y, z1], c), sr);
        probe(sub([tip[0] + hw, y, z1], c), sr);
        probe(sub([0, 0, 0], c), d.pos[1] * 0.5);
      } else {
        const n = wide > 0 || b === HEAD || b === HAND_L || b === HAND_R ? 2 : 3;
        for (let i = 0; i < n; i++) probe(lerp(ca, cb, i / (n - 1.0)), rad, n === 3 && i === 1 ? mul(sub(cb, ca), 0.5) : null);
      }
    }
    for (let b = 1; b < NUM_BONES; b++) {
      const d = s.bones[b], a = d.parent;
      const la = sub(sub(d.pos, s.bones[a].pos), this._com[a]);
      const lb = mul(this._com[b], -1);
      let frame = [0, 0, 0, 1];
      if (isArm(b)) {
        // rotate the frame about Z by the reference angle of the arm, so that the bone lies on -Y
        const sg = b <= HAND_L ? 1 : -1, k = 0.3826834323650898, c = 0.9238795325112867;
        frame = [0, 0, sg * k, c];
      }
      world.joints.push(new Joint(first + a, first + b, la, lb, frame, d.min, d.max));
    }
    // no part passes through another, except where two are joined
    this._pair0 = world.pairs.length;
    for (let a = 0; a < NUM_BONES; a++) for (let b = a + 1; b < NUM_BONES; b++) if (s.bones[b].parent !== a) world.pairs.push({ a: first + a, b: first + b, own: true, on: true, slack: 0 });
    this._pair1 = world.pairs.length;
    for (let o = 0; o < first; o++) for (let b = 0; b < NUM_BONES; b++) world.pairs.push({ a: first + b, b: o, own: false, on: true, slack: 0 });
    shared.bodies = world.count;
    shared.probes = world.probes.length;
    shared.pairs = world.pairs.length;
    shared.crew.push(this);
    world.resetContacts();

    const { pv, rt } = this._restPose();
    this._stand = pv[PELVIS][1];
    this._headStand = add(pv[HEAD], qrot(rt[HEAD], sub(s.bones[HEAD].tip, s.bones[HEAD].pos)))[1];
    this._leg = this._stand;
    this._vscale = Math.sqrt(9.81 * this._leg);
    this._tscale = Math.sqrt(this._leg / 9.81);
    const dist = (a, b) => len(sub(s.bones[a].pos, s.bones[b].pos));
    this._shape = [
      (this._stand / this._headStand - 0.55) * 10,
      ((dist(UPPER_ARM_L, FOREARM_L) + dist(FOREARM_L, HAND_L)) / this._headStand - 0.31) * 10,
      (dist(UPPER_ARM_L, UPPER_ARM_R) / this._headStand - 0.21) * 10,
      (len(sub(s.bones[FOOT_L].tip, s.bones[FOOT_L].pos)) / this._headStand - 0.1) * 10];
    this.reset([0, 0, 0], 0);
    // its own parts may stay as close as they are now; it may overlap with others here, who it has yet to be moved away from
    const others = world.pairs.map((p, i) => (i < this._pair0 || i >= this._pair1 ? p.slack : null));
    world._collidePairs(true);
    others.forEach((slack, i) => { if (slack !== null) world.pairs[i].slack = slack; });
  }

  _restPose() {
    const { _joint0: joint0 } = this;
    const { bones } = this.rig.skel;
    const pv = [[...bones[0].pos]], rt = [[0, 0, 0, 1]];
    for (let b = 1; b < NUM_BONES; b++) {
      const p = bones[b].parent;
      pv[b] = add(pv[p], qrot(rt[p], sub(bones[b].pos, bones[p].pos)));
      rt[b] = qnorm(qmul(rt[p], qexp(qrot(this.world.joints[joint0 + b - 1].frame, bones[b].rest))));
    }
    // the bent knees lower the pelvis: put the lower ankle back at its height
    let drop = pv[FOOT_L][1] - bones[FOOT_L].pos[1];
    const other = pv[FOOT_R][1] - bones[FOOT_R].pos[1];
    if (other < drop) drop = other;
    for (let b = 0; b < NUM_BONES; b++) pv[b][1] -= drop;
    return { pv, rt };
  }

  // Standing at rest
  reset(feet, yaw) {
    const { pv, rt } = this._restPose();
    const [s, c] = sincos(yaw * 0.5);
    const turn = [0, s, 0, c];
    for (let b = 0; b < NUM_BONES; b++) { pv[b] = add(qrot(turn, pv[b]), feet); rt[b] = qmul(turn, rt[b]); }
    this.setPose(pv, rt);
  }

  // Per bone; vel and ang may be null
  setPose(pv, rt, vel = null, ang = null) {
    const { _first: first } = this;
    const { world } = this, { bones } = this.rig.skel, p = [];
    for (let b = 0; b < NUM_BONES; b++) {
      // rebuild positions from the pelvis outwards so that the joints start closed
      const a = bones[b].parent;
      p[b] = b === 0 ? pv[0] : add(p[a], qrot(rt[a], sub(bones[b].pos, bones[a].pos)));
      const c = qrot(rt[b], this._com[b]), w = ang ? ang[b] : [0, 0, 0];
      world.setPos(first + b, add(p[b], c));
      world.setRot(first + b, qnorm(rt[b]));
      world.setAng(first + b, w);
      world.setVel(first + b, vel ? add(vel[b], cross(w, c)) : [0, 0, 0]);
      this._goal[b] = [...bones[b].rest];
      this._target[b] = [...bones[b].rest];
    }
    this._action.fill(0);
    this._tangle(false);
    world.resetContacts();
    world.resetJoints();
    world.touching.fill(0); world.impulse.fill(0);
    world.grabBody = -1;
    this.mode = 'balance';
    if (this._shared.crew.length === 1) { this._shared.time = 0; this._shared.ticks = 0; }
    this._tone = 1; this._calm = 0; this._wait = 0;
    this._hitDir = [0, 0, 0];
    this._guardBone = -1; this._guardTime = 0; this._guardWeight = 0;
    this._updateMode();
    this._remember();
    this._updateNodes();
  }

  // Animation -> ragdoll. Flat node world matrices, now and dt seconds before; before may be null
  setPoseFromNodes(now, before = null, dt = 0) {
    const { rig } = this, count = rig.bodyOf.length;
    const { pivot: pv, rot: rt } = rig.fromNodes(matrices(now, count));
    if (!before || dt <= 0) { this.setPose(pv, rt); return; }
    const { pivot: p0, rot: r0 } = rig.fromNodes(matrices(before, count));
    const k = 1 / dt, vel = [], ang = [];
    for (let b = 0; b < NUM_BONES; b++) {
      vel[b] = mul(sub(pv[b], p0[b]), k);
      ang[b] = mul(qlog(qmul(rt[b], qconj(r0[b]))), k);
    }
    this.setPose(pv, rt, vel, ang);
  }

  _remember() {
    const { x, q } = this.world;
    if (this._prevX.length !== x.length) { this._prevX = x.slice(); this._prevQ = q.slice(); }
    else { this._prevX.set(x); this._prevQ.set(q); }
  }

  bonePosition(bone) {
    const { _first: first } = this;
    const { world } = this;
    return sub(world.pos(first + bone), qrot(world.rot(first + bone), this._com[bone]));
  }

  _centerOfMass() {
    const { _first: first } = this;
    const { world } = this;
    let c = [0, 0, 0];
    for (let b = 0; b < NUM_BONES; b++) c = mad(c, world.pos(first + b), 1 / world.im[first + b]);
    return mul(c, 1 / this._mass);
  }

  _comVelocity() {
    const { _first: first } = this;
    const { world } = this;
    let c = [0, 0, 0];
    for (let b = 0; b < NUM_BONES; b++) c = mad(c, world.vel(first + b), 1 / world.im[first + b]);
    return mul(c, 1 / this._mass);
  }

  _pelvisHeight() {
    const p = this.bonePosition(PELVIS);
    return p[1] - this.world.groundAt(p).y;
  }

  // Rotation vector in the joint frame
  _jointAngles(b) {
    const { _joint0: joint0 } = this;
    const { world } = this, j = world.joints[joint0 + b - 1];
    return qrotInv(j.frame, qlog(qmul(qconj(world.rot(j.a)), world.rot(j.b))));
  }

  _observe(o) {
    const { _first: first, _joint0: joint0 } = this;
    const { world } = this, { bones } = this.rig.skel;
    let n = 0;
    const put = (v) => { o[n++] = v; };
    const put3 = (v) => { o[n++] = v[0]; o[n++] = v[1]; o[n++] = v[2]; };
    const qp = world.rot(first + PELVIS), head = qyaw(qp);
    const local = (v) => qrotInv(head, v);
    const il = 1 / this._leg, iv = 1 / this._vscale;
    const pp = this.bonePosition(PELVIS), com = this._centerOfMass(), cv = this._comVelocity();
    const g = world.groundAt(pp);
    const gn = local(g.n), tipHead = add(this.bonePosition(HEAD), qrot(world.rot(first + HEAD), sub(bones[HEAD].tip, bones[HEAD].pos)));

    put3(qrotInv(qp, [0, 1, 0]));
    put((pp[1] - g.y) / this._stand);
    put((tipHead[1] - g.y) / this._headStand);
    put(gn[0]); put(gn[2]);
    put3(mul(local(cv), iv));
    put3(mul(local(world.ang(first + PELVIS)), this._tscale));
    put3(local(qrot(world.rot(first + CHEST), [0, 1, 0])));
    for (const f of [FOOT_L, FOOT_R]) {
      put3(mul(local(sub(world.pos(first + f), com)), il));
      put3(mul(local(world.vel(first + f)), iv));
      put(world.touching[first + f] ? 1 : 0);
    }
    for (const h of [HAND_L, HAND_R]) {
      put3(mul(local(sub(world.pos(first + h), com)), il));
      put(world.touching[first + h] ? 1 : 0);
    }
    const ang = [], rate = [];
    for (let b = 1; b < NUM_BONES; b++) {
      const j = world.joints[joint0 + b - 1];
      ang[b] = sub(this._jointAngles(b), bones[b].rest);
      rate[b] = qrotInv(j.frame, qrotInv(world.rot(j.a), sub(world.ang(j.b), world.ang(j.a))));
    }
    for (let i = 0; i < NUM_DOFS; i++) put(ang[DOF_BONE[i]][DOF_AXIS[i]]);
    for (let i = 0; i < NUM_DOFS; i++) put(rate[DOF_BONE[i]][DOF_AXIS[i]] * this._tscale);
    for (let i = 0; i < NUM_ACTIONS; i++) put(this._action[i]);
    put(this.strength);
    put3(local(this._hitDir));
    put(this._guardArm === 0 ? this._guardWeight : 0);
    put(this._guardArm === 1 ? this._guardWeight : 0);
    for (let i = 0; i < 4; i++) put(this._shape[i]);
  }

  // Radians from rest per dof, then tone offsets
  _act(a) {
    const { bones } = this.rig.skel;
    this._action.set(a);
    for (let b = 1; b < NUM_BONES; b++) this._goal[b] = [...bones[b].rest];
    for (let i = 0; i < NUM_DOFS; i++) {
      const b = DOF_BONE[i], k = DOF_AXIS[i], g = this._goal[b];
      g[k] = clamp(g[k] + a[i], bones[b].min[k], bones[b].max[k]);
    }
  }

  _control() {
    if (!this.model || this.mode === 'down') return;  // once down: relax from the last pose
    const net = this.model.find(this.mode === 'balance' ? 'balance' : this.mode === 'rise' ? 'rise' : 'fall');
    if (!net) return;
    this._observe(this._obs);
    net.forward(this._obs, this._out);
    this._act(this._out);
  }

  // The joint targets of an upper arm and its forearm that take the hand to a point: two-bone inverse kinematics.
  _reach(up, goal) {
    const { world, _joint0: joint0 } = this, { bones } = this.rig.skel, fore = up + 1, hand = up + 2;
    const d = qrotInv(world.joints[joint0 + up - 1].frame, qrotInv(world.rot(this._first + CHEST), sub(goal, this.bonePosition(up))));
    const l1 = len(sub(bones[fore].pos, bones[up].pos));
    const l2 = len(sub(bones[hand].pos, bones[fore].pos)) + len(sub(bones[hand].tip, bones[hand].pos)) * 0.6;
    const r = clamp(len(d), 0.35 * (l1 + l2), 0.98 * (l1 + l2));
    const flex = PI - acosd((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2));
    const [sn, cs] = sincos(flex);
    const wrist = [0, -l1 - l2 * cs, l2 * sn];
    const turn = qlog(qarc(norm(wrist), norm(d))), bu = bones[up], bf = bones[fore];
    for (let i = 0; i < 3; i++) turn[i] = clamp(turn[i], bu.min[i], bu.max[i]);
    return [turn, [clamp(-flex, bf.min[0], bf.max[0]), 0, 0]];
  }

  // The free hand reaches for the place that was hit.
  _guard(target) {
    const { _first: first, world } = this;
    const want = this._guardTime > 0 && this.mode === 'balance';
    this._guardTime -= DT;
    const weight = this._guardWeight = clamp(this._guardWeight + (want ? DT / 0.12 : -DT / 0.35), 0, 1);
    if (weight <= 0 || this._guardBone < 0) return;
    const up = this._guardArm === 0 ? UPPER_ARM_L : UPPER_ARM_R;
    const [turn, fold] = this._reach(up, add(world.pos(first + this._guardBone), qrot(world.rot(first + this._guardBone), this._guardPoint)));
    target[up] = lerp(target[up], turn, weight);
    target[up + 1] = lerp(target[up + 1], fold, weight);
  }

  _updateMode() {
    const { _first: first } = this;
    const { world } = this;
    const h = this._pelvisHeight() / this._stand;
    const up = qrot(world.rot(first + CHEST), [0, 1, 0])[1], hip = qrot(world.rot(first + PELVIS), [0, 1, 0])[1];
    const speed = len(this._comVelocity()) / this._vscale;
    if (this.mode === 'balance') {
      // or dropping from high up, however upright
      if (h < 0.65 || up < 0.45 || hip < 0.45 || this._comVelocity()[1] < -5 * this._vscale) { this.mode = 'fall'; this._calm = 0; }
    } else if (h > 0.88 && up > 0.85 && hip > 0.85 && speed < 4) {
      this.mode = 'balance';
      this._tangle(false);
    } else if (this.mode === 'fall') {
      this._calm = speed < 0.08 && h < 0.5 ? this._calm + DT : 0;
      if (this._calm > 0.6) { this.mode = 'down'; this._wait = 0; }
    } else if (speed > (this.mode === 'down' ? 0.35 : 0.9)) {
      this.mode = 'fall'; this._calm = 0;
    } else {
      // after a moment on the ground try to get up; give up for a while when it takes too long
      this._wait += DT;
      if (this.mode === 'down') { if (this._wait > 0.7 && this.strength > 0.3 && this.model && this.model.find('rise')) { this.mode = 'rise'; this._wait = 0; } }
      else if (this._wait > 8 || this.strength <= 0.3) { if (this._wait > 8) this._tangle(true); this.mode = 'down'; this._wait = 0; }
    }
    // once down the body relaxes instead of holding a pose; a falling body is half loose
    const down = this.mode === 'down', want = down ? 0.03 : this.mode === 'fall' ? 0.4 : 1, rate = down ? 0.8 * DT : 4 * DT;
    this._tone = clamp(want, this._tone - rate, this._tone + rate);
  }

  // Limbs that are caught under each other after a failed attempt to get up may slip through until it stands.
  _tangle(caught) {
    for (let i = this._pair0; i < this._pair1; i++) this.world.pairs[i].on = !caught;
  }

  // Sets the motors for the next tick
  _drive() {
    const { _joint0: joint0 } = this;
    const { world } = this, { bones } = this.rig.skel, target = [];
    for (let b = 1; b < NUM_BONES; b++) {
      const g = [...this._goal[b]];
      // a falling body tucks its legs, one more than the other
      const tuck = this.mode !== 'fall' ? 0 : b === THIGH_L ? -0.54 : b === SHIN_L ? 0.84 : b === THIGH_R ? -0.3 : b === SHIN_R ? 0.54 : 0;
      if (tuck !== 0) g[0] = clamp(g[0] + tuck, bones[b].min[0], bones[b].max[0]);
      target[b] = this._target[b] = lerp(this._target[b], g, 0.6);
    }
    this._guard(target);
    for (let b = 1; b < NUM_BONES; b++) {
      const d = bones[b], j = world.joints[joint0 + b - 1];
      // less damping lets limbs whip and swing
      const swing = this.mode === 'fall' ? 0.25 : this.mode !== 'balance' || group(b) === 2 ? 1 : group(b) === 1 ? 0.3 : 0.6;
      const s = this.strength * this._tone, gain = clamp(1 + this._action[NUM_DOFS + group(b)], 0.2, 1.6);
      j.target = target[b];
      j.kp = d.stiffness * s * gain;
      j.kd = d.stiffness * (0.012 + 0.08 * s * gain) * swing;
      j.maxTorque = d.torque * (0.05 + 0.95 * s);
    }
  }

  // After a tick
  _settle() {
    this._hitDir = mul(this._hitDir, 0.92);
    this._updateMode();
  }

  step(dt) {
    const { world, _shared: shared } = this, { crew } = shared;
    if (dt > 0) shared.time += dt < 0.25 ? dt : 0.25;  // ignores NaN
    while (shared.time >= DT) {
      shared.time -= DT;
      for (const r of crew) r._remember();
      if (shared.ticks % 2 === 0) for (const r of crew) r._control();
      for (const r of crew) r._drive();
      world.tick(DT);
      shared.ticks++;
      for (const r of crew) r._settle();
    }
    for (const r of crew) {
      const x = r._prevX;
      for (const b of r.balls) {
        const i = b.body * 3;
        b.pos = lerp([x[i], x[i + 1], x[i + 2]], world.pos(b.body), shared.time / DT);
      }
      r._updateNodes();
    }
  }

  hit(bone, point, j) {
    const { _first: first } = this;
    const { world } = this;
    world.applyImpulse(first + bone, point, j);
    const k = 1 / (this._mass * this._vscale);
    this._hitDir = mad(this._hitDir, j, k);
    if (len(j) * k < 0.08 || this.mode !== 'balance') return;
    // guard the torso, head, hips and thighs, with the nearer arm
    if (isArm(bone) || bone === SHIN_L || bone === SHIN_R || bone === FOOT_L || bone === FOOT_R) return;
    this._guardBone = bone;
    this._guardPoint = qrotInv(world.rot(first + bone), sub(point, world.pos(first + bone)));
    if (this._guardWeight <= 0) {
      const left = len(sub(point, this.bonePosition(UPPER_ARM_L))), right = len(sub(point, this.bonePosition(UPPER_ARM_R)));
      this._guardArm = left <= right ? 0 : 1;
    }
    this._guardTime = 0.9;
  }

  // null, or { bone, point, distance }
  raycast(origin, dir) {
    const { _first: first } = this;
    const { world } = this;
    dir = norm(dir);
    let best = null;
    for (let b = 0; b < NUM_BONES; b++) {
      const c = world.cap.subarray((first + b) * 7, (first + b) * 7 + 7), pos = world.pos(first + b), rot = world.rot(first + b);
      const a = add(pos, qrot(rot, [c[0], c[1], c[2]])), e = add(pos, qrot(rot, [c[3], c[4], c[5]]));
      const ab = sub(e, a), l2 = dot(ab, ab);
      let t = 0;
      for (let i = 0; i < 64; i++) {  // sphere tracing
        const p = sub(mad(origin, dir, t), a);
        const u = l2 > 1e-12 ? clamp(dot(p, ab) / l2, 0, 1) : 0, d = len(mad(p, ab, -u)) - c[6];
        if (d < 1e-3) {
          if (!best || t < best.distance) best = { bone: b, point: mad(origin, dir, t), distance: t };
          break;
        }
        t += d;
        if (t > 1000) break;
      }
    }
    return best;
  }

  grab(bone, point) {
    const { _first: first } = this;
    const { world } = this;
    world.resetGrab();
    world.grabBody = first + bone;
    world.grabLocal.set(qrotInv(world.rot(first + bone), sub(point, world.pos(first + bone))));
    world.grabTarget.set(point);
  }
  moveGrab(target) { this.world.grabTarget.set(target); }
  release() { this.world.grabBody = -1; }

  // Returns the ball's body
  addBall(p, vel, radius, mass) {
    const { world } = this, i = 0.4 * mass * radius * radius;
    const id = world.addBody(p, mass, [i, 0, 0, i, 0, i], [0, 0, 0], [0, 0, 0], radius, 0.6);
    world.setVel(id, vel);
    world.probes.push({ body: id, p: new Float64Array(3), r: radius });
    for (let b = 0; b < id; b++) world.pairs.push({ a: id, b, own: false, on: true, slack: 0 });
    world.resetContacts();
    this.balls.push({ pos: [p[0], p[1], p[2]], radius, body: id });
    const x = new Float64Array(id * 3 + 3), q = new Float64Array(id * 4 + 4);
    x.set(this._prevX); x.set(world.pos(id), id * 3);
    q.set(this._prevQ); q.set(world.rot(id), id * 4);
    this._prevX = x; this._prevQ = q;
    return id;
  }

  removeBalls() {
    const { bodies, probes, pairs, crew } = this._shared;
    for (const r of crew) r.balls.length = 0;
    this.world.truncate(bodies, probes, pairs);
    this._prevX = this._prevX.slice(0, bodies * 3);
    this._prevQ = this._prevQ.slice(0, bodies * 4);
  }

  // Node world matrices, interpolated between ticks
  _updateNodes() {
    const { _first: first } = this;
    const { world, _prevX: px, _prevQ: pq } = this, pv = [], rt = [];
    const t = this._shared.time / DT;
    for (let b = 0; b < NUM_BONES; b++) {
      const i = (first + b) * 4, x0 = pq[i], y0 = pq[i + 1], z0 = pq[i + 2], w0 = pq[i + 3], q1 = world.rot(first + b);
      const s = x0 * q1[0] + y0 * q1[1] + z0 * q1[2] + w0 * q1[3] < 0 ? -t : t, k = 1 - t;
      rt[b] = qnorm([x0 * k + q1[0] * s, y0 * k + q1[1] * s, z0 * k + q1[2] * s, w0 * k + q1[3] * s]);
      const n = (first + b) * 3, x = lerp([px[n], px[n + 1], px[n + 2]], world.pos(first + b), t);
      pv[b] = sub(x, qrot(rt[b], this._com[b]));
    }
    const out = this.rig.toNodes(pv, rt);
    for (let i = 0; i < out.length; i++) this.nodeWorld.set(out[i], i * 16);
  }
}
