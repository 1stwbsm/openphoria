// A ragdoll that can be steered. The networks only know how to stand, fall and get up, so walking is laid over
// them: while a direction is held, planned footsteps replace the balance network's pose. Nothing pushes the body
// along: the leg on the ground works out the torques of hip, knee and ankle that carry the weight, keep the speed and
// balance the trunk, and the grip of the foot does the rest. The only help from outside is a weak torque that keeps the
// hips and chest upright. A hard hit takes that away too, and the body falls like any other.
import { Ragdoll } from '../../src/runtime/js/index.js';
import { PI, acosd, add, atan2d, clamp, cross, dot, len, lerp, mad, mul, norm, qrot, qrotInv, qyaw, sub } from '../../src/gp/math.js';

const DT = 1 / 60;
const BODIES = 16, SLICK = 0.05;
const PELVIS = 0, ABDOMEN = 1, CHEST = 2, HEAD = 3, THIGH = [10, 13], ARM = [4, 7];
const UPRIGHT = 20, DAMP = 2.2;   // the torque that keeps the hips and chest upright, and its damping
const OUTSIDE = 0.3;              // the part of it that comes from outside; the planted legs give the rest
const DRIVE = 12, THRUST = 6;     // how firmly the planted legs correct the speed, and at most, m/s^2
const LIFT = 60, SOFTEN = 8, CARRY = 7;  // the same for the height, on top of the weight
const SWEEP = 0.06;               // seconds that the pose of a planted leg is ahead of where it is
const PLACE = 0.1, SIDE = 0.36;   // seconds of extra speed that a step reaches further, ahead and sideways
const WIDTH = 0.05;               // how far out the feet land, radians
const LANDED = 0.85;              // the part of the swing after which the foot is over its landing place
const HOLD = 0.5;                 // how fast it turns against a drift, radians per metre
const FADE = 0.8;           // seconds for the help to end after the last step
const ON_STEPS = 1;         // m/s at most where there are steps
const AHEAD = 0.4;          // how far ahead the hips feel a step down, in leg lengths
const TURN = 4;             // rad/s
const BRAKE = 0.9;          // m/s at most while turning right round
const REACT = 0.6;          // seconds that a hit leaves to the balance network, which knows how to catch itself
const STUN = 0.7;           // seconds without help after a hard hit
const HIP = 0.945;          // hip height while walking, of that in the reference pose
const PUSH_UP = 0.03;       // how much deeper than the ground a standing leg reaches, in leg lengths
const AFLOAT = 0.93;        // the water's push on a falling body, by its weight
const MAX_STEP_UP = 0.3;    // of the leg's length: higher than this is an obstacle, not a step
const COCK = 0.1, SWING = 0.24, BACK = 0.22;  // a punch: seconds to draw the fist back, to swing it and to lower the arm
const EXTRA = 0.12;         // m, the fist's size and a little help
const HASTE = 3;            // seconds at most to turn and step up to what it means to hit
const CALM = 6;             // per second, how quickly the jets stop a body from moving sideways
const PUSH = 30;            // m/s^2, the most that the air in a tube speeds up or slows down

const approach = (value, goal, step) => clamp(goal, value - step, value + step);
const wrap = (angle) => angle - 2 * PI * Math.round(angle / (2 * PI));

export class Walker extends Ragdoll {
  command = [0, 0];         // the wanted velocity over the ground: x and z, m/s
  heading = 0;              // radians, 0 looks along +Z
  #speed = 0; #pace = 0; #phase = 0; #gait = 0; #help = 0; #stun = 0; #floor = 0; #react = 0; #rough = 0; #veer = 0; #course = 0;
  #mu = null;
  #from = [[0, 0, 0], [0, 0, 0]];  // where each foot last stood
  #balance = [0, 0, 0];            // the torque that the planted legs give the trunk

  stairs = [];              // where the stairs are: { x, z, r } round or { x, z, w, d } half sizes

  tubes = [];               // { points, calm, jet, jetFrom } for each tube in the world, see scenes.js
  landed = null;            // where the last punch hit; for whoever wants to show it
  #punch = null;            // { body, point, force, wait, time, arm, done }: `point` is relative to the body, unless that is -1

  pool = null;              // { x, z, w, d, level }: the middle, half sizes and the height of the water

  get walking() { return this.#gait > 0.5; }

  reset(position, yaw) {
    super.reset(position, yaw);
    // the base class resets once before the fields above exist
    if (!this.command) return;
    this.heading = yaw;
    this.#speed = this.#pace = this.#phase = this.#gait = this.#help = this.#stun = this.#react = this.#rough = this.#veer = 0;
    this.#punch = null;
  }

  hit(bone, point, impulse) {
    super.hit(bone, point, impulse);
    const jolt = len(impulse) / this._mass;
    if (jolt > 1.6) this.#stun = STUN;
    if (jolt > 0.3) this.#react = REACT;
  }

  // Hits what is at a point of a body of the world, or with body -1 at a point in the world, after turning and stepping
  // up to it if need be. force: N s
  punch(body, point, force) {
    if (this.mode !== 'balance' || this.strength < 0.1 || (this.#punch && this.#punch.time < COCK + SWING)) return;
    const goal = body < 0 ? point : add(this.world.pos(body), qrot(this.world.rot(body), point));
    const turn = this.#turnTo(goal), arm = Math.abs(turn) > 0.15 && Math.abs(turn) < 1.5 ? (turn > 0 ? 0 : 1) : this.#fist;
    this.#fist = 1 - arm;  // the other one next
    this.#punch = { body, point, force, wait: 0, time: 0, arm, done: false };
  }
  #fist = 1;
  calmDown() { this.#punch = null; }

  // How far it has to turn to face a point, radians to the left
  #turnTo(goal) {
    const look = qrot(qyaw(this.world.rot(this._first + PELVIS)), [0, 0, 1]), from = this.bonePosition(PELVIS);
    return wrap(atan2d(goal[0] - from[0], goal[2] - from[2]) - atan2d(look[0], look[2]));
  }

  // Before it can swing: the way to go, or null when it is in place
  #approach() {
    const p = this.#punch;
    if (!p || p.time > 0 || p.wait > HASTE || Math.hypot(...this.command) > 0.05) return null;
    p.wait += DT;
    const goal = p.body < 0 ? p.point : add(this.world.pos(p.body), qrot(this.world.rot(p.body), p.point));
    const from = this.bonePosition(CHEST), x = goal[0] - from[0], z = goal[2] - from[2], far = Math.hypot(x, z);
    const facing = Math.abs(this.#turnTo(goal)) < 0.5;
    if (far < 1e-6 || (facing && (p.body < 0 || far < 0.76 * this._leg))) return null;
    const pace = (facing ? 1 : 0.3) * Math.sqrt(this._leg) / far;
    return [x * pace, z * pace];
  }

  // Swings the fist, over whatever else the arm was doing
  #strike() {
    const p = this.#punch;
    if (!p) return;
    if (this.mode !== 'balance' || p.time > COCK + SWING + BACK) { this.#punch = null; return; }
    p.time += DT;
    const { world } = this, { bones } = this.rig.skel, up = ARM[p.arm], shoulder = this.bonePosition(up);
    const goal = p.body < 0 ? p.point : add(world.pos(p.body), qrot(world.rot(p.body), p.point));
    const way = norm(sub(goal, shoulder)), long = len(sub(bones[up + 1].pos, bones[up].pos)) + len(sub(bones[up + 2].tip, bones[up + 1].pos));
    const swing = p.time > COCK, weight = p.time < COCK ? p.time / COCK : clamp((COCK + SWING + BACK - p.time) / BACK, 0, 1);
    const [turn, fold] = this._reach(up, mad(shoulder, way, swing ? long : 0.3 * long));
    // the shoulder follows
    const twist = (p.arm ? 0.3 : -0.3) * (swing ? 1 : -0.5);
    for (const [bone, target, firm] of [[up, turn, 3], [up + 1, fold, 3], [ABDOMEN, [0.05, twist, 0], 1], [CHEST, [0.05, twist, 0], 1]]) {
      const d = bones[bone], j = world.joints[this._joint0 + bone - 1];
      j.target = lerp(j.target, target.map((v, i) => clamp(v, d.min[i], d.max[i])), weight);
      if (firm === 1) continue;
      j.kp += (d.stiffness * firm * this.strength - j.kp) * weight;
      j.kd += (d.stiffness * 0.05 * firm * this.strength - j.kd) * weight;
      j.maxTorque += (d.torque * firm * this.strength - j.maxTorque) * weight;
    }
    if (!swing || p.done || p.time > COCK + SWING) return;
    const hand = this.bonePosition(up + 2), fist = add(hand, qrot(world.rot(this._first + up + 2), sub(bones[up + 2].tip, bones[up + 2].pos)));
    const out = dot(sub(fist, shoulder), way);
    if (out < 0.55 * long) return;
    // the nearest thing on the line from the shoulder through the fist
    let best = null;
    for (const other of this._shared.crew) {
      const hit = other === this ? null : other.raycast(shoulder, way);
      if (hit && (!best || hit.distance < best.distance)) best = { ...hit, other };
    }
    const thing = this._shared.props?.raycast(shoulder, way);
    if (thing && (!best || thing.distance < best.distance)) best = thing;
    if (!best || best.distance > out + EXTRA) return;
    p.done = true;
    this.landed = best.point;
    // a thing is lighter than a character, so the same punch sends it off at the same speed at most
    if (best.other) best.other.hit(best.bone, best.point, mul(way, p.force));
    else world.applyImpulse(best.body, best.point, mul(way, Math.min(p.force, world.mass(best.body) * 6)));
  }

  // The air in the tubes
  #blow() {
    const { world, _shared: shared } = this, tubes = world.statics.filter(({ tube }) => tube);
    for (const r of shared.crew) {
      const center = r._centerOfMass(), v = r._comVelocity();
      this.tubes.forEach(({ points, calm, jet, jetFrom }, i) => {
        const { tube } = tubes[i], at = tube.nearest(center);
        if (!at || len(sub(center, at.center)) > tube.radius) return;
        let near = 0, least = Infinity;
        points.forEach((p, k) => { const d = (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2 + (p[2] - center[2]) ** 2; if (d < least) { least = d; near = k; } });
        const driven = jet > 0 && near >= jetFrom, along = dot(v, at.way), side = mad(v, at.way, -along);
        const push = mad(mul(side, -Math.min((driven ? CALM : calm) * DT, 1)), at.way, driven ? clamp(jet - along, -PUSH * DT, PUSH * DT) : 0);
        for (let b = r._first; b < r._first + BODIES; b++) world.setVel(b, add(world.vel(b), push));
      });
    }
  }

  _drive() {
    super._drive();
    if (this._shared.crew[0] === this) { this.#float(); this.#blow(); }  // once for everything in the world
    const command = this.#approach() ?? this.command;
    // on stairs a falling body is slick, so that it tumbles down instead of sticking to them
    const slick = this.mode === 'fall' && this.#onStairs();
    const first = this._first;
    this.#mu ??= this.world.mu.slice(first, first + BODIES);
    for (let b = 0; b < BODIES; b++) this.world.mu[first + b] = this.#mu[b] * (slick ? SLICK : 1);
    const wanted = this.mode === 'balance' ? Math.hypot(...command) : 0;
    this.#stun = Math.max(0, this.#stun - DT);
    this.#react = Math.max(0, this.#react - DT);
    if (this.mode !== 'balance') this.#speed = this.#gait = this.#help = 0;
    if (wanted > 0.05 && this.#gait === 0 && this.#react === 0) {
      const look = qrot(qyaw(this.world.rot(this._first + PELVIS)), [0, 0, 1]);
      this.heading = atan2d(look[0], look[2]);
      this.#phase = 0;
    }
    let ahead = 1;          // slower while turning round
    if (wanted > 0.05) {
      // turn a little against a drift to one side
      const course = atan2d(command[0], command[1]), now = this._comVelocity();
      const aside = now[0] * Math.cos(course) - now[2] * Math.sin(course);
      if (Math.abs(wrap(course - this.#course)) > 0.3) this.#veer = 0;
      this.#course = course;
      this.#veer = clamp(this.#veer - HOLD * aside * DT, -0.5, 0.5);
      const turn = wrap(course + this.#veer - this.heading);
      // brake before turning right round
      const rate = Math.abs(turn) > 2.2 && this.#pace > BRAKE * Math.sqrt(this._leg) ? 0 : TURN * DT;
      this.heading = wrap(this.heading + clamp(turn, -rate, rate));
      ahead = Math.max(0.15, Math.cos(turn));
    }
    this.#rough = Math.max(this.#rough - 2 * DT, wanted > 0.05 && this.#stepsAhead() ? 1 : 0);
    const pace = Math.min(wanted * ahead, this.#rough > 0 ? ON_STEPS * Math.sqrt(this._leg) : Infinity);
    this.#speed = approach(this.#speed, pace, (this.#rough > 0 ? 6 : wanted > 0.05 ? 3 : 4) * DT);
    const active = this.#react === 0 && (wanted > 0.05 || this.#speed > 0.25);
    this.#gait = approach(this.#gait, active ? 1 : 0, DT / (active ? 0.2 : 0.3));
    this.#help = approach(this.#help, this.#stun > 0 ? 0 : active ? 1 : 0, DT / (this.#stun > 0 ? 0.05 : active ? 0.2 : FADE));
    const pelvis = this.bonePosition(PELVIS), look = [Math.sin(this.heading), 0, Math.cos(this.heading)];
    let under = this.world.groundAt(pelvis).y;
    // going down, the hips sink before the foot has to reach the lower step
    const next = this.world.groundAt(mad(pelvis, look, AHEAD * this._leg)).y;
    if (this.#rough > 0 && under - next < MAX_STEP_UP * this._leg) under = Math.min(under, next);
    this.#floor = this.#help > 0 ? this.#floor + (under - this.#floor) * 0.2 : under;  // stairs feel like a ramp to the hips
    if (this.#gait > 0) this.#step();
    if (this.#help > 0) this.#steady();
    else this.#balance = [0, 0, 0];
    if (this.#punch && (this.#punch.time > 0 || command === this.command)) this.#strike();
  }

  // Water pushes up and slows down. A falling body floats, one that means to stand sinks to where it can.
  #float() {
    if (!this.pool) return;
    const { world, _shared: shared } = this, { x, v, w, count, gravity } = world, { x: px, z: pz, w: pw, d: pd, level } = this.pool;
    const soak = (b, lift) => {
      const o = b * 3, wet = clamp((level - x[o + 1]) / 0.3 + 0.5, 0, 1);
      if (wet === 0 || Math.abs(x[o] - px) > pw || Math.abs(x[o + 2] - pz) > pd || world.asleep(b)) return;
      const speed = Math.sqrt(v[o] * v[o] + v[o + 1] * v[o + 1] + v[o + 2] * v[o + 2]), slow = 1 / (1 + (0.8 + 0.9 * speed) * wet * DT);
      v[o + 1] += gravity * lift * wet * DT;
      for (let i = 0; i < 3; i++) { v[o + i] *= slow; w[o + i] *= 1 / (1 + 2 * wet * DT); }
    };
    for (const { _first: first, mode } of shared.crew) for (let b = 0; b < BODIES; b++) soak(first + b, mode === 'fall' ? AFLOAT : 0.3);
    for (const { body, lift } of shared.props?.list ?? []) soak(body, lift);
    for (let b = shared.bodies; b < count; b++) soak(b, 1.9);  // balls
  }

  // Leaves the world to the others. The last one's bodies move to the place that this one's had, so everyone in the
  // world has to have the same rig, and nothing but ragdolls and balls may have been added after the second.
  leave() {
    const { world, _shared: shared } = this, { crew } = shared;
    if (crew.length < 2) throw new Error('someone has to stay');
    this.removeBalls();
    const last = crew.reduce((a, b) => (b._first > a._first ? b : a)), end = last._first;
    for (const r of [this, last]) r._tangle(false);
    for (let b = 0; b < BODIES; b++) {
      const from = end + b, to = this._first + b;
      world.setPos(to, world.pos(from)); world.setRot(to, world.rot(from)); world.setVel(to, world.vel(from)); world.setAng(to, world.ang(from));
    }
    world.joints.length = last._joint0;
    Object.assign(shared, { bodies: end, probes: world.probes.findIndex(({ body }) => body >= end), pairs: last._pair0 });
    for (const key of ['_first', '_joint0', '_pair0', '_pair1']) last[key] = this[key];
    crew.splice(crew.indexOf(this), 1);
    world.truncate(shared.bodies, shared.probes, shared.pairs);
    world.resetJoints();
    this.release();
    for (const r of crew) r._remember();
  }

  #onStairs() {
    const [px, , pz] = this.bonePosition(PELVIS);
    return this.stairs.some(({ x, z, r, w, d }) => (r ? Math.hypot(px - x, pz - z) < r : Math.abs(px - x) < w && Math.abs(pz - z) < d));
  }

  // Whether the ground has an edge to climb or climb down within the next metre
  #stepsAhead() {
    const from = this.bonePosition(PELVIS), ahead = [Math.sin(this.heading), 0, Math.cos(this.heading)], leg = this._leg;
    let before = null;
    for (let d = -0.4; d < 1; d += 0.08) {
      const { y } = this.world.groundAt(mad(from, ahead, d * leg)), edge = before === null ? 0 : Math.abs(y - before);
      if (edge > 0.045 * leg && edge < MAX_STEP_UP * leg) return true;
      before = y;
    }
    return false;
  }

  // `effort` is a world torque that the motor gives besides holding the pose
  #aim(bone, goal, gain, effort = null) {
    const d = this.rig.skel.bones[bone], j = this.world.joints[this._joint0 + bone - 1], t = this.#gait;
    const target = goal.map((v, i) => clamp(v, d.min[i], d.max[i]));
    if (effort) {
      const turn = mul(qrotInv(this.world.rot(j.a), effort), this.strength / (d.stiffness * gain * Math.max(this.strength, 0.1)));
      target.forEach((v, i) => { target[i] = v + turn[i]; });
    }
    j.target = lerp(j.target, target, t);
    j.kp += (d.stiffness * gain * this.strength - j.kp) * t;
    j.kd += (d.stiffness * (0.012 + 0.06 * gain * this.strength) - j.kd) * t;
  }

  #step() {
    const { bones } = this.rig.skel, leg = this._leg, now = this._comVelocity();
    const ahead = [Math.sin(this.heading), 0, Math.cos(this.heading)];
    const real = dot(now, ahead), left = [ahead[2], 0, -ahead[0]], sideways = dot(now, left);
    this.#pace += (clamp(real, this.#speed - 0.3, this.#speed + 0.3) - this.#pace) * 0.15;
    const v = this.#pace;
    const cadence = (0.72 + 0.65 * v / Math.sqrt(leg)) / Math.sqrt(leg);  // step cycles per second
    this.#phase = (this.#phase + cadence * DT) % 1;
    const stance = clamp(0.65 - 0.06 * v, 0.5, 0.6);  // the part of a cycle that a foot is on the ground
    const stride = v / cadence * stance, here = this.#floor;
    const aside = clamp(SIDE * sideways / leg, -0.45, 0.45);  // step to where a push sends the body

    // what the planted legs share: the weight, the height, the speed and the balance of the trunk
    const phases = [0, 1].map((side) => (this.#phase + side * 0.5) % 1);
    const load = phases.map((p, side) => (this.world.touching[this._first + THIGH[side] + 2] && p < stance ? clamp(Math.min(p, stance - p) / 0.06 + 0.15, 0, 1) : 0));
    const loads = load[0] + load[1], velocity = this._comVelocity();
    const carry = this.world.gravity + clamp(LIFT * (this.#floor + 0.97 * this._stand - this.bonePosition(PELVIS)[1]) - SOFTEN * velocity[1], -5, CARRY);
    const force = mul(ahead, clamp(DRIVE * (this.#speed - real), -THRUST, THRUST));
    force[1] = carry;

    const up = qrot(this.world.rot(this._first + PELVIS), [0, 1, 0]), pitch = -dot(up, ahead), roll = -dot(up, left);

    for (const side of [0, 1]) {
      const thigh = THIGH[side], shin = thigh + 1, foot = thigh + 2, p = phases[side];
      const l1 = len(sub(bones[shin].pos, bones[thigh].pos)), l2 = len(sub(bones[foot].pos, bones[shin].pos));
      const swing = p > stance ? Math.min((p - stance) / (1 - stance) / LANDED, 1) : 0, ease = swing * swing * (3 - 2 * swing);
      const hip = this.bonePosition(thigh), knuckle = this.bonePosition(shin), ankle = this.bonePosition(foot);
      const actual = dot(sub(ankle, hip), ahead), planted = load[side] > 0;
      if (swing === 0) this.#from[side] = ankle;
      // a planted foot stays where it is; the other lands where it can catch the body
      const landing = clamp(stride / 2 + PLACE * (real - this.#speed), -0.6 * leg, 0.6 * leg);
      const start = clamp(dot(sub(this.#from[side], hip), ahead), -0.6 * leg, 0.6 * leg);
      const reach = swing > 0 ? start + (landing - start) * ease : planted ? actual - SWEEP * this.#speed : stride * (0.5 - p / stance);
      const toe = len(sub(bones[foot].tip, bones[foot].pos));
      const floor = (distance) => {
        const y = this.world.groundAt(mad(hip, ahead, distance)).y - here;
        return y > MAX_STEP_UP * leg ? 0 : Math.max(y, -1.6 * MAX_STEP_UP * leg);  // a wall, or a pit
      };
      // the foot in the air clears whatever is under it and where it will land
      let rise = swing > 0 ? Math.max(floor(reach), floor(reach + toe), swing > 0.15 ? floor(landing + toe) : -1) : floor(reach);
      // and the edge that it leaves, which it may be behind
      if (swing > 0 && swing < 0.7) rise = Math.max(rise, floor(actual), floor(actual + toe));
      const lift = (0.07 + 0.05 * v) * leg * Math.sin(PI * swing);
      // the standing leg reaches a little deeper than the ground, to push the hip up to its height
      const height = hip[1] - here, high = swing > 0 ? height : clamp(HIP * bones[thigh].pos[1], height, height + PUSH_UP * leg);
      const down = Math.max(0.3 * leg, high - rise - bones[foot].pos[1] - lift);
      const r = clamp(Math.sqrt(reach * reach + down * down), 0.4 * (l1 + l2), 0.995 * (l1 + l2));
      const knee = PI - acosd((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2));
      const forward = atan2d(reach, down) + acosd((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r));
      let hipEffort = null, kneeEffort = null;
      if (planted) {
        const share = mul(force, this._mass * load[side] / loads);
        hipEffort = sub(cross(sub(hip, ankle), share), mul(this.#balance, load[side] / loads));
        kneeEffort = cross(sub(knuckle, ankle), share);
      }
      // the angles are meant in the world, so take off how far the hips are tilted; a planted foot stays where it is
      const out = side ? -1 : 1, away = dot(sub(ankle, hip), left);
      const across = swing > 0 ? atan2d(dot(sub(this.#from[side], hip), left), down) * (1 - ease) + (out * WIDTH + aside) * ease : planted ? atan2d(away, down) : 0;
      this.#aim(thigh, [-forward + pitch, 0, across - roll], 1.3, hipEffort);
      this.#aim(shin, [knee, 0, 0], 1.3, kneeEffort);
      this.#aim(foot, [forward - knee, 0, planted || swing > 0 ? -across : 0], 1);

      // the arm swings with the other leg
      const arm = ARM[side], rest = bones[arm].rest, back = Math.cos(2 * PI * p) * Math.min(0.16 + 0.2 * v, 0.7);
      this.#aim(arm, [rest[0] + back, rest[1], rest[2] * 1.12], 0.5);
      this.#aim(arm + 1, [bones[arm + 1].rest[0] - 0.15 - 0.22 * v - 0.3 * Math.max(0, -back), 0, 0], 0.5);
    }
    const twist = 0.09 * Math.min(v, 2) * Math.cos(2 * PI * this.#phase);
    this.#aim(ABDOMEN, [0.02 * v, twist, 0], 1);
    this.#aim(CHEST, [0.02 * v, twist, 0], 1);
    this.#aim(HEAD, [0, -twist, 0], 1);
  }

  // The torques that keep the trunk upright and turn it: a part comes from outside, the rest from the planted legs.
  #steady() {
    const { world } = this, help = this.#help * this.strength, mass = this._mass, size = mass * this._leg * this._leg;
    const ahead = [Math.sin(this.heading), 0, Math.cos(this.heading)];
    const look = qrot(qyaw(world.rot(this._first + PELVIS)), [0, 0, 1]), turn = wrap(this.heading - atan2d(look[0], look[2]));
    this.#balance = [0, 0, 0];
    for (const [bone, share] of [[PELVIS, 1], [CHEST, 0.7]]) {
      const up = qrot(world.rot(this._first + bone), [0, 1, 0]), wish = add([0, 1, 0], mul(ahead, 0.05 * this.#speed)), spin = world.ang(this._first + bone);
      const torque = mad(mul(cross(up, wish), UPRIGHT), spin, -DAMP);
      torque[1] = bone === PELVIS ? clamp(9 * turn, -8, 8) * this.#gait - 1.3 * spin[1] : 0;
      this.#twist(this._first + bone, mul(torque, OUTSIDE * size * share * help * DT));
      this.#balance = mad(this.#balance, torque, (1 - OUTSIDE) * size * share);
    }
  }

  #twist(body, impulse) {
    const { iw, w } = this.world, o = body * 9;
    for (let i = 0; i < 3; i++) w[body * 3 + i] += iw[o + i * 3] * impulse[0] + iw[o + i * 3 + 1] * impulse[1] + iw[o + i * 3 + 2] * impulse[2];
  }
}
