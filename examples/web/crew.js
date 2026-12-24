// The characters in the demo's world and what can be done with them: spawning, removing, sending them to a place.
import { add, dot, len, mad, norm, qrot, qrotInv, qyaw, sub } from '../../src/gp/math.js';
import { addMap, CANNON, POOL, Props, PROPS, STAIRS, START, TUBES } from './scenes.js';
import { Walker } from './walker.js';

const FRICTION = 0.9, MAX_BALLS = 20, PELVIS = 0, CHEST = 2, HEAD = 3, BONES = 16;
export const MOST = 8;  // characters
// What each one's colours are multiplied by; the first is as the model has them
const TINTS = [[1, 1, 1], [0.36, 0.62, 1], [1, 0.40, 0.34], [0.46, 0.88, 0.42], [1, 0.76, 0.22], [0.72, 0.48, 1], [0.30, 0.86, 0.86], [0.36, 0.37, 0.40]];
// Where to look for room: to the side and behind, metres
const ROOM = [[0, 0], [1.2, 0], [-1.2, 0], [0, -1.2], [1.2, -1.2], [-1.2, -1.2], [2.3, 0], [-2.3, 0], [2.3, -1.2], [-2.3, -1.2], [0, 1.3], [1.2, 1.3], [-1.2, 1.3], [0, -2.4], [3.5, 0], [-3.5, 0]];

export class Crew {
  // The first character comes with the world. Each has besides what a Walker has: id, from 1, tint,
  // power, the strength it has unless it is limp, and stuck, the seconds since it last stood while not falling either.
  constructor(rig, model) {
    this.rig = rig;
    this.model = model;
    this.list = [];
    this.#join(new Walker(rig, model));
    const [first] = this.list;
    this.world = first.world;
    addMap(this.world, FRICTION);
    this.props = new Props(first, PROPS);
    this.reset();
  }

  #join(walker) {
    const id = TINTS.findIndex((_, i) => !this.list.some((other) => other.id === i + 1)) + 1;
    Object.assign(walker, { id, tint: TINTS[id - 1], power: 1, limp: false, stuck: 0, stairs: STAIRS, pool: POOL, tubes: TUBES });
    this.list.push(walker);
    this.list.sort((a, b) => a.id - b.id);
    return walker;
  }

  // Next to someone who stands, else at the start. Null when there are enough. Thrown balls disappear.
  spawn(beside) {
    if (this.list.length >= MOST) return null;
    this.clearBalls();
    const feet = beside.bonePosition(PELVIS), look = qrot(qyaw(beside.world.rot(beside._first)), [0, 0, 1]), yaw = Math.atan2(look[0], look[2]);
    feet[1] = this.world.groundAt(feet).y;
    const spot = beside.mode === 'balance' ? this.#room(feet, yaw) : null;
    const walker = this.#join(new Walker(this.rig, this.model, beside));
    if (spot) walker.reset(spot, yaw);
    else this.place(walker, START);
    return walker;
  }

  remove(walker) {
    if (this.list.length < 2) return;
    for (const other of this.list) other.calmDown();  // bodies change places
    walker.leave();
    this.list.splice(this.list.indexOf(walker), 1);
    [this.props.ragdoll] = this.list;
  }

  // Stands someone at a place, or next to it if somebody is there already
  place(walker, { feet, yaw }) {
    walker.reset(this.#room(feet, yaw, walker) ?? feet, yaw);
    walker.stuck = 0;
  }

  // Puts everything back, and everyone at the start
  reset() {
    this.clearBalls();
    this.props.reset();
    this.world.gravity = 9.81;
    this.list.forEach((walker, i) => walker.reset([0, 0, 1000 + 5 * i], 0));  // out of each other's way
    for (const walker of this.list) { this.limp(walker, false); this.place(walker, START); }
  }

  // No strength at all, when it falls over and stays down, or its power
  limp(walker, limp) {
    walker.limp = limp;
    walker.strength = limp ? 0 : walker.power;
  }

  // A spot near `feet` on the same level with nobody and nothing on it, else null
  #room(feet, yaw, except = null) {
    const side = [Math.cos(yaw), 0, -Math.sin(yaw)], ahead = [Math.sin(yaw), 0, Math.cos(yaw)], { world } = this;
    const taken = [...this.list.filter((other) => other !== except).map((other) => [other.bonePosition(PELVIS), 1]),
      ...this.props.list.map(({ body, size }) => [world.pos(body), 0.35 + Math.min(Math.max(...size), 0.5)])];
    for (const [aside, forward] of ROOM) {
      const spot = mad(mad(feet, side, aside), ahead, forward), hip = add(spot, [0, 0.9, 0]);
      if (taken.some(([[x, y, z], far]) => Math.hypot(x - spot[0], z - spot[2]) < far && Math.abs(y - hip[1]) < 2)) continue;
      const level = [[0, 0], [0.35, 0], [-0.35, 0], [0, 0.35], [0, -0.35]].every(([dx, dz]) => Math.abs(world.groundAt(add(hip, [dx, 0, dz])).y - spot[1]) < 0.12);
      if (level) return spot;
    }
    return null;
  }

  // Advances everyone. With `rescue`, whoever cannot get up is put back on their feet where they lie.
  step(dt, rescue = false, held = null) {
    this.list[0].step(dt);
    for (const walker of this.list) {
      const { mode } = walker;
      if (mode === 'balance' || walker.limp || walker === held) walker.stuck = 0;
      else if (mode !== 'fall') walker.stuck += dt;
      if (!rescue || walker.stuck < (walker.strength > 0.3 ? 12 : 3)) continue;
      const at = walker.bonePosition(PELVIS), look = qrot(qyaw(walker.world.rot(walker._first)), [0, 0, 1]);
      this.place(walker, { feet: [at[0], this.world.groundAt(add(at, [0, 0.5, 0])).y, at[2]], yaw: Math.atan2(look[0], look[2]) });
    }
  }

  // Lets someone punch what a ray points at if that is in reach or a step away, else whoever is that way, else the air
  punch(walker, eye, direction, force) {
    const chest = walker.bonePosition(CHEST), hit = this.pick(eye, direction, walker);
    if (hit && len(sub(hit.point, chest)) < 2.6) { walker.punch(hit.body, this.#within(hit.body, hit.point), force); return; }
    const way = hit ? sub(hit.point, chest) : [...direction];
    way[1] = 0;
    const ahead = len(way) > 1e-6 ? norm(way) : qrot(qyaw(walker.world.rot(walker._first)), [0, 0, 1]);
    let best = null, least = 1.9;
    for (const other of this.list) {
      const to = sub(other.bonePosition(CHEST), chest), far = len(to);
      if (other !== walker && far < least && dot(to, ahead) > 0.5 * far) { best = other; least = far; }
    }
    if (best) walker.punch(best._first + CHEST, [0, 0.1, 0], force);
    else walker.punch(-1, mad(chest, ahead, 5), force);
  }

  #within(body, point) { return qrotInv(this.world.rot(body), sub(point, this.world.pos(body))); }

  // ---- balls ----

  balls() { return this.list.flatMap(({ balls }) => balls); }
  clearBalls() { this.list[0].removeBalls(); }

  throwBall(from, velocity, radius, mass) {
    if (this.balls().length >= MAX_BALLS) this.clearBalls();
    this.list[0].addBall(from, velocity, radius, mass);
  }

  // ---- what the buttons in the world do, apart from 'go' ----

  press({ act, group }, walker) {
    const { world } = this;
    if (act === 'restore') this.props.reset(group);
    else if (act === 'gravity') world.gravity = world.gravity > 5 ? 1.62 : 9.81;
    else if (act === 'launch') {
      for (let b = 0; b < BONES; b++) world.setVel(walker._first + b, [0, 17, -2]);
      walker.mode = 'fall';
    } else if (act === 'rain') {
      const [x, , z] = walker.bonePosition(PELVIS);
      this.clearBalls();
      for (let i = 0; i < 14; i++) {
        const a = i * 2.39996, r = 0.55 * Math.sqrt(i);
        this.throwBall([x + r * Math.sin(a), 7 + 0.9 * i, z + r * Math.cos(a)], [0, -2, 0], 0.13 + 0.03 * (i % 3), 2.5);
      }
    } else if (act === 'cannon') {
      const way = sub(walker.bonePosition(CHEST), CANNON), time = len(way) / 19;
      this.throwBall(mad(CANNON, way, 0.9 / len(way)), [way[0] / time, way[1] / time + world.gravity * time / 2, way[2] / time], 0.15, 7);
    }
  }

  // The nearest character or thing under a ray: { walker, bone, body, point, distance }, without the first two for a thing; else null
  pick(eye, direction, except = null) {
    const hits = this.list.filter((walker) => walker !== except).map((walker) => {
      const hit = walker.raycast(eye, direction);
      return hit && { ...hit, walker, body: walker._first + hit.bone };
    });
    return [...hits, this.props.raycast(eye, direction)].filter(Boolean).sort((a, b) => a.distance - b.distance)[0] ?? null;
  }
}

// The middle of a character's head
export const headOf = (walker) => walker.world.pos(walker._first + HEAD);
// What a portrait shows: from the chest to the top of the head
export function bustOf(walker) {
  const bottom = walker.bonePosition(CHEST), neck = walker.bonePosition(HEAD), middle = headOf(walker);
  return { bottom, top: mad(middle, norm(sub(middle, neck)), len(sub(middle, neck)) * 1.15) };
}
