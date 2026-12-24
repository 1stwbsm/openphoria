// World space is metres with +Y up; a character faces +Z at yaw 0. Quaternions are x, y, z, w.
// Matrices are 16 numbers, column-major.

export type Vec3 = ArrayLike<number> & Iterable<number>;
export type Quat = ArrayLike<number> & Iterable<number>;
export type Mode = 'balance' | 'fall' | 'down' | 'rise';

/** The bodies in order. Wherever a bone is asked for, it is an index into this list. */
export const BONES: readonly [
  'pelvis', 'abdomen', 'chest', 'head',
  'upper_arm_l', 'forearm_l', 'hand_l', 'upper_arm_r', 'forearm_r', 'hand_r',
  'thigh_l', 'shin_l', 'foot_l', 'thigh_r', 'shin_r', 'foot_r',
];

// ---- files ----

export interface GlbNode {
  name: string;
  /** -1 for a root */
  parent: number;
  children: number[];
  /** Rest pose */
  local: number[];
  world: number[];
}
export interface Glb {
  nodes: GlbNode[];
  /** The joints of the first skin, else empty */
  joints: number[];
  json: any;
  bin: Uint8Array;
}
/** Throws if the file is not a valid GLB. */
export function parseGlb(data: ArrayBuffer | ArrayBufferView): Glb;
/** Tightly packed, with normalised integers as floats. */
export function readAccessor(glb: Glb, index: number): { array: ArrayLike<number>; count: number; size: number };

/** The networks of a MODEL.BIN */
export interface Model {
  readonly nets: readonly (readonly [name: string, net: { readonly sizes: readonly number[] }])[];
}
/** Throws if the file is damaged. */
export function parseModel(data: ArrayBuffer | ArrayBufferView): Model;

export interface Bone {
  name: string;
  parent: number;
  /** Reference pose, metres */
  pos: number[];
  tip: number[];
  radius: number;
  /** Fraction of the total */
  mass: number;
  /** Rotation vectors in the joint frame, radians */
  min: number[];
  max: number[];
  rest: number[];
  /** N m / rad */
  stiffness: number;
  /** N m */
  torque: number;
  aliases: string[];
}
export interface Skeleton { bones: Bone[]; height: number; mass: number }
export interface RigMap {
  skel: Skeleton;
  /** Bone name -> node name, for rigs whose bones are not found by themselves */
  nodes: Map<string, string>;
}
/** Takes the text of a RIGMAP.JSON or the parsed object. Throws if it is not valid. */
export function parseRigMap(source: string | object): RigMap;

/** A character: the canonical skeleton fitted to a model. Any number of ragdolls may share one. */
export class Rig {
  private constructor();
  /** Throws, naming the bones it could not find. */
  static fromGlb(glb: Glb, map: RigMap): Rig;
  /** No model: the default proportions and no nodes. */
  static fromMap(map: RigMap): Rig;
  readonly skel: Skeleton;
  /** Per bone: its node, or -1 if the rig has no such bone */
  readonly nodeOf: number[];
  /** Per node: the bone that carries it, or -1 for nodes above the pelvis */
  readonly bodyOf: number[];
  /** The matrix from the model's own units and axes, in which nodeWorld is, to world metres; and its inverse */
  readonly fromModel: number[];
  readonly toModel: number[];
}

// ---- simulation ----

/** The surroundings of a ragdoll, or of several that share them. */
export class World {
  /** m/s², downwards */
  gravity: number;
  /** The plane is dot(normal, p) = offset, solid below. Returns its index. */
  addPlane(normal: Vec3, offset: number, friction: number): number;
  addBox(center: Vec3, rotation: Quat, halfExtents: Vec3, friction: number): number;
  /** Removes all planes and boxes. */
  clearStatics(): void;
  /** The highest static surface straight below a point; hit is false if there is none. */
  groundAt(from: Vec3): { y: number; n: number[]; hit: boolean };
}

export interface Ball { readonly pos: number[]; readonly radius: number; readonly body: number }
export interface RayHit { bone: number; point: number[]; distance: number }

export class Ragdoll {
  /** Stands at the origin at first. Without a model only the joint springs act. Throws if the model does not fit this version.
   * With `other` it joins the world of that ragdoll: the two collide, and step() of either advances both. Add balls only
   * after the last ragdoll. */
  constructor(rig: Rig, model: Model | null, other?: Ragdoll | null);
  readonly rig: Rig;
  readonly world: World;
  readonly mode: Mode;
  readonly balls: readonly Ball[];
  /** 0 limp .. 1 full */
  strength: number;
  /**
   * World matrices of the GLB's nodes, 16 floats each, in the model's own units and axes (see Rig.fromModel).
   * Always the same array; step, reset and setPoseFromNodes update it.
   */
  readonly nodeWorld: Float32Array;

  /** Advances by dt seconds, at most 0.25, in fixed ticks of 1/60 s with interpolated output. */
  step(dt: number): void;
  /** Standing at rest, with the feet at this point. */
  reset(feet: Vec3, yaw: number): void;
  /** Takes over from animation: flat node world matrices now and dt seconds before. `before` may be null for no motion. */
  setPoseFromNodes(now: Float32Array | Float64Array | number[], before: Float32Array | Float64Array | number[] | null, dt: number): void;

  /** The position of the bone's joint, metres. */
  bonePosition(bone: number): number[];
  /** An impulse in N s. A hard one also makes a hand reach for the spot. */
  hit(bone: number, worldPoint: Vec3, impulse: Vec3): void;
  /** The first bone that a ray hits. */
  raycast(origin: Vec3, direction: Vec3): RayHit | null;
  /** Pulls this point of the body towards a target until released. */
  grab(bone: number, worldPoint: Vec3): void;
  moveGrab(worldTarget: Vec3): void;
  release(): void;

  /** A dynamic ball that collides with the character. Returns its body. */
  addBall(position: Vec3, velocity: Vec3, radius: number, mass: number): number;
  removeBalls(): void;
}
