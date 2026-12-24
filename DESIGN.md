# openphoria design

## Layout
| path | contents |
|---|---|
| `src/gp/` | General purpose code, one `.hpp` and one `.js` per module: `math`, `json` (C++ only), `glb` |
| `src/runtime/native/` | The compiled runtime (C++17, C API in `openphoria.h`) |
| `src/runtime/js/` | The JS runtime (ES modules, no dependencies, browser and Node) |
| `src/train/` | PPO trainer, evaluation. Links the shipped native runtime |
| `build/MODEL.BIN` | The trained networks |
| `assets/` | `RIGMAP.JSON`, made by `tools/make_assets.py`, and `DEFAULT.GLB`, made with Blender by `tools/make_model.py` (shape in `mannequin.py`, paint in `livery.py`) |
| `examples/web/`, `tests/` | Demo and tests; walking (`walker.js`) exists only in the demo, not in the C++ or JS runtime |

CMake's build directory is `out/`, never `build/`.

## Conventions
* World space: metres, +Y up. A character faces +Z in its reference pose, so +X is its left.
* Quaternions are x,y,z,w. Matrices are column-major.
* 16 canonical bodies in `skeleton.hpp` order. Joint `i` connects body `i` to its parent.
* A body's rotation is identity in the RIGMAP reference pose.
* Joint rotations are rotation vectors in the joint frame. For arm bones that frame is the reference
  frame rotated about Z so that the bone lies on -Y. For all others it is the reference frame.
* Fixed tick 1/60 s, 4 physics substeps, policy every 2nd tick (30 Hz).

## Determinism
JS and native must give bit-identical trajectories. Runtime code therefore uses `double`, only
`+ - * / sqrt floor` plus `math.hpp`, the same operation order in both languages, and no libm
trigonometry. Compile with `-ffp-contract=off`, without `-ffast-math`.

## Style
Small and plain. C++17 / modern ES modules, 2-space indent, no third-party dependencies in `src/`.
Comments say why, not what. No speculative options.

## Collisions between body parts

Every two parts of a body collide unless a joint connects them, and so do the parts of different ragdolls. These capsules
are a little thicker than the bones (`cover` in `ragdoll.cpp`) to fit clothes and armour; the spheres that touch the
ground are not. Parts that are close in the rest pose may stay that close (`Pair::slack`), so any rig stands without
pushing itself apart. Parts of one body slide along each other without friction. If an attempt to get up takes longer
than 8 s, they stop colliding until the character stands, so that it cannot stay tangled.

## Nothing passes through anything

- **Contacts ahead of time**: two shapes get a contact as soon as they could meet within the substep, at the speed they have. At up to
  about 5 m/s that is the usual 2 cm, so slow motion, and what the networks learnt, is as without it.
- **Sides**: a contact knows its normal from the substep before. What was pushed past the middle of a wall, a box or a limb goes back out
  the way it came, not out on the other side.
- **Edges**: the middle sphere of a limb slides along it to where a box is nearest, so a rail or the edge of a step cannot sink in
  between two spheres.
- The rims of tubes are solid. In the demo, walls lead people into the middle of a tube, where its floor is level with the tower.

The `walls` scenario of the runtime tests checks these.

## Worlds

- **Tubes** (`addTube`) are smooth hollow pipes along evenly spaced points. Bodies touch the inside or the outside of the wall.
- **Boxes** (`setBox`) give a body flat faces towards other bodies. Everything else counts as a capsule.
- **Sleep**: a body put to sleep has no velocity and costs next to nothing until something faster than 0.3 m/s touches it, which wakes
  everything that rests on it as well. This is what makes a loose brick wall affordable.
- **Pairs**: once per step the world lists the pairs of bodies that could meet during it, and the substeps only look at those.
- Dropping fast counts as falling however upright the character is: from 5 times the speed scale, about 15 m/s for the default character.

## The two demos

`examples/web/scenes.js` and the shaders in `examples/web/renderer.js` are the source for both. `tools/make_native_data.mjs` writes them
to `examples/native/generated`, which `nix flake check` compares. `examples/native/player.cpp` is a port of `walker.js` and the moving
parts of `scenes.js` and `crew.js`, which spawns and removes ragdolls. Removing one moves the last one's bodies into its place in the
world, so everyone in the demo has the same rig.

- **Jumping** (`walker.js`) turns a push on the ground into the torques of hip, knee and ankle, like walking does, so the height comes
  from the legs. In the air it does not turn; each leg stretches for the ground below its own foot.
- **Punching** (`walker.js`) swings the arm with the same reach that protects the head in a fall. When the fist is out, the nearest
  thing on the line from the shoulder gets the force of the slider as an impulse, a prop at most 6 m/s worth of it.
- **Air in the tubes**: `calm` damps sideways motion, and from the point `jetFrom` on, `jet` brings everyone to one speed. That makes
  both launches of the brick slide the same for everyone. The mouth of the floating tube and the wall are placed where the
  flight ends up (`flightOf` in `scenes.js`), so a change to a ramp moves them along.
- **Supports** of the tubes are made as long as fits: `glassGap` measures how far a box is from the glass of every tube.
- **Frosted glass** (`renderer.js`): everything else is drawn first, and the tubes then show a blurred, tinted copy of that picture.
  Glass is not seen through glass.
- **Level of detail** (`detail.js`, `detail.cpp`, the vertex shader). Tubes, hills, trees, balls and barrels are coarse meshes. Near the
  camera the vertex shader splits each triangle and rounds it along the normals (Phong tessellation), into as many parts as keep it
  within half a pixel of its curve. WebGL2 has no tessellation stage, so a triangle is drawn as an instance of a flat patch that
  looks up its corners in a texture. Each edge gets its number of parts from the edge alone, the same on both sides, so there are
  no gaps; `tests/detail.test.mjs` checks the data behind this. Characters are split at most in two, and from 8 m on they step down
  to versions with fewer triangles, which are made from any `.glb` when it loads: vertices in the same cell of a grid become one,
  with cells smaller than a pixel. What is out of view is not drawn.
- **The network panel** (`brain.js`, `brain.cpp`) runs the network again on the same inputs and keeps its layers. While walking, planned
  footsteps replace the pose that the network decides on.

## Interfaces

### `src/gp/glb.hpp`, `src/gp/glb.js`
```cpp
struct GlbNode { std::string name; int parent; std::vector<int> children; M4 local, world; };  // rest pose
struct Glb { std::vector<GlbNode> nodes; std::vector<int> joints;  // joints of the first skin, else empty
             static Glb parse(const uint8_t* data, size_t size); };  // throws std::runtime_error
```
JS: `parseGlb(arrayBuffer)` returns `{ nodes, joints, json, bin }`, where nodes have the same fields, and
`readAccessor(glb, index)` returns `{ array, count, size }` (tightly packed, normalised integers as floats).

### `src/runtime/native/rig.hpp`, `src/runtime/js/rig.js`
```cpp
struct RigMap { Skeleton skel; std::map<std::string, std::string> nodes;  // canonical bone -> node name overrides
                static RigMap parse(const char* json, size_t size); };
struct Rig {
  Skeleton skel;                     // proportions of this character in the reference pose, metres
  int nodeOf[NUM_BONES];             // -1 when the rig has no such bone and it was synthesised
  std::vector<int> bodyOf;           // per node: the body that carries it, -1 for nodes above the pelvis
  static Rig fromGlb(const Glb&, const RigMap&);  // throws, naming the bones it could not find
  static Rig fromMap(const RigMap&);              // no model: just the default skeleton
  // pivot = world position of the joint at the bone's head (not the centre of mass)
  void toNodes(const V3* pivot, const Q4* rot, M4* nodeWorld) const;    // in the model's own units and axes
  void fromNodes(const M4* nodeWorld, V3* pivot, Q4* rot) const;        // inverse, for animation -> ragdoll
};
```
JS mirrors this: `parseRigMap(textOrObject)`, `Rig.fromGlb(glb, map)`, `Rig.fromMap(map)`, `skel.bones[i].pos` as arrays.

### `src/runtime/native/model.hpp`, `src/runtime/js/model.js`
```cpp
struct Net { std::vector<int> sizes;                       // in, hidden..., out
             std::vector<float> mean, invStd, outScale;
             std::vector<float> weights;                   // per layer: W[out][in] row-major, then b[out]
             void forward(const double* in, double* out) const; };
struct Model { std::vector<std::pair<std::string, Net>> nets; const Net* find(const std::string&) const;
               static Model parse(const uint8_t*, size_t); std::vector<uint8_t> serialize() const; };
```
`forward`: x = clamp((in - mean) * invStd, -5, 5); each hidden layer applies
`act(x) = x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x*x) / (27 + 9*x*x)`; the output is `clamp(y, -1, 1) * outScale`.

### `src/train/ppo.hpp`
```cpp
struct Env { virtual ~Env() = default;
             virtual void reset() = 0;                      // starts a new episode
             virtual void observe(float* obs) = 0;
             struct Step { float reward; bool terminal, timeout; };
             virtual Step step(const float* action) = 0; };  // action already clamped to [-1, 1]
struct Mirror { std::vector<int> index; std::vector<float> sign; };  // mirrored[i] = sign[i] * x[index[i]]
```

### `src/runtime/js/index.js`
```js
const model = parseModel(arrayBuffer), map = parseRigMap(text), glb = parseGlb(arrayBuffer);
const rig = Rig.fromGlb(glb, map);
const rd = new Ragdoll(rig, model);      // model may be null: PD control only
const second = new Ragdoll(rig, model, rd);  // in the same world: they collide, step() either one
rd.world.addPlane([nx,ny,nz], offset, friction); rd.world.addBox(center, quat, halfExtents, friction);
rd.reset([x, y, z], yaw);                // feet at this point, standing
rd.addBall(pos, vel, radius, mass);      // rd.balls: [{ pos, radius, body }]
rd.removeBalls();
rd.step(dt);                             // any dt, fixed ticks inside
rd.nodeWorld;                            // Float32Array, 16 per glb node, interpolated, updated by step and reset
rd.rig.fromModel;                        // matrix from the model's units and axes to world space
rd.hit(bone, worldPoint, impulse);       // bone is an index in BONES order; N s; also triggers the guard reflex
rd.raycast(origin, dir);                 // null or { bone, point, distance }
rd.grab(bone, worldPoint); rd.moveGrab(worldTarget); rd.release();
rd.strength = 1;                         // 0 limp .. 1 full
rd.mode;                                 // 'balance' | 'fall' | 'down' | 'rise'
rd.bonePosition(bone)                    // [x, y, z], metres
```

## Modes

`balance` until the pelvis or chest drops too low or tilts too far, then `fall`. After 0.6 s of lying still the
body goes `down`: it relaxes from its last pose. 0.7 s later it tries to `rise`, if the model has that network, for
at most 8 s before it rests and tries again. Whenever it is upright, `balance` takes over.

How loose the body is depends on the mode, not on the networks. In `fall`, muscle tone goes to 40 %, joint damping to
25 %, and the legs tuck on top of what the network asks for. In `balance`, damping is 30 % in the arms and 60 % in the
torso and head. These numbers are in `Ragdoll::drive` and `updateMode`, and can be changed without training again.

## Videos

`tools/film.sh <scene> <out.mp4>` simulates a scene of `tools/film.mjs` with the JS runtime and renders it with
Blender. The scenes choose where things start and what is thrown; the rest is simulated.
