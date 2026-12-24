# openphoria

Active ragdolls that try to stay on their feet. An open source take on what NaturalMotion's *euphoria*
made famous: characters that are simulated rather than animated, that step to catch their balance, reach
for where they were hit, put their arms out when they fall, and try to get up again.

* **Learned control.** Small neural networks for balance, falling and getting up drive
  torque-limited joints. They were trained with reinforcement learning in the same simulation that ships.
* **Any humanoid rig.** Swap `assets/DEFAULT.GLB` for your own model. Bones are matched by name or by
  shape, proportions are measured from the rig, and the networks were trained on random bodies.
* **Native and web.** A C++17 library with a C API, and a plain JavaScript version for the browser.
  Both have no dependencies and compute bit-identical results.

## Try it

**[Play the demo in your browser](https://1stwbsm.github.io/openphoria/)**, on a computer with a keyboard.

Or download it from the [latest release](https://github.com/1stwbsm/openphoria/releases/latest): one file for Windows or Linux,
or a zip for the browser, where you open its `index.html`. Or, from a copy of this repository:

```sh
nix run .#demo                  # in the browser; or: node examples/web/serve.mjs
nix run .#native                # the same as a native program, on Linux
```

Click to punch, drag a ragdoll or a thing to pull it, drag the background to look around. Drop a `.glb` on the page or window to use your own character.

| Key | |
|---|---|
| W A S D, Shift | walk, run |
| Space | jump |
| E | press the button you stand next to |
| R | go limp, and back to the strength that is set |
| N | spawn another ragdoll, up to eight |
| Backspace | put everything and everyone back |
| T, 1 to 6, 0 | teleport to the tube slide, brick slide, long stairs, giant steps, spiral stairs, concrete drop, pool drop, playground |
| V | detach the camera: W A S D fly it, E and Q move it up and down, Shift makes it faster, the wheel changes the speed. V again returns to the ragdoll |
| B, F | throw a ball, shove your own ragdoll |
| G, P | slow motion, pause |

With more than one ragdoll, each has a card with its portrait. The camera and the keys follow the one whose card you click.

A punch goes to what you click if it is within a step or two, else to the nearest ragdoll that way, else into the air. The ragdoll
turns and steps up to its target first. The slider "Punch and shove" sets how hard it hits.

The panel at the bottom left shows the network that is in control: what it sees, how its two hidden layers respond, the
strongest connections at that moment, and what it decides for each joint. Orange is positive, blue negative.

### Walking in the demo

**W A S D** walks relative to the camera, and **Shift** runs. The networks only know how to stand, fall and get up, so
`examples/web/walker.js` lays walking over them. Nothing pushes the character along: it plans footsteps, and the leg on the ground
carries the weight and drives the body forward through the grip of the foot. The only outside help is a weak torque that
keeps the hips and chest upright. A hard hit takes that away, and the character falls and gets up as usual.
A jump works the same way: it crouches, pushes off with its feet, draws up its legs and gives way as it lands. While running it
first waits for a foot to come down in front. Below two thirds of its strength it stays on the ground.
The map, with its slides, stairs, bricks, pool and buttons, is in `examples/web/scenes.js`.

### A copy that runs anywhere

`node tools/make_standalone.mjs [folder]` puts the demo, runtime, networks, character and rig map in one folder,
`standalone/` by default. Move it anywhere, then double-click its `index.html` or serve it from any web server.
Run it again after a change.

### The native demo, as one file

`nix build .#portable` makes `openphoria-demo-linux-x86_64` and `openphoria-demo-windows-x86_64.exe`. Each has the networks,
character and map inside, needs nothing installed besides a graphics driver with OpenGL 3.3, and writes no files.
The Linux one needs glibc 2.28 (2018) or later and X11 or XWayland.
Without Nix, see [`examples/native/build.sh`](examples/native/build.sh). After a change to the map or the shaders of the web demo,
run `node tools/make_native_data.mjs`.

## Use it

JavaScript:

```js
import { parseGlb, parseModel, parseRigMap, Ragdoll, Rig } from 'openphoria';

const rig = Rig.fromGlb(parseGlb(glbBytes), parseRigMap(rigmapText));
const ragdoll = new Ragdoll(rig, parseModel(modelBytes));
ragdoll.world.addPlane([0, 1, 0], 0, 0.9);
ragdoll.reset([0, 0, 0], 0);

// every frame
ragdoll.step(dt);
draw(ragdoll.nodeWorld);        // a world matrix per GLB node
ragdoll.hit(2, point, [0, 0, 120]);   // bone, world position, impulse in N s
```

C, C++ and anything with a C FFI (see [`openphoria.h`](src/runtime/native/openphoria.h)):

```c
op_model* model = op_model_load(bin, bin_size);
op_ragdoll* r = op_ragdoll_create(model, rigmap, rigmap_size, glb, glb_size);
op_add_plane(r, (float[]){0, 1, 0}, 0, 0.9f);
op_reset(r, (float[]){0, 0, 0}, 0);

op_step(r, dt);
op_get_nodes(r, matrices);
```

A second ragdoll can join the world of the first, `new Ragdoll(rig, model, first)` or
`op_ragdoll_create_beside`. They collide, and stepping one advances both.

To take over from an animation, pass the node matrices of the last two frames to `op_set_pose` or
`setPoseFromNodes`: the ragdoll starts in that pose with that motion.

## Layout

| path | |
|---|---|
| `src/gp` | general purpose code: math, JSON, GLB |
| `src/runtime` | the runtime, `native` and `js` |
| `src/train` | training and evaluation |
| `build/MODEL.BIN` | the trained networks |
| `assets/DEFAULT.GLB` | the default character |
| `assets/RIGMAP.JSON` | the reference pose, joint limits, strengths and bone names |

[DESIGN.md](DESIGN.md) explains the conventions and file formats.

## Build

```sh
nix build                       # the native library
nix develop                     # a shell with every tool
nix flake check                 # all tests
```

Without Nix, any C++17 compiler and CMake will do. Use `out/`, as `build/` holds the model:

```sh
cmake -B out -DCMAKE_BUILD_TYPE=Release && cmake --build out -j && ctest --test-dir out
```

## Your own character

Replace `assets/DEFAULT.GLB`, or pass another file at run time. The rig needs a pelvis, a spine, a neck or
head, and upper and lower arms and legs. T-poses, A-poses, centimetres and Z-up are all handled. If a bone
isn't found, name it in `RIGMAP.JSON`:

```json
"nodes": { "pelvis": "Bone_017", "thigh_l": "Bone_042" }
```

RIGMAP.JSON describes the reference pose that every rig is compared with. Its limits, stiffness and torque
values shape how the body moves; large changes call for retraining.
