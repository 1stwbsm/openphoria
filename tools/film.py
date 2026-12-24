"""Renders what film.mjs simulated:

    blender -b --python-exit-code 1 --python tools/film.py -- scene.json out.mp4 [--size 1920x1080] [--frames 0,60,90] [--part 1/3]

--frames writes stills next to the video instead; --part renders only a share of the frames, to be run
side by side; film.sh does that. Pictures go to out.mp4.frames/, then ffmpeg makes the video.
"""
import json, os, subprocess, sys
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
args = sys.argv[sys.argv.index("--") + 1:]
option = lambda name, default: args[args.index(name) + 1] if name in args else default
film, out = json.load(open(args[0])), os.path.abspath(args[1])
width, height = map(int, option("--size", "1920x1080").split("x"))
C = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])  # Y up to Z up
at = lambda p: Vector((p[0], -p[2], p[1]))

# camera per scene: offset from what it follows, focal length, height it looks at, how much it follows (x, z)
VIEWS = {"stand": ((1.7, 1.25, 4.3), 46, .88, 0), "ball": ((3.3, 1.35, 3.7), 42, .92, .6),
         "stairs": ((5.0, 1.7, 5.2), 34, 0, 1), "crash": ((7.4, 1.8, 1.2), 34, .8, .9)}
ORBIT = {"stand": 70}  # degrees the camera turns during the scene

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene

def material(name, color, rough, metal=0):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough; b.inputs["Metallic"].default_value = metal
    return m

def tiles(m, color, line, size, wide):
    """Thin lines on a grid in world space."""
    t = m.node_tree; new = t.nodes.new; g = new("ShaderNodeNewGeometry"); x = new("ShaderNodeSeparateXYZ"); t.links.new(g.outputs["Position"], x.inputs[0]); last = None
    for axis in "XY":
        a = new("ShaderNodeMath"); a.operation = "PINGPONG"; a.inputs[1].default_value = size / 2; t.links.new(x.outputs[axis], a.inputs[0])
        b = new("ShaderNodeMath"); b.operation = "LESS_THAN"; b.inputs[1].default_value = wide / 2; t.links.new(a.outputs[0], b.inputs[0])
        if last: c = new("ShaderNodeMath"); c.operation = "MAXIMUM"; t.links.new(last.outputs[0], c.inputs[0]); t.links.new(b.outputs[0], c.inputs[1]); last = c
        else: last = b
    mix = new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.inputs["A"].default_value = (*color, 1); mix.inputs["B"].default_value = (*line, 1)
    t.links.new(last.outputs[0], mix.inputs["Factor"]); t.links.new(mix.outputs["Result"], t.nodes["Principled BSDF"].inputs["Base Color"])

# ---- cast: pose bones get exactly the matrices that the runtime gave
glb = os.path.join(ROOT, "assets/DEFAULT.GLB"); cast = []
raw = open(glb, "rb").read(); doc = json.loads(raw[20:20 + int.from_bytes(raw[12:16], "little")]); names = [n.get("name") for n in doc["nodes"]]
from_model = np.array(film["fromModel"]).reshape(4, 4).T
for i in range(len(film["frames"][0]["nodes"])):
    before = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=glb)
    new = [o for o in bpy.data.objects if o not in before]; rig = next(o for o in new if o.type == "ARMATURE")
    for o in new: o.hide_render = o.type != "MESH" or o.name.startswith("Icosphere")
    skin = next(o for o in new if o.type == "MESH" and not o.name.startswith("Icosphere"))
    if i:  # the second one is blue where the first is orange
        m = skin.material_slots[0].material; t = m.node_tree; inp = t.nodes["Principled BSDF"].inputs["Base Color"]; source = inp.links[0].from_socket
        h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Hue"].default_value = .05; h.inputs["Saturation"].default_value = 1.0; t.links.new(source, h.inputs["Color"]); t.links.new(h.outputs[0], inp)
    bones = [b for b in rig.pose.bones]; rest = {b.name: np.array(b.bone.matrix_local) for b in bones}
    rest_world = {}
    for k, n in enumerate(doc["nodes"]):
        for c in n.get("children", []): rest_world.setdefault("parent", {})[c] = k
    def rest_of(k):
        n = doc["nodes"][k]; m = np.eye(4); m[:3, 3] = n.get("translation", [0, 0, 0]); p = rest_world.get("parent", {}).get(k)  # this rig has no rotations
        return m if p is None else rest_of(p) @ m
    inverse = {b.name: np.linalg.inv(rest_of(names.index(b.name))) for b in bones}
    cast.append((rig, bones, rest, inverse)); rig.matrix_world = Matrix.Identity(4)

def pose(frame):
    for (rig, bones, rest, inverse), flat in zip(cast, film["frames"][frame]["nodes"]):
        M = np.array(flat).reshape(-1, 4, 4).transpose(0, 2, 1); now = {}
        for b in bones:  # parents come first
            now[b.name] = C @ from_model @ M[names.index(b.name)] @ inverse[b.name] @ C.T @ rest[b.name]
            p = b.parent; local = now[b.name] if p is None else np.linalg.inv(now[p.name]) @ now[b.name]
            offset = rest[b.name] if p is None else np.linalg.inv(rest[p.name]) @ rest[b.name]
            b.matrix_basis = Matrix(np.linalg.inv(offset) @ local)
    for k, o in enumerate(balls):
        here = k < len(film["frames"][frame]["balls"]); o.hide_render = not here
        if here:
            x, y, z, r, qx, qy, qz, qw = film["frames"][frame]["balls"][k]; o.location = at((x, y, z)); o.scale = (r, r, r); o.rotation_quaternion = Quaternion((qw, qx, -qz, qy))

# ---- set
floor = material("floor", (.5, .5, .5), .55); tiles(floor, (.30, .32, .35), (.20, .215, .24), 1, .012)
bpy.ops.mesh.primitive_plane_add(size=160); bpy.context.object.data.materials.append(floor)
concrete, edge = material("concrete", (.40, .41, .43), .7), material("edge", (.80, .20, .03), .5)
def box(c, h, m, bevel=.008):
    bpy.ops.mesh.primitive_cube_add(size=2, location=at(c)); o = bpy.context.object; o.scale = (h[0], h[2], h[1]); bpy.ops.object.transform_apply(location=False, rotation=False)
    b = o.modifiers.new("b", "BEVEL"); b.width = bevel; b.segments = 3; o.data.materials.append(m)
for c, h in film["boxes"]:
    box(c, h, concrete); box((c[0], c[1] + h[1] - .012, c[2] + h[2] - .010), (h[0] - .01, .0125, .0115), edge, .003)
balls = []
for _ in range(max(len(f["balls"]) for f in film["frames"])):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=64, ring_count=32); o = bpy.context.object; bpy.ops.object.shade_smooth(); o.rotation_mode = "QUATERNION"
    o.data.materials.append(material("ball", (.80, .17, .02), .4)); o.data.materials.append(material("band", (.02, .02, .025), .5)); balls.append(o)
    for p in o.data.polygons: p.material_index = int(abs(p.center.z) < .12 or abs(p.center.x) < .10)

world = bpy.data.worlds.new("w"); sc.world = world; world.use_nodes = True; bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.50, .56, .64, 1); bg.inputs[1].default_value = .55
sun = bpy.data.lights.new("sun", "SUN"); sun.energy = 3.4; sun.angle = np.radians(3); sun.color = (1, .95, .88); o = bpy.data.objects.new("sun", sun); sc.collection.objects.link(o); o.rotation_euler = (np.radians(42), np.radians(12), np.radians(38))
rim = bpy.data.lights.new("rim", "SUN"); rim.energy = 1.1; rim.angle = np.radians(12); rim.color = (.75, .86, 1); o = bpy.data.objects.new("rim", rim); sc.collection.objects.link(o); o.rotation_euler = (np.radians(-62), np.radians(8), np.radians(20))
# distance haze hides the edge of the floor
t = floor.node_tree; ray, mix, sky = t.nodes.new("ShaderNodeCameraData"), t.nodes.new("ShaderNodeMixShader"), t.nodes.new("ShaderNodeEmission")
ramp = t.nodes.new("ShaderNodeMapRange"); ramp.inputs["From Min"].default_value = 9; ramp.inputs["From Max"].default_value = 34; ramp.interpolation_type = "SMOOTHSTEP"
sky.inputs[0].default_value = (.50, .56, .64, 1); sky.inputs[1].default_value = .55; output = t.nodes["Material Output"]
t.links.new(ray.outputs["View Distance"], ramp.inputs["Value"]); t.links.new(ramp.outputs[0], mix.inputs[0]); t.links.new(t.nodes["Principled BSDF"].outputs[0], mix.inputs[1]); t.links.new(sky.outputs[0], mix.inputs[2]); t.links.new(mix.outputs[0], output.inputs["Surface"])

# ---- camera: follows the average of the cast, smoothed both ways in time
offset, lens, look_height, follow = VIEWS[film["name"]]
path = np.array([np.mean(f["centre"], 0) for f in film["frames"]])
if film["name"] == "crash":  # the one that gets hit, then both
    one, both = np.array([f["centre"][0] for f in film["frames"]]), path; near = np.abs(both - one).max(1) < .45; hit = int(np.argmax(near)) if near.any() else 0
    path = np.where(np.arange(len(one))[:, None] < hit, one, both)
if film["name"] == "stairs": path[:, 1] = np.maximum(path[:, 1], .5)
else: path[:, 1] = 0
def smooth(a, n=45):
    k = np.hanning(2 * n + 1); k /= k.sum(); return np.stack([np.convolve(np.pad(c, n, "edge"), k, "valid") for c in a.T], 1)
path = path[0] + (smooth(path) - path[0]) * follow
cam = bpy.data.cameras.new("c"); cam.lens = lens; camera = bpy.data.objects.new("c", cam); sc.collection.objects.link(camera); sc.camera = camera

def aim(frame):
    p = path[frame]; target = at((p[0], p[1] + look_height, p[2])); turn = np.radians(ORBIT.get(film["name"], 0)) * (frame / len(path) - .5); c, s = np.cos(turn), np.sin(turn)
    camera.location = at((p[0] + offset[0] * c + offset[2] * s, p[1] + offset[1], p[2] - offset[0] * s + offset[2] * c))
    camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()

sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 24; sc.eevee.use_raytracing = True
sc.render.resolution_x, sc.render.resolution_y = width, height; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = .35
sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 96

def encode(folder):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(film["fps"]), "-i", f"{folder}/%05d.jpg", "-c:v", "libx264", "-preset", "slow", "-crf", "18",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)

def render(frame, path):
    pose(frame); aim(frame); sc.render.filepath = path; bpy.ops.render.render(write_still=True)

count = len(film["frames"])
if "--frames" in args:
    for f in map(int, option("--frames", "0").split(",")): render(f, f"{out}.{f:04d}.jpg")
else:
    folder = out + ".frames"; os.makedirs(folder, exist_ok=True); part, parts = map(int, option("--part", "1/1").split("/"))
    for f in range(part - 1, count, parts): render(f, f"{folder}/{f:05d}.jpg")
    if parts == 1:
        encode(folder)
        print("wrote", out)
