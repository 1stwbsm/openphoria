"""Builds assets/DEFAULT.GLB in Blender:

    blender -b --python tools/make_model.py [-- --size 2048] [--pictures DIR]

The mesh comes from mannequin.py, the paint from livery.py and the skeleton from
make_assets.py. Blender reduces the mesh, unwraps it and bakes ambient occlusion.
"""
import json, os, struct, sys, tempfile, time
import bpy
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutils import Matrix, Vector
import livery, mannequin as M
from make_assets import ROOT, bones

START = time.time()
def log(*a): print(f"[{time.time() - START:5.1f}s]", *a, flush=True)

def to_blender(name, v, f):
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f.tolist()); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob

def decimated(v, f, triangles):
    """Collapse edges where the surface is flat. Returns triangles."""
    ob = to_blender("tmp", v, f)
    t = ob.modifiers.new("t", "TRIANGULATE")
    d = ob.modifiers.new("d", "DECIMATE"); d.ratio = min(1, triangles / (2 * len(f)))
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = ev.to_mesh()
    me.calc_loop_triangles()
    v2 = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v2)
    f2 = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", f2)
    ev.to_mesh_clear(); bpy.data.objects.remove(ob)
    return v2.reshape(-1, 3), f2.reshape(-1, 3)

def compact(v, f):
    used = np.unique(f); m = np.full(len(v), -1); m[used] = np.arange(len(used))
    return v[used], m[f]

def build_parts():
    parts, hide = [], []
    for name, bone, f, under, lo, hi, h, tris, mirrored, mat in M.shells():
        v, q = M.mesh(f, lo, hi, h)
        if under is not None:                      # drop the inside, which the suit hides
            deep = under(v) < (-.0085 if f in (M.chest, M.pauldron, M.upper_arm) else -.0025); q = q[~deep[q].all(1)]; v, q = compact(v, q)
        v, t = decimated(v, q, tris); v = M.settle(f, v, 1)
        n = M.normals(f, v)
        if mirrored:
            m = np.array([-1, 1, 1], np.float32); l, r = (bone, bone) if bone == "head" else (bone + "_l", bone + "_r")
            parts += [(name + "_l", l, mat, v, n, t), (name + "_r", r, mat, v * m, n * m, t[:, ::-1])]
        else: parts.append((name, bone, mat, v, n, t))
        if mat == M.SHELL and under is not None: hide.append((f, mirrored, lo, hi))
        log(f"{name:11s} {len(t):5d} triangles")
    v, q = M.mesh(M.suit, (-.60, .02, -.13), (.60, 1.60, .15), .005)
    s = (np.abs(v) - np.float32(M.SHOULDER)) @ np.float32(M.ARM)
    out = ((np.abs(v[:, 0]) > .3) & (s > .553)) | (v[:, 1] < .060)         # gloves and shoes take over
    for f, mirrored, lo, hi in hide:                                        # and what lies well under a shell
        p = v * np.float32([1, 1, 1]); p[:, 0] = np.abs(p[:, 0]); inside = np.all((p > np.array(lo) - .01) & (p < np.array(hi) + .01), 1)
        k = np.flatnonzero(inside); n = M.normals(M.suit, p[k])
        cover = np.ones(len(k), bool); reach = .013
        if f in (M.chest, M.pauldron): cover = np.linalg.norm(p[k] - M.SHOULDER, axis=1) > .165  # a raised arm bares the shoulder
        a = np.cross(n, [.3, .9, .2]); a /= np.linalg.norm(a, axis=1)[:, None]; b = np.cross(n, a)
        for x, y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)): cover &= f((p[k] + n * .002 + reach * (x * a + y * b)).astype(np.float32)) < .002
        out[k[cover]] = True
    q = q[~out[q].all(1)]; v, q = compact(v, q)
    v, t = decimated(v, q, 7000)
    parts.append(("suit", None, M.RUBBER, v, M.normals(M.suit, v), t))
    log(f"suit        {len(t):5d} triangles; total {sum(len(p[5]) for p in parts)}")
    return parts

# ---------------------------------------------------------------- unwrapping and textures

def unwrap(parts):
    """Joins the parts, unwraps them and returns vertex arrays split along the UV seams."""
    v = np.concatenate([p[3] for p in parts]); n = np.concatenate([p[4] for p in parts])
    base = np.cumsum([0] + [len(p[3]) for p in parts]); t = np.concatenate([p[5] + b for p, b in zip(parts, base)])
    ob = to_blender("mannequin", v, t); me = ob.data
    me.polygons.foreach_set("use_smooth", np.ones(len(t), bool)); me.normals_split_custom_set_from_vertices(n.tolist())
    bpy.context.view_layer.objects.active = ob; ob.select_set(True); me.uv_layers.new(name="uv")
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=np.radians(62), island_margin=.0, area_weight=.2)
    bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, margin_method="FRACTION", margin=.0012)
    bpy.ops.object.mode_set(mode="OBJECT")
    me.calc_tangents(uvmap="uv"); k = len(me.loops)
    def get(items, name, size, kind=np.float32): a = np.empty(k * size, kind); items.foreach_get(name, a); return a.reshape(-1, size) if size > 1 else a
    vi, tan, sign, uv = get(me.loops, "vertex_index", 1, np.int32), get(me.loops, "tangent", 3), get(me.loops, "bitangent_sign", 1), get(me.uv_layers["uv"].data, "uv", 2)
    key = np.column_stack([vi, np.round(uv * 65536).astype(np.int64), sign > 0]); _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    back = back.ravel(); T = np.zeros((len(first), 3), np.float32); np.add.at(T, back, tan)
    N = n[vi[first]]; T -= (T * N).sum(1)[:, None] * N; T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]
    part = np.repeat(np.arange(len(parts)), [len(p[3]) for p in parts])[vi[first]]
    log(f"unwrapped: {len(first)} vertices, {len(t)} triangles")
    return ob, dict(P=v[vi[first]], N=N, T=np.column_stack([T, np.where(sign[first] > 0, 1, -1)]).astype(np.float32),
                    uv=np.column_stack([uv[first, 0], 1 - uv[first, 1]]).astype(np.float32), part=part, tris=back.reshape(-1, 3))

def rasterise(mesh, size):
    """The triangle and barycentric coordinates under the centre of every texel."""
    face = np.full((size, size), -1, np.int32); bary = np.zeros((size, size, 2), np.float32)
    corners = mesh["uv"][mesh["tris"]] * size - .5
    lo, hi = np.maximum(np.ceil(corners.min(1) - .01), 0).astype(int), np.minimum(np.floor(corners.max(1) + .01), size - 1).astype(int)
    a = corners[:, 0]; e1, e2 = corners[:, 1] - a, corners[:, 2] - a; det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    for i in np.flatnonzero((np.abs(det) > 1e-9) & (hi >= lo).all(1)):
        x = np.arange(lo[i, 0], hi[i, 0] + 1) - a[i, 0]; y = (np.arange(lo[i, 1], hi[i, 1] + 1) - a[i, 1])[:, None]
        b1, b2 = (x * e2[i, 1] - y * e2[i, 0]) / det[i], (y * e1[i, 0] - x * e1[i, 1]) / det[i]
        m = (b1 >= -1e-3) & (b2 >= -1e-3) & (b1 + b2 <= 1.001); at = slice(lo[i, 1], hi[i, 1] + 1), slice(lo[i, 0], hi[i, 0] + 1)
        face[at][m] = i; bary[at][m] = np.stack([b1[m], b2[m]], 1)
    return face, bary

def bleed(image, known, steps=10):
    """Grows the islands outwards, so that filtering finds no background at the seams."""
    for _ in range(steps):
        total, count = np.zeros_like(image), np.zeros(known.shape, np.float32)
        for ax, d in ((0, 1), (0, -1), (1, 1), (1, -1)):
            k = np.roll(known, d, ax); total += np.roll(image, d, ax) * k[..., None]; count += k
        new = ~known & (count > 0); image[new] = total[new] / count[new][:, None]; known = known | new
    return image

def bake_occlusion(ob, size):
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.samples = 48; sc.cycles.use_denoising = False
    if sc.world is None: sc.world = bpy.data.worlds.new("w")
    sc.world.light_settings.distance = .10
    mat = bpy.data.materials.new("bake"); mat.use_nodes = True; ob.data.materials.append(mat)
    im = bpy.data.images.new("ao", size, size, float_buffer=True); node = mat.node_tree.nodes.new("ShaderNodeTexImage"); node.image = im; mat.node_tree.nodes.active = node
    sc.render.bake.margin = 0; bpy.ops.object.bake(type="AO", margin=6)
    a = np.empty(size * size * 4, np.float32); im.pixels.foreach_get(a); a = a.reshape(size, size, 4)[::-1, :, 0]
    for _ in range(2): a = (2 * a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 6
    log("occlusion baked"); return a

def textures(parts, mesh, ob, size):
    face, bary = rasterise(mesh, size); known = face >= 0; log(f"rasterised, {known.mean():.0%} of the texture used")
    ao = bake_occlusion(ob, size // 2).repeat(2, 0).repeat(2, 1)
    yy, xx = np.nonzero(known); f, b = face[yy, xx], bary[yy, xx]; owner = mesh["part"][mesh["tris"][f, 0]]
    w = np.column_stack([1 - b.sum(1), b]).astype(np.float32)
    color, rough, bump = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32)
    order = np.argsort(owner, kind="stable"); cut = np.searchsorted(owner[order], np.arange(len(parts) + 1))
    for i, (name, *_ ) in enumerate(parts):
        side = -1 if name.endswith("_r") else 1; short = name[:-2] if name[-2:] in ("_l", "_r") else name
        for k in np.array_split(order[cut[i]:cut[i + 1]], 1 + (cut[i + 1] - cut[i]) // 400000):
            c = mesh["tris"][f[k]]; at = lambda a: np.einsum("ij,ijk->ik", w[k], a[c][..., :3])
            P, N, T = at(mesh["P"]), at(mesh["N"]), at(mesh["T"]); N /= np.linalg.norm(N, axis=1)[:, None]
            T -= (T * N).sum(1)[:, None] * N; T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]; B = np.cross(N, T) * mesh["T"][c[:, 0], 3:]
            e = .0003; coat = livery.finish(livery.paint(short, side, P), P)
            dt = (livery.paint(short, side, P + e * T).h - livery.paint(short, side, P - e * T).h) / (2 * e)
            db = (livery.paint(short, side, P + e * B).h - livery.paint(short, side, P - e * B).h) / (2 * e)
            n = np.column_stack([-dt, -db, np.ones(len(k))]); n /= np.linalg.norm(n, axis=1)[:, None]
            color[yy[k], xx[k]] = coat.c; rough[yy[k], xx[k], 1] = coat.r; bump[yy[k], xx[k]] = n
    rough[..., 0] = np.clip(ao, 0, 1) * known; log("painted")
    srgb = np.where(color < .0031308, 12.92 * color, 1.055 * np.maximum(color, 1e-6) ** (1 / 2.4) - .055)
    half = lambda a: a.reshape(size // 2, 2, size // 2, 2, -1).mean((1, 3))
    return bleed(srgb, known), half(bleed(rough, known)), bleed(bump * .5 + .5, known)

def jpeg(a, quality):
    h, w, _ = a.shape; im = bpy.data.images.new("out", w, h); im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(np.concatenate([a[::-1], np.ones((h, w, 1), np.float32)], 2).astype(np.float32).ravel())
    path = os.path.join(tempfile.mkdtemp(), "t.jpg"); im.filepath_raw = path; im.file_format = "JPEG"; im.save(quality=quality)
    data = open(path, "rb").read(); os.remove(path); os.rmdir(os.path.dirname(path)); bpy.data.images.remove(im); return data

# ---------------------------------------------------------------- skin and file

def suit_weights(P, index):
    """The suit bends in the gaps between the shells, and is rigid beneath them."""
    A = np.abs(P); s, x, y, z = M.along(A), A[:, 0], P[:, 1], P[:, 2]; W = np.zeros((len(P), len(index)), np.float32); step = M.smoothstep
    arm = step(-.040, .035, s + .4 * np.maximum(y - 1.44, 0)) * step(.140, .188, x + .10 * step(1.36, 1.30, y) * (x > .19))
    off = np.linalg.norm(A - M.SHOULDER - np.maximum(s, 0)[:, None] * M.ARM, axis=1); arm = np.where(x > .24, 1, arm * step(.112, .070, off))  # only near the arm
    leg = step(.012, -.012, M.brief(np.column_stack([x, y, z]))) * (~(x > .24)); left = step(-.012, .012, P[:, 0])
    trunk = (1 - arm) * (1 - leg); a, b, c = step(1.035, 1.10, y), step(1.185, 1.235, y), step(1.470, 1.550, y) * step(.092, .066, x)
    for bone, w in (("pelvis", 1 - a), ("abdomen", a * (1 - b)), ("chest", b * (1 - c)), ("head", c)): W[:, index[bone]] = trunk * w
    elbow, wrist = step(.255, .325, s), step(.520, .565, s); knee, ankle = step(.545, .455, y), step(.125, .095, y)
    for side, f in (("_l", left), ("_r", 1 - left)):
        for bone, w in (("upper_arm", arm * (1 - elbow)), ("forearm", arm * elbow * (1 - wrist)), ("hand", arm * elbow * wrist),
                        ("thigh", leg * (1 - knee)), ("shin", leg * knee * (1 - ankle)), ("foot", leg * knee * ankle)): W[:, index[bone + side]] = f * w
    return W

def skin(parts, mesh, index):
    W = np.zeros((len(mesh["P"]), len(index)), np.float32)
    for i, (name, bone, *_ ) in enumerate(parts):
        k = mesh["part"] == i
        if bone is None: W[k] = suit_weights(mesh["P"][k], index)
        elif bone[:-2] == "knee": W[k, index["thigh" + bone[-2:]]] = W[k, index["shin" + bone[-2:]]] = .5   # halfway through the bend
        else: W[k, index[bone]] = 1
    top = np.argsort(-W, 1, kind="stable")[:, :4]; w = np.take_along_axis(W, top, 1); w = np.round(w / w.sum(1)[:, None] * 255); w[:, 0] += 255 - w.sum(1)
    top[w == 0] = 0
    return top.astype(np.uint8), w.astype(np.uint8)

def write(path, mesh, joints, weights, images, bs, node):
    names = [b["name"] for b in bs]; pos = [np.array(b["position"]) for b in bs]; nodes = [{"name": "Armature", "children": [1]}]
    for i, b in enumerate(bs):
        nd = {"name": node[b["name"]], "translation": (pos[i] - (pos[names.index(b["parent"])] if b["parent"] else 0)).round(6).tolist()}
        ch = [j + 1 for j, c in enumerate(bs) if c["parent"] == b["name"]]
        if ch: nd["children"] = ch
        nodes.append(nd)
    nodes.append({"name": "Mannequin", "mesh": 0, "skin": 0})
    ibm = np.tile(np.eye(4, dtype=np.float32), (len(bs), 1, 1)); ibm[:, 3, :3] = -np.array(pos)
    blob, views, acc = bytearray(), [], []
    def view(data, target=None):
        blob.extend(b"\0" * (-len(blob) % 4)); views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), **({"target": target} if target else {})}); blob.extend(data); return len(views) - 1
    def put(a, ct, ty, target=None, **more): acc.append({"bufferView": view(a.tobytes(), target), "componentType": ct, "count": len(a), "type": ty, **more}); return len(acc) - 1
    P = mesh["P"].astype(np.float32); t = mesh["tris"].reshape(-1); small = len(P) < 65535
    at = {"POSITION": put(P, 5126, "VEC3", 34962, min=P.min(0).tolist(), max=P.max(0).tolist()), "NORMAL": put(mesh["N"].astype(np.float32), 5126, "VEC3", 34962),
          "TANGENT": put(mesh["T"], 5126, "VEC4", 34962), "TEXCOORD_0": put(mesh["uv"], 5126, "VEC2", 34962),
          "JOINTS_0": put(joints, 5121, "VEC4", 34962), "WEIGHTS_0": put(weights, 5121, "VEC4", 34962, normalized=True)}
    ix = put(t.astype(np.uint16 if small else np.uint32), 5123 if small else 5125, "SCALAR", 34963); im = put(ibm.reshape(-1, 16), 5126, "MAT4")
    pics = [{"name": n, "mimeType": "image/jpeg", "bufferView": view(d)} for n, d in images]; blob.extend(b"\0" * (-len(blob) % 4))
    doc = {"asset": {"version": "2.0", "generator": "openphoria make_model.py"}, "scene": 0, "scenes": [{"nodes": [0, len(nodes) - 1]}], "nodes": nodes,
           "meshes": [{"name": "Mannequin", "primitives": [{"attributes": at, "indices": ix, "material": 0}]}],
           "materials": [{"name": "Mannequin", "normalTexture": {"index": 2}, "occlusionTexture": {"index": 1},
                          "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicRoughnessTexture": {"index": 1}, "metallicFactor": 0}}],
           "textures": [{"sampler": 0, "source": i} for i in range(3)], "images": pics, "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
           "skins": [{"joints": list(range(1, len(bs) + 1)), "inverseBindMatrices": im, "skeleton": 1}],
           "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": acc}
    js = json.dumps(doc, separators=(",", ":")).encode(); js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob)
    log(f"{path}: {os.path.getsize(path) / 1e6:.1f} MB; " + ", ".join(f"{n} {len(d) / 1e6:.1f}" for n, d in images))

# ---------------------------------------------------------------- pictures

def pictures(path, folder, views=None, pose={}):
    """Renders the finished file, as another program would load it."""
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=path)
    for o in bpy.data.objects: o.hide_render = o.type != "MESH" or o.name.startswith("Icosphere")
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    for name, (axis, degrees) in pose.items():             # parents first; axes in the file's space
        b = rig.pose.bones[name]; at = Matrix.Translation(b.matrix.translation); x, y, z = axis
        b.matrix = at @ Matrix.Rotation(np.radians(degrees), 4, Vector((x, -z, y))) @ at.inverted() @ b.matrix; bpy.context.view_layer.update()
    sc = bpy.context.scene; sc.render.engine = "BLENDER_EEVEE"; sc.eevee.taa_render_samples = 24
    sc.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .57, .6, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .42
    def lamp(loc, size, power):
        l = bpy.data.lights.new("l", "AREA"); l.size = size; l.energy = power; o = bpy.data.objects.new("l", l); sc.collection.objects.link(o)
        o.location = loc; c = o.constraints.new("TRACK_TO"); c.target = aim; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    aim = bpy.data.objects.new("aim", None); sc.collection.objects.link(aim); aim.location = (0, 0, 1)
    lamp((2, -2.5, 3), 1.2, 75); lamp((-2.5, -1.5, 1.6), 2, 14); lamp((-.5, 3, 2.4), 1.2, 80)
    cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
    look = bpy.data.objects.new("look", None); sc.collection.objects.link(look)
    c = co.constraints.new("TRACK_TO"); c.target = look; c.track_axis = "TRACK_NEGATIVE_Z"; c.up_axis = "UP_Y"
    all_views = {"front": ((1.3, -4.6, 1.25), (0, 0, .89), 70, (900, 1100)), "back": ((-2.0, 4.4, 1.3), (0, 0, .89), 70, (900, 1100)),
                 "side": ((4.8, -.3, 1.1), (0, 0, .89), 70, (700, 1100)), "head": ((.55, -1.3, 1.62), (0, 0, 1.56), 85, (900, 800)),
                 "hand": ((1.15, -.62, 1.12), (.62, 0, .99), 85, (900, 800)), "feet": ((.75, -.95, .42), (.08, -.03, .12), 60, (900, 700)), "torso": ((.5, -1.9, 1.35), (.05, 0, 1.18), 75, (900, 900))}
    for name in views or all_views:
        co.location, look.location, cam.lens, (sc.render.resolution_x, sc.render.resolution_y) = all_views[name]
        sc.render.filepath = os.path.join(folder, name + ".png"); bpy.ops.render.render(write_still=True)
    log("pictures in", folder)

if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    option = lambda name, default: args[args.index(name) + 1] if name in args else default
    path = option("--out", os.path.join(ROOT, "assets/DEFAULT.GLB")); size = int(option("--size", 4096))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bs, node = bones(); parts = build_parts(); ob, mesh = unwrap(parts)
    color, orm, bump = textures(parts, mesh, ob, size)
    joints, weights = skin(parts, mesh, {b["name"]: i for i, b in enumerate(bs)})
    write(path, mesh, joints, weights, [("color", jpeg(color, 92)), ("surface", jpeg(orm, 88)), ("normal", jpeg(bump, 92))], bs, node)
    if "--pictures" in args: pictures(path, option("--pictures", "."))
