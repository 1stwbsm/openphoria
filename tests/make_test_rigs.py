#!/usr/bin/env python3
"""Writes rigs that differ from assets/DEFAULT.GLB in naming, axes, units, bind pose
and proportions into a directory, with expected.json saying what Rig should make of them.
Usage: make_test_rigs.py <directory>. Needs only numpy."""
import json, os, struct, sys
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
REF = {b["name"]: b for b in json.load(open(os.path.join(ROOT, "assets/RIGMAP.JSON")))["bones"]}
BONES = list(REF)
rng = np.random.default_rng(1)


def rot(axis, degrees):
    x, y, z = np.array(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def humanoid(leg=1.0, head=1.0):
    """Joint positions in the reference pose. Keys are canonical bones plus a few usual extras."""
    p = {n: np.array(b["position"]) for n, b in REF.items()}
    drop = (1 - leg) * (p["thigh_l"][1] - p["foot_l"][1])
    p["skull"] = np.array([0, 1.57, 0])
    p["crown"] = p["skull"] + (np.array(REF["head"]["tip"]) - p["skull"]) * head
    p["spine_mid"] = (p["abdomen"] + p["chest"]) / 2
    for s, m in (("l", 1), ("r", -1)):
        for b in ("shin_", "foot_"):
            p[b + s] = p["thigh_" + s] + (p[b + s] - p["thigh_" + s]) * leg
        p["clavicle_" + s] = np.array([.03 * m, 1.42, 0])
        wrist, tip = p["hand_" + s], np.array(REF["hand_" + s]["tip"])
        p["middle1_" + s], p["middle2_" + s], p["middle_end_" + s] = (wrist + (tip - wrist) * t for t in (.5, .75, 1))
        p["thumb1_" + s], p["thumb_end_" + s] = wrist + [.02 * m, -.02, .03], wrist + [.05 * m, -.04, .05]
        p["twist_" + s] = (p["forearm_" + s] + wrist) / 2
        toe = np.array(REF["foot_" + s]["tip"]) - REF["foot_" + s]["position"]
        p["toe_" + s], p["toe_end_" + s] = p["foot_" + s] + toe * [.7, .9, .7], p["foot_" + s] + toe
        p["ik_" + s] = p["foot_" + s].copy()
        p["wing1_" + s], p["wing2_" + s], p["wing_end_" + s] = (np.array([x * m, 1.4, -.2]) for x in (.1, .7, 1.4))
    p = {n: v - [0, drop, 0] for n, v in p.items()}
    p["root"] = np.zeros(3)
    return p


ARM = ("upper_arm_", "forearm_", "hand_", "twist_", "middle1_", "middle2_", "middle_end_", "thumb1_", "thumb_end_")


def pose(p, arm=0, leg=0, toes=0):
    """The same body with the arms raised, the legs spread and the toes turned out by some degrees."""
    q = {n: v.copy() for n, v in p.items()}
    for s, m in (("l", 1), ("r", -1)):
        for n in ARM: q[n + s] = p["upper_arm_" + s] + rot([0, 0, m], arm) @ (p[n + s] - p["upper_arm_" + s])
        for n in ("shin_", "foot_"): q[n + s] = p["thigh_" + s] + rot([0, 0, m], leg) @ (p[n + s] - p["thigh_" + s])
        for n in ("toe_", "toe_end_"): q[n + s] = q["foot_" + s] + rot([0, m, 0], toes) @ (p[n + s] - p["foot_" + s])
    lift = p["foot_l"][1] - q["foot_l"][1]
    return {n: v + ([0, lift, 0] if n != "root" else 0) for n, v in q.items()}


def glb(path, nodes, joints):
    doc = {"asset": {"version": "2.0"}, "nodes": nodes, "skins": [{"joints": joints}]}
    text = json.dumps(doc, separators=(",", ":")).encode()
    write(path, text)


def write(path, text, length=None, magic=0x46546C67, version=2, chunk=None):
    text += b" " * (-len(text) % 4)
    head = struct.pack("<IIIII", magic, version, 20 + len(text) if length is None else length, len(text) if chunk is None else chunk, 0x4E4F534A)
    with open(path, "wb") as f: f.write(head + text)


def rig(out, file, tree, at, axes=np.eye(3), unit=1.0, wrapper=None, stretch=False, joints=None, shuffle=False, **expect):
    """tree: (node name, key in `at`, parent node name). wrapper: matrix of an "Armature" node above it all."""
    W, names, parents = [], [], []
    if wrapper is not None: W.append(wrapper); names.append("Armature"); parents.append(-1)
    for name, key, parent in tree:
        R = np.linalg.qr(rng.normal(size=(3, 3)))[0]  # any bone orientation must work
        R *= np.linalg.det(R)
        M = np.eye(4)
        M[:3, :3] = axes @ R @ (np.diag([1, 1.5, .5]) if stretch else np.eye(3))
        M[:3, 3] = axes @ at[key] * unit
        W.append(M); names.append(name)
        parents.append(names.index(parent) if parent else 0 if wrapper is not None else -1)
    order = rng.permutation(len(W)) if shuffle else np.arange(len(W))
    index = np.argsort(order)
    nodes = []
    for i in order:
        L = W[i] if parents[i] < 0 else np.linalg.inv(W[parents[i]]) @ W[i]
        node = {"name": names[i], "matrix": L.T.reshape(-1).tolist()}
        kids = [int(index[j]) for j in range(len(W)) if parents[j] == i]
        if kids: node["children"] = kids
        nodes.append(node)
    skin = [int(index[i]) for i in range(len(W)) if (names[i] in joints if joints else names[i] != "Armature")]
    glb(os.path.join(out, file), nodes, skin)
    return dict(file=file, **expect)


def expected(p, bones, scale=1.0, override=None):
    """bones: canonical bone -> node name. A missing bone is synthesised, but lands in the same place."""
    return dict(bones={b: bones.get(b) for b in BONES}, override=override or {},
                pos=[(p[b] * scale).tolist() for b in BONES], height=float(p["crown"][1] * scale))


def sides(rows):
    """Expands rows that contain a (left, right) pair into one row per side."""
    out = []
    for name, key, parent in rows:
        if key.endswith("_"):
            for s, S, long in (("l", "L", "Left"), ("r", "R", "Right")):
                f = lambda t: t.replace("<s>", s).replace("<S>", S).replace("<Side>", long)
                out.append((f(name), key + s, f(parent)))
        else: out.append((name, key, parent))
    return out


def bones_of(tree, neck="head"):
    return {("head" if k == neck else k): n for n, k, _ in tree if k in REF or k == neck}


def main(out):
    os.makedirs(out, exist_ok=True)
    std, cases = humanoid(), []

    mixamo = sides([(f"mixamorig:{n}", k, p and f"mixamorig:{p}") for n, k, p in [
        ("Hips", "pelvis", None), ("Spine", "abdomen", "Hips"), ("Spine1", "spine_mid", "Spine"), ("Spine2", "chest", "Spine1"),
        ("Neck", "head", "Spine2"), ("Head", "skull", "Neck"), ("HeadTop_End", "crown", "Head"),
        ("<Side>Shoulder", "clavicle_", "Spine2"), ("<Side>Arm", "upper_arm_", "<Side>Shoulder"), ("<Side>ForeArm", "forearm_", "<Side>Arm"),
        ("<Side>Hand", "hand_", "<Side>ForeArm"), ("<Side>HandThumb1", "thumb1_", "<Side>Hand"), ("<Side>HandThumb2", "thumb_end_", "<Side>HandThumb1"),
        ("<Side>HandMiddle1", "middle1_", "<Side>Hand"), ("<Side>HandMiddle2", "middle2_", "<Side>HandMiddle1"), ("<Side>HandMiddle3", "middle_end_", "<Side>HandMiddle2"),
        ("<Side>UpLeg", "thigh_", "Hips"), ("<Side>Leg", "shin_", "<Side>UpLeg"), ("<Side>Foot", "foot_", "<Side>Leg"),
        ("<Side>ToeBase", "toe_", "<Side>Foot"), ("<Side>Toe_End", "toe_end_", "<Side>ToeBase")]])
    cm = np.diag([.01, .01, .01, 1.0])
    cm[:3, :3] = rot([1, 0, 0], 90) * .01
    cases.append(rig(out, "mixamo.glb", mixamo, pose(std, arm=45), wrapper=cm, **expected(std, bones_of(mixamo))))
    # exported without the armature: plain centimetres, and names mangled by a converter
    raw = [(n.replace("mixamorig:", "mixamorig") + "_07", k, p and p.replace("mixamorig:", "mixamorig") + "_07") for n, k, p in mixamo]
    cases.append(rig(out, "mixamo_cm.glb", raw, pose(std, arm=45), unit=100, **expected(std, bones_of(raw))))

    unreal = sides([
        ("root", "root", None), ("pelvis", "pelvis", "root"), ("spine_01", "abdomen", "pelvis"), ("spine_02", "spine_mid", "spine_01"), ("spine_03", "chest", "spine_02"),
        ("neck_01", "head", "spine_03"), ("head", "skull", "neck_01"),
        ("clavicle_<s>", "clavicle_", "spine_03"), ("upperarm_<s>", "upper_arm_", "clavicle_<s>"), ("lowerarm_<s>", "forearm_", "upperarm_<s>"),
        ("lowerarm_twist_01_<s>", "twist_", "lowerarm_<s>"), ("hand_<s>", "hand_", "lowerarm_<s>"), ("middle_01_<s>", "middle1_", "hand_<s>"),
        ("middle_02_<s>", "middle2_", "middle_01_<s>"), ("middle_03_<s>", "middle_end_", "middle_02_<s>"),
        ("thigh_<s>", "thigh_", "pelvis"), ("calf_<s>", "shin_", "thigh_<s>"), ("foot_<s>", "foot_", "calf_<s>"), ("ball_<s>", "toe_end_", "foot_<s>"),
        ("ik_foot_root", "root", "root"), ("ik_foot_<s>", "ik_", "ik_foot_root")])
    flat = {**std, "crown": np.array([0, 1.57 + .65 * .26, 0])}  # no end bone: the skull is estimated
    zup = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)     # up +Z, facing +X, so left is +Y
    s = 1.75 / flat["crown"][1]
    cases.append(rig(out, "unreal.glb", unreal, pose(std, arm=-12, leg=6, toes=8), axes=zup, unit=100, **expected(flat, bones_of(unreal), s)))

    def number(tree, seed):
        ids = np.random.default_rng(seed).permutation(len(tree))
        new = {n: f"bone_{ids[i]:03d}" for i, (n, _, _) in enumerate(tree)}
        return [(new[n], k, p and new[p]) for n, k, p in tree]
    numbered = number(mixamo, 2)
    want = bones_of(numbered)
    cases.append(rig(out, "numbered.glb", numbered, pose(std, arm=45), axes=rot([0, 1, 0], -90), shuffle=True, **expected(std, want)))
    bare = number([t for t in unreal if not t[1].startswith(("toe", "ik", "twist", "root")) or t[1] == "root" and t[0] == "root"], 3)
    blender = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # up +Z, facing -Y
    want = bones_of(bare)
    plain = {**std}
    cases.append(rig(out, "numbered_z.glb", bare, pose(std, arm=30), axes=blender, shuffle=True, **expected(plain, want)))
    # the first skin is only the eyes
    cases.append(rig(out, "eyes.glb", numbered, pose(std, arm=45), joints=[n for n, k, _ in numbered if k == "skull"], **expected(std, bones_of(numbered))))

    vrm = sides([(f"J_Bip_{'<S>' if k.endswith('_') else 'C'}_{n}", k, p and f"J_Bip_{'<S>' if side else 'C'}_{p}") for n, k, p, side in [
        ("Hips", "pelvis", None, 0), ("Spine", "abdomen", "Hips", 0), ("Chest", "spine_mid", "Spine", 0), ("UpperChest", "chest", "Chest", 0),
        ("Neck", "head", "UpperChest", 0), ("Head", "skull", "Neck", 0), ("HeadEnd", "crown", "Head", 0),
        ("Shoulder", "clavicle_", "UpperChest", 0), ("UpperArm", "upper_arm_", "Shoulder", 1), ("LowerArm", "forearm_", "UpperArm", 1), ("Hand", "hand_", "LowerArm", 1),
        ("UpperLeg", "thigh_", "Hips", 0), ("LowerLeg", "shin_", "UpperLeg", 1), ("Foot", "foot_", "LowerLeg", 1), ("ToeBase", "toe_", "Foot", 1)]])
    child = {n: v * .75 for n, v in humanoid(leg=.65, head=1.9).items()}
    # facing 30 degrees off the axes: too far to snap
    cases.append(rig(out, "child.glb", vrm, pose(child, arm=45), axes=rot([0, 1, 0], 30), **expected(child, bones_of(vrm))))

    minimal = sides([
        ("Hips", "pelvis", None), ("Chest", "chest", "Hips"), ("Head", "head", "Chest"),
        ("Shoulder.<S>", "clavicle_", "Chest"), ("UpperArm.<S>", "upper_arm_", "Shoulder.<S>"), ("LowerArm.<S>", "forearm_", "UpperArm.<S>"),
        ("UpperLeg.<S>", "thigh_", "Hips"), ("LowerLeg.<S>", "shin_", "UpperLeg.<S>")])
    cases.append(rig(out, "minimal.glb", minimal, std, **expected(std, bones_of(minimal))))

    rigify = sides([(f"DEF-{n}", k, p and f"DEF-{p}") for n, k, p in [
        ("spine", "pelvis", None), ("spine.001", "abdomen", "spine"), ("spine.002", "spine_mid", "spine.001"), ("spine.003", "chest", "spine.002"),
        ("spine.004", "head", "spine.003"), ("spine.006", "crown", "spine.004"), ("pelvis.<S>", "thigh_", "spine"),
        ("shoulder.<S>", "clavicle_", "spine.003"), ("upper_arm.<S>", "upper_arm_", "shoulder.<S>"), ("forearm.<S>", "forearm_", "upper_arm.<S>"),
        ("forearm.<S>.001", "twist_", "forearm.<S>"), ("hand.<S>", "hand_", "forearm.<S>.001"),
        ("thigh.<S>", "thigh_", "spine"), ("shin.<S>", "shin_", "thigh.<S>"), ("foot.<S>", "foot_", "shin.<S>"), ("toe.<S>", "toe_", "foot.<S>")]])
    odd = np.diag([2, .5, 1, 1.0]) @ np.block([[rot([1, 2, 3], 40), np.zeros((3, 1))], [np.zeros((1, 3)), 1]])  # non-uniform parent
    cases.append(rig(out, "rigify.glb", rigify, pose(std, arm=20), wrapper=odd, stretch=True, **expected(std, bones_of(rigify))))

    biped = sides([(f"Bip01{n}", k, p if p is None else f"Bip01{p}") for n, k, p in [
        ("", "pelvis", None), (" Pelvis", "pelvis", ""), (" Spine", "abdomen", " Pelvis"), (" Spine1", "chest", " Spine"), (" Neck", "head", " Spine1"), (" Head", "skull", " Neck"),
        (" HeadNub", "crown", " Head"), (" <S> Clavicle", "clavicle_", " Neck"), (" <S> UpperArm", "upper_arm_", " <S> Clavicle"), (" <S> Forearm", "forearm_", " <S> UpperArm"),
        (" <S> Hand", "hand_", " <S> Forearm"), (" <S> Thigh", "thigh_", " Spine"), (" <S> Calf", "shin_", " <S> Thigh"), (" <S> Foot", "foot_", " <S> Calf"), (" <S> Toe0", "toe_", " <S> Foot")]])
    cases.append(rig(out, "biped.glb", biped, pose(std, arm=40), **expected(std, bones_of(biped))))

    # Wings are wider than the arms, so the shape misleads: the user names the arms.
    winged = number(mixamo + sides([("wing1<s>", "wing1_", "mixamorig:Spine2"), ("wing2<s>", "wing2_", "wing1<s>"), ("wing3<s>", "wing_end_", "wing2<s>")]), 4)
    want = bones_of(winged)
    arms = {b: want[b] for b in BONES if "arm" in b or "hand" in b}
    cases.append(rig(out, "winged.glb", winged, pose(std, arm=45), **expected(std, want, override=arms)))

    json.dump(cases, open(os.path.join(out, "expected.json"), "w"), indent=1)

    # Not a usable humanoid: the error must name what is missing.
    rig(out, "no_arms.glb", [t for t in minimal if "Arm" not in t[0]], std)

    # Malformed files.
    bad = lambda name, doc, **k: write(os.path.join(out, f"bad_{name}.glb"), doc if isinstance(doc, bytes) else json.dumps(doc).encode(), **k)
    bad("magic", {"nodes": []}, magic=1)
    bad("version", {"nodes": []}, version=1)
    bad("length", {"nodes": []}, length=1 << 30)
    bad("chunk", {"nodes": []}, chunk=0xFFFFFFF0)
    bad("json", b'{"nodes":[}')
    bad("deep", b'{"nodes":' + b"[" * 100000)
    bad("cycle", {"nodes": [{"children": [1]}, {"children": [2]}, {"children": [1]}]})
    bad("loop", {"nodes": [{"children": [1]}, {"children": [0]}]})
    bad("self", {"nodes": [{"children": [0]}]})
    bad("two_parents", {"nodes": [{"children": [2]}, {"children": [2]}, {}]})
    bad("child_range", {"nodes": [{"children": [1]}]})
    bad("child_negative", {"nodes": [{"children": [-1]}, {}]})
    bad("child_fraction", {"nodes": [{"children": [.5]}, {}]})
    bad("matrix", {"nodes": [{"matrix": [1, 2, 3]}]})
    bad("rotation", {"nodes": [{"rotation": ["x", 0, 0, 1]}]})
    bad("overflow", {"nodes": [{"scale": [1e200] * 3, "children": [1]}, {"scale": [1e200] * 3}]})
    bad("joints", {"nodes": [{}], "skins": [{"joints": [7]}]})
    bad("nodes", {"nodes": {"a": 1}})
    bad("node", {"nodes": [3]})
    bad("name", {"nodes": [{"name": 3}]})


if __name__ == "__main__":
    main(sys.argv[1])
