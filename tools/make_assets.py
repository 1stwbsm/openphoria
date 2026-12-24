#!/usr/bin/env python3
"""Generates assets/RIGMAP.JSON. Needs only numpy.

The rig is authored once, for the left side, and mirrored. make_model.py builds
the default character around it.
"""
import json, os
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
S = 0.5 ** 0.5
SHOULDER = np.array([0.185, 1.42, 0.0])
ARM = np.array([S, -S, 0.0])
ELBOW = SHOULDER + 0.29 * ARM
WRIST = ELBOW + 0.255 * ARM
HTIP = WRIST + 0.17 * ARM

# name, parent, position, tip, radius, mass, min, max, rest, stiffness, torque, node, aliases
CENTRE = [
    ("pelvis", None, [0, .97, 0], [0, 1.07, 0], .115, .142, None, None, [0, 0, 0], 0, 0, "Hips",
     ["hips", "pelvis", "hip", "root"]),
    ("abdomen", "pelvis", [0, 1.07, 0], [0, 1.22, 0], .11, .139, [-.35, -.4, -.35], [.7, .4, .35], [0, 0, 0], 700, 250, "Spine",
     ["spine", "abdomen", "waist", "spine0", "spine01", "belly", "lowerspine"]),
    ("chest", "abdomen", [0, 1.22, 0], [0, 1.44, 0], .13, .216, [-.3, -.4, -.3], [.5, .4, .3], [0, 0, 0], 600, 220, "Chest",
     ["upperchest", "chest", "spine2", "spine3", "spine03", "spine02", "spine1", "thorax", "upperspine", "ribcage", "torso"]),
    ("head", "chest", [0, 1.49, 0], [0, 1.75, 0], .09, .081, [-.7, -.9, -.5], [.7, .9, .5], [0, 0, 0], 80, 40, "Head",
     ["neck", "neck1", "neck01", "head"]),
]
LEFT = [
    ("upper_arm", "chest", SHOULDER, ELBOW, .045, .028, [-2.0, -1.2, -.85], [.8, 1.2, 1.9], [0, 0, -.6], 120, 70, "UpperArm",
     ["upperarm", "arm", "uparm", "shoulder", "humerus", "bicep"]),
    ("forearm", "upper_arm", ELBOW, WRIST, .038, .016, [-2.4, 0, 0], [0, 0, 0], [-.25, 0, 0], 90, 50, "Forearm",
     ["forearm", "lowerarm", "elbow", "loarm", "ulna", "radius"]),
    ("hand", "forearm", WRIST, HTIP, .035, .006, [-.7, -.6, -.5], [.7, .6, .5], [0, 0, 0], 15, 8, "Hand",
     ["hand", "wrist", "palm"]),
    ("thigh", "pelvis", [.095, .93, 0], [.10, .50, 0], .07, .100, [-2.0, -.6, -.4], [.6, .6, .9], [-.12, 0, .03], 600, 250, "UpperLeg",
     ["thigh", "upperleg", "upleg", "leg1", "hip", "femur"]),
    ("shin", "thigh", [.10, .50, 0], [.10, .08, 0], .05, .0465, [0, 0, 0], [2.4, 0, 0], [.22, 0, 0], 500, 250, "LowerLeg",
     ["shin", "lowerleg", "calf", "loleg", "leg", "knee", "tibia"]),
    ("foot", "shin", [.10, .08, 0], [.11, .02, .17], .02, .0145, [-.6, -.1, -.3], [.8, .1, .3], [-.10, 0, -.03], 400, 160, "Foot",
     ["foot", "ankle"]),
]

def bones():
    out, node = [], {}
    def add(name, parent, pos, tip, rad, mass, lo, hi, rest, k, t, n, alias, side):
        m = np.array([-1, 1, 1]) if side == "r" else np.ones(3)
        b = dict(name=name, parent=parent, side=side or "c",
                 position=(np.array(pos) * m).round(5).tolist(), tip=(np.array(tip) * m).round(5).tolist(),
                 radius=rad, mass=mass)
        if lo is None: lo = hi = [0, 0, 0]
        if side == "r":  # reflecting a rotation vector across X negates its y and z
            lo, hi, rest = [lo[0], -hi[1], -hi[2]], [hi[0], -lo[1], -lo[2]], [rest[0], -rest[1], -rest[2]]
        b.update(min=[float(v) + 0 for v in lo], max=[float(v) + 0 for v in hi], rest=[float(v) + 0 for v in rest],
                 stiffness=k, torque=t, aliases=alias)
        out.append(b); node[name] = n
    for c in CENTRE: add(*c, None)
    for s, S_ in (("l", "Left"), ("r", "Right")):
        for (name, par, *rest, n, alias) in LEFT:
            p = par if par in ("chest", "pelvis") else f"{par}_{s}"
            add(f"{name}_{s}", p, *rest, S_ + n, alias, s)
    order = ["pelvis", "abdomen", "chest", "head"] + [f"{b}_{s}" for b in ("upper_arm", "forearm", "hand") for s in "l"] \
        + [f"{b}_r" for b in ("upper_arm", "forearm", "hand")] + [f"{b}_l" for b in ("thigh", "shin", "foot")] + [f"{b}_r" for b in ("thigh", "shin", "foot")]
    d = {b["name"]: b for b in out}
    return [d[n] for n in order], node

def rigmap(bs):
    doc = {
        "format": "openphoria.rigmap", "version": 1,
        "description": "The reference pose. Positions are metres, +Y up, +Z forward, +X the character's left. "
                       "min/max/rest are rotation vectors in radians relative to this pose; arm axes follow the arm (x = flexion, y = twist, z = raise).",
        "height": 1.75, "mass": 75,
        "nodes": {},
        "bones": bs,
    }
    txt = json.dumps(doc, indent=1)
    import re
    txt = re.sub(r"\[\s+([^\[\]{}]*?)\s+\]", lambda m: "[" + re.sub(r"\s*\n\s*", " ", m.group(1)) + "]", txt)
    open(os.path.join(ROOT, "assets/RIGMAP.JSON"), "w").write(txt + "\n")

# ---------------------------------------------------------------- mesh

if __name__ == "__main__":
    rigmap(bones()[0])
