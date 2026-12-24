"""The shape of the default character, as signed distance fields in metres.

+Y up, +Z forward, +X the character's left. A dark suit covers the whole body and
bends at the joints; hard shells sit on top of it, one bone each, so they never
stretch. Everything is defined for the left side and mirrored.
"""
import numpy as np

S = 0.5 ** 0.5
SHOULDER = np.array([.185, 1.42, 0]); ARM = np.array([S, -S, 0]); ACROSS = np.array([S, S, 0])
ELBOW = SHOULDER + .29 * ARM
WRIST = ELBOW + .255 * ARM
HIP, KNEE, ANKLE = np.array([.095, .93, 0]), np.array([.10, .50, 0]), np.array([.10, .08, 0])


def V(*a): return np.array(a, np.float32)
def length(p): return np.sqrt(np.einsum("ij,ij->i", p, p))
def smoothstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)

def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25
def smax(a, b, k): return -smin(-a, -b, k)

def cone(P, a, b, ra, rb, wide=(1, 1, 1)):
    """A capsule from a to b with two radii, stretched by `wide` along the axes."""
    q = V(*wide); p = (P - V(*a)) / q; ab = (V(*b) - V(*a)) / q
    t = np.clip(p @ ab / max(ab @ ab, 1e-9), 0, 1)
    return (length(p - t[:, None] * ab) - (ra + (rb - ra) * t)) * min(wide)

def ball(P, c, r, axes=None):
    """An ellipsoid; axes are the rows of its rotation."""
    p = P - V(*c)
    if axes is not None: p = p @ np.array(axes, np.float32).T
    r = V(*r); a = length(p / r); b = length(p / (r * r))
    return a * (a - 1) / np.maximum(b, 1e-6)

def disc(P, c, axis, r, half, bevel=.002):
    p = P - V(*c); h = p @ V(*axis); d = np.sqrt(np.maximum((p * p).sum(1) - h * h, 0))
    x, y = d - r + bevel, np.abs(h) - half + bevel
    return np.minimum(np.maximum(x, y), 0) + np.hypot(np.maximum(x, 0), np.maximum(y, 0)) - bevel

def on_arm(P, s, up=0, z=0): return SHOULDER + s * ARM + up * ACROSS + np.array([0, 0, z])
def arm(s, up=0, z=0): return tuple(SHOULDER + s * ARM + up * ACROSS + np.array([0, 0, z]))
ARM_AXES = [ARM, ACROSS, [0, 0, 1]]

# ---------------------------------------------------------------- the body under the shells

def torso(P):
    d = ball(P, (0, 1.290, -.008), (.150, .172, .100))
    d = smin(d, cone(P, (0, 1.405, -.018), (.135, 1.42, -.014), .062, .050), .05)
    d = smin(d, ball(P, (.070, 1.345, .046), (.082, .056, .036)), .035)            # chest
    d = smin(d, ball(P, (.085, 1.30, -.055), (.070, .100, .050)), .04)             # back
    d = smin(d, cone(P, (0, 1.08, .000), (0, 1.17, -.002), .092, .099, (1.30, 1, .92)), .06)
    d = smin(d, ball(P, (0, .990, -.006), (.138, .080, .090)), .05)
    d = smin(d, ball(P, (.068, .925, -.046), (.070, .076, .060)), .04)             # seat
    d = smin(d, cone(P, (0, 1.50, -.022), (.115, 1.435, -.02), .034, .036), .05)   # trapezius
    return smin(d, cone(P, (0, 1.42, -.014), (0, 1.56, .004), .055, .050, (1, 1, 1.05)), .03)

def upper(P): return smin(torso(P), arm_body(P), .035)
def lower(P): return smin(torso(P), leg_body(P), .03)

def head(P):
    d = ball(P, (0, 1.660, -.010), (.077, .092, .097))
    d = smin(d, ball(P, (0, 1.612, .020), (.060, .078, .070)), .035)
    d = smin(d, cone(P, (0, 1.556, .050), (.034, 1.580, .010), .024, .030), .035)  # jaw
    return smin(d, ball(P, (0, 1.655, .062), (.052, .040, .028)), .03)

def arm_body(P):
    d = ball(P, arm(.005, .004), (.072, .056, .058), ARM_AXES)                     # deltoid
    d = smin(d, cone(P, arm(.05), arm(.27), .044, .036), .04)
    d = smin(d, ball(P, arm(.155, .004, .016), (.080, .034, .030), ARM_AXES), .025)  # biceps
    d = smin(d, ball(P, arm(.145, 0, -.018), (.090, .036, .030), ARM_AXES), .025)    # triceps
    d = smin(d, cone(P, arm(.29), arm(.36, 0, .003), .036, .042), .025)
    d = smin(d, ball(P, arm(.36, .010, .008), (.075, .034, .034), ARM_AXES), .025)
    return smin(d, cone(P, arm(.37), arm(.55), .040, .0255, (1, 1, 1.06)), .02)

def leg_body(P):
    d = cone(P, (.092, .89, .004), (.099, .56, .006), .077, .049)
    d = smin(d, ball(P, (.112, .760, .026), (.052, .140, .052)), .03)              # quadriceps
    d = smin(d, ball(P, (.094, .73, -.030), (.050, .140, .046)), .03)              # hamstrings
    d = smin(d, cone(P, (.10, .53, .006), (.10, .46, .004), .048, .044), .03)
    d = smin(d, cone(P, (.10, .46, .002), (.10, .10, -.008), .043, .0305), .03)
    d = smin(d, ball(P, (.111, .375, -.026), (.036, .092, .040)), .025)            # calf, outer
    return smin(d, ball(P, (.088, .360, -.026), (.034, .088, .040)), .025)         # calf, inner

def foot_body(P):
    d = cone(P, (.10, .105, -.010), (.10, .070, -.012), .036, .037)
    d = smin(d, ball(P, (.10, .046, -.038), (.034, .044, .038)), .025)             # heel
    d = smin(d, cone(P, (.10, .066, .012), (.108, .036, .100), .034, .024, (1.12, 1, 1)), .03)
    return smin(d, ball(P, (.109, .030, .118), (.043, .026, .050)), .025)          # toes

def suit(P):
    Q = P * V(1, 1, 1); Q[:, 0] = np.abs(Q[:, 0])
    d = smin(smin(torso(Q), arm_body(Q), .035), leg_body(Q), .03)
    d = smin(d, foot_body(Q), .025) + .014 * smoothstep(.116, .088, Q[:, 1])  # tucked into the shoe
    d = d + .0045 * smoothstep(.105, .070, length(Q - V(*SHOULDER) - .02 * V(*ARM)))  # and clear of the shoulder cap
    return smin(d, head(Q), .02)

def finger(P, start, angles, lengths, r0, r1):
    """Phalanges that curl towards the palm, which faces down and inwards (-ACROSS)."""
    d, p, a = None, np.array(start, float), 0
    n = len(lengths)
    for i in range(n):
        a += np.radians(angles[i]); q = p + lengths[i] * (np.cos(a) * ARM - np.sin(a) * ACROSS)
        ra, rb = r0 + (r1 - r0) * i / n, r0 + (r1 - r0) * (i + 1) / n
        c = cone(P, p, q, ra, rb); d = c if d is None else smin(d, c, .003); p = q
    return d

FINGERS = [(.0305, .044, .026, .021, .0088), (.0103, .048, .029, .022, .0092), (-.0100, .045, .027, .022, .0088), (-.0290, .035, .021, .019, .0078)]
def glove(P):
    w = .545  # the wrist, along the arm
    d = cone(P, arm(w - .02), arm(w + .02), .0255, .0245, (1, 1, 1.12))
    p = (P - V(*arm(w + .055, .001))) @ np.array(ARM_AXES, np.float32).T           # the palm: a rounded box
    q = np.abs(p) - V(.034, .0045, .027 - .0) ; q[:, 2] += .06 * (p[:, 0] < 0) * -p[:, 0]
    d = smin(d, length(np.maximum(q, 0)) + np.minimum(q.max(1), 0) - .0105, .018)
    d = smin(d, ball(P, arm(w + .038, -.008, .024), (.032, .013, .016), ARM_AXES), .012)  # ball of the thumb
    for z, a, b, c, r in FINGERS:
        d = smin(d, finger(P, arm(w + .088, .002, z), (10, 20, 16), (a, b, c), r, r * .80), .006)
    t0, t1, t2, t3 = arm(w + .022, -.004, .030), arm(w + .050, -.012, .053), arm(w + .078, -.017, .064), arm(w + .101, -.021, .066)
    d = smin(d, cone(P, t0, t1, .0125, .0110), .012)
    d = smin(d, cone(P, t1, t2, .0108, .0098), .003)
    return smin(d, cone(P, t2, t3, .0098, .0078), .003)

# ---------------------------------------------------------------- shells
# A shell is the body grown by a thickness, cut to a region (negative inside).

def brief(P): return (P[:, 1] - (.868 + 1.45 * (P[:, 0] - .03))) * .57             # the leg line of the hips
def along(P, o=SHOULDER, d=ARM): return (P - V(*o)) @ V(*d)
def band(x, lo, hi): return np.maximum(lo - x, x - hi)

def visor_region(P):
    x, y, z = P[:, 0], P[:, 1] - 1.640, P[:, 2]
    top, low = .030 - 1.2 * x * x, -.032 + .22 * np.maximum(x - .02, 0)
    return smax(smax(band(y, low, top), .004 - z, .012), x - .090, .01)

def helmet(P):
    cut = 1.548 + .10 * np.maximum(.02 - P[:, 2], 0) + .28 * np.maximum(-.035 - P[:, 2], 0) - P[:, 1]
    d = smax(head(P) - .005, cut, .006)
    return smax(d, -(visor_region(P) - .0018), .0035)
def visor(P): return smax(head(P) - .0035, visor_region(P), .003)
def ear(P): return disc(P, (.0745, 1.628, -.018), (1, 0, .05), .0185, .010, .003)

def chest_region(P):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    front = smoothstep(-.03, .05, z)
    low = 1.198 + front * .052 * np.exp(-(x / .062) ** 2) + .010 * smoothstep(.06, .14, x) - y
    neck = -(length((P - V(0, 1.50, -.004)) * V(1, .52, 1)) - .0835)
    sleeve = -cone(P, arm(-.010, .004, -.002), arm(.35, -.02), .078, .088)
    return smax(smax(low, neck, .01), sleeve, .01)
def chest(P): return smax(upper(P) - .008, chest_region(P), .008)

def abs_plate(P, i):
    y0 = 1.205 - .0385 * i
    r = np.maximum(band(P[:, 1] + .35 * np.maximum(P[:, 0] - .03, 0), y0 - .0345, y0), P[:, 0] - (.070 - .004 * i))
    r = np.maximum(r, .008 - chest_region(P))
    return smax(smax(torso(P) - .0065, r, .007), .02 - P[:, 2], .006)
def spine_plate(P, i):
    y0 = 1.180 - .032 * i
    return smax(smax(torso(P) - .0065, np.maximum(band(P[:, 1], y0 - .0275, y0), P[:, 0] - (.036 - .003 * i)), .007), P[:, 2] + .02, .006)

def hips(P):
    top = P[:, 1] - (1.040 - .022 * smoothstep(0, .06, .07 - P[:, 0]) * smoothstep(-.02, .05, P[:, 2]))
    d = lower(P) - .008
    return smax(smax(d, -brief(P), .008), top, .008)

def thigh(P):
    low = .583 + .020 * smoothstep(0, .04, P[:, 2]) * np.exp(-((P[:, 0] - .10) / .03) ** 2) - P[:, 1]
    return smax(smax(lower(P) - .0075, smax(brief(P) + .016, P[:, 1] - 1.000, .02), .008), low, .008)
def knee(P):
    r = ball(P, (.10, .512, .058), (.037, .050, .060))
    return smax(leg_body(P) - .011, r, .010)
def shin(P):
    high = P[:, 1] - (.432 - .035 * smoothstep(.01, -.04, P[:, 2]))
    low = .132 - .012 * smoothstep(0, .03, P[:, 2]) - P[:, 1]
    return smax(smax(leg_body(P) - .007, high, .008), low, .008)
def knee_disc(P): return np.minimum(disc(P, (.1545, .50, .004), (1, 0, 0), .0170, .0055), disc(P, (.0455, .50, .004), (1, 0, 0), .0170, .0055))

def footprint(P):
    flat = P * V(1, 0, 1)
    return smin(cone(flat, (.100, 0, -.040), (.103, 0, .03), .0385, .0370), ball(flat, (.1085, 0, .098), (.0490, .05, .080)), .04)
def toe_lift(P): return .010 * smoothstep(.10, .19, P[:, 2]) ** 1.5 + .004 * smoothstep(-.05, -.08, P[:, 2])
def shoe(P):
    y, z = P[:, 1], P[:, 2]
    top = .100 - .052 * smoothstep(.004, .105, z) - .012 * smoothstep(.10, .17, z)
    d = smax(footprint(P) + .0015 + 2.6 * np.maximum(y - .03, 0) ** 2, y - top, .045)
    d = smin(d, cone(P, (.10, .115, -.012), (.10, .070, -.014), .0385, .040), .022)
    collar = y - (.108 - .10 * np.maximum(z - .0, 0) + .10 * np.maximum(-z - .03, 0))
    return smax(smax(d, collar, .006), .019 + toe_lift(P) * .8 - y, .003)
def sole(P):
    t = toe_lift(P); return smax(footprint(P) - .0015, band(P[:, 1], t, .0225 + t * .8), .005)

def pauldron(P):
    s = along(P); r = smax(band(s, -.060, .088 - .030 * smoothstep(.01, -.05, along(P, SHOULDER, ACROSS))), .150 - P[:, 0] + .10 * np.maximum(1.40 - P[:, 1], 0), .02)
    r = smax(r, -(along(P, SHOULDER, ACROSS) + .030 + .5 * np.maximum(s, 0)), .045)
    return smax(upper(P) - .010, r, .010)
def upper_arm(P):
    cut = np.maximum(band(along(P), .112 - .012 * smoothstep(.01, -.05, along(P, SHOULDER, ACROSS)), .240), cone(P, arm(0), arm(.3), .068, .068))
    return smax(upper(P) - .0065, cut, .007)
def forearm(P): return smax(arm_body(P) - .0065, band(along(P) + .16 * np.maximum(P[:, 2], 0), .338, .522), .007)
def elbow_disc(P):
    return np.minimum(disc(P, arm(.29, .0385), ACROSS, .0140, .0050), disc(P, arm(.29, -.0385), ACROSS, .0140, .0050))
def cuff(P): return smax(arm_body(P) - .0045, band(along(P), .5295, .5445), .005)
def hand_plate(P):
    s = along(P) - .545; u = along(P, SHOULDER, ACROSS)
    r = np.maximum(np.maximum(band(s, .016, .084), np.abs(P[:, 2]) - .0305), .004 - u)
    return smax(glove(P) - .0038, r, .005)

# name, bone, field, body it lies on, box around it, voxel, triangles, mirrored, material
SHELL, DARK, GLASS, RUBBER, ACCENT = range(5)
def shells():
    both = lambda f: lambda P: f(np.abs(P) * V(1, 0, 0) + P * V(0, 1, 1))
    c = lambda n, b, f, u, lo, hi, h, t, m=SHELL: (n, b, both(f), both(u), lo, hi, h, t, False, m)
    l = lambda n, b, f, u, lo, hi, h, t, m=SHELL: (n, b, f, u, lo, hi, h, t, True, m)
    out = [
        c("helmet", "head", helmet, head, (-.10, 1.52, -.13), (.10, 1.77, .11), .003, 3600),
        c("visor", "head", visor, head, (-.10, 1.59, -.01), (.10, 1.69, .11), .0025, 1000, GLASS),
        l("ear", "head", ear, None, (.05, 1.60, -.05), (.10, 1.66, .02), .0018, 420, DARK),
        c("chest", "chest", chest, upper, (-.21, 1.17, -.15), (.21, 1.49, .13), .0035, 4200),
        c("hips", "pelvis", hips, lower, (-.20, .83, -.15), (.20, 1.08, .13), .0035, 2800),
        l("pauldron", "upper_arm", pauldron, upper, (.10, 1.32, -.09), (.29, 1.51, .09), .003, 1700),
        l("upper_arm", "upper_arm", upper_arm, upper, (.20, 1.19, -.08), (.42, 1.42, .08), .003, 1500),
        l("elbow_disc", "forearm", elbow_disc, None, (.33, 1.16, -.03), (.46, 1.27, .03), .0015, 500, DARK),
        l("forearm", "forearm", forearm, arm_body, (.36, 1.00, -.07), (.60, 1.24, .08), .003, 1700),
        l("cuff", "forearm", cuff, arm_body, (.52, 1.00, -.05), (.61, 1.09, .05), .002, 500, ACCENT),
        l("glove", "hand", glove, None, (.53, .82, -.06), (.74, 1.08, .09), .002, 3000, RUBBER),
        l("hand_plate", "hand", hand_plate, glove, (.55, .94, -.05), (.69, 1.07, .05), .0018, 800),
        l("thigh", "thigh", thigh, lower, (.0, .56, -.12), (.21, 1.05, .12), .0035, 2600),
        l("knee", "knee", knee, leg_body, (.05, .44, .0), (.15, .57, .09), .0025, 800, DARK),
        l("knee_disc", "knee", knee_disc, None, (.03, .47, -.02), (.17, .53, .03), .0015, 600, DARK),
        l("shin", "shin", shin, leg_body, (.04, .10, -.09), (.17, .46, .08), .003, 2000),
        l("shoe", "foot", shoe, None, (.04, .01, -.10), (.18, .13, .20), .003, 1800, DARK),
        l("sole", "foot", sole, None, (.04, -.01, -.10), (.18, .05, .20), .0025, 1200),
    ]
    for i in range(3): out.append(c(f"abs{i}", "abdomen", lambda P, i=i: abs_plate(P, i), torso, (-.10, 1.06, .0), (.10, 1.23, .13), .0025, 800, DARK))
    for i in range(4): out.append(c(f"spine{i}", "abdomen", lambda P, i=i: spine_plate(P, i), torso, (-.06, 1.04, -.13), (.06, 1.20, .0), .0025, 420, DARK))
    return out

# ---------------------------------------------------------------- meshing

def mesh(f, lo, hi, h, block=12):
    """Surface nets over the blocks of a grid that the surface can pass through."""
    lo = np.array(lo, float); cells = np.ceil((np.array(hi) - lo) / h / block).astype(int); n = cells * block + 1
    corner = np.stack(np.meshgrid(*[np.arange(c) for c in cells], indexing="ij"), -1).reshape(-1, 3)
    mid = f((lo + (corner + .5) * block * h).astype(np.float32))
    near = np.abs(mid) < block * h * 1.5
    D = np.ones(n, np.float32)
    for c in corner[~near & (mid < 0)]: D[tuple(slice(a * block, a * block + block + 1) for a in c)] = -1
    g = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    keep = corner[near]
    for k in range(0, len(keep), 200):
        idx = keep[k:k + 200, None] * block + g
        D[idx[..., 0], idx[..., 1], idx[..., 2]] = f((lo + idx.reshape(-1, 3) * h).astype(np.float32)).reshape(idx.shape[:2])
    inside = D < 0
    cells = np.zeros(n - 1, np.uint8)
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1): cells += inside[i:n[0] - 1 + i, j:n[1] - 1 + j, k:n[2] - 1 + k]
    act = (cells > 0) & (cells < 8); C = np.argwhere(act)
    index = np.full(n - 1, -1); index[act] = np.arange(len(C))
    total, count = np.zeros((len(C), 3)), np.zeros(len(C))
    for a in np.ndindex(2, 2, 2):
        for i in range(3):
            if a[i]: continue
            b = np.array(a); b[i] = 1
            da, db = D[tuple((C + a).T)], D[tuple((C + b).T)]; x = (da < 0) != (db < 0)
            t = np.where(x, da / np.where(x, da - db, 1), 0)
            p = C + np.array(a, float); p[:, i] += t
            total += p * x[:, None]; count += x
    v = (lo + total / count[:, None] * h).astype(np.float32)
    faces = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        s0 = [slice(1, n[m] - 1) for m in range(3)]; s1 = list(s0); s0[i] = slice(0, n[i] - 1); s1[i] = slice(1, n[i])
        a, b = inside[tuple(s0)], inside[tuple(s1)]; off = np.ones(3, int); off[i] = 0
        for flip, m in ((False, a & ~b), (True, ~a & b)):
            c = np.argwhere(m) + off
            def at(dj, dk): q = c.copy(); q[:, j] -= dj; q[:, k] -= dk; return index[tuple(q.T)]
            q = np.stack([at(1, 1), at(0, 1), at(0, 0), at(1, 0)], 1)
            faces.append(q[:, ::-1] if flip else q)
    v = settle(f, v)
    return v, np.concatenate(faces)

def gradient(f, v, e=8e-4):
    g = np.stack([f(v + V(*(e * np.eye(3)[i]))) - f(v - V(*(e * np.eye(3)[i]))) for i in range(3)], 1) / (2 * e)
    return g
def normals(f, v):
    g = gradient(f, v); return g / np.maximum(length(g), 1e-9)[:, None]
def settle(f, v, steps=2):
    for _ in range(steps):
        g = gradient(f, v); v = v - np.clip(f(v) / np.maximum((g * g).sum(1), .2), -.002, .002)[:, None] * g
    return v.astype(np.float32)
