"""Colours and fine relief of the default character, evaluated per texel, so that
every line is as sharp as the texture allows. Colours are linear."""
import numpy as np
import mannequin as M
from mannequin import V, S, length, smoothstep, band

SHELL, GREY, DARK, BLACK = (.74, .73, .70), (.235, .24, .25), (.050, .053, .060), (.012, .013, .016)
RUBBER, ORANGE, WHITE = (.026, .028, .032), (.80, .165, .018), (.80, .80, .78)
AA = .00028  # half the width of an edge, about one texel

FONT = {  # strokes on a 4 x 6 grid
    "O": [[(1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0)]], "P": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)]],
    "E": [[(4, 0), (0, 0), (0, 6), (4, 6)], [(0, 3), (3, 3)]], "N": [[(0, 0), (0, 6), (4, 0), (4, 6)]], "H": [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    "R": [[(0, 0), (0, 6), (3, 6), (4, 5), (4, 4), (3, 3), (0, 3)], [(2, 3), (4, 0)]], "I": [[(0, 0), (0, 6)]], "A": [[(0, 0), (0, 5), (1, 6), (3, 6), (4, 5), (4, 0)], [(0, 2.4), (4, 2.4)]],
    "L": [[(0, 6), (0, 0), (4, 0)]], "1": [[(0, 5), (1, 6), (1, 0)]], "-": [[(0, 3), (3, 3)]], " ": []}
FONT["0"] = FONT["O"]

def text(u, v, string, size, weight=.5):
    """Distance to a line of text centred on (0, 0), `size` high."""
    k = size / 6; strokes, x = [], 0
    for c in string:
        w = max([p[0] for l in FONT[c] for p in l], default=2)
        for l in FONT[c]: strokes += [((a[0] + x) * k, a[1] * k, (b[0] + x) * k, b[1] * k) for a, b in zip(l, l[1:])]
        x += w + 1.9
    half = (x - 1.9) * k / 2; d = np.full(len(u), 1., np.float32)
    near = np.flatnonzero((np.abs(u) < half + size) & (np.abs(v) < size)); p, q = u[near] + half, v[near] + size / 2
    best = d[near]
    for x0, y0, x1, y1 in strokes:
        dx, dy = x1 - x0, y1 - y0; t = np.clip(((p - x0) * dx + (q - y0) * dy) / (dx * dx + dy * dy), 0, 1)
        best = np.minimum(best, np.hypot(p - x0 - t * dx, q - y0 - t * dy))
    d[near] = best - weight * k
    return d

def slot(u, v, hu, hv, r):
    a, b = np.abs(u) - hu + r, np.abs(v) - hv + r
    return np.hypot(np.maximum(a, 0), np.maximum(b, 0)) + np.minimum(np.maximum(a, b), 0) - r

def noise(P, f):
    p = P * f; i = np.floor(p); w = p - i; w = w * w * (3 - 2 * w); i = i.astype(np.int64); out = 0
    for c in np.ndindex(2, 2, 2):
        q = i + np.array(c); h = (q[:, 0] * 73856093 ^ q[:, 1] * 19349663 ^ q[:, 2] * 83492791) & 0xffffff
        h = ((h * 1103515245 + 12345) >> 7) & 0xffff
        out = out + h / 65535 * np.prod(np.where(np.array(c), w, 1 - w), 1)
    return out.astype(np.float32)

class Coat:
    def __init__(s, n, color, rough):
        s.h = np.zeros(n, np.float32); s.c = np.tile(np.float32(color), (n, 1)); s.r = np.full(n, rough, np.float32); s.front = 1
    def fill(s, d, color, rough=None):
        """Paints where d < 0."""
        a = np.clip(.5 - d / (2 * AA), 0, 1) * s.front
        s.c += (np.float32(color) - s.c) * a[:, None]
        if rough is not None: s.r += (rough - s.r) * a
    def groove(s, d, width=.0013, depth=.0009, shade=.72):
        e = np.abs(d) - width / 2; s.h -= depth * smoothstep(.0005, -.0005, e) * s.front
        s.c *= 1 - shade * (np.clip(.5 - e / (2 * AA), 0, 1) * s.front)[:, None]
    def inlay(s, d, color, rough, depth=.0008):
        """A recessed panel of another material with a gap around it."""
        s.fill(d, color, rough); s.h -= depth * smoothstep(.0005, -.0005, d) * s.front; s.groove(d, .0011, .0006, .8)
    def screw(s, P, at, r=.0030):
        d = length(P - V(*at)); s.fill(d - r, DARK, .35); s.groove(d - r, .0008, .0005, .8)
        s.h -= .0009 * smoothstep(.0004, -.0004, d - r * .42) * s.front; s.fill(d - r * .42, BLACK, .6)
    def target(s, u, v, r):
        """The marker that cameras track on crash test dummies."""
        d = np.hypot(u, v); q = np.where(u * v > 0, 1, -1) * np.minimum(np.abs(u), np.abs(v))
        s.fill(d - r, BLACK, .42); s.fill(d - r * .90, ORANGE, .42); s.fill(np.maximum(d - r * .90, q), BLACK, .42)
        s.groove(d - r, .0005, .0002, .3)

def edge_line(c, region, inset=.0085): c.groove(region + inset, .0010, .0007, .62)

def paint(name, side, P):
    """name without its side; side is 1 for left and centre parts, -1 for right ones. P in world space."""
    A = P * V(1, 1, 1); A[:, 0] = np.abs(A[:, 0]); x, y, z = P.T.copy(); ax = A[:, 0]; n = len(P)
    s, u = M.along(A), M.along(A, M.SHOULDER, M.ACROSS)
    if name == "helmet":
        c = Coat(n, SHELL, .30)
        c.groove(M.visor_region(A) - .0115, .0011, .0008)
        c.groove(np.where(z < -.020, y - (1.600 + .10 * (z + .02)), 1), .0012, .0009)
        crest = np.where((y > 1.672) | (z < -.02), ax - .0145, 1); c.fill(np.where((y > 1.684) | (z < -.03), crest, 1), GREY, .4); c.groove(crest)
        c.front = z > .03
        for i in range(3): c.inlay(slot(ax - .0145, y - (1.590 - .0085 * i), .0085 - .0012 * i, .0019, .0018), BLACK, .7, .0016)
        c.front = z < -.05; c.fill(text(-x, y - 1.578, "OP-01", .0095), DARK, .45); c.front = 1
    elif name == "visor":
        c = Coat(n, (.006, .007, .010), .07); c.fill(M.visor_region(A) + .0028, (.010, .012, .017), .05)
    elif name == "chest":
        c = Coat(n, SHELL, .36); e = M.chest_region(A); edge_line(c, e, .0100)
        collar = length((A - V(0, 1.50, -.004)) * V(1, .52, 1)) - .1080; c.inlay(collar, GREY, .48, .0005)
        c.inlay(np.maximum(.126 + .25 * np.maximum(y - 1.27, 0) - ax, y - 1.318), GREY, .48, .0005)
        c.fill(np.maximum(np.abs(collar - .0045) - .0011, .055 - z), ORANGE, .4)
        f = c.front = (z > .0).astype(np.float32)
        c.groove(np.where((y < 1.392) & (y > 1.262), x, 1), .0013, .0010)
        c.groove(np.where((ax < .125), y - (1.292 - .42 * ax + 3.6 * ax * ax), 1), .0014, .0010)                       # under the chest
        c.inlay(np.maximum(slot(ax - .098 + .25 * (y - 1.245), y - 1.243, .020, .0125, .003), 0 - z), DARK, .55)
        for i in range(3): c.groove(np.where(np.abs(ax - .098 + .25 * (y - 1.245)) < .016, y - (1.2365 + .0065 * i), 1), .0018, .0014)
        for q in ((.045, 1.275, 0), (.128, 1.375, 0)): c.screw(np.stack([ax, y, 0 * y], 1), q)
        c.target(x - .073, y - 1.352, .0200)
        c.fill(text(x + .073, y - 1.357, "OP-01", .0125), DARK, .45); c.fill(slot(x + .073, y - 1.344, .0265, .0008, .0004), ORANGE, .45)
        c.front = 1 - f
        c.groove(np.where(y < 1.40, ax - .021, 1), .0013, .0010); c.inlay(slot(x, y - 1.305, .0125, .064, .003), DARK, .55)
        for i in range(9): c.groove(np.where(ax < .0095, y - (1.253 + .013 * i), 1), .0030, .0018)
        c.groove(np.where((ax > .021), y - (1.300 + .35 * ax), 1)); c.groove(np.where(ax > .021, y - (1.235 - .10 * ax), 1))
        for q in ((.036, 1.292, 0), (.120, 1.322, 0), (.036, 1.248, 0)): c.screw(np.stack([ax, y, 0 * y], 1), q)
        c.fill(text(-x + .078, y - 1.268, "OPENPHORIA", .0085), DARK, .45)
        c.front = 1
    elif name == "hips":
        c = Coat(n, SHELL, .36); edge_line(c, M.brief(A) * -1, .0095); f = c.front = (z > 0).astype(np.float32)
        c.groove(np.where(y < .985, x, 1), .0013, .0010); c.groove(y - (.985 + .10 * ax)); c.inlay(slot(x, y - 1.0005, .0165, .0062, .002), GREY, .45); c.fill(text(x, y - 1.0005, "01", .0062), WHITE, .45)
        c.front = 1 - f; c.groove(x, .0013, .0010); c.groove(y - (.985 + .25 * ax)); c.screw(np.stack([ax, y, 0 * y], 1), (.030, 1.006, 0)); c.front = 1
        c.fill(np.maximum(band(z, -.021, .021), 1.0 - y), GREY, .5)
    elif name == "pauldron":
        c = Coat(n, SHELL, .36); c.groove(s - .064, .0012, .0009); c.fill(band(s, .067, .0725), ORANGE if side > 0 else GREY, .42)
        c.groove(s + .030, .0010, .0007, .62); c.front = u > .02; c.target(s - .020, z - .002, .0165); c.front = 1
    elif name == "upper_arm":
        c = Coat(n, SHELL, .38); c.groove(s - .228, .0010, .0007, .62); c.groove(s - .128, .0010, .0007, .62); c.front = u > 0
        c.inlay(slot(s - .178, z, .036, .0115, .004), GREY, .5); c.screw(np.stack([s, 0 * s, z], 1), (.150, 0, 0)); c.screw(np.stack([s, 0 * s, z], 1), (.206, 0, 0)); c.front = 1
    elif name == "forearm":
        c = Coat(n, SHELL, .38); c.groove(s - .508, .0010, .0007, .62); t = s + .16 * np.maximum(z, 0); c.groove(t - .350, .0010, .0007, .62); c.front = u > 0
        c.inlay(np.maximum(np.abs(z) - (.0165 - .055 * (s - .38)), band(s, .372, .488)), DARK, .5)
        c.fill(np.maximum(np.abs(z) - .0014, band(s, .384, .452)), ORANGE, .4); c.fill(text((s - .471) * -side, z, "L" if side > 0 else "R", .0085), WHITE, .45); c.front = 1
        c.front = u < -.004; c.groove(np.where(band(s, .39, .47) < 0, np.abs(z) - .010, 1)); c.front = 1
    elif name == "cuff": c = Coat(n, ORANGE, .42); c.groove(s - .537, .0010, .0008, .5)
    elif name == "hand_plate": c = Coat(n, SHELL, .38); w = s - .545; c.inlay(slot(w - .050, z, .021, .0165, .003), GREY, .5); c.fill(np.maximum(np.abs(z) - .0011, np.abs(w - .050) - .013), ORANGE, .4)
    elif name == "glove":
        c = Coat(n, RUBBER, .72); w = s - .545; c.h += .00012 * np.sin((w + z) * 2 * np.pi / .0032) * np.sin((w - z) * 2 * np.pi / .0032)
        for k in (.004, .009, .014): c.groove(w - k, .0016, .0010, .35)
        c.front = w > .08
        for f, ang in ((1, 10), (2, 30)):
            for q in M.FINGERS:
                a0 = np.radians(10); p = q[1] * np.cos(a0); p2 = p + q[2] * np.cos(np.radians(30)); c.groove(np.where(np.abs(z - q[0]) < .0098, w - .088 - (p if f == 1 else p2), 1), .0013, .0008, .4)
        c.front = 1; palm = np.maximum(slot(w - .052, z, .026, .024, .008), u + .004); c.fill(palm, DARK, .85); c.groove(np.where(u < -.004, palm, 1), .0010, .0007, .5)
    elif name == "thigh":
        c = Coat(n, SHELL, .36); edge_line(c, M.brief(A) + .016, .0110); low = .583 + .020 * smoothstep(0, .04, z) * np.exp(-((ax - .10) / .03) ** 2); c.groove(y - low - .010, .0010, .0007, .62)
        out = c.front = (ax > .12).astype(np.float32); half = .017 + .055 * np.maximum(y - .70, 0)
        c.inlay(np.maximum(np.abs(z - .002) - half, band(y, .655, .850)), GREY, .5); c.fill(np.maximum(np.abs(z - .002) - .0016, band(y, .690, .795)), ORANGE, .4)
        c.target(z - .002, y - .824, .0150); c.fill(text((z - .002) * -side, y - .670, "L" if side > 0 else "R", .012), WHITE, .45)
        c.front = 1 - out; f = c.front = (z > .02) * (1 - out); c.groove(np.where(band(y, .64, .80) < 0, ax - (.075 + .10 * (.80 - y)), 1)); c.screw(np.stack([ax, y, 0 * y], 1), (.108, .632, 0)); c.front = 1
    elif name == "knee":
        c = Coat(n, DARK, .5); d = length((A - V(.10, .512, .058)) * V(1.35, 1, 0)); c.groove(d - .036); c.groove(d - .024, .0010, .0007); c.inlay(slot(ax - .10, y - .512, .0085, .0032, .003), ORANGE, .4, .0004)
    elif name == "shin":
        c = Coat(n, SHELL, .36); high = .432 - .035 * smoothstep(.01, -.04, z); c.groove(y - high + .010, .0010, .0007, .62); c.groove(y - .144 + .012 * smoothstep(0, .03, z), .0010, .0007, .62)
        f = c.front = (z > .012).astype(np.float32); c.groove(np.where(y > .175, np.abs(ax - .10) - (.0065 + .042 * (y - .17)), 1)); c.fill(np.maximum(np.abs(ax - .10) - .005, np.abs(y - .395) - .010), ORANGE, .4)
        for i in range(3): c.groove(np.where(np.abs(ax - .10) < .0095, y - (.360 - .008 * i), 1), .0024, .0015)
        c.front = z < -.018; c.inlay(np.maximum(np.abs(ax - .10) - (.0125 + .035 * np.maximum(y - .20, 0)), band(y, .195, .372)), GREY, .5)
        for i in range(5): c.groove(np.where(np.abs(ax - .10) < .010, y - (.335 - .010 * i), 1), .0030, .0016)
        c.front = 1
    elif name == "shoe":
        c = Coat(n, (.040, .043, .050), .62); c.h += .00012 * np.sin((y + z) * 2 * np.pi / .0032) * np.sin((z - y + ax) * 2 * np.pi / .0032) * (z > .0) * (y > .03)
        c.groove(z - .118 + .35 * np.maximum(y - .02, 0), .0014, .0010); c.groove(np.where(z < .1, y - (.047 + .10 * np.maximum(-z, 0)), 1), .0012, .0009)
        strap = np.where(y > .050, np.abs(z - .046 + .25 * (ax - .10)) - .0125, 1); c.inlay(strap, GREY, .6, -.0008); c.fill(np.maximum(strap + .0095, .012 - (ax - .10)), ORANGE, .5)
        c.front = z < -.040; c.fill(np.maximum(np.abs(ax - .10) - .0085, band(y, .040, .098)), ORANGE, .42); c.groove(np.maximum(np.abs(ax - .10) - .0085, band(y, .040, .098)), .0010, .0007); c.front = 1
    elif name == "sole":
        c = Coat(n, SHELL, .55); c.groove(np.where(y > .003, y - .0125 - .010 * smoothstep(.10, .19, z) ** 1.5, 1), .0016, .0012, .5); under = y < .0022 + M.toe_lift(A)
        c.fill(np.where(under, -1, 1), DARK, .8); c.front = under; c.groove(np.where(M.footprint(A) < -.008, (z * 1.0 + .35 * np.abs(ax - .103)) % .012 - .006, 1), .0045, .0022, .5); c.front = 1
    elif name in ("ear", "elbow_disc", "knee_disc"):
        c = Coat(n, DARK, .42)
        centre = {"ear": V(.0745, 1.628, -.018), "knee_disc": V(.10, .50, .004), "elbow_disc": M.ELBOW.astype(np.float32)}[name]; axis = M.ACROSS if name == "elbow_disc" else np.array([1, 0, 0])
        q = A - centre; h = q @ V(*axis); d = np.sqrt(np.maximum((q * q).sum(1) - h * h, 0)); r = {"ear": .0185, "knee_disc": .017, "elbow_disc": .014}[name]
        c.fill(np.abs(d - r * .62) - r * .10, ORANGE, .4); c.groove(d - r * .78, .0009, .0007); c.groove(d - r * .46, .0009, .0007); c.inlay(d - r * .22, BLACK, .6)
    elif name.startswith("abs") or name.startswith("spine"):
        c = Coat(n, (.075, .079, .088), .48); i = int(name[-1])
        if name[0] == "a": c.groove(np.where(ax < .060, y + .35 * np.maximum(ax - .03, 0) - (1.205 - .0385 * i - .0290), 1), .0010, .0008); c.fill(np.maximum(np.abs(ax - .046) - .0070, np.abs(y - (1.205 - .0385 * i - .0165)) - .0012), ORANGE if i == 0 else GREY, .4)
        else: c.groove(ax - .012, .0010, .0008)
    else:  # suit: ribs where it bends, a fine weave elsewhere
        c = Coat(n, RUBBER, .78); arm = ax > .23; leg = ~arm & (y < .84)
        rib = np.where(arm, smoothstep(.05, .040, np.abs(s - .29)), np.where(leg, np.maximum(smoothstep(.078, .066, np.abs(y - .508)), smoothstep(.045, .035, np.abs(y - .115))),
              np.maximum(smoothstep(.085, .072, np.abs(y - 1.115)), smoothstep(.045, .035, np.abs(y - 1.515)))))
        t = np.where(arm, s, y); c.h += .0011 * rib * np.abs(np.sin(t * np.pi / .0085)) ** .7; c.c *= (1 - .45 * rib * (np.abs(np.sin(t * np.pi / .0085)) < .3))[:, None]
        c.h += .00012 * (1 - rib) * np.sin((ax + y) * 2 * np.pi / .0034) * np.sin((y - ax + z) * 2 * np.pi / .0034)
    return c

def finish(c, P):
    """Slight variation, so that large areas do not look like plastic wrap."""
    a, b = noise(P, 14.), noise(P + 3, 95.)
    c.r = np.clip(c.r + (a - .5) * .10 + (b - .5) * .05, .04, 1); c.c = np.clip(c.c * (1 + (a - .5) * .05)[:, None], 0, 1)
    return c
