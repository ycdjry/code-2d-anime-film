"""Who is in the film. One function per character, so that  film.py sheet snail  can show it.

The sample: a snail as big as a cart whose shell is a home. It shows each way to build a thing: turned (lathe, tube), cut (plate), melted anew
for every drawing (soft), hanging and swinging (hangs), painted on (skin for areas, brush for marks). Units are metres, it faces -Y."""

import numpy as np, math
from geo import *
from cel import pen, dab
from rig import Puppet, rot

BODY = mat("snail", (240, 212, 164), ink=(118, 74, 54), shade=(1.12, 1.0, 0.92), smooth=True)
SOLE = mat("snail sole", (214, 172, 122), on=BODY, ink=(118, 74, 54), smooth=True)
SHELL = mat("shell", (208, 126, 82), ink=(92, 46, 40), smooth=True)
BAND = mat("shell band", (242, 216, 168), on=SHELL, ink=(120, 72, 54), smooth=True)
GROW = mat("shell lines", (176, 96, 66), on=SHELL, ink=(92, 46, 40), smooth=True)
WOOD = mat("wood", (158, 116, 78))
DOOR = mat("door", (88, 140, 128), "enamel")
TRIM = mat("trim", (236, 220, 184))
PANE = mat("pane", (255, 218, 138), "glow")
EYE = mat("eye", (46, 34, 38), rim=False)
LINEN = mat("linen", (250, 248, 240), ink=(110, 112, 126), smooth=True)
RED = mat("red cloth", (204, 74, 62), ink=(92, 30, 34), smooth=True)
OCHRE = mat("ochre cloth", (232, 178, 84), ink=(116, 74, 34), smooth=True)

# the shell is a tube wound on a growing spiral, in the plane x = 0
TURNS, GROWTH, FAT, WIDE = 2.7, math.log(2.2) / (2 * math.pi), 0.47, 1.30


def coil(back):
    """middle of the tube and its radius, `back` radians before the mouth of the shell"""
    r = np.exp(-GROWTH * back)
    a = back - 0.62
    return np.stack([0 * r, -r * np.cos(a), r * np.sin(a)], -1), FAT * r


def shell():
    b = np.linspace(TURNS * 2 * math.pi, 0, 190)
    P, r = coil(b)
    m = tube(P, r, SHELL, 0, 44).scaled(WIDE, 1, 1)
    V, sn = m.arr()
    m.V, m.sn = [V], [unit(sn * 0.62 + unit(V) * 0.38)]

    def skin(P, cls, pid):  # bands along the coil and growth lines across it, from the place on the coil
        q = np.hypot(P[:, 1], P[:, 2])
        a = np.arctan2(P[:, 2], -P[:, 1]) + 0.62
        k = np.round((-np.log(np.maximum(q, 1e-3)) / GROWTH - a) / (2 * math.pi)).clip(0, TURNS)
        t = a + 2 * math.pi * k
        o = (q / np.exp(-GROWTH * t) - 1) / FAT
        w = fbm(np.stack([t * 1.6, o, o * 0], 1), 1.0, 2, 7) - 0.5
        g = (t * 2.3 + 0.8 * w + 0.10 * np.abs(o)) % 1
        c = np.where((o > 0.10 + 0.16 * w) & (o < 0.52 + 0.16 * w), BAND, np.where(g < 0.17 + 0.12 * w, GROW, SHELL))
        return c, k + 1

    m.skin = skin
    e = np.exp(-GROWTH * TURNS * 2 * math.pi)
    m.join(sphere(e * 0.62, SHELL, 9), T(sx=1.5))
    return m


def window(r, bars=True):
    """a round window facing -Y"""
    m = M().join(cyl(r * 1.08, 0.22, TRIM, 5, 40, 0.01), T(0, 0.11, 0, rx=90)).join(torus(r, r * 0.17, TRIM, 1, 40, 10), T(rx=90))
    m.join(disc(r, PANE, 2), T(0, -0.005, 0, rx=90))
    if bars:
        m.join(rbox(r * 0.10, r * 0.16, r * 2, r * 0.04, TRIM, 3))
        m.join(rbox(r * 2, r * 0.16, r * 0.10, r * 0.04, TRIM, 4))
    return m


def door():
    a = np.linspace(0, math.pi, 15)
    arch = lambda w, h: [(-w, 0), (w, 0)] + [(w * math.cos(q), h + w * math.sin(q)) for q in a]
    m = plate(arch(0.31, 0.52), 0.22, TRIM, 1)
    m.join(plate(arch(0.235, 0.50), 0.08, DOOR, 2), T(0, -0.10, 0.035))
    for x in (-0.115, 0, 0.115):
        m.join(rbox(0.012, 0.02, 0.62, 0.005, IRON, 3), T(x, -0.142, 0.36))
    m.join(window(0.085, False), T(0, -0.142, 0.56))
    m.join(sphere(0.028, BRASS, 5), T(0.16, -0.155, 0.30))
    m.join(rbox(0.80, 0.34, 0.06, 0.02, WOOD, 6, seed=2), T(0, -0.10, -0.02))
    return m


def on_shell(back, side=-1, lift=0.0, m=None):
    """a thing that faces -Y, set on the flank of the shell"""
    P, r = coil(np.float64(back))
    return M().join(m, T(side * (r * WIDE + lift), P[1], P[2], rz=side * 90))


def snail():
    top, _ = coil(np.float64(2.05))
    r = coil(np.float64(2.05))[1]
    c0 = np.array([0, top[1] * 1.30, top[2] + r * 0.80])
    pipe = np.array([c0, c0 + [0, -0.02, 0.34], c0 + [0, -0.13, 0.60], c0 + [0, -0.15, 1.16]])
    tip = pipe[-1]
    rear = np.array([0, 0.72, 0.70])
    post = np.array([rear, rear + [0, 0.24, 0.80], rear + [0, 0.52, 1.66]])
    a, b = pipe[-1] - [0, 0, 0.12], post[-1] - [0, 0, 0.06]
    u = np.linspace(0, 1, 40)[:, None]
    line = a + (b - a) * u - [0, 0, 0.16] * np.sin(u * math.pi)
    chimney = (
        tube(spline3(pipe), 0.085, IRON, 0, 18)
        .join(cyl(0.105, 0.06, IRON, 1), T(*pipe[1]))
        .join(lathe([(0.001, 0.26), (0.17, 0.10), (0.175, 0.085)], 40, IRON, 2, thick=0.02), T(*tip))
        .join(tube([tip - [0.07, 0, 0.02], tip + [-0.07, 0, 0.14]], 0.010, IRON, 3), None)
        .join(tube([tip + [0.07, 0, -0.02], tip + [0.07, 0, 0.14]], 0.010, IRON, 3), None)
    )
    J = {
        "root": (None, (0, 0, 0)),
        "shell": ("root", (0, 0.30, 1.12)),
        "neck": ("root", (0, -0.98, 0.40)),
        "head": ("neck", (0, -0.50, 0.62)),
    }
    feel = M()
    [
        feel.join(tube([(x * 0.09, -0.22, -0.11), (x * 0.13, -0.32, -0.17), (x * 0.15, -0.39, -0.17)], (0.040, 0.030, 0.020), BODY, 1, 12))
        for x in (1, -1)
    ]
    parts = [
        ("shell", "shell", shell()),
        ("door", "shell", on_shell(0.42, -1, -0.02, M().join(door(), T(0, 0, -0.42)))),
        ("window1", "shell", on_shell(2.55, -1, 0.035, window(0.185))),
        ("window2", "shell", on_shell(4.05, -1, 0.02, window(0.125))),
        ("window3", "shell", on_shell(1.5, 1, 0.04, window(0.20))),
        ("chimney", "shell", chimney),
        ("post", "shell", tube(post, (0.045, 0.040, 0.032), WOOD, 0, 12)),
        ("line", "shell", tube(line, 0.009, INK, 0, 6)),
        ("feelers", "head", feel),
    ]
    p = Puppet(
        "snail",
        J,
        parts,
        {"body": body},
        lambda q, pup: {
            "root": T(*q.get("at", (0, 0, 0)), *q.get("turn", (0, 0, 0))),
            "shell": rot(*q.get("shell", (0, 0, 0))),
            "neck": rot(*q.get("neck", (0, 0, 0))),
            "head": rot(*q.get("head", (0, 0, 0))),
        },
    )
    p.hangs = []
    for x, n in ((1, "eyeL"), (-1, "eyeR")):  # the stalks are springs, they lag and tremble by themselves
        P = np.array([(x * 0.11, -0.02, 0.12), (x * 0.15, -0.06, 0.32), (x * 0.20, -0.12, 0.52), (x * 0.24, -0.20, 0.70)])
        p.hangs.append(dict(name=n, joint="head", P=P, pin=1, stiff=0.55, fall=0.12, air=1.4, loose=0.86, skin=stalk))
    for n, u0, u1, h, K in (("sheet", 0.08, 0.50, 0.74, LINEN), ("towel", 0.57, 0.74, 0.50, RED), ("shirt", 0.80, 0.94, 0.36, OCHRE)):
        i = np.linspace(u0, u1, 7)
        top = np.stack([np.interp(i, u[:, 0], line[:, k]) for k in range(3)], 1)
        G = top[None] - np.array([0, 0, 1.0]) * np.linspace(0, h, 8)[:, None, None]
        p.hangs.append(
            dict(name=n, joint="shell", P=G, pin=1, air=4.5, loose=0.93, stiff=0.10, skin=lambda X, K=K: sheet(X, K, 0, K, th=0.006))
        )
    p.chimney = ("shell", tuple(tip + [0, 0, 0.22]))
    p.close = ("head", (0, 0, 0.25), 2.2)
    p.rest = dict(shell=(-8, 0, 0))
    p.scene = dict(wk=1.6, old=0.02, glow=0.75)
    return p


def spline3(P, n=30):
    from scipy.interpolate import make_interp_spline

    return make_interp_spline(np.linspace(0, 1, len(P)), P, min(3, len(P) - 1))(np.linspace(0, 1, n))


def stalk(X):
    X = spline3(X, 14)
    m = tube(X, np.interp(np.linspace(0, 1, 14), (0, 0.3, 1), (0.062, 0.046, 0.040)), BODY, 0, 14)
    c = X[-1] + unit(X[-1] - X[-2]) * 0.05
    m.join(sphere(0.098, EYE, 1), T(*c))
    m.brush = lambda P, C, L, px, scene: dab(
        dab(C, np.linalg.norm(P - c - np.array([-0.036, -0.072, 0.056]), axis=1) - 0.030, px, (255, 255, 250)),
        np.linalg.norm(P - c - np.array([0.036, -0.084, -0.034]), axis=1) - 0.014,
        px,
        (190, 176, 180),
    )
    return m


def body(W, pose):
    """foot, neck and head in one skin. phase runs waves along the sole from tail to head, which is how a snail walks"""
    ph, R, at = pose.get("phase", 0.0), W["root"][:3, :3], lambda j, p: (W[j] @ np.append(np.asarray(p, float), 1))[:3]
    S = []
    st = pose.get("stretch", 1.0)
    for i in range(11):
        u = i / 10
        y = -1.12 + 3.0 * u * st
        w = 0.40 * (1 - 0.10 * u) * min(1, (1.12 - u) * 1.9) ** 0.6
        s = math.sin(2 * math.pi * (u * 2.6 + ph))
        S.append(ball(at("root", (0, y, 0.13 + 0.016 * s)), (w * (1 + 0.035 * s), 0.32, 0.055 + 0.155 * (1 - u) ** 0.7), BODY, R, k=0.12))
    S += [
        ball(at("root", (0, -0.35, 0.42)), (0.42, 0.72, 0.34), BODY, R, k=0.2),
        limb(at("neck", (0, 0.05, 0)), at("head", (0, 0.06, 0)), 0.31, 0.225, BODY, k=0.16),
        ball(at("head", (0, -0.05, 0)), (0.245, 0.30, 0.225), BODY, W["head"][:3, :3], k=0.12),
    ]
    m = soft(S, k=0.12, h=0.042, lean=0.30)
    inv, foot = np.linalg.inv(W["head"]), np.linalg.inv(W["root"])
    m.skin = lambda P, cls, pid: (np.where((P @ foot[:3, :3].T + foot[:3, 3])[:, 2] < 0.10, SOLE, BODY), pid)

    def brush(P, C, lum, px, scene):  # a small smile
        q = P @ inv[:3, :3].T + inv[:3, 3]
        f = q[:, 1] < -0.10
        x = np.where(q[:, 0] < 0, -1, 1) * np.hypot(q[:, 0], 0)
        d = pen(
            x[f],
            q[f, 2],
            [(-0.15, -0.035), (-0.08, -0.085), (0, -0.10), (0.08, -0.085), (0.15, -0.035)],
            (0.010, 0.020, 0.022, 0.020, 0.010),
        )
        C[f] = dab(C[f], d, px[f], (118, 66, 54), lum[f])
        return C

    m.brush = brush
    return m
