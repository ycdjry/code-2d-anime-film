"""Who is in the film. One function per character, so that  film.py sheet whale  can show it.

whale: a paper lantern in the shape of a whale, with a bamboo pole in its mouth to carry the small lamp on, as people carry theirs. Bamboo hoops under paper, a lamp burning inside, a lacquered vent where the blowhole is and a
cap with a tassel below it, as on any lantern. The skin is one mesh made anew for every drawing, bent along the spine, so it swims.
lamp: a small round lantern on a cord, the whale's own kind. The cord hangs from a point that is moved: a mouth first, then a hook.
Units are metres, they face -Y."""

import numpy as np, math
from geo import *
from cel import pen, dab
from rig import Puppet

RIB = (128, 44, 40)  # hoops and outline: a deep red, never black
# paper with light behind it: three flat tones each, nearest the flame first. Glow = no outer light on it
R0 = mat("red hot", (255, 158, 78), "glow", ink=RIB, smooth=True)
R9 = mat("red core", (255, 192, 104), "glow", on=R0, ink=RIB, smooth=True)
R1 = mat("red mid", (238, 104, 62), "glow", on=R0, ink=RIB, smooth=True)
R2 = mat("red edge", (186, 62, 58), "glow", on=R0, ink=(92, 32, 44), smooth=True)
C0 = mat("cream hot", (255, 240, 176), "glow", on=R0, ink=(196, 104, 58), smooth=True)
C9 = mat("cream core", (255, 250, 212), "glow", on=R0, ink=(206, 120, 66), smooth=True)
C1 = mat("cream mid", (255, 212, 128), "glow", on=R0, ink=(184, 90, 54), smooth=True)
C2 = mat("cream edge", (226, 150, 92), "glow", on=R0, ink=(142, 64, 50), smooth=True)
LACQ = mat("lacquer", (58, 40, 48), ink=(26, 18, 28), smooth=True)
GOLD = mat("gold", (226, 176, 92), ink=(96, 58, 40), smooth=True)
SILK = mat("silk", (214, 62, 56), ink=(98, 26, 38), smooth=True)
EMBER = mat("ember", (255, 226, 140), "glow", ink=(150, 70, 40), smooth=True)
CANE = mat("cane", (220, 157, 94), ink=(92, 56, 40), smooth=True)
CORD = mat("cord", (96, 52, 46), ink=(52, 28, 34), smooth=True)

# the hull ------------------------------------------------------------------------------------
LONG = 6.0
NOSE = -2.7  # y of the tip
_S = np.array([0, 0.004, 0.014, 0.035, 0.08, 0.15, 0.25, 0.37, 0.50, 0.63, 0.76, 0.88, 1.0])
_TOP = np.array([0.0, 0.22, 0.40, 0.60, 0.83, 1.00, 1.08, 1.03, 0.85, 0.60, 0.38, 0.23, 0.17])
_BOT = np.array([0.0, 0.26, 0.48, 0.72, 1.00, 1.20, 1.27, 1.17, 0.92, 0.61, 0.36, 0.20, 0.14])
_WID = np.array([0.0, 0.24, 0.45, 0.68, 0.94, 1.12, 1.19, 1.12, 0.91, 0.63, 0.39, 0.22, 0.14])
HOOP = np.array(
    [0, 0.026, 0.080, 0.145, 0.205, 0.265, 0.325, 0.385, 0.445, 0.505, 0.565, 0.625, 0.685, 0.745, 0.80, 0.855, 0.905, 0.955, 1.0]
)


def _prof(s, A):
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(_S, A)(s)


def spine(s, q):
    """middle of the hull at s (0 nose, 1 tail) in the root's axes, and its slope. The beat runs from head to tail and grows"""
    ph, amp, side = q.get("phase", 0.0), q.get("amp", 1.0), q.get("side", 0.0)
    s = np.asarray(s, float)
    f = lambda s: (
        0.30 * np.clip(s - 0.35, 0, 1) ** 1.5
        + amp * (0.62 * np.clip(s - 0.10, 0, 1) ** 1.9 * np.sin(ph - 2.3 * s) + 0.055 * (1 - s) ** 2 * np.sin(ph + 1.5))
        + q.get("lift", 0.0) * np.clip(s - 0.30, 0, 1) ** 1.7
    )
    g = lambda s: side * np.clip(s - 0.25, 0, 1) ** 1.8
    e = 1e-3
    P = np.stack([g(s), NOSE + LONG * s, f(s)], -1)
    t = np.stack([(g(s + e) - g(s - e)) / (2 * e), 0 * s + LONG, (f(s + e) - f(s - e)) / (2 * e)], -1)
    return P, unit(t)


def frame(s, q):
    """spine point with its axes (right, back, up) as a matrix in the root's axes"""
    P, t = spine(np.float64(s), q)
    r = unit(np.cross(t, [0, 0, 1.0]))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, t, np.cross(r, t), P
    return m


def hull(W, q):
    root = W["root"]
    sub = 5
    u = np.concatenate([np.linspace(0, 1, sub, endpoint=False)] * (len(HOOP) - 1) + [[1.0]])
    k = np.concatenate([np.repeat(np.arange(len(HOOP) - 1), sub), [len(HOOP) - 2]])
    s = HOOP[k] + (HOOP[k + 1] - HOOP[k]) * u
    s[0] = 1e-5
    puff = 1 + (0.050 * np.sin(np.pi * u) ** 0.75) * (k > 0)  # paper swells between the hoops
    n = 72
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, z = np.cos(a), np.sin(a)
    c, z = np.sign(c) * np.abs(c) ** 0.92, np.sign(z) * np.abs(z) ** 0.92  # a little square, bamboo is
    top, bot, wid = (_prof(s, A) * puff for A in (_TOP, _BOT, _WID))
    P, t = spine(s, q)
    r = unit(np.cross(t, np.tile([0, 0, 1.0], (len(t), 1))))
    up = np.cross(r, t)
    X = wid[:, None] * c
    Z = np.where(z > 0, top[:, None], bot[:, None]) * z
    V = P[:, None] + r[:, None] * X[..., None] + up[:, None] * Z[..., None]
    lean = (t * (s - 0.42)[:, None] * 1.3)[:, None]
    N = unit(r[:, None] * (X / np.maximum(wid[:, None], 0.05))[..., None] + up[:, None] * z[..., None] + lean)
    F = np.array(grid_faces(len(s), n))
    m = M()
    R, o = root[:3, :3], root[:3, 3]
    m.add(V.reshape(-1, 3) @ R.T + o, F, R1, np.repeat(k[:-1], n) + 1, N.reshape(-1, 3) @ R.T)
    tail = frame(1.0, q)[:3, 3]
    m.add(
        np.concatenate([V[-1], tail[None]]) @ R.T + o,
        np.array([(n, j, (j + 1) % n) for j in range(n)]),
        LACQ,
        40,
        np.tile(R @ [0, 1.0, 0], (n + 1, 1)),
    )

    ss = np.linspace(0, 1, 200)
    sp, _ = spine(ss, q)
    inv = np.linalg.inv(root)
    TOP, BOT = _prof(ss, _TOP), _prof(ss, _BOT)

    def place(P):
        """world -> s along the hull, h height there (-1 belly .. 1 back), side, metres above the spine"""
        p = P @ inv[:3, :3].T + inv[:3, 3]
        s = np.interp(p[:, 1], sp[:, 1], ss)
        dz = p[:, 2] - np.interp(p[:, 1], sp[:, 1], sp[:, 2])
        dx = p[:, 0] - np.interp(p[:, 1], sp[:, 1], sp[:, 0])
        tip = 0.80 * np.clip((0.09 - s) / 0.09, 0, 1)  # at the nose the hull shrinks to a point: measure by true height there
        h = np.where(dz > 0, dz / np.maximum(np.interp(s, ss, TOP), tip + 0.05), dz / np.maximum(np.interp(s, ss, BOT), tip + 0.05))
        return s, h, dx, dz

    breath = q.get("flame", 0.0)

    def skin(P, cls, pid):
        s, h, dx, dz = place(P)
        w = fbm(np.stack([s * 7, h * 1.6, np.sign(dx) * 3.0], 1), 1.0, 2, 11) - 0.5
        i = np.clip(np.searchsorted(HOOP, s) - 1, 0, len(HOOP) - 2)
        u = (s - HOOP[i]) / (HOOP[i + 1] - HOOP[i])
        # light: strongest low in the middle of the hull, falls to the ends, to back and keel, and where paper meets a hoop
        b = (
            1.0
            + breath
            - 0.85 * np.abs((s - 0.34) / 0.56) ** 2.0
            - 0.95 * np.abs(h + 0.10) ** 2.4
            - 0.20 * np.abs(2 * u - 1) ** 3
            + 0.34 * w
            + 0.45 * np.clip((0.045 - s) / 0.03, 0, 1) * (h < 0.7)
        )
        tone = np.where(b > 0.84, 3, np.where(b > 0.46, 0, np.where(b > 0.02, 1, 2)))
        belly = h < edge(s) + 0.05 * w
        c = np.where(belly, np.array([C0, C1, C2, C9])[tone], np.array([R0, R1, R2, R9])[tone])
        return np.where(cls == LACQ, LACQ, c), pid

    m.skin = skin
    m.brush = lambda P, C, L, px, scene: face(place(P), C, px, q)
    return m


_E = np.array(
    [
        (0, -0.10),
        (0.05, -0.12),
        (0.12, -0.19),
        (0.20, -0.27),
        (0.255, -0.27),
        (0.31, -0.32),
        (0.38, -0.42),
        (0.50, -0.52),
        (0.62, -0.62),
        (0.74, -0.80),
        (0.84, -1.3),
        (1.0, -1.5),
    ]
)


def edge(s):
    """where the red back ends and the pale belly begins, as height -1..1. The mouth runs along its front"""
    from scipy.interpolate import PchipInterpolator

    return PchipInterpolator(*_E.T)(np.clip(s, 0, 1))


EYE_S, EYE_Z = 0.222, 0.02


def face(at, C, px, q):
    s, h, dx, dz = at
    y = (s - EYE_S) * LONG  # metres, + toward the tail
    px = np.maximum(px, 1e-4)
    # pleats of the throat: painted strokes, not ink
    b = (s > 0.03) & (s < 0.60) & (h < edge(s) - 0.05)
    if b.any():
        an = np.arctan2(-dz[b] / np.maximum(_prof(s[b], _BOT), 0.05), np.abs(dx[b]) / np.maximum(_prof(s[b], _WID), 0.05))
        d = np.full(b.sum(), 9e9)
        for k, a in enumerate((0.62, 0.92, 1.22)):
            e = 0.57 - 0.05 * (k % 2) - 0.03 * k
            w = 0.013 * np.clip((s[b] - 0.03 - 0.012 * k) / 0.06, 0, 1) * np.clip((e - s[b]) / 0.16, 0, 1)
            d = np.minimum(d, np.where(w > 0, np.abs(an - a) * _prof(s[b], _WID) - w, 9e9))
        C[b] = dab(C[b], d, px[b], (222, 138, 80))
    f = s < 0.36
    y, z, c, k = y[f], dz[f], C[f], px[f]
    # mouth: along the border of red and cream, turned up at the corner
    m = np.linspace(0.0, 0.262, 22)
    zz = edge(m) * np.maximum(_prof(m, _BOT), 0.80 * np.clip((0.09 - m) / 0.09, 0, 1) + 0.05)
    part = q.get("mouth", 0.0)
    L = list(zip((m - EYE_S) * LONG, zz)) + [((0.272 - EYE_S) * LONG, zz[-1] + 0.030), ((0.280 - EYE_S) * LONG, zz[-1] + 0.080)]
    n = np.linspace(0, 1, len(L))
    c = dab(
        c,
        pen(y, z, L, np.interp(n, (0, 0.10, 0.6, 0.88, 1), (0.030, 0.038, 0.034, 0.030, 0.010)) + 0.09 * part * np.clip(1 - n * 2.2, 0, 1)),
        k,
        (112, 36, 38),
    )
    # eye: dark, wet, with a lid that can fall. q["eye"]: 1 open .. 0 shut, q["look"]: where it looks, (+ toward the nose, + up)
    z = z - EYE_Z
    r, lid = 0.165, 1 - q.get("eye", 1.0)
    ly, lz = q.get("look", (0, 0))
    ly = -ly
    ring = np.hypot(y, z * 1.04) - r
    bow = 1.1 - 2.3 * lid
    top = r * (1.02 - 1.72 * lid) - bow * y * y  # its edge: arched when open, a cradle when shut
    cut = lambda d, e=0.012: np.maximum(d, z - top + e)
    if lid < 0.96:
        # a soft fold round what is open. The lid is not drawn: it is paper like the rest
        c = dab(c, np.maximum(ring - 0.030, z - top - 0.030), k, (204, 82, 58))
        at_ = lambda a, b, y0=0, z0=0: np.hypot(y - ly * a - y0, z - lz * a - z0)
        c = dab(c, cut(ring, 0), k, (50, 28, 38))
        c = dab(c, np.maximum(cut(at_(0.045, 0, 0, -0.022) - r * 0.76), ring + 0.014), k, (124, 66, 46))
        c = dab(c, np.maximum(cut(at_(0.062, 0, 0, 0.004) - r * 0.60), ring + 0.018), k, (36, 20, 32))
        c = dab(c, cut(at_(0.030, 0, 0.056, 0.062) - 0.044), k, (255, 252, 240))  # the moon
        c = dab(c, cut(at_(0.030, 0, -0.062, -0.060) - 0.021), k, (255, 206, 128))  # its own lamp
    yy = np.linspace(-r * 1.08, r * 1.14, 9)
    tt = np.minimum(r * (1.02 - 1.72 * lid) - bow * yy**2, np.sqrt(np.maximum((r * 1.14) ** 2 - yy**2, 0)) + 0.004)
    c = dab(c, pen(y, z, list(zip(yy, tt)), np.interp(np.linspace(0, 1, 9), (0, 0.4, 1), (0.016, 0.036, 0.020))), k, (72, 26, 36))
    C[f] = c
    return C


# fins: paper on bamboo fingers -----------------------------------------------------------------
def paddle(base, out, back, up, long, chord, bend, sweep, fingers=5, pid=1, tones=(R1, R2)):
    """a fin as a sheet. out: along it, back: across it, up: its upper side. bend(u): how far it curls up at u. The fingers are panels: their borders get inked"""
    u, v = np.meshgrid(np.linspace(0, 1, 15), np.linspace(0, 1, 11), indexing="ij")
    w = chord * np.interp(u, (0, 0.10, 0.45, 0.80, 0.94, 1), (0.42, 0.62, 1.0, 0.72, 0.42, 0.10))
    x = long * u
    y = sweep * long * u**1.6 + (v - 0.30) * w + 0.035 * np.sin(v * fingers * math.pi) ** 2 * w * (v > 0.5) * u
    z = bend(u) + 0.05 * np.sin(np.pi * v) * chord
    G = base + out * x[..., None] + back * y[..., None] + up * z[..., None]
    m = sheet(G, tones[0], pid, tones[0], th=0.012, per=3)
    iv = np.linalg.inv(np.stack([out, back, up], 1))

    def skin(P, cls, pd):
        p = (P - base) @ iv.T
        a = np.clip(p[:, 0] / long, 0, 1)
        w = chord * np.interp(a, (0, 0.10, 0.45, 0.80, 0.94, 1), (0.42, 0.62, 1.0, 0.72, 0.42, 0.10))
        v = (p[:, 1] - sweep * long * a**1.6) / w + 0.30
        k = np.floor(np.clip(v, 0, 0.999) * fingers)
        g = np.abs(((v * fingers) % 1) - 0.5)
        return np.where(a + 0.25 * g > 0.62, tones[1], tones[0]), pid + k

    m.skin = skin
    return m


def fins(W, q):
    root = W["root"]
    m = []
    for x, nm in ((1, "fin_L"), (-1, "fin_R")):
        fr = root @ frame(0.345, q)
        lo = fr @ np.append([x * _prof(np.float64(0.345), _WID) * 0.90, 0, -0.52], 1)
        a = math.radians(q.get(nm, 46.0))  # degrees below level
        lag = math.radians(q.get(nm + "_tip", 0.0))
        yaw = math.radians(q.get("sweep", 34.0))
        out = np.array([x * math.cos(a) * math.cos(yaw), math.sin(yaw), -math.sin(a) * math.cos(yaw)])
        back = unit(np.array([-x * math.sin(yaw) * math.cos(a) * 0.9, math.cos(yaw), math.sin(yaw) * math.sin(a) * 0.3 - 0.25]))
        up = unit(np.cross(back, out)) * (-x)
        up = up if up[2] > 0 else -up
        R = fr[:3, :3]
        m.append(
            paddle(
                lo[:3], R @ out, R @ back, R @ up, 2.05, 1.22, lambda u, lag=lag: 1.6 * math.sin(lag) * u**2 + 0.10 * u * (1 - u), 0.10, 4
            )
        )
    return m


def fin_part(i):
    return lambda W, q: fins(W, q)[i]


def flukes(W, q):
    """two broad leaves of paper at the end, level as a whale's are. q["tail"]: turned up or down against the stock, q["twist"]: rolled toward the camera, q["tip"]: tips bent up by the air"""
    beat = -24 * q.get("amp", 1.0) * math.cos(q.get("phase", 0.0) - 2.3 - 0.5)
    fr = W["root"] @ frame(1.0, q) @ T(rx=q.get("tail", 24.0) + beat, ry=q.get("twist", -18.0))
    R, o = fr[:3, :3], fr[:3, 3]
    u, v = np.meshgrid(np.linspace(0, 1, 13), np.linspace(-1, 1, 25), indexing="ij")  # u from the leading to the hind edge, v across
    a, span = np.abs(v), 1.72
    lead = np.interp(a, (0, 0.10, 0.35, 0.65, 0.88, 1), (0.0, 0.10, 0.30, 0.62, 1.00, 1.34))
    hind = np.interp(a, (0, 0.05, 0.25, 0.50, 0.75, 0.92, 1), (0.66, 0.74, 1.02, 1.12, 1.18, 1.27, 1.36))
    y = lead * (1 - u) + hind * u - 0.02
    droop = math.radians(q.get("tip", 0.0))
    z = math.sin(droop) * 1.5 * a**2 + 0.06 * np.sin(np.pi * u) * (1 - a)
    G = np.stack([v * span, y, z], -1) @ R.T + o
    m = sheet(G, R1, 1, R1, th=0.014, per=2)
    iv = np.linalg.inv(fr)

    def skin(P, cls, pid):  # bamboo fingers run out from the stock like the bones of a fan
        p = P @ iv[:3, :3].T + iv[:3, 3]
        an = np.arctan2(p[:, 0], p[:, 1] + 0.42) / 0.235
        d = np.hypot(p[:, 0], p[:, 1] + 0.1)
        g = np.abs(an % 1 - 0.5)
        return np.where(d + 0.30 * g > 1.34, R2, np.where(d + 0.30 * g < 0.72, R0, R1)), 40 + np.floor(an)

    m.skin = skin
    return m


def fittings(W, q):
    """what is not paper: the vent on top, the cap below, the collar of the tail"""
    root = W["root"]
    m = M()
    fr = frame(CAP, q)
    top, bot = _prof(np.float64(CAP), _TOP), _prof(np.float64(CAP), _BOT)
    m.join(
        lathe(
            [(0.24, -0.10), (0.25, 0.02), (0.21, 0.07), (0.20, 0.15), (0.235, 0.18), (0.235, 0.22), (0.17, 0.22), (0.16, 0.04)],
            40,
            lambda r, z, a: np.where((z > 0.045) & (z < 0.085), GOLD, LACQ),
            lambda r, z, a: np.where(z > 0.045, np.where(z > 0.085, 3, 2), 1),
            smooth=False,
            wob=0,
        ),
        root @ fr @ T(0, 0, top - 0.01),
    )
    m.join(disc(0.18, EMBER, 4), root @ fr @ T(0, 0, top + 0.13))
    h = np.linspace(0, math.pi, 13)  # the wire it was once carried by
    m.join(tube(np.stack([0 * h, 0.24 * np.cos(h), 0.16 + 0.34 * np.sin(h)], 1), 0.020, LACQ, 5, 10), root @ fr @ T(0, 0, top))
    m.join(
        lathe(
            [(0.001, -0.10), (0.10, -0.10), (0.15, -0.06), (0.24, 0.0), (0.26, 0.09)],
            40,
            lambda r, z, a: np.where((z > -0.03) & (z < 0.03), GOLD, LACQ),
            lambda r, z, a: np.where(z > -0.03, np.where(z > 0.03, 9, 8), 7),
            smooth=False,
            wob=0,
        ),
        root @ fr @ T(0, 0, -bot + 0.0),
    )
    P = np.array([(0.10, 0.62, -0.10), (0.05, 0.20, -0.06), (0.0, -0.35, 0.03), (0.0, -0.95, 0.06)]) + [
        0,
        NOSE + q.get("reach", 0.0),
        -0.10,
    ]
    P[:, 2] += spine(np.float64(0.03), q)[0][2]
    if q.get("pole", 1.0) > 0:
        m.join(tube(P, (0.034, 0.032, 0.028, 0.020), CANE, 50, 12), root)
        for v in (0.28, 0.62):
            c = P[2] + (P[3] - P[2]) * v
            m.join(torus(0.029, 0.009, CANE, 51, 18, 6), root @ T(*c, rx=90))
    t = frame(0.985, q)
    r = _prof(np.float64(0.985), _TOP)
    m.join(
        lathe([(r * 0.95, -0.10), (r * 1.12, -0.08), (r * 1.12, 0.10), (r * 0.9, 0.12)], 36, LACQ, 12, smooth=False, wob=0),
        root @ t @ T(rx=90),
    )
    return m


CAP = 0.335


def tassel(X):
    """a knot and a skirt of silk threads"""
    from scipy.interpolate import make_interp_spline

    X = make_interp_spline(np.linspace(0, 1, len(X)), X, 3)(np.linspace(0, 1, 26))
    u = np.linspace(0, 1, 26)
    r = np.interp(
        u, (0, 0.10, 0.12, 0.20, 0.23, 0.27, 0.36, 0.80, 0.97, 1), (0.016, 0.016, 0.060, 0.072, 0.040, 0.052, 0.088, 0.105, 0.075, 0.004)
    )
    m = tube(X, r, SILK, 1, 18)
    d = unit(np.gradient(X, axis=0))
    a = unit(np.cross(d[12], [0.3, 0.2, 1.0]))
    b = np.cross(d[12], a)

    def skin(P, cls, pid):  # the threads: panels round it, only on the skirt
        i = np.argmin(((P[:, None] - X[None, ::2]) ** 2).sum(-1), 1) * 2
        q = P - X[i]
        k = np.floor((np.arctan2(q @ b, q @ a) + math.pi) / (2 * math.pi) * 9)
        return np.where((i > 1) & (i < 6), GOLD, SILK), np.where(i > 7, 10 + k, np.where(i < 6, 1, 2))

    m.skin = skin
    return m


def whale():
    j = {"root": (None, (0, 0, 0)), "cap": ("root", (0, 0, 0)), "mouth": ("root", (0, 0, 0)), "eye": ("root", (0, 0, 0))}

    def solve(q, pup):
        fr = frame(CAP, q)
        return {
            "root": T(*q.get("at", (0, 0, 0)), *q.get("turn", (0, 0, 0))),
            "cap": fr @ T(0, 0, -_prof(np.float64(CAP), _BOT) - 0.10),
            "mouth": T(0, NOSE - 0.93 + q.get("reach", 0.0), -0.045 + spine(np.float64(0.03), q)[0][2]),
            "eye": frame(EYE_S, q) @ T(-1.05, 0, EYE_Z),
        }

    p = Puppet("whale", j, [], {"hull": hull, "finL": fin_part(0), "finR": fin_part(1), "flukes": flukes, "fittings": fittings}, solve)
    P = np.stack([0 * np.arange(9.0), 0 * np.arange(9.0), -np.linspace(0, 1.15, 9)], 1)
    p.hangs = [dict(name="tassel", joint="cap", P=P, pin=1, stiff=0.02, air=2.2, loose=0.93, skin=tassel)]
    p.rest = dict(phase=0.6, amp=0.7)
    p.close = ("eye", (0, -0.45, -0.05), 3.0)
    p.scene = dict(glow=1.0)
    return p


# the small lamp ---------------------------------------------------------------------------------
LR, LH = 0.225, 0.185  # half width and half height of its paper


def small(X):
    """cord and lantern, hung along the last piece of the cord"""
    X = np.asarray(X, float)
    z = unit(X[-3] - X[-1])
    x = unit(np.cross([0, 1.0, 0], z))
    F = np.eye(4)
    F[:3, 0], F[:3, 1], F[:3, 2], F[:3, 3] = x, np.cross(z, x), z, X[-1]
    m = tube(X, 0.011, CORD, 0, 8)
    n = 7
    v = np.linspace(-1, 1, n * 4 + 1)
    r = LR * (1 - np.abs(v) ** 2.6 * 0.52) * (1 + 0.045 * np.abs(np.sin(v * n / 2 * np.pi + (n % 2) * np.pi / 2)))
    body_ = lathe(
        list(zip(r, v * LH)), 48, C1, lambda r_, z_, a: np.clip(np.floor((z_ / LH + 1) / 2 * n), 0, n - 1) + 1, smooth=False, wob=0
    )
    m.join(body_, F @ T(0, 0, -LH - 0.035))
    for s, at in ((1, -0.022), (-1, -2 * LH - 0.048)):
        m.join(cyl(0.115, 0.050, LACQ, 20 + s, 28, 0.010, wob=0), F @ T(0, 0, at))
    m.join(tube([(0, 0, -2 * LH - d) for d in (0.06, 0.12, 0.15, 0.22, 0.30)], (0.010, 0.012, 0.032, 0.040, 0.030), SILK, 30, 12), F)
    iv = np.linalg.inv(F @ T(0, 0, -LH - 0.035))

    def skin(P, cls, pid):
        p = P @ iv[:3, :3].T + iv[:3, 3]
        d = np.hypot(np.hypot(p[:, 0], p[:, 1]) * 0.0 + p[:, 2] / LH * 1.0, 0.0)
        return np.where(cls == C1, np.where(np.abs(d) < 0.46, C0, np.where(np.abs(d) < 0.86, C1, C2)), cls), pid

    m.skin = skin
    return m


def lamp():
    p = Puppet("lamp", {"root": (None, (0, 0, 0))}, [], {}, lambda q, pup: {"root": T(*q["at"])})
    P = np.stack([np.zeros(7), np.zeros(7), -np.linspace(0, 0.34, 7)], 1)
    p.hangs = [dict(name="light", joint="root", P=P, pin=1, stiff=0.0, air=0.25, loose=0.985, skin=small)]
    p.rest = dict(at=(0, 0, 0))
    p.scene = dict(glow=1.0)
    return p


# the hook by the window ----------------------------------------------------------------------------
def hook():
    """a bent iron rod screwed into the ledge above the window, its open end to the left. The origin is where a cord lies"""
    FE = mat("wrought", (104, 98, 108), ink=(24, 22, 32), smooth=True)
    a = np.linspace(-0.25, math.pi, 14)
    curl = np.stack([-0.058 * np.cos(a), 0 * a, 0.058 - 0.058 * np.sin(a)], 1)
    rod = np.concatenate([[[-0.082, 0, 0.098]], curl, [[0.060, 0, 0.13], [0.052, 0, 0.22], [0.050, 0, 0.38]]])
    m = tube(rod, np.interp(np.linspace(0, 1, len(rod)), (0, 0.1, 1), (0.012, 0.017, 0.019)), FE, 0, 12)
    m.join(cyl(0.048, 0.034, FE, 1, 20, 0.008, wob=0), T(0.050, 0, 0.352))
    p = Puppet("hook", {"root": (None, (0, 0, 0))}, [("iron", "root", m)], {}, lambda q, pup: {"root": T(*q.get("at", (0, 0, 0)))})
    p.rest = {}
    return p
