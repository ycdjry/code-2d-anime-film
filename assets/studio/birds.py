"""Small birds. bird() is one soft form of breast, rump and head, wings folded on the flank or spread with every feather, painted by rule.

  from birds import *                                          in cast.py
  def robin(): return bird("robin", **ROBIN)                   film.py sheet robin
  st.pose(dict(at=L, turn=(0, 0, -60), **perk(f)))             sitting: holds still, then is somewhere else two frames later
  st.pose(hop(f, 48, A, B))                                    from A to B, 8 frames from frame 48
  st.pose(dict(at=path(K, f), turn=(pitch, roll, yaw), **wings(f)))   flying, on ones: four drawings to a beat, bursts with the wings shut between
Lengths are in bird lengths (beak to tail), `size` is that in units. It faces -Y and stands on its toes at z = 0."""

import math
import numpy as np
from geo import *
from cel import pen, dab
from rig import Puppet

__all__ = "bird wings perk hop BEAT BLUETAIL ROBIN SPARROW TIT BLACKBIRD".split()

# fmt: off
BLUETAIL = dict(size=0.14, back=(92, 126, 178), bright=(120, 158, 208), flank=(226, 142, 74), belly=(244, 238, 224), flight=(74, 92, 128))
ROBIN = dict(size=0.14, back=(140, 116, 88), bright=(158, 134, 104), flank=(232, 122, 62), belly=(244, 238, 224), flight=(104, 86, 72),
    bib=1)
SPARROW = dict(size=0.14, back=(150, 104, 72), bright=(214, 190, 156), flank=(204, 184, 156), belly=(236, 226, 208), flight=(96, 72, 60),
    cap=(142, 84, 58), bill=0.9)
TIT = dict(size=0.13, back=(66, 58, 66), bright=(226, 190, 186), flank=(250, 246, 240), belly=(250, 246, 240), flight=(58, 52, 60),
    cap=(250, 246, 240), bill=0.45, tail=1.6)
BLACKBIRD = dict(size=0.25, back=(58, 54, 66), bright=(80, 78, 98), flank=(58, 54, 66), belly=(58, 54, 66), flight=(46, 43, 55), bill=1.4,
    beak=(232, 164, 70), eye=(24, 20, 26))
# fmt: on

C0, AX, UP2, HB = np.array([0, -0.02, 0.395]), np.array([0, -0.88, 0.475]), np.array([0, 0.475, 0.88]), np.array([0, -0.225, 0.695])
E, N, A0 = np.array([0.915, -0.403]), np.array([0.403, 0.915]), np.array([-0.185, 0.515])  # the folded wing: along, across, where it starts
KNOT = (0, 0.04, 0.13, 0.30, 0.45, 0.60, 0.75, 0.90, 1)
G = np.linspace(0, 1, 49)
even = lambda v, n=5: np.convolve(np.pad(v, n // 2, "edge"), np.ones(n) / n, "valid")
HI = even(np.interp(G, KNOT, (0.012, 0.052, 0.086, 0.096, 0.086, 0.068, 0.050, 0.031, 0.006)))
LO = even(np.interp(G, KNOT, (0.012, 0.058, 0.098, 0.118, 0.107, 0.082, 0.055, 0.030, 0.006)))
W8, T8 = np.array([0.45, 0.74, 0.92, 1.0, 1.0, 0.93, 0.70, 0.16]), np.linspace(0, 1, 8)
ease = lambda u: (lambda q: q * q * (3 - 2 * q))(np.clip(u, 0, 1))


def _sdf(P, hb):
    """breast, rump and head melted together"""

    def melt(a, b, k):
        h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
        return b * (1 - h) + a * h - k * h * (1 - h)

    def egg(c, ax, r):
        q = P - c
        a = unit(np.asarray(ax, float))
        u = np.array([0, -a[2], a[1]])
        return (np.sqrt((q[..., 0] / r[1]) ** 2 + ((q @ a) / r[0]) ** 2 + ((q @ u) / r[2]) ** 2) - 1) * min(r)

    b = melt(egg(C0, AX, (0.335, 0.258, 0.240)), egg(np.array([0, 0.205, 0.300]), (0, 0.90, -0.40), (0.245, 0.150, 0.118)), 0.10)
    return melt(b, np.linalg.norm((P - hb) / np.array([0.196, 0.206, 0.194]), axis=-1) * 0.196 - 0.196, 0.105)


def _body(hb, cls):
    from skimage.measure import marching_cubes

    h = 0.0125
    x, y, z = np.arange(-0.325, 0.33, h), np.arange(-0.50, 0.52, h), np.arange(0.08, 0.96, h)
    V, F, *_ = marching_cubes(_sdf(np.stack(np.meshgrid(x, y, z, indexing="ij"), -1), hb), 0.0)
    V = V * h + [x[0], y[0], z[0]]
    n = unit(np.stack([_sdf(V + d, hb) - _sdf(V - d, hb) for d in np.eye(3) * 1e-3], 1))
    if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * n[F[:, 0]]).sum(1).mean() < 0:
        F = F[:, ::-1]
    m = M()
    return m.add(V, F.astype(np.int32), cls, 0, unit(0.62 * n + 0.38 * unit(V - np.array([0, -0.08, 0.47]))))


def _beak(cls, k):
    m = M()
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    for q, (h0, h1, L) in enumerate(((0.034, 0.004, 0.118), (0.004, -0.026, 0.100))):  # upper and lower, a line between them
        V = [
            [
                0.032 * (1 - v**1.5) * math.cos(t),
                -0.178 - L * v * k,
                -0.014 + (h0 + h1) / 2 * (1 - v) + ((h0 - h1) / 2 * (1 - v**1.6) + 0.002) * math.sin(t) - 0.010 * v * v * k,
            ]
            for v in np.linspace(0, 1, 7)
            for t in a
        ]
        m.add(V, np.array(grid_faces(7, 16)), cls, 4 + q * 4, unit(np.array(V) - np.array([0, -0.15, -0.012])))
    return m


def _blade(m, p, d, e, n, L, w, cls, pid, bow=0.05, W=W8):
    """one feather: base, direction, across, normal. Round tip, a little bowed"""
    c = p + d * (L * T8[:, None]) - n * (bow * L * T8[:, None] ** 2)
    F = np.array([[i, i + 1, 8 + i + 1, 8 + i] for i in range(7)])
    m.add(np.concatenate([c - e * (w * W[:, None]), c + e * (w * W[:, None])]), F, cls, pid, np.tile(unit(n + d * 0.25), (16, 1)))


def _folded(s, hb, cls):
    """a shell lying on the flank"""
    A, B = np.meshgrid(G, np.linspace(-1, 1, 21), indexing="ij")
    wd = np.where(B > 0, B * HI[:, None], B * LO[:, None])
    Y, Z = (A0[i] + 0.66 * A * E[i] + wd * N[i] for i in (0, 1))
    xs = np.linspace(0, 0.36, 73)
    ins = _sdf(np.stack(np.broadcast_arrays(xs[None, None], Y[..., None], Z[..., None]), -1), hb) < 0.012
    xb = np.where(ins.any(-1), xs[72 - np.argmax(ins[..., ::-1], -1)], 0)
    xc = np.interp(A, KNOT, [0.165, 0.200, 0.240, 0.262, 0.250, 0.220, 0.175, 0.115, 0.070]) - 0.055 * B * B
    X = np.pad(np.maximum(xb, xc), 2, "edge")
    X = sum(X[i : i + 49, j : j + 21] for i in range(5) for j in range(5)) / 25 + 0.006
    V = np.stack([s * X, Y, Z], -1)
    n = unit(np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1)))
    n = n * np.sign(n[..., :1] * s + 1e-9)
    m = M()
    return m.add(V.reshape(-1, 3), np.array(grid_faces(49, 21, False)), cls, 40 + (s > 0) * 8, unit(n.reshape(-1, 3) + [0, 0, 0.25]))


def _spread(s, c, up, tip, flex=0.0, twist=0.0, sweep=0.0):
    """an open wing. up, tip: height of arm and hand in degrees. flex: 0 open .. 1 wrist bent, hand trailing. twist: leading edge down. sweep: forward"""
    m = M()
    f = flex
    al, be = math.radians(10 + 34 * f), math.radians(6 + 74 * f)
    La, Lh = 0.285 * (1 - 0.22 * f), 0.150
    wr = La * np.array([math.cos(al), -math.sin(al)])
    hd = np.array([math.cos(be), math.sin(be)])
    g = np.linspace(0, 1.3, 53)
    an = np.radians(up) + np.radians(tip - up) * ease((g / (0.60 * (1 - 0.45 * f)) - 0.22) / 0.55)
    cx, cz = (np.r_[0, np.cumsum(q(an))[:-1]] * g[1] for q in (np.cos, np.sin))
    Rw = T(rz=-s * sweep)[:3, :3] @ T(rx=twist)[:3, :3]
    S = np.array([s * (0.125 + 0.045 * f), -0.085, 0.545 - 0.075 * f])

    def pt(X, Y, off=0.0):
        """wing plane -> bird: bent along the span, turned at the shoulder"""
        X = np.maximum(np.asarray(X, float), 0)
        q = np.interp(X, g, an)
        P = [s * (np.interp(X, g, cx) - off * np.sin(q)), np.broadcast_to(Y, X.shape), np.interp(X, g, cz) + off * np.cos(q)]
        return np.stack(P, -1) @ Rw.T + S

    def nm(X):
        q = np.interp(max(X, 0), g, an)
        return np.array([-s * math.sin(q), 0, math.cos(q)]) @ Rw.T

    fe = []  # base in the plane, angle, length, half width: seven along the arm, nine on the hand
    for v in np.arange(7) / 6:
        fe.append((wr * (0.10 + 0.86 * v), math.radians(97 - 8 * v), 0.285 + 0.02 * math.sin(v * 3), 0.040))
    for v in np.arange(9) / 8:
        fe.append(
            (
                wr + hd * Lh * v,
                math.radians(88 - (88 - math.degrees(be)) * v**1.12),
                0.300 + 0.115 * math.sin(min(1.0, v * 1.25) * 1.6) - 0.070 * v**4,
                0.036,
            )
        )
    F = np.array([[j, j + 1, 8 + j + 1, 8 + j] for j in range(7)])
    for i, (b, th, L, w) in enumerate(fe):
        dx, dy = math.cos(th), math.sin(th)
        X, Y = b[0] + dx * T8 * L, b[1] + dy * T8 * L
        V = np.concatenate([pt(X + k * dy * w * W8, Y - k * dx * w * W8, 0.002 * (i % 2)) for k in (-1, 1)])
        n = nm(float(X[4]))
        m.add(V, F, c["flight"], 10 + i // 2, np.tile(n, (16, 1)))
        m.add(V - n * 0.007, F, c["grey"], 20 + i // 2, np.tile(-n, (16, 1)))
    # coverts: from the leading edge back over the feather roots, scalloped; two layers above, one below
    le = np.concatenate([np.outer(np.linspace(0, 1, 26), wr), wr + np.outer(np.linspace(0, 1, 15)[1:], hd * (Lh * 1.35))])
    k = len(le)
    u = np.linspace(0, 1, k)
    le = np.stack([np.convolve(np.pad(le[:, j], 3, mode="reflect", reflect_type="odd"), np.ones(7) / 7, "valid") for j in (0, 1)], 1)
    bk = np.interp(u, [0, 0.64, 1], [math.radians(96), math.radians(88 - 20 * f), be + math.radians(16)])
    ch, nose = np.interp(u, [0, 0.10, 0.60, 0.85, 1], [0.150, 0.168, 0.165, 0.125, 0.030]), np.interp(u, [0, 0.5, 1], [0.030, 0.020, 0.006])
    v = np.linspace(0, 1, 7)
    arch = np.sin(v * math.pi * 0.85) * 0.022
    for lay, (cl, off, r, pid) in enumerate(((c["back"], 0.010, 1.0, 1), (c["bright"], 0.015, 0.50, 2), (c["pale"], -0.018, 1.02, 3))):
        q = (ch * r * (1 + 0.10 * np.abs(np.sin(u * math.pi * (6 if lay != 1 else 4)))))[:, None]
        X, Y = le[:, :1] + np.cos(bk)[:, None] * q * v, le[:, 1:] - nose[:, None] * (1 - v) + np.sin(bk)[:, None] * q * v
        P = np.stack([pt(X[:, j], Y[:, j], off + arch[j] * (1 if lay != 2 else 0.4)) for j in range(7)], 1)
        n = np.array([nm(float(a)) for a in X[:, 3]]) * (1 if lay != 2 else -1)
        n = unit(n[:, None] + (np.array([0, 1.0, 0]) @ Rw.T) * ((v - 0.45) * 1.1)[None, :, None])
        m.add(P.reshape(-1, 3), np.array(grid_faces(k, 7, False)), cl, pid, n.reshape(-1, 3))
    return m


def beat(flap, fold=0.0):
    """the wing at a height of the beat: tips lag behind the arm, wings reach forward at the bottom; with bent wrists they hang along the flank"""
    f, k = min(1.0, fold * 1.75), [-55, -10, 34, 70]
    q = lambda *v: np.interp(flap, k, v) * (1 - f)
    return dict(
        up=flap * (1 - f) - 66 * f,
        tip=flap * (1 - f) + q(12, 28, 24, 8) - 76 * f,
        flex=f,
        twist=q(0, 14, 18, 2) - 4 * f,
        sweep=q(26, 22, 4, -10) - 6 * f,
    )


def _tail(c, spread, lift, k):
    m = M()
    a = math.radians(-24 + lift)
    f, up = np.array([0, math.cos(a), math.sin(a)]), np.array([0, -math.sin(a), math.cos(a)])
    W = np.array([0.55, 0.78, 0.90, 0.97, 1.0, 1.0, 0.90, 0.42])
    for i, u in enumerate(np.linspace(-1, 1, 7)):
        d = unit(f + np.array([u * 0.62 * spread, 0, 0]))
        e = unit(unit(np.cross(d, up)) + up * (-0.62 * u))
        p = np.array([u * 0.030, 0.345, 0.262]) + up * (0.010 - 0.004 * abs(i - 3))
        n = unit(up + np.array([u * 0.5, 0, 0]))
        L = (0.345 + 0.018 * u * u) * k
        _blade(m, p, d, e, n, L, 0.036, c["back"] if abs(i - 3) != 1 else c["flight"], 30 + i, 0.04, W)
        _blade(m, p - n * 0.006, d, e, -n, L, 0.036, c["flight"], 37 + (i > 3), -0.04, W)
    return m


def _legs(c, tuck):
    m = M()
    D = c["dark"]
    for s in (1, -1):
        hip = np.array([s * 0.085, 0.0, 0.20])
        ft = np.array([s * 0.07, 0.21, 0.185]) if tuck > 0.5 else np.array([s * 0.10, -0.03, 0.0])
        m.join(tube(np.array([hip, (hip + ft) / 2 + ([0, 0.02, -0.022] if tuck > 0.5 else [0, 0.045, 0]), ft]), 0.012, D, 5, 6))
        if tuck > 0.5:
            m.join(tube(np.array([ft, ft + [0, 0.055, -0.008]]), (0.012, 0.005), D, 5, 5))
            continue
        for d in [(math.sin(a) * 0.10, -math.cos(a) * 0.10, 0) for a in (-0.5, 0, 0.5)] + [(0, 0.08, 0)]:
            m.join(tube(np.array([ft, ft + d]), (0.011, 0.005), D, 5, 5))
    return m


def bird(name, size, back, bright, flank, belly, flight, cap=None, dark=(44, 38, 42), beak=(86, 78, 74), eye=(44, 38, 42), bill=1.0, tail=1.0, bib=0):
    """back: upper side, bright: shoulder and brow, flank: a patch under the wing (bib=1: over breast and face as well), flight: the long feathers,
    cap: the head, if it differs from the back. bill, tail: how long. Pose: at, turn (pitch, roll, yaw), head (pitch, tilt, yaw), eyes 1 open .. 0 shut,
    flap None or degrees, fold, tuck 1 legs drawn in, bob (body down), spread and lift of the tail"""
    q = lambda n, rgb, **k: mat(f"{name} {n}", rgb, **k)
    mix = lambda a, b, u: tuple(x * (1 - u) + y * u for x, y in zip(a, b))
    c = dict(belly=q("belly", belly), dark=q("dark", dark), beak=q("beak", beak), flight=q("flight", flight, rim=False))
    c.update(back=q("back", back), bright=q("bright", bright), flank=q("flank", flank), cap=q("cap", cap or back))
    c.update(pale=q("underwing", mix(belly, back, 0.25), rim=False), grey=q("grey", mix(flight, belly, 0.45), rim=False))
    BODY, WING = q("plumage", back), q("wing", back)

    def solve(p, pup):
        return {"root": T(*p.get("at", (0, 0, 0)), *p.get("turn", (0, 0, 0)), s=size)}

    def make(W, p):
        hb = HB + [0, 0, p.get("bob", 0.0)]
        a, t, y = p.get("head", (0, 0, 0))
        Hd = T(*hb, rx=a, ry=t, rz=y)
        flap, fold = p.get("flap"), p.get("fold", 0.0)
        b = _body(hb, BODY)
        b.join(_beak(c["beak"], bill), Hd)
        b.join(_tail(c, p.get("spread", 0.25), p.get("lift", 0.0), tail))
        b.join(_legs(c, p.get("tuck", 0.0)))
        for s in (1, -1):
            b.join(_folded(s, hb, WING) if flap is None or fold > 0.5 else _spread(s, c, **beat(flap, fold)))
        m = M()
        m.join(b, W["root"])
        inv, eyes = np.linalg.inv(W["root"]), p.get("eyes", 1.0)

        def skin(X, cls, pid):
            """colour areas of body and folded wing, and the few feather lines worth drawing"""
            cls, pid = cls.copy(), pid.copy()
            X = X @ inv[:3, :3].T + inv[:3, 3]
            i = cls == BODY
            if i.any():
                P = X[i]
                h = (P - Hd[:3, 3]) @ Hd[:3, :3]
                x, hy, hz = np.abs(P[:, 0]), h[:, 1], h[:, 2]
                s, u = (P - C0) @ AX, (P - C0) @ UP2
                n = fbm(P, 9.0, 2, 77) - 0.5
                top = np.interp(s, [-0.42, -0.2, 0.05, 0.16, 0.24, 0.33], [-0.02, 0.025, 0.03, 0.02, 0.055, 0.13]) + 0.012 * n
                low = np.interp(s, [-0.37, -0.27, -0.12, 0.02, 0.14, 0.22, 0.265], [0.03, -0.050, -0.112, -0.132, -0.108, -0.045, 0.07])
                low = low + 0.022 * (np.abs((s * 11 % 1) - 0.5) * 2 - 0.5) + 0.02 * n - (0.36 * ease((s + 0.02) / 0.10) if bib else 0)
                k = np.where(u > top, c["back"], np.where((u > low) & ((x > 0.045) | bool(bib)), c["flank"], c["belly"]))
                k = np.where((s < -0.20) & (u > 0.055) & (k == c["back"]), c["bright"], k)
                jaw = (
                    np.interp(hy, [-0.25, -0.15, -0.08, 0.0, 0.05, 0.09, 0.13], [-0.030, -0.044, -0.060, -0.082, -0.125, -0.20, -0.34])
                    + 0.008 * n
                )
                brow = (np.abs(hz - 0.088 - 0.10 * (hy + 0.10)) < 0.013 * np.clip(1 - ((hy + 0.085) / 0.075) ** 2, 0, 1)) & (x > 0.06)
                r = np.linalg.norm(P - hb, axis=1) - 0.02 * n
                # the pale throat turns with the head
                on = (r < 0.222) | ((hz < jaw) & (r < 0.222 + 0.09 * np.clip((0.07 - hy) / 0.12, 0, 1)))
                face = (hz < jaw) | (bool(bib) & (np.hypot((hy + 0.17) / 0.16, (hz + 0.03) / 0.115) < 1 + 0.3 * n))
                cls[i] = np.where(
                    on, np.where(face, c["flank"] if bib else c["belly"], np.where(brow & (cap is None), c["bright"], c["cap"])), k
                )
            i = cls == WING
            if i.any():
                q = X[i][:, 1:] - A0
                a, wd = q @ E / 0.66, q @ N
                b = np.clip(wd / np.where(wd > 0, np.interp(a, G, HI), np.interp(a, G, LO)), -1, 1)
                sc = 0.035 * np.abs(np.sin((b + 1) * 4.7))
                c1, c2 = 0.43 - 0.07 * b + sc, 0.20 - 0.05 * b + sc * 0.6
                st = np.clip(np.floor((b + 1.0) * 1.5 + 0.35 * (a - 0.7)), 0, 2)
                cls[i] = np.where(a < c2, c["bright"], np.where(a < c1, c["back"], c["flight"]))
                pid[i] = pid[i] + np.where(a < c2, 0, np.where(a < c1, 1, 2 + st)).astype(pid.dtype)
            return cls, pid

        def brush(X, C, lum, px, scene):
            h = (X @ inv[:3, :3].T + inv[:3, 3] - Hd[:3, 3]) @ Hd[:3, :3]
            for x in (1, -1):
                e = np.array([x * 0.163, -0.108, 0.030])
                n = unit(e)
                t = unit(np.cross([0, 0, 1.0], n))
                i = np.linalg.norm(h - e, axis=1) < 0.075
                if not i.any():
                    continue
                d = h[i] - e
                u, v, w = d @ t, d @ np.cross(n, t), px[i] / size
                if eyes < 0.25:
                    g = np.linspace(-1, 1, 7)
                    C[i] = dab(
                        C[i],
                        pen(u, v, [(k * 0.040, -0.016 * (1 - k * k)) for k in g], [0.006, 0.011, 0.013, 0.014, 0.013, 0.011, 0.006]),
                        w,
                        dark,
                        lum[i],
                    )
                    continue
                C[i] = dab(C[i], (np.hypot(u / 0.040, v / (0.043 * eyes)) - 1) * 0.040, w, eye)
                C[i] = dab(C[i], np.hypot(u + 0.012, v - 0.015 * eyes) - 0.0115, w, (255, 253, 248))
            return C

        m.skin, m.brush = skin, brush
        return m

    p = Puppet(name, {"root": (None, (0, 0, 0)), "eye": ("root", tuple(HB))}, (), {"all": make}, solve)
    p.rest = {}
    p.poses = [
        dict(flap=66, tuck=1, turn=(-12, 0, 0)),
        dict(flap=-50, tuck=1),
        dict(flap=0, fold=0.45, tuck=1),
        dict(head=(-6, -20, 40), lift=24, eyes=0.0),
    ]
    p.close = ("eye", (0, -0.05, 0), 0.8 * size)
    p.scene = dict(old=0.0)
    return p


# acting ---------------------------------------------------------------------------------
BEAT = ((66, 0), (34, 0), (-50, 0), (0, 0.45))  # up, coming down, down, wrists bent on the way up


def wings(f, on=9, off=7):
    """flying, a new drawing every frame: `on` frames of beats, `off` frames with the wings shut. off=0 for heavy birds, climbing, slowing down"""
    q = int(f) % (on + off)
    return dict(flap=BEAT[q % 4][0], fold=BEAT[q % 4][1], tuck=1.0) if q < on else dict(flap=None, tuck=1.0)


def perk(f, seed=1, calm=1.0):
    """a bird that sits: the head holds, then is somewhere else two frames later; now and then the tail flicks, it blinks. calm: 2 half as often"""
    r, f = np.random.default_rng(seed), max(f, 0)  # it holds still through the frames before the cut
    t, a, b = 0, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    while t <= f:
        a, b, s = b, (r.uniform(-14, 8), r.uniform(-18, 18), r.uniform(-62, 62)), t
        t += int(r.integers(9, 34) * calm)
        flick, wink = r.random() < 0.35, r.random() < 0.3
    u = min((f - s) / 2, 1.0)
    return dict(
        head=tuple(x + (y - x) * u for x, y in zip(a, b)), lift=22.0 * (flick and f - s < 4), eyes=float(not (wink and 3 <= f - s < 6))
    )


def hop(f, f0, a, b, high=0.35):
    """from a to b in 8 frames: crouch, up, land in a crouch, stand. Lengths in units; high: how high, in parts of the way"""
    a, b, q = np.asarray(a, float), np.asarray(b, float), f - f0
    d = b - a
    yaw = math.degrees(math.atan2(d[0], -d[1]))
    u = min(max((q - 2) / 3, 0), 1)
    P = a + d * u + [0, 0, 4 * u * (1 - u) * high * np.linalg.norm(d)]
    return dict(at=tuple(P), turn=(-10.0 * (2 <= q < 5), 0, yaw), bob=-0.06 * (0 <= q < 2 or 5 <= q < 7), lift=18.0 * (5 <= q < 7))
