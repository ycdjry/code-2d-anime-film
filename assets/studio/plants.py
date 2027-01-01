"""Plants, stones and leaf shade, as flat leaves that carry one drawing normal per clump, so that they shade as masses and not as confetti.
Sizes are in units; the defaults suit plants seen from a few units away."""

import numpy as np, math
from geo import *
from geo import grid_faces, nvec, fbm
from cel import pen, dab


def leafcards(B, D, N, L, W, cls, rnd, sn, fold=0.12, bend=0.18):
    """leaf shapes: B base, D direction, N face normal, all (n,3)"""
    n = len(B)
    D = unit(D)
    S = unit(np.cross(D, N))
    N = unit(np.cross(S, D))
    L = np.broadcast_to(L, (n,))[:, None]
    W = np.broadcast_to(W, (n,))[:, None]
    p = lambda t, s, h: B + D * L * t + S * W * s + N * L * h
    V = np.stack(
        [
            p(0, 0, 0),
            p(0.32, -0.46, fold * 0.5),
            p(0.32, 0.46, fold * 0.5),
            p(0.68, -0.38, -bend * 0.3 + fold * 0.4),
            p(0.68, 0.38, -bend * 0.3 + fold * 0.4),
            p(1, 0, -bend),
        ],
        1,
    ).reshape(-1, 3)
    o = np.arange(n)[:, None] * 6
    t = np.concatenate([o + [[0, 2, 1]], o + [[3, 4, 5]]])
    q = o + [[1, 2, 4, 3]]
    r = np.broadcast_to(rnd, (n,))
    m = M()
    m.V.append(V)
    m.sn.append(np.repeat(unit(np.broadcast_to(sn, (n, 3))), 6, 0))
    m.ed.append(np.full(n * 6, 9.0))
    m.up.append(np.zeros(n * 6))
    m.n = n * 6
    c = np.broadcast_to(cls, (n,)).astype(float)
    m.Q.append((q, c.copy(), np.zeros(n), r.copy()))
    m.T3.append((t, np.tile(c, 2), np.zeros(2 * n), np.tile(r, 2)))
    return m


def blades(B, D, side, L, W, droop, cls, rnd, sn, k=4):
    """grass: tapered strips that bow under their own weight"""
    n = len(B)
    D = unit(D)
    side = unit(side)
    L = np.broadcast_to(L, (n,))[:, None]
    W = np.broadcast_to(W, (n,))[:, None]
    droop = np.broadcast_to(droop, (n,))[:, None]
    out = unit(D * [1, 1, 0] + 1e-6)
    V = []
    for i in range(k + 1):
        t = i / k
        P = B + D * L * t + (out * 0.55 - [0, 0, 1]) * L * droop * t * t
        w = W * (1 - t) ** 0.7 * 0.5
        V += [P - side * w, P + side * w]
    V = np.stack(V, 1).reshape(-1, 3)
    q = 2 * (k + 1)
    o = np.arange(n)[:, None] * q
    Q = np.concatenate([o + [[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2]] for i in range(k)])
    m = M()
    m.V.append(V)
    m.sn.append(np.repeat(unit(np.broadcast_to(sn, (n, 3))), q, 0))
    m.ed.append(np.full(n * q, 9.0))
    m.up.append(np.zeros(n * q))
    m.n = n * q
    r = np.broadcast_to(rnd, (n,))
    m.Q.append((Q, np.full(n * k, float(cls)), np.zeros(n * k), np.tile(r, k)))
    return m


def sample(V, q, t, n, rng):
    """area-weighted points on a mesh: positions, normals"""
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], t]) if len(t) else np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    a, b, c = V[tri[:, 0]], V[tri[:, 1]], V[tri[:, 2]]
    cr = np.cross(b - a, c - a)
    ar = np.linalg.norm(cr, axis=1)
    i = rng.choice(len(tri), n, p=ar / ar.sum())
    u, v = rng.random(n), rng.random(n)
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return a[i] + (b - a)[i] * u[:, None] + (c - a)[i] * v[:, None], unit(cr[i]), ar.sum() / 2


def rnddir(rng, n, z=0.0):
    a = rng.random(n) * 2 * np.pi
    return np.stack([np.cos(a), np.sin(a), np.full(n, z)], 1)


LEAVES = dict(  # lobes: (angle from the tip, length, width); teeth: size (below 0 round ones), number; fuller towards the foot below 1; notch at the tip; its colours
    maple=([(0, 1.0, 0.15), (41, 0.93, 0.145), (82, 0.74, 0.125), (122, 0.44, 0.09)], (0.16, 6), 0.62, 0, (206, 62, 44), (236, 128, 58)),
    plane=([(0, 1.0, 0.27), (52, 0.86, 0.23), (104, 0.52, 0.16)], (0.42, 3), 0.75, 0, (214, 120, 48), (240, 182, 84)),
    oak=([(0, 1.0, 0.27)], (-0.24, 4), 1.2, 0, (168, 102, 58), (204, 146, 82)),
    beech=([(0, 1.0, 0.30)], (0.06, 11), 0.9, 0, (134, 160, 78), (180, 188, 96)),
    willow=([(0, 1.0, 0.09)], (0.0, 1), 1.0, 0, (160, 172, 90), None),
    petal=([(0, 1.0, 0.42)], (0.0, 1), 1.5, 0.14, (248, 206, 214), (238, 158, 176)),
    ginkgo=(None, None, None, None, (238, 192, 58), None),
)


def _outline(kind, n=220):
    """how far the edge is from the middle, for n directions; angle 0 is the tip"""
    th = np.linspace(-np.pi, np.pi, n, endpoint=False)
    if kind == "ginkgo":  # a fan with a slit
        w = np.clip((np.radians(74) - np.abs(th)) / 0.16, 0, 1)
        r = 0.05 + 0.91 * w**0.7 * (1 - 0.10 * (np.abs(th) / 1.29) ** 2) * (1 + 0.022 * np.sin(th * 23)) - 0.34 * np.exp(-((th / 0.055) ** 2))
        return th, r, 0.0, [(a, 0.80) for a in (-62, -48, -34, -20, -8, 8, 20, 34, 48, 62)]
    lobes, (saw, teeth), full, notch, *_ = LEAVES[kind]
    c = 0.45 if len(lobes) == 1 else 0.0  # a plain blade is measured from its middle
    k = np.linspace(0, 1.05, 420)[None]
    x, y = k * np.sin(th)[:, None], k * np.cos(th)[:, None] + c
    inside = np.zeros((n, k.size), bool)
    for a, l, w in [(s * a, l, w) for a, l, w in lobes for s in ((1, -1) if a else (1,))]:
        t = (x * math.sin(math.radians(a)) + y * math.cos(math.radians(a))) / l
        d = np.abs(x * math.cos(math.radians(a)) - y * math.sin(math.radians(a))) / l
        q = np.clip(t, 0, 1)
        edge = saw * (q * teeth % 1.0 - 0.6) * (q > 0.25) if saw >= 0 else saw * np.cos(2 * np.pi * q * teeth)
        h = w * np.sin(np.pi * q**full) ** 0.85 * (1 + edge) + 0.02 * (q < 0.5)
        inside |= (t > -0.02) & (t < 1 - notch * np.exp(-((d / 0.06) ** 2))) & (d < h)
    r = np.where(inside.all(1), 1, np.argmin(inside, 1) / k.size * 1.05)
    veins = [(s * a, l * 0.88) for a, l, _ in lobes for s in ((1, -1) if a else (1,))]
    return th, np.maximum(r, 0.03), c, veins


def leaf(name="leaf", kind="maple", size=0.10, coat=None, warm=None, back=None, vein=None, ink=None, stalk=0.55):
    """one leaf that plays a part (the many in the wind are fx.Leaves): a Puppet that lies flat, face up, tip to -Y, turning about the foot of its blade.
    size: from there to the tip. kinds: maple plane oak beech willow ginkgo petal. coat, and warm round the veins: its colours if not the usual ones.
    pose: at, turn, curl (0 flat, .3 alive, 1 dry). Let it fall with motion.flutter"""
    from rig import Puppet, T

    dark = lambda c, k: tuple(int(v * k) for v in c)
    coat, warm = (coat, warm) if coat else LEAVES[kind][-2:]
    stalk = 0.04 if kind == "petal" else stalk
    ink = ink or dark(coat, 0.46)
    m = lambda n, c, **k: mat(f"{name} {n}", c, ink=ink, smooth=True, **k)
    FACE, WARM = m("face", coat), m("warm", warm or coat)
    BACK, STEM = m("back", back or tuple(int(v * 0.8 + 50) for v in coat)), m("stem", dark(coat, 0.72))
    th, r, c, veins = _outline(kind)
    k = np.linspace(0.002, 1, 9)[:, None]
    X, Y = k * r * np.sin(th), k * r * np.cos(th) + c
    vein = vein or dark(coat, 0.66)

    def blade(W, pose):
        A, u = W["root"], pose.get("curl", 0.3)
        z = u * (0.55 * np.abs(X) ** 1.6 + 0.30 * (Y - 0.3) ** 2 - 0.10 + 0.05 * np.sin(5 * th) * k**2)
        P = np.stack([X * (1 - 0.25 * u * np.abs(X)), -Y, z], -1) * size
        g = sheet((P @ A[:3, :3].T + A[:3, 3])[:, ::-1], FACE, 0, BACK, wrap=True, per=1, th=0.012 * size)
        inv = np.linalg.inv(A)
        lp = lambda Q: (Q @ inv[:3, :3].T + inv[:3, 3]) / size
        if warm:

            def skin(Q, cls, pid):
                q = lp(Q)
                a, d = np.arctan2(q[:, 0], -q[:, 1] - c), np.hypot(q[:, 0], q[:, 1] + c)
                near = d < np.interp(a, th, r) * (0.52 + 0.16 * (fbm(np.c_[q[:, :2], 0 * a] + 3, 5.0, 2, 11) - 0.5) * 2)
                return np.where((cls == FACE) & near, WARM, cls), pid

            g.skin = skin

        def brush(Q, C, L, px, scene):
            q = lp(Q)
            x, y, px = q[:, 0], -q[:, 1], px / size
            for a, l in veins:
                s, e = math.sin(math.radians(a)), math.cos(math.radians(a))
                C = dab(C, pen(x, y, [(0, 0), (s * l * 0.5, e * l * 0.5), (s * l, e * l)], (0.030, 0.020, 0.006)), px, vein, L, 0.85)
            if len(veins) == 1 and kind != "petal":  # side veins of a plain blade
                for y0 in np.arange(0.14, 0.82, 0.11):
                    for s in (1, -1):
                        w = 0.1 + 0.9 * np.interp(math.atan2(0.25, y0 + 0.10 - c), th, r)
                        C = dab(C, pen(x, y, [(0, y0), (s * w * 0.55, y0 + w * 0.42)], (0.012, 0.004)), px, vein, L, 0.7)
            return C

        g.brush = brush
        return g

    v = np.linspace(0, 1, 9)
    s = tube(np.stack([0.10 * v**2, stalk * v - 0.02, 0.10 * v**1.5], 1) * size, np.interp(v, (0, 1), (0.016, 0.024)) * size, STEM, 0, 8)
    p = Puppet(name, {"root": (None, (0, 0, 0))}, [("stalk", "root", s)], {"blade": blade}, lambda q, pup: {"root": T(*q.get("at", (0, 0, 0)), *q.get("turn", (0, 0, 0)))})
    p.rest = dict(turn=(48, 0, 0), curl=0.3)
    p.poses = [dict(turn=(48, r, z), curl=q) for r, z, q in ((40, 20, 0.3), (-40, -30, 0.5), (0, 90, 0.2), (150, 0, 0.6))]
    return p


def tufts(P, N, rng, size=0.10, per=5, cls=MOSS, lush=1.0):
    """little rosettes of moss leaves"""
    n = len(P)
    P = np.repeat(P, per, 0)
    N = np.repeat(N, per, 0)
    m = n * per
    D = unit(N * 0.55 + rnddir(rng, m, 0.25) * rng.uniform(0.5, 1.1, (m, 1)))
    L = size * rng.uniform(0.6, 1.35, m) * lush
    r = np.clip(np.repeat(rng.random(n), per) * 0.55 + rng.random(m) * 0.45, 0, 0.999)
    return leafcards(
        P - N * 0.01 + rnddir(rng, m) * size * 0.25,
        D,
        N + rnddir(rng, m) * 0.3,
        L,
        L * rng.uniform(0.42, 0.7, m),
        cls,
        r,
        unit(N + rnddir(rng, m) * 0.35),
    )


def flowers(P, U, rng, h=(0.12, 0.34), r=0.062, cls=FLW, petals=5, face=(-0.1, -0.95, 0.26)):
    """small star flowers on thin stems, U is up. face: towards the camera, or half of them show their backs"""
    n = len(P)
    H = rng.uniform(*h, n)[:, None]
    lean = rnddir(rng, n) * rng.uniform(0.05, 0.35, (n, 1))
    top = P + (U + lean) * H
    m = blades(P, U + lean, unit(np.cross(U + lean, rnddir(rng, n))), H[:, 0], 0.016, 0.02, STEM, rng.random(n) * 0.5 + 0.3, U, k=3)
    F = unit(U * 0.38 + np.asarray(face) * 0.85 + rnddir(rng, n) * 0.5)  # flower facing
    A = unit(np.cross(F, rnddir(rng, n)))
    Bq = np.cross(F, A)
    ph = rng.random(n) * 6.28
    sz = r * rng.uniform(0.75, 1.2, n)
    for k in range(petals):
        a = ph + 2 * np.pi * k / petals
        D = A * np.cos(a)[:, None] + Bq * np.sin(a)[:, None]
        m.join(leafcards(top, unit(D + F * 0.18), F, sz, sz * 0.86, cls, rng.random(n), F, fold=0.05, bend=0.10))
    m.join(leafcards(top + F * sz[:, None] * 0.10 - A * sz[:, None] * 0.22, A, F, sz * 0.44, sz * 0.5, FLY, rng.random(n), F, 0, 0))
    # a pair of leaves low on the stem
    for s in (1, -1):
        d = unit(rnddir(rng, n) * s + U * 0.5)
        m.join(leafcards(P + (U + lean) * H * 0.25, d, U, sz * 1.5, sz * 0.7, LEAF, rng.random(n), U))
    return m


def fern(P, U, rng, L=0.9, fronds=7, cls=LEAF):
    m = M()
    a0 = rng.random() * 6.28
    for i in range(fronds):
        a = a0 + 6.28 * i / fronds + rng.normal() * 0.25
        l = L * rng.uniform(0.65, 1.1)
        out = np.array([math.cos(a), math.sin(a), 0])
        k = 15
        t = np.linspace(0, 1, k)[:, None]
        C = P + (out * 0.85 * t + U * (1.05 * t - 1.15 * t**2.1)) * l
        tg = unit(np.gradient(C, axis=0))
        sd = unit(np.cross(tg, U))
        nr = unit(np.cross(sd, tg))
        r = rng.random()
        m.join(tube(C, np.linspace(0.013, 0.004, k) * L / 0.9, STEM, 0, 5, rnd=0.3))
        w = np.sin(np.clip(t[:, 0] * 1.08 + 0.10, 0, 1) * np.pi) ** 0.8 * 0.30 * l
        for s in (1, -1):
            m.join(
                leafcards(
                    C[1:-1],
                    unit(sd[1:-1] * s + tg[1:-1] * 0.55 - nr[1:-1] * 0.12),
                    nr[1:-1],
                    w[1:-1],
                    0.072 * l,
                    cls,
                    np.clip(r + rng.normal(size=k - 2) * 0.08 + 0.1 * s, 0, 0.99),
                    unit(nr[1:-1] + sd[1:-1] * s * 0.3),
                    bend=0.25,
                )
            )
    return m


def tree(base, up, rng, H=4.6, spread=2.3, leaves=5200, lean=(-0.55, 0.35), r0=0.42, big=1.0):
    """gnarled old tree. returns trunk/branches mesh and crown mesh"""
    k = 16
    t = np.linspace(0, 1, k)
    c = np.stack(
        [
            base[0] + lean[0] * H * t**1.5 + 0.22 * np.sin(t * 5.2 + 1),
            base[1] + lean[1] * H * t**1.4 + 0.16 * np.sin(t * 4.1),
            base[2] + H * t * 0.82,
        ],
        1,
    )
    wood = tube(c, r0 * (1 - 0.72 * t) * (1 + 0.12 * np.sin(t * 19)) * (1 + 1.0 * np.exp(-t * 15)), BARK, 1, 26, wob=0.10)
    tips = []
    for i in range(11):
        j = int(5 + i * 0.9)
        a = i * 2.4 + rng.normal() * 0.3
        L = spread * rng.uniform(0.65, 1.15) * (1.15 - 0.4 * i / 11)
        d = np.array([math.cos(a), math.sin(a), rng.uniform(0.25, 0.75)])
        u = np.linspace(0, 1, 9)[:, None]
        b = c[min(j, k - 1)] + d * L * u + np.array([0, 0, 1]) * L * 0.28 * u**2 + nvec(d * L * u + i, 1.3, 7) * 0.22 * u
        wood.join(tube(b, r0 * 0.34 * (1 - 0.8 * u[:, 0]), BARK, 2 + i, 10, wob=0.04))
        tips += [b[-1], b[5]]
        for q in range(2):
            a2 = a + rng.normal() * 1.0
            d2 = np.array([math.cos(a2), math.sin(a2), rng.uniform(0.1, 0.8)])
            b2 = b[4 + q * 2] + d2 * L * 0.5 * u
            wood.join(tube(b2, r0 * 0.15 * (1 - 0.8 * u[:, 0]), BARK, 20 + i, 8))
            tips.append(b2[-1])
    tips = np.array(tips)
    crown = M()
    per = int(leaves / big**1.6) // len(tips)
    for q in tips:
        R = spread * rng.uniform(0.26, 0.42)
        n = per
        off = rng.random(3) * 40
        lump = lambda d: 1 + nvec(d + off, 1.5, 9)[:, :1] * 0.7
        # a dark heart so the crown reads as a mass, not as loose leaves
        b = sphere(1.0, LEAF, 0, 26, 40)
        V, sn = b.arr()
        b.V = [q + V * lump(V) * R * [1.02, 1.02, 0.60]]
        b.sn = [unit(V)]
        b.ed = [np.full(len(V), 5.0)]
        crown.join(b)
        d = unit(rng.normal(size=(n, 3)) + [0, 0, 0.15])
        rr = np.where(rng.random(n) < 0.8, rng.uniform(0.93, 1.12, n), rng.uniform(1.1, 1.3, n))
        P = q + d * lump(d) * rr[:, None] * R * [1.05, 1.05, 0.64]
        form = unit(d * [1, 1, 1.3] + [0, 0, 0.25])
        s = rng.uniform(0.10, 0.19, n) * big
        cl = fbm(P, 2.6, 1, 14)
        crown.join(
            leafcards(
                P,
                unit(d * 0.55 + rnddir(rng, n, -0.35)),
                unit(form + rng.normal(size=(n, 3)) * 0.35),
                s,
                s * 0.62,
                LEAF,
                np.clip(0.12 + 0.75 * cl + 0.25 * (d[:, 2] * 0.5) + rng.normal(size=n) * 0.10, 0, 0.99),
                form,
            )
        )
    return wood, crown


def roots(P, N, base, ends, rng, r=0.15):
    """roots that creep over a surface, given as points and normals, from base toward each (end point, thickness)"""
    from scipy.spatial import cKDTree

    kd = cKDTree(P)
    m = M()
    for i, (e, rr) in enumerate(ends):
        k = 34
        u = np.linspace(0, 1, k)
        e = np.asarray(e, float)
        way = (
            base
            + (e - base) * u[:, None]
            + nvec(np.stack([u * 3, u * 0 + i * 3.1, u * 0], 1), 1.6, 40 + i) * r * 2.8 * np.sin(u * np.pi)[:, None]
        )
        R = r * rr * (1 - 0.80 * u) * (1 + 0.16 * np.sin(u * 23 + i))
        j = kd.query(way)[1]
        q = u > 0.06
        way[q] = P[j[q]] + N[j[q]] * R[q, None] * 0.35
        for _ in range(3):
            way[1:-1] = (way[:-2] + 2 * way[1:-1] + way[2:]) / 4
        m.join(tube(way, R, BARK, 40 + i, 12, wob=0.2 * r))
    return m


def surface(parts, W):
    """points and normals of posed parts, for roots() and overgrow(). parts: [(name, joint, M)], W: joint matrices"""
    P, N = [], []
    for _, j, m in parts:
        V, sn = m.arr()
        P.append(V @ W[j][:3, :3].T + W[j][:3, 3])
        N.append(sn @ W[j][:3, :3].T)
    return np.concatenate(P), unit(np.concatenate(N))


def overgrow(parts, W, seed=5, density=1.0, fine=1.0, lim=0.645, skip=(), unit_=1.0):
    """what settled on something that has not moved for a century: moss, grass, flowers, ferns, only where it faces the sky. parts: [(name, joint, M)],
    W: joint matrices of the pose it slept in. Returns [(name, joint, M)] clumps in joint space: hang them on the puppet, Stage.release() lets them fall.
    Fine leaves and few of them; on small parts it soon looks like camouflage"""
    rng = np.random.default_rng(seed)
    out = []
    fs = min(fine, 1.25) * unit_
    for i, (name, j, m) in enumerate(parts):
        if name.startswith(tuple(skip)) and skip:
            continue
        V, _ = m.arr()
        q, t, *_ = m.faces()
        w = W[j]
        P, N, _ = sample(V, q, t, int(1500 * density * max(1, (np.linalg.norm(np.ptp(V, axis=0)) / unit_) ** 2) / fine**1.4), rng)
        Nw = N @ w[:3, :3].T
        o = P / unit_ + i * 3.17
        g = fbm(o, 1.2, 1, 61) * 0.5 + fbm(o, 3.7, 1, 62) * 0.3 + fbm(o, 11.0, 1, 63) * 0.2 + 0.42 * Nw[:, 2] * 0.5
        ok = (g > lim) & (Nw[:, 2] > 0.04)
        P, N, Nw, g = P[ok], N[ok], Nw[ok], g[ok]
        if len(P) < 6:
            continue
        U = unit(Nw * 0.6 + [0, 0, 0.8]) @ w[:3, :3]
        tk = np.clip((g - lim) / 0.12, 0, 1)
        clump = np.floor(fbm(P / unit_ + i * 3.1, 1.15, 1, 91) * 9).astype(int)
        for c in np.unique(clump):
            k = clump == c
            Pk, Uk, Nk, t_ = P[k], U[k], N[k], tk[k]
            mm = tufts(Pk + Nk * (0.02 + 0.07 * t_[:, None]) * unit_, unit(Nk + Uk), rng, 0.085 * fine * unit_, 5, MOSS)
            s = rng.random(k.sum())
            a = (s < 0.10) & (t_ > 0.25)
            n = a.sum()
            if n:
                b = 6
                B = np.repeat(Pk[a], b, 0) + rnddir(rng, n * b) * 0.05 * unit_
                D = unit(np.repeat(Uk[a], b, 0) + rnddir(rng, n * b) * 0.55)
                mm.join(
                    blades(
                        B,
                        D,
                        np.cross(D, rnddir(rng, n * b, 0.3)),
                        rng.uniform(0.14, 0.42, n * b) * fs,
                        0.024 * fs,
                        rng.uniform(0.05, 0.35, n * b),
                        LEAF,
                        rng.random(n * b),
                        np.repeat(Uk[a], b, 0),
                    )
                )
            for a, (h0, h1), r, cl in (
                ((s > 0.965) & (t_ > 0.15), (0.12, 0.34), 0.062, FLW),
                ((s > 0.955) & (s < 0.965), (0.10, 0.22), 0.045, FLY),
            ):
                if a.sum():
                    mm.join(flowers(Pk[a], Uk[a], rng, (h0 * fs, h1 * fs), r * fs, cl))
            for z in np.flatnonzero((s > 0.28) & (s < 0.29) & (t_ > 0.3))[:3]:
                mm.join(fern(Pk[z], Uk[z], rng, rng.uniform(0.35, 0.75) * fs, 6))
            out.append((f"{name}_g{c}", j, mm))
    return out


def flora(spots, seed=1, lush=1.0, fs=1.0, unit=1.0):
    """moss, grass, flowers and ferns in round patches, to seat a character in a painted ground: (x, y, radius, amount). fs: size of the plants"""
    rng = np.random.default_rng(seed)
    m = M()
    up = np.array([0, 0, 1.0])
    for x, y, r, k in spots:
        n = int(260 * k * r * r * lush / fs**2)
        a = rng.random(n) * 6.283
        q = r * np.sqrt(rng.random(n)) * 1.05
        P = np.stack([x + np.cos(a) * q, y + np.sin(a) * q, np.full(n, -0.04)], 1)
        U = np.tile(up, (n, 1))
        P[:, 2] += 0.10 * np.clip(1 - q / r, 0, 1) + 0.05 * (fbm(P, 1.3, 2, 3) - 0.5)
        m.join(tufts(P, U, rng, 0.13 * fs, 5, MOSS))
        i = rng.random(n) < 0.45
        b = 5
        c = i.sum()
        B = np.repeat(P[i], b, 0) + rnddir(rng, c * b) * 0.07 * fs
        D = unit(np.tile(up, (c * b, 1)) + rnddir(rng, c * b) * rng.uniform(0.1, 0.75, (c * b, 1)))
        m.join(
            blades(
                B,
                D,
                np.cross(D, rnddir(rng, c * b, 0.2)),
                rng.uniform(0.25, 0.75, c * b) * fs,
                0.034 * fs,
                rng.uniform(0.08, 0.45, c * b),
                LEAF,
                rng.random(c * b),
                up,
            )
        )
        i = rng.random(n) < 0.035
        if i.sum():
            m.join(flowers(P[i], U[i], rng, (0.25 * fs, 0.55 * fs), 0.075 * fs))
        i = np.flatnonzero(rng.random(n) < 0.012 * lush)
        for z in i[:14]:
            m.join(fern(P[z], up, rng, rng.uniform(0.7, 1.35) * fs, 7))
    return m


def turf(x0, y0, x1, y1, step=0.12, bump=0.16, seed=2, hills=()):
    """mossy ground sheet. hills: (x, y, r, h) humps of earth"""
    X, Y = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step), indexing="ij")
    r, c = X.shape
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    z = (fbm(P, 0.55, 3, seed) - 0.5) * bump * 2.2 - 0.07
    for x, y, q, h in hills:
        z += h * np.exp(-((P[:, 0] - x) ** 2 + (P[:, 1] - y) ** 2) / q**2)
    P[:, 2] = z
    G = P.reshape(r, c, 3)
    n = unit(np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)).reshape(-1, 3))
    F = np.array(grid_faces(r, c, wrap=False))
    m = M()
    m.add(P, F, MOSS, 0, unit(n + [0, 0, 0.4]), 0.30, np.full(len(P), 5.0))
    m.z = z.reshape(r, c)
    m.g = (x0, y0, step)
    return m


def gobo(L, at_, u0=-22, soft=3.2, n=620, seed=4, size=(0.25, 0.62)):
    """leaves between the sun and the subject: solid for u < 0, thinning out over `soft`. L: light travel direction"""
    d = unit(np.asarray(L, float))
    u = unit(np.cross(d, [0, 0, 1.0]))
    v = np.cross(u, d)
    g = np.random.default_rng(seed)
    o = np.asarray(at_, float) - d * 14
    m = M()
    m.add(np.array([o + u * a + v * b for a, b in ((u0, -14), (0, -14), (0, 14), (u0, 14))]), [(0, 1, 2, 3)], DARK, 0, np.tile(-d, (4, 1)))
    a = soft * g.random(n) ** 1.7
    b = g.uniform(-9, 9, n)
    s = g.uniform(*size, n)
    f = unit(u[None] * g.normal(size=(n, 1)) + v[None] * g.normal(size=(n, 1)))
    m.join(
        leafcards(
            o + u * a[:, None] + v * b[:, None] - f * s[:, None] * 0.5,
            f,
            np.tile(-d, (n, 1)) + rnddir(g, n) * 0.3,
            s,
            s * 0.62,
            DARK,
            0.5,
            -d,
        )
    )
    m.u = u
    return m


def twigs(L, at_, n=30, seed=4, reach=(1.0, 3.6), leaf=(0.26, 0.44), span=6.5, u0=-22):
    """shade of real branches: solid for u < 0, and leafy twigs that reach out of it into the light"""
    d = unit(np.asarray(L, float))
    u = unit(np.cross(d, [0, 0, 1.0]))
    v = np.cross(u, d)
    g = np.random.default_rng(seed)
    o = np.asarray(at_, float) - d * 14
    at2 = lambda a, b: o + u * np.asarray(a)[..., None] + v * np.asarray(b)[..., None]
    m = M()
    m.add(np.array([o + u * a + v * b for a, b in ((u0, -14), (0, -14), (0, 14), (u0, 14))]), [(0, 1, 2, 3)], DARK, 0, np.tile(-d, (4, 1)))
    B, D, S = [], [], []

    def twig(a, b, an, cv, ln, big):
        k = max(3, int(ln / 0.06))
        s = np.linspace(0, ln, k)
        q = an + cv * s
        A, C = a + np.cumsum(np.cos(q)) * ln / k, b + np.cumsum(np.sin(q)) * ln / k
        w = 0.030 * (1 - 0.75 * s / ln)
        P = at2(A, C)
        nn = u[None] * -np.sin(q)[:, None] + v[None] * np.cos(q)[:, None]
        m.add(
            np.concatenate([P - nn * w[:, None], P + nn * w[:, None]]),
            [(i, i + 1, k + i + 1, k + i) for i in range(k - 1)],
            DARK,
            0,
            np.tile(-d, (2 * k, 1)),
        )
        for j, x in enumerate(np.arange(0.16, ln, 0.155)):
            i = min(int(x / ln * k), k - 1)
            an2 = q[i] + (1 if j % 2 else -1) * g.uniform(0.55, 1.05)
            B.append(P[i])
            D.append(u * math.cos(an2) + v * math.sin(an2))
            S.append(g.uniform(*leaf) * big * (1 - 0.35 * x / ln))
        B.append(P[-1])
        D.append(u * math.cos(q[-1]) + v * math.sin(q[-1]))
        S.append(leaf[1] * 0.8 * big)
        return A, C, q

    for b in np.linspace(-span, span, n) + g.normal(size=n) * span / n * 0.9:
        ln = g.uniform(*reach) * (1 if g.random() < 0.62 else 0.45)
        A, C, q = twig(-0.25, b, g.normal() * 0.34 - 0.12, g.normal() * 0.16 - 0.06, ln, 1.0)
        for sd in (-1, 1):
            if ln > 1.6 and g.random() < 0.7:
                i = int(len(A) * g.uniform(0.25, 0.6))
                twig(A[i], C[i], q[i] + sd * g.uniform(0.5, 0.9), -sd * 0.25, ln * g.uniform(0.25, 0.45), 0.85)
    # a ragged edge of single leaves
    k = 260
    B += list(at2(g.uniform(-0.2, 0.22, k), g.uniform(-9, 9, k)))
    an = g.uniform(-1.2, 1.2, k)
    D += list(u[None] * np.cos(an)[:, None] + v[None] * np.sin(an)[:, None])
    S += list(g.uniform(*leaf, k))
    B, D, S = np.array(B), np.array(D), np.array(S)
    m.join(leafcards(B, D, np.tile(-d, (len(B), 1)) + rnddir(g, len(B)) * 0.22, S, S * 0.46, DARK, 0.5, -d))
    m.u = u
    return m


def rock(rng, r):
    s = sphere(1.0, SOIL, 0, 7, 10)
    V, sn = s.arr()
    k = 1 + nvec(V + rng.random(3) * 50, 1.1, 5)[:, :1] * 0.75
    s.V = [V * k * r * rng.uniform(0.65, 1.2, 3)]
    s.sn = [unit(V)]
    return s


def meadow(
    x0, y0, x1, y1, n=9000, h=(0.25, 0.6), w=0.012, seed=3, z=None, lean=(0.10, 0), flowers_=0.004, cls=LEAF, face=(0, -1, 0.2), clear=()
):
    """standing grass over a stretch of ground, in tufts, with a few flowers. z: f(x, y) height of the ground. clear: (x, y, r) round patches of trodden, shorter grass.
    Put it in Stage(plants=...) and it moves with Stage.sway()"""
    r = np.random.default_rng(seed)
    k = max(1, n // 7)
    cx, cy = r.uniform(x0, x1, k), r.uniform(y0, y1, k)
    i = r.integers(0, k, n)
    s = (h[0] + h[1]) * 0.12
    x, y = cx[i] + r.normal(size=n) * s, cy[i] + r.normal(size=n) * s
    g = np.zeros(n) if z is None else z(x, y)
    P = np.stack([x, y, g - 0.02], 1)
    up = np.array([0, 0, 1.0])
    L = r.uniform(*h, n) * (0.65 + 0.7 * fbm(np.stack([x, y, x * 0], 1), 1.1 / max(h[1], 0.1) * 0.5, 2, seed))
    for a, b, q in clear:
        L *= 0.25 + 0.75 * np.clip((np.hypot(x - a, y - b) / q - 0.5) * 2, 0, 1)
    D = unit(up + rnddir(r, n) * r.uniform(0.02, 0.30, (n, 1)) + np.array([*lean, 0]))
    side = unit(np.cross(D, np.asarray(face, float) + rnddir(r, n) * 0.5))
    m = blades(
        P,
        D,
        side,
        L,
        w * r.uniform(0.6, 1.3, n),
        r.uniform(0.05, 0.40, n),
        cls,
        np.clip(0.25 + 0.5 * r.random(n) + 0.25 * (L / h[1] - 0.5), 0, 0.99),
        up,
        k=5,
    )
    j = r.random(n) < flowers_
    if j.sum():
        m.join(flowers(P[j], np.tile(up, (j.sum(), 1)), r, (h[0] * 0.9, h[1] * 0.95), h[1] * 0.055, face=face))
    return m
