"""Modelling: small meshes from lathes, tubes, boxes, soft bodies, hair locks. Nothing here is seen on screen as 3D;
the renderer (passes.py) only reads which surface is where, and cel.py inks and paints it.

Every face carries  cls  material number (mat), pid  panel id: a change of panel id draws an ink line, rnd  luck 0..1.
Every vertex carries sn, the "drawing normal": the simple form a painter would shade, not the bumps of the mesh.
A mesh M may also carry  skin(P, cls, pid) -> cls, pid  and  brush(P, C, lum, px, scene) -> C : painting on the model, worked out
per pixel from the position P on the object (C colour, lum light on it, px size of a pixel there), so patterns, eyes and emblems have clean edges at any size.

Z is up, characters face -Y, their left is +X. Pick a unit and keep it (1 unit = 1 m; 2 m for giants)."""

import numpy as np, math
from numba import njit, prange

# materials --------------------------------------------------------------------
MATS = 512  # the last six belong to rust and grime, see cel.py
NAMES, RGB, KIND, ON = {}, np.zeros((MATS, 3), np.float32), np.zeros(MATS, np.int32), np.zeros(MATS, np.int32)
INKS, SMOOTH, NORIM = np.full((MATS, 3), -1, np.float32), np.zeros(MATS, bool), np.zeros(MATS, bool)
SHADE = np.ones((MATS, 3), np.float32)
KINDS = dict(flat=0, enamel=1, iron=2, metal=3, leaf=4, petal=5, inside=6, glow=7, glass=8, polish=9)


class Mat(int):
    """the number of a material. fingerprint.inside() tells it from other numbers: one more material in cast.py shifts those of all behind it"""


def mat(name, rgb=None, kind="flat", on=None, ink=None, shade=None, smooth=False, rim=True, _n=[21]):
    """a material: its number, made on first use. rgb: colour in neutral light.
    kind: flat; enamel old paint with chips, rust, runs (a new cup is flat or polish); iron blotched with rust; metal one hard highlight; leaf three or four greens by
    form and luck; petal flat, inked like foliage; inside always in shade (mouths, undersides); glow never shaded;
    polish mirrors a window and a dark room in flat bands: copper, silver, glaze, lacquer; glass is clear, what is in it or behind it shows: make it a part of its own.
    on: material underneath, so that this one's border is rounded like brushed-on paint. ink: colour of its lines (skin, pale cloth). shade: tint in the shade, (1.2, 1, .9) keeps skin warm.
    smooth: never a line across it where the form folds. rim: False keeps rim light off (feathers, hair tips)"""
    if name in NAMES and rgb is None:
        return NAMES[name]
    if rgb is None:
        raise KeyError(f"material {name!r} has no colour yet")
    if name not in NAMES:
        NAMES[name] = Mat(_n[0])
        _n[0] += 1
    k = NAMES[name]
    RGB[k] = rgb
    KIND[k] = KINDS[kind]
    ON[k] = 0 if on is None else (on if isinstance(on, (int, np.integer)) else NAMES[on])
    SMOOTH[k], NORIM[k] = smooth, not rim
    if ink is not None:
        INKS[k] = ink
    if shade is not None:
        SHADE[k] = shade
    return k


for _i, (_n, _c, _k) in enumerate(
    (
        ("paint", (222, 214, 192), "enamel"),
        ("iron", (112, 104, 102), "iron"),
        ("verm", (186, 84, 62), "enamel"),
        ("brass", (196, 158, 92), "metal"),
        ("bronze", (112, 146, 130), "flat"),
        ("dark", (34, 30, 34), "inside"),
        ("lens", (58, 66, 74), "flat"),
        ("lid", (150, 142, 130), "enamel"),
        ("lamp", (255, 214, 120), "glow"),
        ("bark", (118, 98, 78), "flat"),
        ("moss", (122, 146, 66), "leaf"),
        ("leaf", (110, 150, 74), "leaf"),
        ("stem", (92, 116, 60), "leaf"),
        ("flower", (246, 244, 236), "petal"),
        ("flower_yellow", (246, 206, 92), "petal"),
        ("flower_blue", (128, 146, 214), "petal"),
        ("soil", (112, 84, 62), "flat"),
        ("black", (40, 30, 28), "flat"),
        ("ground", (110, 130, 80), "flat"),
        ("under", (128, 118, 112), "inside"),
    )
):
    NAMES[_n] = _i + 1
    RGB[_i + 1] = _c
    KIND[_i + 1] = KINDS[_k]
PAINT, IRON, VERM, BRASS, BRONZE, DARK, LENS, LID, LAMP, BARK, MOSS, LEAF, STEM, FLW, FLY, FLB, SOIL, INK, GROUND, UNDER = range(1, 21)
ON[VERM] = PAINT
SMOOTH[LID] = True


# noise ------------------------------------------------------------------------
@njit(cache=True, fastmath=True)
def _h(ix, iy, iz, s):
    n = (ix * 374761393 + iy * 668265263 + iz * 1274126177 + int(s) * 974634777) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / 16777215.0


@njit(cache=True, fastmath=True)
def _vn(x, y, z, s):
    ix, iy, iz = math.floor(x), math.floor(y), math.floor(z)
    fx, fy, fz = x - ix, y - iy, z - iz
    ix, iy, iz = int(ix), int(iy), int(iz)
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    w = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    r = 0.0
    for a in range(2):
        for b in range(2):
            for c in range(2):
                r += _h(ix + a, iy + b, iz + c, s) * (u if a else 1 - u) * (v if b else 1 - v) * (w if c else 1 - w)
    return r


@njit(cache=True, parallel=True, fastmath=True)
def fbm(P, freq, octv, seed):
    """P (N,3) -> value noise fbm, roughly 0..1, mean 0.5"""
    n = P.shape[0]
    out = np.empty(n, np.float32)
    for i in prange(n):
        a, f, t, m = 0.5, freq, 0.0, 0.0
        for o in range(octv):
            t += a * _vn(P[i, 0] * f + 17.3 * o, P[i, 1] * f - 9.1 * o, P[i, 2] * f + 4.7 * o, seed + o)
            m += a
            a *= 0.5
            f *= 2.03
        out[i] = t / m
    return out


def nvec(P, freq, seed):
    P = np.asarray(P, np.float64)
    return np.stack([fbm(P, freq, 2, seed + 31 * k) - 0.5 for k in range(3)], 1) * 2


def wobble(V, wob, size, *waves):
    """no hand draws true: the skin pushed about by wob, which is meant for things about 1 across. On a cup or a hat the same push would only shove the whole thing off its middle, so it shrinks with them.
    size: half of how big the thing is; waves: (how fine, how much, seed)"""
    s = min(1.0, max(float(size), 1e-6))
    for freq, k, seed in waves:
        V = V + nvec(V / s, freq, seed) * wob * k * s
    return V


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# mesh accumulator ---------------------------------------------------------------
class M:
    """tri and quad soup with per-face cls/pid/rnd and per-vertex sn, ed, up. flesh: a word. Where two parts with the same one run into each other, a hand and its forearm, no line is drawn"""

    skin = brush = flesh = None

    def __init__(s):
        s.V, s.sn, s.ed, s.up = [], [], [], []
        s.Q, s.T3 = [], []  # (faces, cls, pid, rnd)
        s.n = 0

    def add(s, V, F, cls, pid=0, sn=None, rnd=0.0, ed=None, up=None):
        V = np.asarray(V, float).reshape(-1, 3)
        k = len(F)
        if k == 0:
            return s
        full = lambda a: np.broadcast_to(np.asarray(a, float), (k,)).copy()
        c, p, r = full(cls), full(pid), full(rnd)
        if isinstance(F, np.ndarray):
            F = F.astype(np.int64) + s.n
            (s.Q if F.shape[1] == 4 else s.T3).append((F, c, p, r))
        else:
            ln = np.array([len(f) for f in F])
            for n, L in ((4, s.Q), (3, s.T3)):
                i = np.flatnonzero(ln == n)
                if len(i):
                    L.append((np.array([F[j] for j in i], np.int64) + s.n, c[i], p[i], r[i]))
        s.V.append(V)
        s.sn.append(unit(V - V.mean(0)) if sn is None else np.asarray(sn, float).reshape(-1, 3))
        s.ed.append(np.full(len(V), 9.0) if ed is None else np.asarray(ed, float))
        s.up.append(np.zeros(len(V)) if up is None else np.asarray(up, float))
        s.n += len(V)
        return s

    def join(s, o, T=None, pid0=0):
        if o.skin or o.brush:  # a pattern knows nothing but points in space: in the bigger thing it would have no way to find its own piece again
            raise ValueError("join() would lose the pattern of this mesh (its skin or brush). Keep it a part of its own, prop('ring', ('tube', a), ('rope', b)), or give the pattern to the joined mesh")
        V, sn = o.arr()
        if T is not None:
            R = T[:3, :3]
            V = V @ R.T + T[:3, 3]
            sn = unit(sn @ np.linalg.inv(R))
        base = s.n
        s.V.append(V)
        s.sn.append(sn)
        s.ed += o.ed
        s.up += o.up
        s.n += len(V)
        for L, K in ((s.Q, o.Q), (s.T3, o.T3)):
            for f, c, p, r in K:
                L.append((f + base, c, p + pid0, r))
        return s

    def of(s, name, pid=None):
        """everything in this one material"""
        for L in (s.Q, s.T3):
            for i, (f, c, p, r) in enumerate(L):
                L[i] = (
                    f,
                    np.full(len(c), float(mat(name) if isinstance(name, str) else name)),
                    p if pid is None else np.full(len(p), float(pid)),
                    r,
                )
        return s

    def scaled(s, x, y=None, z=None):
        return M().join(s, T(sx=x, sy=x if y is None else y, sz=x if z is None else z))

    def arr(s):
        return np.concatenate(s.V), np.concatenate(s.sn)

    def faces(s):
        """quads then tris, with attributes in the same order"""
        cat = lambda L, i, d: np.concatenate([q[i] for q in L]) if L else np.zeros(d)
        q, t = cat(s.Q, 0, (0, 4)).astype(np.int32), cat(s.T3, 0, (0, 3)).astype(np.int32)
        return q, t, *(np.concatenate([cat(s.Q, i, 0), cat(s.T3, i, 0)]) for i in (1, 2, 3))

    def wear(s):
        """distance from every vertex to the nearest seam, rim or material change"""
        from scipy.spatial import cKDTree

        V, _ = s.arr()
        q, t, c, p, _ = s.faces()
        e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]], t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        nq, nt = len(q), len(t)
        fi = np.concatenate([np.tile(np.arange(nq), 4), np.tile(np.arange(nt) + nq, 3)])
        e = np.sort(e, 1)
        o = np.lexsort((e[:, 1], e[:, 0]))
        e, fi = e[o], fi[o]
        same = np.all(e[1:] == e[:-1], 1)
        i = np.flatnonzero(same)
        a, b = fi[i], fi[i + 1]
        P = V

        def fn(f):
            idx = np.where((f < nq)[:, None], q[np.minimum(f, max(nq - 1, 0))][:, :3] if nq else 0, 0)
            if nt:
                idx = np.where((f < nq)[:, None], idx, t[np.clip(f - nq, 0, nt - 1)])
            return unit(np.cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]]))

        hot = (c[a] != c[b]) | (p[a] != p[b]) | (np.sum(fn(a) * fn(b), 1) < 0.72)
        single = np.ones(len(e), bool)
        single[i] = False
        single[i + 1] = False
        ev = np.concatenate([e[i][hot], e[single]])
        if len(ev) == 0:
            s.ed = [np.full(len(V), 9.0)]
            return s
        pts = np.concatenate([V[ev[:, 0]], V[ev[:, 1]], V[ev].mean(1)])
        s.ed = [cKDTree(pts).query(V, workers=-1)[0]]
        return s


# transforms ----------------------------------------------------------------------
def T(x=0, y=0, z=0, rx=0, ry=0, rz=0, s=1.0, sx=1, sy=1, sz=1):
    a, b, c = (math.radians(v) for v in (rx, ry, rz))
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    m = np.eye(4)
    m[:3, :3] = Z @ Y @ X @ np.diag([s * sx, s * sy, s * sz])
    m[:3, 3] = (x, y, z)
    return m


def grid_faces(r, c, wrap=True):
    F = []
    for i in range(r - 1):
        for j in range(c if wrap else c - 1):
            k = (j + 1) % c
            F.append((i * c + j, i * c + k, (i + 1) * c + k, (i + 1) * c + j))
    return F


def spline(prof, per=5):
    """a smooth line through points, flat or in space; repeated points stay corners. per: how many pieces between two"""
    P = np.asarray(prof, float)
    out = []
    n = len(P)
    for i in range(n - 1):
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n - 1)]
        if np.allclose(p1, p2):
            continue
        if np.allclose(p0, p1):
            p0 = p1
        if np.allclose(p2, p3):
            p3 = p2
        for t in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3))
    out.append(P[-1])
    out = np.array(out)
    if P.shape[1] == 2 and P[:, 0].min() >= 0:  # the outline of something turned: never past its axis
        out[:, 0] = np.maximum(out[:, 0], 0)
    return out


def lathe(
    prof,
    segs=96,
    cls=PAINT,
    pid=0,
    per=4,
    smooth=True,
    flute=None,
    sy=1.0,
    wob=0.02,
    seed=0,
    k=0.65,
    proxy=None,
    drop=None,
    thick=None,
    under=None,
):
    """Surface of revolution round Z.
    cls, pid: value or f(r, z, ang) on face centres. drop: f(P) -> bool faces to remove.
    thick: turn the sheet into a shell. k: how far sn leans to the proxy ellipsoid."""
    p = spline(prof, per) if smooth else np.asarray(prof, float)
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    R = np.repeat(p[:, :1], segs, 1)
    Z = np.repeat(p[:, 1:], segs, 1)
    A = np.repeat(a[None], len(p), 0)
    if flute:
        R = R * flute(A, Z)
    V = np.stack([R * np.sin(A), -R * np.cos(A) * sy, Z], -1).reshape(-1, 3)
    F = grid_faces(len(p), segs)
    V = wobble(V, wob, np.ptp(V, axis=0).max() / 2, (0.9, 1, seed), (2.7, 0.35, seed + 5))
    # geometric normals of the grid
    G = V.reshape(len(p), segs, 3)
    du = np.roll(G, -1, 1) - np.roll(G, 1, 1)
    dv = np.gradient(G, axis=0)
    ng = unit(np.cross(du, dv).reshape(-1, 3))
    c = V.mean(0)
    ext = np.maximum(np.ptp(V, axis=0) / 2, 1e-3) if proxy is None else np.asarray(proxy, float)
    if proxy is None:
        c = (V.max(0) + V.min(0)) / 2
    np_ = unit((V - c) / ext**2)
    if (ng * np_).sum() < 0:
        ng = -ng
        F = [f[::-1] for f in F]
    sn = unit(ng * (1 - k) + np_ * k)
    fc = V[np.array(F)].mean(1)
    fr, fa = np.hypot(fc[:, 0], fc[:, 1] / sy), np.arctan2(fc[:, 0], -fc[:, 1])
    cl = np.broadcast_to(cls(fr, fc[:, 2], fa) if callable(cls) else cls, (len(F),)).astype(float)
    pd = np.broadcast_to(pid(fr, fc[:, 2], fa) if callable(pid) else pid, (len(F),)).astype(float)
    if drop is not None:
        keep = ~drop(fc)
        F = [f for f, q in zip(F, keep) if q]
        cl, pd = cl[keep], pd[keep]
    m = M()
    if thick:
        n = len(V)
        inner = V - ng * thick
        FI = [tuple(i + n for i in f[::-1]) for f in F]
        # rim faces along open edges
        cnt = {}
        for q, f in enumerate(F):
            for i in range(len(f)):
                e = (f[i], f[(i + 1) % len(f)])
                key = (min(e), max(e))
                cnt.setdefault(key, []).append((e, q))
        rim, rc = [], []
        for key, l in cnt.items():
            if len(l) == 1:
                (x, y), q = l[0]
                rim.append((y, x, x + n, y + n))
                rc.append(cl[q])
        uc = under if under is not None else cls
        m.add(
            np.concatenate([V, inner]),
            F + FI + rim,
            np.concatenate([cl, np.full(len(FI), uc) if not callable(uc) else cl, rc]),
            np.concatenate([pd, np.full(len(FI), 90), np.full(len(rim), 91)]),
            np.concatenate([sn, -sn]),
        )
    else:
        m.add(V, F, cl, pd, sn)
    return m


def tube(path, rad, cls=IRON, pid=0, segs=10, cap=True, rnd=0.0, wob=0):
    """Tube along a polyline. rad: scalar or per point."""
    P = np.asarray(path, float)
    n = len(P)
    rad = np.broadcast_to(np.asarray(rad, float), (n,))
    t = unit(np.gradient(P, axis=0))
    ref = np.array([0, 0, 1.0]) if abs(t[0][2]) < 0.9 else np.array([1.0, 0, 0])
    u = unit(np.cross(t[0], ref))
    U = [u]
    for i in range(1, n):
        u = U[-1] - t[i] * np.dot(U[-1], t[i])
        U.append(unit(u))
    U = np.array(U)
    W = np.cross(t, U)
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    N = U[:, None] * np.cos(a)[None, :, None] + W[:, None] * np.sin(a)[None, :, None]
    V = (P[:, None] + N * rad[:, None, None]).reshape(-1, 3)
    if wob:
        V = V + nvec(V, 2.0, 3) * wob
    F = grid_faces(n, segs)
    F = [f[::-1] for f in F]
    sn = N.reshape(-1, 3)
    if cap:
        V = np.concatenate([V, P[:1], P[-1:]])
        sn = np.concatenate([sn, -t[:1], t[-1:]])
        a0, a1 = n * segs, n * segs + 1
        F += [(a0, j, (j + 1) % segs) for j in range(segs)]
        o = (n - 1) * segs
        F += [(a1, o + (j + 1) % segs, o + j) for j in range(segs)]
    if cls == BARK:  # length and girth, so that the bark can be inked along the grain
        L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]) + 20 + 7 * (pid % 13)
        ed = np.repeat(L, segs)
        up = (np.abs(a - np.pi)[None] * rad[:, None]).ravel()
        if cap:
            ed = np.concatenate([ed, L[:1], L[-1:]])
            up = np.concatenate([up, [0, 0]])
        return M().add(V, F, cls, pid, sn, rnd, ed=ed, up=up)
    return M().add(V, F, cls, pid, sn, rnd)


def fill(profile, level, c, top=None, gap=0.94, pid=40, seg=64, **k):
    """what stands in a vessel up to this height, coffee, milk, sand: profile as of lathe() for the vessel, its inside; top: material of the surface. Empty below the lowest point"""
    P = np.array([(r, z) for r, z in profile], float)
    P = P[np.argsort(P[:, 1], kind="stable")]
    zs = np.linspace(P[0, 1] + 0.01 * np.ptp(P[:, 1]), max(level, P[0, 1] + 0.012 * np.ptp(P[:, 1])), 12)
    r = np.maximum(np.interp(zs, P[:, 1], P[:, 0]) * gap, 0.001)
    m = lathe([(0.001, zs[0]), *zip(r, zs)], seg, c, pid, wob=0, **k)
    return m.join(disc(r[-1], top or c, pid + 1, seg, zs[-1]))


def torus(R, r, cls=BRASS, pid=0, segs=64, rs=12, sy=1.0, wob=0.0):
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    b = np.linspace(0, 2 * np.pi, rs, endpoint=False)
    A, B = np.meshgrid(a, b, indexing="ij")
    V = np.stack([(R + r * np.cos(B)) * np.cos(A), (R + r * np.cos(B)) * np.sin(A) * sy, r * np.sin(B)], -1)
    N = np.stack([np.cos(B) * np.cos(A), np.cos(B) * np.sin(A), np.sin(B)], -1)
    F = []
    for i in range(segs):
        for j in range(rs):
            i2, j2 = (i + 1) % segs, (j + 1) % rs
            F.append((i * rs + j, i2 * rs + j, i2 * rs + j2, i * rs + j2))
    V = V.reshape(-1, 3)
    if wob:
        V = V + nvec(V, 1.5, 9) * wob
    return M().add(V, F, cls, pid, unit(N.reshape(-1, 3)))


def sphere(r=1.0, cls=IRON, pid=0, n=20, m=32, zmin=-1.0, scale=(1, 1, 1), rnd=0.0):
    th = np.linspace(math.acos(max(-1, zmin)), 0, n)
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    TH, A = np.meshgrid(th, a, indexing="ij")
    N = np.stack([np.sin(TH) * np.cos(A), np.sin(TH) * np.sin(A), np.cos(TH)], -1).reshape(-1, 3)
    V = N * r * np.asarray(scale)
    return M().add(V, grid_faces(n, m), cls, pid, unit(N / np.asarray(scale)), rnd)


def rbox(sx, sy, sz, r=0.1, cls=IRON, pid=0, n=6, wob=0.012, seed=0, k=0.6):
    """Rounded box as a superellipsoid-like cube sphere. Full sizes sx, sy, sz."""
    hs = np.array([sx, sy, sz]) / 2
    r = min(r, 0.98 * hs.min())  # a small box has small corners
    m = M()
    g = np.linspace(-1, 1, 2 * n + 1)
    q = len(g)
    # denser near the edges
    g = np.sign(g) * (1 - (1 - np.abs(g)) ** 1.6)
    for ax in range(3):
        for s in (-1, 1):
            A, B = np.meshgrid(g, g, indexing="ij")
            P = np.zeros((q, q, 3))
            o = [i for i in range(3) if i != ax]
            P[..., ax] = s
            P[..., o[0]] = A
            P[..., o[1]] = B
            P = P.reshape(-1, 3) * hs
            c = np.clip(P, -(hs - r), hs - r)
            d = P - c
            N = unit(d + 1e-9 * np.sign(P))
            V = c + N * r
            sn = unit(N * (1 - k) + unit(V / hs**2) * k)
            F = grid_faces(q, q, wrap=False)
            # orient outward
            a, b, cc = V[F[0][0]], V[F[0][1]], V[F[0][2]]
            mid = F[len(F) // 2]
            nn = np.cross(V[mid[1]] - V[mid[0]], V[mid[2]] - V[mid[0]])
            if nn[ax] * s < 0:
                F = [f[::-1] for f in F]
            V = wobble(V, wob, hs.max(), (1.3, 1, seed))
            m.add(V, F, cls, pid, sn)
    return m


def disc(r, cls=DARK, pid=0, segs=48, z=0.0, up=1):
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    V = np.concatenate([[[0, 0, z]], np.stack([r * np.cos(a), r * np.sin(a), np.full(segs, z)], 1)])
    F = [(0, 1 + i, 1 + (i + 1) % segs) if up > 0 else (0, 1 + (i + 1) % segs, 1 + i) for i in range(segs)]
    return M().add(V, F, cls, pid, np.tile([0, 0, float(up)], (segs + 1, 1)))


def cyl(r, h, cls=IRON, pid=0, segs=40, bev=0.04, wob=0.008, seed=0, k=0.35):
    """Capped cylinder centred on origin along Z with softened rims."""
    H, bev = h / 2, min(bev, 0.45 * r, 0.45 * h)
    pr = [
        (0.001, -H),
        (r - bev, -H),
        (r - bev * 0.3, -H + bev * 0.3),
        (r, -H + bev),
        (r, H - bev),
        (r - bev * 0.3, H - bev * 0.3),
        (r - bev, H),
        (0.001, H),
    ]
    return lathe(pr, segs, cls, pid, smooth=False, wob=wob, seed=seed, k=k)


def plate(poly, th=0.05, cls=PAINT, pid=0, bev=0.25):
    """a board cut to an outline [(x, z), ..], facing -Y: doors, wings, fins, gears, letters. bev: how much of the edge is rounded off"""
    P = np.asarray(poly, float)
    x, z = P.T
    P = P if (x * np.roll(z, -1) - np.roll(x, -1) * z).sum() > 0 else P[::-1]
    n = len(P)
    I = list(range(n))
    F = []
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    while len(I) > 3:  # clip ears
        for j in range(len(I)):
            a, b, c = I[j - 1], I[j], I[(j + 1) % len(I)]
            if cr(P[a], P[b], P[c]) > 0 and not any(
                cr(P[a], P[b], P[q]) >= 0 and cr(P[b], P[c], P[q]) >= 0 and cr(P[c], P[a], P[q]) >= 0 for q in I if q not in (a, b, c)
            ):
                break
        F.append((a, b, c))
        I.pop(j)
    F = np.array(F + [tuple(I)])
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    o = unit(np.stack([d[:, 1], d[:, 0] * 0, -d[:, 0]], 1))
    b = min(th * bev, 0.2 * np.ptp(P, axis=0).min())
    lay = lambda y, k: np.stack([P[:, 0], np.full(n, y), P[:, 1]], 1) - o * k
    R = [lay(-th / 2, b), lay(-th / 2 + b, 0), lay(th / 2 - b, 0), lay(th / 2, b)]
    N = [np.array([0, -1.0, 0]) + o * 0.25, o + [0, -0.35, 0], o + [0, 0.35, 0], np.array([0, 1.0, 0]) + o * 0.25]
    m = M()
    G = np.array(grid_faces(4, n))
    m.add(np.concatenate(R), G[:, ::-1], cls, pid, unit(np.concatenate(N)))
    m.add(R[0], F, cls, pid, np.tile([0, -1.0, 0], (n, 1)))
    m.add(R[3], F[:, ::-1], cls, pid, np.tile([0, 1.0, 0], (n, 1)))
    return m


# soft bodies: animals, creatures, clouds of dough ------------------------------------------
def ball(c, r, cls, ax=None, k=None, pid=0, cut=False):
    """ellipsoid. r: radius or three of them; ax: 3x3 whose columns are its axes"""
    return dict(t=0, c=np.asarray(c, float), r=np.broadcast_to(np.asarray(r, float), (3,)).copy(), ax=ax, cls=cls, k=k, pid=pid, cut=cut)


def limb(a, b, ra, rb, cls, k=None, pid=0, cut=False):
    """round bar from a to b, ra thick at a, rb at b"""
    return dict(t=1, a=np.asarray(a, float), b=np.asarray(b, float), r=(ra, rb), cls=cls, k=k, pid=pid, cut=cut)


def _pack(shapes, k):
    """one row a shape: limb?, cut?, melt, centre, then a bar from it with its two radii, or three radii and the axes"""
    A = np.zeros((len(shapes), 18))
    for a, q in zip(A, shapes):
        a[:3] = q["t"], q["cut"], k if q["k"] is None else q["k"]
        if q["t"]:
            a[3:6], a[6:9], a[9:11] = q["a"], q["b"] - q["a"], q["r"]
        else:
            a[3:6], a[6:9], a[9:] = q["c"], q["r"], np.eye(3).ravel() if q["ax"] is None else np.asarray(q["ax"]).ravel()
    return A


@njit(cache=True)
def _dist(a, x, y, z):
    x, y, z = x - a[3], y - a[4], z - a[5]
    if a[0]:
        t = min(max((x * a[6] + y * a[7] + z * a[8]) / max(a[6] * a[6] + a[7] * a[7] + a[8] * a[8], 1e-12), 0.0), 1.0)
        return math.sqrt((x - t * a[6]) ** 2 + (y - t * a[7]) ** 2 + (z - t * a[8]) ** 2) - (a[9] + (a[10] - a[9]) * t)
    x, y, z = (x * a[9] + y * a[12] + z * a[15]) / a[6], (x * a[10] + y * a[13] + z * a[16]) / a[7], (x * a[11] + y * a[14] + z * a[17]) / a[8]
    m = math.sqrt(x * x + y * y + z * z)
    n = math.sqrt((x / a[6]) ** 2 + (y / a[7]) ** 2 + (z / a[8]) ** 2)
    return m * (m - 1) / n if n > 1e-9 else -min(a[6], a[7], a[8])


@njit(cache=True, parallel=True)
def _melt(A, P, out):
    for i in prange(len(P)):
        d = 0.0
        for j in range(len(A)):
            e, w = _dist(A[j], P[i, 0], P[i, 1], P[i, 2]), A[j, 2]
            if j == 0:
                d = e
            elif A[j, 1]:
                h = min(max(0.5 - 0.5 * (d + e) / w, 0.0), 1.0)
                d = d * (1 - h) - e * h + w * h * (1 - h)
            else:
                h = min(max(0.5 + 0.5 * (d - e) / w, 0.0), 1.0)
                d = d * (1 - h) + e * h - w * h * (1 - h)
        out[i] = d


@njit(cache=True, parallel=True)
def _near(A, P, out):
    for i in prange(len(P)):
        b, k = 1e30, 0
        for j in range(len(A)):
            e = _dist(A[j], P[i, 0], P[i, 1], P[i, 2])
            if e < b:
                b, k = e, j
        out[i] = k


@njit(cache=True)
def close(P, c, r):
    """numbers of the points within r of c"""
    f = np.empty(len(P), np.bool_)
    for i in range(len(P)):
        f[i] = (P[i, 0] - c[0]) ** 2 + (P[i, 1] - c[1]) ** 2 + (P[i, 2] - c[2]) ** 2 < r * r
    return np.flatnonzero(f)


@njit(cache=True, parallel=True)
def string(P, L):
    """distance of the points P to the line through the points L"""
    out = np.empty(len(P))
    for i in prange(len(P)):
        m = 1e30
        for j in range(len(L) - 1):
            a, b, c = L[j + 1, 0] - L[j, 0], L[j + 1, 1] - L[j, 1], L[j + 1, 2] - L[j, 2]
            x, y, z = P[i, 0] - L[j, 0], P[i, 1] - L[j, 1], P[i, 2] - L[j, 2]
            t = min(max((x * a + y * b + z * c) / (a * a + b * b + c * c + 1e-12), 0.0), 1.0)
            m = min(m, (x - t * a) ** 2 + (y - t * b) ** 2 + (z - t * c) ** 2)
        out[i] = math.sqrt(m)
    return out


def sdf(shapes, P, k=0.05):
    """distance to the melted body"""
    P = np.asarray(P, float)
    out = np.empty(P[..., 0].size)
    _melt(_pack(shapes, k), np.ascontiguousarray(P.reshape(-1, 3)), out)
    return out.reshape(P.shape[:-1])


def soft(shapes, k=0.05, h=0.012, lean=0.35, centre=None, pad=None):
    """one smooth skin over balls and limbs. k: how far they melt into each other, h: mesh step. Colours belong to the nearest shape and
    their borders are found per pixel. Cheap enough to be made anew for every drawing, so joints bend like flesh: no skinning weights.
    lean, centre: how much the drawing normal leans to one simple ball round `centre` (0 for limbs, .3-.6 for heads)"""
    from skimage.measure import marching_cubes

    lo = (
        np.min([(q["c"] - q["r"].max()) if not q["t"] else np.minimum(q["a"], q["b"]) - max(q["r"]) for q in shapes if not q["cut"]], 0)
        - 2 * h
        - k * 0.3
    )
    hi = (
        np.max([(q["c"] + q["r"].max()) if not q["t"] else np.maximum(q["a"], q["b"]) + max(q["r"]) for q in shapes if not q["cut"]], 0)
        + 2 * h
        + k * 0.3
    )
    ax = [np.arange(lo[i], hi[i] + h, h) for i in range(3)]
    D = sdf(shapes, np.stack(np.meshgrid(*ax, indexing="ij"), -1), k)
    V, F, *_ = marching_cubes(D, 0.0)
    V = V * h + lo
    e = h * 0.5
    n = unit(np.stack([sdf(shapes, V + d, k) - sdf(shapes, V - d, k) for d in np.eye(3) * e], 1))
    if (np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) * n[F[:, 0]]).sum(1).mean() < 0:
        F = F[:, ::-1]
    c = (lo + hi) / 2 if centre is None else np.asarray(centre, float)
    own = [q for q in shapes if not q["cut"]]
    C, I = np.array([q["cls"] for q in own]), np.array([q["pid"] for q in own])

    own = _pack(own, k)

    def nearest(P):
        out = np.empty(len(P), np.int64)
        _near(own, np.ascontiguousarray(P, float), out)
        return out

    m = M()
    j = nearest(V[F].mean(1))
    m.add(V, F.astype(np.int64), C[j], I[j], unit(n * (1 - lean) + unit(V - c) * lean))
    if len(set(zip(C, I))) > 1:
        m.skin = lambda P, cls, pid: (lambda j: (C[j], I[j]))(nearest(P))
    return m


def lock(path, out, w, th=None, cls=0, pid=0, segs=8, prof=None, rnd=0.5):
    """one lock of hair, a tail, a leaf of cloth: a flat bar along path that swells and runs out in a point.
    out: which way is up from the head, one direction or one per point; w: half width, th: half thickness (default w * .35)"""
    P = np.asarray(path, float)
    n = len(P)
    t = unit(np.gradient(P, axis=0))
    o = np.broadcast_to(np.asarray(out, float), P.shape)
    o = unit(o - t * (o * t).sum(1, keepdims=True))
    s = np.cross(t, o)
    u = np.linspace(0, 1, n)
    f = (
        np.interp(u, (0, 0.12, 0.42, 0.75, 1), (0.62, 0.86, 1, 0.66, 0))
        if prof is None
        else np.interp(u, np.linspace(0, 1, len(prof)), prof)
    )
    a = np.linspace(0, 2 * np.pi, segs, endpoint=False)
    th = w * 0.35 if th is None else th
    N = s[:, None] * np.cos(a)[None, :, None] * w + o[:, None] * np.sin(a)[None, :, None] * th
    V = (P[:, None] + N * np.maximum(f, 0.012)[:, None, None]).reshape(-1, 3)
    sn = unit(o[:, None] * (0.55 + np.sin(a)[None, :, None]) + s[:, None] * np.cos(a)[None, :, None] * 0.45).reshape(-1, 3)
    m = M()
    m.add(V, np.array(grid_faces(n, segs)), cls, pid, sn, rnd)
    return m


def sheet(G, cls=0, pid=0, back=None, wrap=False, th=0.004, per=3, sn=None, rnd=0.0):
    """a grid of points (rows, columns, 3) as cloth: smoothed between the points, with a lining `back`. The outside is where columns x rows points"""
    from scipy.interpolate import make_interp_spline

    G = np.asarray(G, float)
    r, c = G.shape[:2]
    k = min(3, r - 1)
    G = make_interp_spline(np.arange(r), G, k, axis=0)(np.linspace(0, r - 1, (r - 1) * per + 1)) if per > 1 and r > 2 else G
    if per > 1 and c > 2:
        if wrap:
            G = make_interp_spline(np.arange(-3, c + 4), np.concatenate([G[:, -3:], G, G[:, :4]], 1), 3, axis=1)(
                np.linspace(0, c, c * per, endpoint=False)
            )
        else:
            G = make_interp_spline(np.arange(c), G, min(3, c - 1), axis=1)(np.linspace(0, c - 1, (c - 1) * per + 1))
    r, c = G.shape[:2]
    du = (np.roll(G, -1, 1) - np.roll(G, 1, 1)) if wrap else np.gradient(G, axis=1)
    n = unit(np.cross(du, np.gradient(G, axis=0)))
    F = np.array(grid_faces(r, c, wrap))
    m = M()
    s = n if sn is None else unit(n * 0.55 + np.asarray(sn, float) * 0.45)
    m.add(G.reshape(-1, 3), F, cls, pid, s.reshape(-1, 3), rnd)
    m.add((G - n * th).reshape(-1, 3), F[:, ::-1], UNDER if back is None else back, 90, -s.reshape(-1, 3), rnd)
    return m
