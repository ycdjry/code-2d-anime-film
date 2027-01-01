"""Data passes for the ink-and-paint stage: which surface is seen where, its depth, ids, place on the object and in the world, and
hard sunlight. A visibility buffer plus a shadow map in numba: a full frame at 2880x1620 takes about 1 s on 4 cores.
Nothing here is ever seen on screen."""

import numpy as np, hashlib, math, os
import numba
from numba import njit, prange
import geo
from geo import KIND
from comp import W as FW, H as FH

if os.environ.get("THREADS"):
    numba.set_num_threads(min(int(os.environ["THREADS"]), numba.config.NUMBA_NUM_THREADS))
_S = dict(objs=[], sun=np.array([0, 0, -1.0]), cam=None, crop=None, pct=100)


class Obj:
    """hidden: not there at all. casts: throws a shadow. seen: False for things that only throw a shadow (leaves out of frame)"""

    def __init__(s, name, index):
        s.name, s.index, s.W, s.hidden, s.casts, s.seen, s.N, s.skin, s.brush, s.flesh = name, index, np.eye(4), False, True, True, None, None, None, None

    @property
    def location(s):
        return s.W[:3, 3]

    @location.setter
    def location(s, p):
        s.W[:3, 3] = p


# meshes ------------------------------------------------------------------------------
@njit(cache=True, parallel=True, fastmath=True)
def _fnorm(V, F, FN):
    for i in prange(len(F)):
        a, b, c, d = F[i]
        if d < 0:
            u, v = V[b] - V[a], V[c] - V[a]
        else:
            u, v = V[c] - V[a], V[d] - V[b]
        x, y, z = u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]
        l = math.sqrt(x * x + y * y + z * z) + 1e-20
        FN[i, 0], FN[i, 1], FN[i, 2] = x / l, y / l, z / l


@njit(cache=True)
def _csr(F, nv):
    st = np.zeros(nv + 1, np.int32)
    for f in F:
        for k in range(4):
            if f[k] >= 0:
                st[f[k] + 1] += 1
    for i in range(nv):
        st[i + 1] += st[i]
    at = st[:-1].copy()
    L = np.empty(st[-1], np.int32)
    for i in range(len(F)):
        for k in range(4):
            v = F[i, k]
            if v >= 0:
                L[at[v]] = i
                at[v] += 1
    return st, L


@njit(cache=True, parallel=True, fastmath=True)
def _corner(V, F, FN, st, L, tf, tk, cosA, out):
    """smooth normals that stop at hard edges, one per triangle corner"""
    for i in prange(len(tf)):
        f = tf[i]
        n0, n1, n2 = FN[f]
        for k in range(3):
            v = F[f, tk[i, k]]
            x = y = z = 0.0
            for q in range(st[v], st[v + 1]):
                g = L[q]
                m0, m1, m2 = FN[g]
                if n0 * m0 + n1 * m1 + n2 * m2 >= cosA:
                    j = 0
                    nn = 3 if F[g, 3] < 0 else 4
                    while F[g, j] != v:
                        j += 1
                    a, b = V[F[g, (j + 1) % nn]] - V[v], V[F[g, (j + nn - 1) % nn]] - V[v]
                    c = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (
                        math.sqrt((a[0] ** 2 + a[1] ** 2 + a[2] ** 2) * (b[0] ** 2 + b[1] ** 2 + b[2] ** 2)) + 1e-20
                    )
                    w = math.acos(min(1.0, max(-1.0, c)))
                    x += m0 * w
                    y += m1 * w
                    z += m2 * w
            l = math.sqrt(x * x + y * y + z * z) + 1e-20
            out[i, k, 0], out[i, k, 1], out[i, k, 2] = x / l, y / l, z / l


def reset():
    _S.update(objs=[], cam=None, crop=None)


def objects():
    return _S["objs"]


def _normals(o):
    if o.leafy:
        return
    FN = np.empty((len(o.F), 3), np.float32)
    _fnorm(o.V, o.F, FN)
    if o.csr is None:
        o.csr = _csr(o.F, len(o.V))
    o.N = np.empty((len(o.T), 3, 3), np.float32)
    _corner(o.V, o.F, FN, *o.csr, o.tf, o.tk, math.cos(math.radians(38)), o.N)


def add(name, m, index, op=None):
    """M -> object. op: optional rest coordinates for texture lookup."""
    V, sn = m.arr()
    q, t, c, p, rd = m.faces()
    nq, nt = len(q), len(t)
    o = Obj(name, index)
    o.skin, o.brush, o.flesh = m.skin, m.brush, m.flesh
    F = np.full((nq + nt, 4), -1, np.int32)
    F[:nq] = q
    F[nq:, :3] = t
    o.T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]], t]).astype(np.int32)
    o.tf = np.concatenate([np.arange(nq), np.arange(nq), np.arange(nt) + nq]).astype(np.int32)
    o.V = np.ascontiguousarray(V, np.float32)
    o.sn = np.ascontiguousarray(sn, np.float32)
    o.op = o.V.copy() if op is None else np.ascontiguousarray(op, np.float32)
    o.eu = np.stack([np.concatenate(m.ed), np.concatenate(m.up)], 1).astype(np.float32)
    o.fa = np.stack([c, p], 1).astype(np.int32)
    o.rd = rd.astype(np.float32)
    o.csr = None
    o.leafy = bool(np.isin(KIND[o.fa[:, 0]], (4, 5)).all()) if len(c) else True
    if not o.leafy:
        o.F = F
        o.tk = np.concatenate([np.tile([0, 1, 2], (nq, 1)), np.tile([0, 2, 3], (nq, 1)), np.tile([0, 1, 2], (nt, 1))]).astype(np.int32)
    _normals(o)
    _ball(o)
    _S["objs"].append(o)
    return o


def looks(k):
    """a material by what it looks like, as one number"""
    q = b"".join(a[i].tobytes() for i in (k, geo.ON[k]) for a in (geo.RGB, KIND, geo.INKS, geo.SHADE, geo.SMOOTH, geo.NORIM))
    return int.from_bytes(hashlib.sha1(q).digest()[:8], "little", signed=True)


def _made_of(o):
    """a fingerprint of a mesh and its paints"""
    t = np.zeros(geo.MATS, np.int64)
    for k in np.unique(o.fa[:, 0]):
        t[k] = looks(k)
    return hashlib.sha1(b"".join(a.tobytes() for a in (o.op, o.T, o.eu, o.rd, o.fa[:, 1], t[o.fa[:, 0]]))).hexdigest()


def _ball(o):
    """bounding sphere, and a buffer for projected points"""
    if len(o.V) == 0:
        o.c, o.r, o.P = np.zeros(3), 0.0, None
        return
    a, b = o.V.min(0), o.V.max(0)
    o.c = (a + b).astype(float) / 2
    o.r = float(np.linalg.norm(b - a)) / 2
    if getattr(o, "P", None) is None or len(o.P) != len(o.V):
        o.P = np.zeros((len(o.V), 3), np.float32)


def instance(o, W=None, index=None):
    """another copy of a mesh, sharing its data"""
    import copy

    q = copy.copy(o)
    q.P = np.zeros((len(o.V), 3), np.float32)
    q.W = np.eye(4) if W is None else np.array(W, float)
    q.index = o.index if index is None else index
    _S["objs"].append(q)
    return q


def move(o, V, sn=None):
    """new vertex positions for a deforming object (vines, grass)"""
    o.V = np.ascontiguousarray(V, np.float32)
    _normals(o)
    _ball(o)
    if sn is not None:
        o.sn = np.ascontiguousarray(sn, np.float32)


def made_of(o):
    """a fingerprint of its mesh and its paints, worked out once"""
    o.id = getattr(o, "id", None) or _made_of(o)
    return o.id


def swap(o, m):
    """a new mesh for the same object: soft bodies are made again for every drawing"""
    o.id = None
    q = add(o.name, m, o.index)
    _S["objs"].pop()
    keep = {k: getattr(o, k) for k in ("W", "hidden", "casts", "seen", "index", "name")}
    o.__dict__.update(q.__dict__)
    o.__dict__.update(keep)


def place(o, W):
    o.W = np.array(W, float)


def remove(o):
    _S["objs"].remove(o)


# camera and sun ----------------------------------------------------------------------
def camera(loc, look, lens=35, roll=0, res=(FW, FH), pct=150, shift=(0, 0), crop=None):
    """crop = (x, y, w, h) in frame pixels draws only that part of the frame"""
    l = np.array(loc, float)
    f = np.array(look, float) - l
    f /= np.linalg.norm(f)
    x = np.cross(f, [0, 0, 1.0])
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(x, f)
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    x, y = c * x + s * y, -s * x + c * y
    M = np.stack([x, y, -f])
    _S["cam"] = (np.hstack([M, (-M @ l)[:, None]]), lens / 36, res[0], res[1], shift)
    _S["crop"] = crop or (0, 0, *res)
    _S["pct"] = pct


def proj(P):
    """world points -> frame pixels (x, y, distance), whatever the crop"""
    M_, k, W, H, sh = _S["cam"]
    P = np.atleast_2d(np.asarray(P, float))
    Q = P @ M_[:, :3].T + M_[:, 3]
    d = -Q[:, 2]
    return np.stack([W * (0.5 + k * Q[:, 0] / d - sh[0]), H * 0.5 - W * (k * Q[:, 1] / d - sh[1]), d], 1)


def sun(direction):
    d = np.asarray(direction, float)
    _S["sun"] = d / np.linalg.norm(d)


# passes ------------------------------------------------------------------------------
@njit(cache=True, parallel=True, fastmath=True)
def _persp(V, M, fx, cx, cy, P):
    """x px, y px, 1/depth (or -1 behind the lens)"""
    for i in prange(len(V)):
        x, y, z = V[i, 0], V[i, 1], V[i, 2]
        d = -(M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + M[2, 3])
        if d < 0.05:
            P[i, 0] = P[i, 1] = 0
            P[i, 2] = -1
            continue
        P[i, 0] = cx + fx * (M[0, 0] * x + M[0, 1] * y + M[0, 2] * z + M[0, 3]) / d
        P[i, 1] = cy - fx * (M[1, 0] * x + M[1, 1] * y + M[1, 2] * z + M[1, 3]) / d
        P[i, 2] = 1 / d


@njit(cache=True, parallel=True, fastmath=True)
def _ortho(V, M, P):
    for i in prange(len(V)):
        x, y, z = V[i, 0], V[i, 1], V[i, 2]
        for k in range(3):
            P[i, k] = M[k, 0] * x + M[k, 1] * y + M[k, 2] * z + M[k, 3]


@njit(cache=True, parallel=True, fastmath=True)
def _raster(P, T, base, zb, tb, ids, nb):
    """nearest triangle wins; larger third coordinate = nearer"""
    h, w = zb.shape
    for b in prange(nb):
        ya, yb = h * b // nb, h * (b + 1) // nb
        for i in range(len(T)):
            a, e, c = T[i]
            y0, y1, y2 = P[a, 1], P[e, 1], P[c, 1]
            mx = max(y0, y1, y2)
            if mx < ya + 0.5:
                continue
            mn = min(y0, y1, y2)
            if mn > yb - 0.5:
                continue
            r0, r1 = max(ya, int(math.ceil(mn - 0.5))), min(yb - 1, int(math.floor(mx - 0.5)))
            if r0 > r1:
                continue
            x0, x1, x2 = float(P[a, 0]), float(P[e, 0]), float(P[c, 0])
            lo, hi = min(x0, x1, x2), max(x0, x1, x2)
            if hi < 0.5 or lo > w - 0.5:
                continue
            c0, c1 = max(0, int(math.ceil(lo - 0.5))), min(w - 1, int(math.floor(hi - 0.5)))
            if c0 > c1:
                continue
            z0, z1, z2 = P[a, 2], P[e, 2], P[c, 2]
            if z0 <= 0 or z1 <= 0 or z2 <= 0:
                continue
            y0, y1, y2 = float(y0), float(y1), float(y2)
            ar = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if ar == 0:
                continue
            iv = 1 / ar
            for y in range(r0, r1 + 1):
                py = y + 0.5
                for x in range(c0, c1 + 1):
                    px = x + 0.5
                    w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * iv
                    if w0 < 0:
                        continue
                    w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * iv
                    w2 = 1 - w0 - w1
                    if w1 < 0 or w2 < 0:
                        continue
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    if z > zb[y, x]:
                        zb[y, x] = z
                        if ids:
                            tb[y, x] = base + i


@njit(cache=True)
def _bin(tb, off):
    """pixel lists per object"""
    f = tb.ravel()
    n = len(off) - 1
    cnt = np.zeros(n + 1, np.int64)
    w = np.empty(len(f), np.int32)
    last = 0
    for p in range(len(f)):
        t = f[p]
        if t < 0:
            w[p] = -1
            continue
        if not (off[last] <= t < off[last + 1]):
            last = np.searchsorted(off, t, side="right") - 1
        w[p] = last
        cnt[last + 1] += 1
    for i in range(n):
        cnt[i + 1] += cnt[i]
    at = cnt[:-1].copy()
    L = np.empty(cnt[-1], np.int32)
    for p in range(len(f)):
        if w[p] >= 0:
            L[at[w[p]]] = p
            at[w[p]] += 1
    return cnt, L


@njit(cache=True, parallel=True, fastmath=True)
def _fill(px, w, tb, base, P, T, tf, V, sn, op, eu, fa, rd, N, Mw, eye, oi, Z, NN, SN, OP, CL, PI, OI, RD, ED, UP, WP, NG):
    leafy = len(N) == 0
    for j in prange(len(px)):
        p = px[j]
        i = tb.ravel()[p] - base
        a, b, c = T[i]
        X, Y = p % w + 0.5, p // w + 0.5
        x0, y0, x1, y1, x2, y2 = float(P[a, 0]), float(P[a, 1]), float(P[b, 0]), float(P[b, 1]), float(P[c, 0]), float(P[c, 1])
        iv = 1 / ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))
        k0 = ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) * iv * P[a, 2]
        k1 = ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) * iv * P[b, 2]
        k2 = (1 - ((x1 - X) * (y2 - Y) - (x2 - X) * (y1 - Y)) * iv - ((x2 - X) * (y0 - Y) - (x0 - X) * (y2 - Y)) * iv) * P[c, 2]
        s = k0 + k1 + k2
        z = 1 / s
        k0 *= z
        k1 *= z
        k2 *= z
        Z[p] = z
        f = tf[i]
        CL[p] = fa[f, 0]
        PI[p] = fa[f, 1]
        OI[p] = oi
        RD[p] = rd[f]
        ED[p] = k0 * eu[a, 0] + k1 * eu[b, 0] + k2 * eu[c, 0]
        UP[p] = k0 * eu[a, 1] + k1 * eu[b, 1] + k2 * eu[c, 1]
        q0, q1, q2 = (
            k0 * V[a, 0] + k1 * V[b, 0] + k2 * V[c, 0],
            k0 * V[a, 1] + k1 * V[b, 1] + k2 * V[c, 1],
            k0 * V[a, 2] + k1 * V[b, 2] + k2 * V[c, 2],
        )
        s0, s1, s2 = (
            k0 * sn[a, 0] + k1 * sn[b, 0] + k2 * sn[c, 0],
            k0 * sn[a, 1] + k1 * sn[b, 1] + k2 * sn[c, 1],
            k0 * sn[a, 2] + k1 * sn[b, 2] + k2 * sn[c, 2],
        )
        u0, u1, u2, v0, v1, v2 = (
            V[b, 0] - V[a, 0],
            V[b, 1] - V[a, 1],
            V[b, 2] - V[a, 2],
            V[c, 0] - V[a, 0],
            V[c, 1] - V[a, 1],
            V[c, 2] - V[a, 2],
        )
        g0, g1, g2 = u1 * v2 - u2 * v1, u2 * v0 - u0 * v2, u0 * v1 - u1 * v0
        if leafy:
            n0, n1, n2 = g0, g1, g2
        else:
            n0, n1, n2 = (
                k0 * N[i, 0, 0] + k1 * N[i, 1, 0] + k2 * N[i, 2, 0],
                k0 * N[i, 0, 1] + k1 * N[i, 1, 1] + k2 * N[i, 2, 1],
                k0 * N[i, 0, 2] + k1 * N[i, 1, 2] + k2 * N[i, 2, 2],
            )
        G0, G1, G2, M0, M1, M2 = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        for r in range(3):
            WP[p, r] = Mw[r, 0] * q0 + Mw[r, 1] * q1 + Mw[r, 2] * q2 + Mw[r, 3]
            SN[p, r] = Mw[r, 0] * s0 + Mw[r, 1] * s1 + Mw[r, 2] * s2
            OP[p, r] = k0 * op[a, r] + k1 * op[b, r] + k2 * op[c, r]
        G0, G1, G2 = (
            Mw[0, 0] * g0 + Mw[0, 1] * g1 + Mw[0, 2] * g2,
            Mw[1, 0] * g0 + Mw[1, 1] * g1 + Mw[1, 2] * g2,
            Mw[2, 0] * g0 + Mw[2, 1] * g1 + Mw[2, 2] * g2,
        )
        l = math.sqrt(G0 * G0 + G1 * G1 + G2 * G2) + 1e-30
        G0 /= l
        G1 /= l
        G2 /= l
        M0, M1, M2 = (
            Mw[0, 0] * n0 + Mw[0, 1] * n1 + Mw[0, 2] * n2,
            Mw[1, 0] * n0 + Mw[1, 1] * n1 + Mw[1, 2] * n2,
            Mw[2, 0] * n0 + Mw[2, 1] * n1 + Mw[2, 2] * n2,
        )
        l = math.sqrt(M0 * M0 + M1 * M1 + M2 * M2) + 1e-30
        fl = -1.0 if G0 * (eye[0] - WP[p, 0]) + G1 * (eye[1] - WP[p, 1]) + G2 * (eye[2] - WP[p, 2]) < 0 else 1.0
        NN[p, 0], NN[p, 1], NN[p, 2] = fl * M0 / l, fl * M1 / l, fl * M2 / l
        NG[p, 0], NG[p, 1], NG[p, 2] = fl * G0, fl * G1, fl * G2


@njit(cache=True, parallel=True, fastmath=True)
def _range(WP, CL, A):
    """light-space bounds of what is seen"""
    n = 64
    lo, hi = np.full((n, 2), 1e9), np.full((n, 2), -1e9)
    m = len(CL)
    for b in prange(n):
        for p in range(m * b // n, m * (b + 1) // n):
            if CL[p] == 0:
                continue
            for k in range(2):
                v = A[k, 0] * WP[p, 0] + A[k, 1] * WP[p, 1] + A[k, 2] * WP[p, 2]
                if v < lo[b, k]:
                    lo[b, k] = v
                if v > hi[b, k]:
                    hi[b, k] = v
    return lo, hi


@njit(cache=True, parallel=True, fastmath=True)
def _light(WP, NN, NG, CL, S, M, tx, L, out):
    """1 where the sun reaches; M world -> shadow map (u px, v px, nearness)"""
    h, w = S.shape
    for p in prange(len(CL)):
        if CL[p] == 0 or NN[p, 0] * L[0] + NN[p, 1] * L[1] + NN[p, 2] * L[2] <= 0:
            continue
        x, y, z = WP[p]
        u = M[0, 0] * x + M[0, 1] * y + M[0, 2] * z + M[0, 3] - 0.5
        v = M[1, 0] * x + M[1, 1] * y + M[1, 2] * z + M[1, 3] - 0.5
        d = M[2, 0] * x + M[2, 1] * y + M[2, 2] * z + M[2, 3]
        c = abs(NG[p, 0] * L[0] + NG[p, 1] * L[1] + NG[p, 2] * L[2])
        d += 0.003 + min(0.10, tx * 1.6 * math.sqrt(1 - min(c * c, 1.0)) / (c + 1e-3))
        i, j = int(math.floor(u)), int(math.floor(v))
        fu, fv = u - i, v - j
        q = 0.0
        for a in range(2):
            for b in range(2):
                ii, jj = i + a, j + b
                k = (fu if a else 1 - fu) * (fv if b else 1 - fv)
                if ii < 0 or jj < 0 or ii >= w or jj >= h or S[jj, ii] <= d:
                    q += k
        if q > 0.5:
            out[p] = 1


def render():
    """dict of images: z distance, n normal, sn drawing normal, op place on the object, wp place in the world, cls material, pid panel, oid object,
    rnd luck, ed distance to the nearest seam, up how open to the sky, lit 1 where the sun reaches; eye: to the right, up, towards the camera, in the world; at: where the camera stands"""
    cam, k, W, H, sh = _S["cam"]
    cx, cy, cw, ch = _S["crop"]
    s = _S["pct"] / 100
    w, h = int(cw * s), int(ch * s)
    nb = numba.get_num_threads() * 3
    ob = [o for o in _S["objs"] if not o.hidden and len(o.T)]
    vis = [o for o in ob if o.seen]
    off = np.concatenate([[0], np.cumsum([len(o.T) for o in vis])]).astype(np.int64)
    zb = np.zeros((h, w), np.float32)
    tb = np.full((h, w), -1, np.int32)
    C4 = np.vstack([cam, [0, 0, 0, 1]])
    PP = {}
    fx, ox, oy = W * k * s, (W * (0.5 - sh[0]) - cx) * s, (H * 0.5 + W * sh[1] - cy) * s
    for n, o in enumerate(vis):
        q = cam[:, :3] @ (o.W[:3, :3] @ o.c + o.W[:3, 3]) + cam[:, 3]
        r = o.r * np.linalg.norm(o.W[:3, 0]) + 1e-3
        d = -q[2]
        if d + r < 0.05:
            continue
        if d - r > 0.05:  # clearly beside the frame?
            t = (d * d - r * r) ** 0.5
            m = r / t * fx * 1.5 + 2
            x, y = ox + fx * q[0] / d, oy - fx * q[1] / d
            if x + m < 0 or y + m < 0 or x - m > w or y - m > h:
                continue
        P = o.P
        _persp(o.V, C4 @ o.W, fx, ox, oy, P)
        _raster(P, o.T, off[n], zb, tb, True, nb)
        PP[n] = P
    N = w * h
    f3 = lambda: np.zeros((N, 3), np.float32)
    Z = np.full(N, 1e10, np.float32)
    NN, SN, OP, WP, NG = f3(), f3(), f3(), f3(), f3()
    CL, PI, OI = (np.zeros(N, np.int32) for _ in range(3))
    RD, ED, UP = (np.zeros(N, np.float32) for _ in range(3))
    st, L = _bin(tb, off)
    eye = -cam[:, :3].T @ cam[:, 3]
    no = np.zeros((0, 3, 3), np.float32)
    for n, P in PP.items():
        if st[n + 1] > st[n]:
            o = vis[n]
            _fill(
                L[st[n] : st[n + 1]],
                w,
                tb,
                off[n],
                P,
                o.T,
                o.tf,
                o.V,
                o.sn,
                o.op,
                o.eu,
                o.fa,
                o.rd,
                no if o.N is None else o.N,
                o.W,
                eye,
                o.index,
                Z,
                NN,
                SN,
                OP,
                CL,
                PI,
                OI,
                RD,
                ED,
                UP,
                WP,
                NG,
            )
    lit = np.zeros(N, np.float32)
    if len(L):
        l = _S["sun"]
        u = np.cross(l, [0, 0, 1.0])
        u = u / np.linalg.norm(u) if np.linalg.norm(u) > 1e-4 else np.array([1.0, 0, 0])
        v = np.cross(u, l)
        lo, hi = _range(WP, CL, np.stack([u, v]))
        lo, hi = lo.min(0), hi.max(0)
        tx = 2.0 * float(np.median(Z[L[::97]])) / (W * k * s)
        e = hi - lo
        tx = max(tx, e.max() / 8192, math.sqrt(e[0] * e[1] / 50e6))
        nw, nh = (int(q / tx) + 4 for q in e)
        M = np.vstack([np.append(u, 2 * tx - lo[0]) / tx, np.append(v, 2 * tx - lo[1]) / tx, np.append(-l, 200.0), [0, 0, 0, 1]])
        S = np.zeros((nh, nw), np.float32)
        for o in ob:
            if not o.casts:
                continue
            Q = M @ o.W
            c = Q[:3, :3] @ o.c + Q[:3, 3]
            r = o.r * np.linalg.norm(o.W[:3, 0]) / tx + 2
            if c[0] + r < 0 or c[1] + r < 0 or c[0] - r > nw or c[1] - r > nh:
                continue
            P = o.P
            _ortho(o.V, Q, P)
            _raster(P, o.T, 0, S, tb, False, nb)
        _light(WP, NN, NG, CL, S, M, tx, -l, lit)
    r = lambda a: a.reshape(h, w, *a.shape[1:])
    return dict(
        z=r(Z),
        n=r(NN),
        sn=r(SN),
        op=r(OP),
        cls=r(CL),
        pid=r(PI),
        oid=r(OI),
        rnd=r(RD),
        ed=r(ED),
        up=r(UP),
        lit=r(lit),
        wp=r(WP),
        px=1 / (W * k * s),
        eye=cam[:, :3],
        at=eye,
        skin={o.index: o.skin for o in vis if o.skin},
        brush={o.index: o.brush for o in vis if o.brush},
        flesh={o.index: o.flesh for o in vis if o.flesh},
    )
