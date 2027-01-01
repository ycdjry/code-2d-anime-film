"""Ink and paint. Turns data passes into a cel: traced lines with pressure and taper over flat, hard-edged colour.
No gradients anywhere on the cel: that is what makes it read as drawn.

A scene is a dict; LIGHT holds tested ones, change a copy: dict(LIGHT["gold"], weight=.9, moss=.2)
 light    sun direction it travels, key colour in the sun, amb in the shade, dark in deep shade, sky + skydir + skyterm second light from the sky,
          rim colour + rimdir (dx, dy, width px) towards the light, lamps [dict(at, r, cols, power)] fires and lanterns
 shapes   term where the shade starts (-1..1), deep where the darkest tone starts, soft how rounded its border, wander how uneven
 lines    weight, ink / inklit / inkgreen colours in shade, in light, on plants, wob, zthr depth jump that draws a line, crease, leafink
 wear     wear, old, wk pattern size, moss: only on enamel and iron
 hand     wet, pale, sat: not a cel but watercolour or brush and ink, see hand()
 leaves   fol tint, leafrnd how mixed, leafrim
"""

import numpy as np, cv2, math
from numba import njit, prange
from skimage.morphology import skeletonize
import geo
from geo import fbm, _vn, RGB, KIND, ON, INKS, SHADE, SMOOTH, NORIM, KINDS, BARK, UNDER

RUST, RUSTL, CHIP, PAINT2, MOSSF, GRIME = range(geo.MATS - 6, geo.MATS)  # what age does to paint: share of the paint's own colour, plus this
WMUL = np.ones(geo.MATS, np.float32)
WMUL[RUST:] = 0, 0.45, 0, 0.95, 0, 0.85
WADD = np.zeros((geo.MATS, 3), np.float32)
WADD[RUST:] = (150, 92, 60), (83, 51, 33), (128, 116, 108), (0, 0, 0), (132, 146, 82), (0, 0, 0)

_D = dict(
    sun=(-0.8, 0.25, -0.55),
    key=(0.70, 0.80, 0.80),
    amb=(0.43, 0.55, 0.61),
    dark=(0.29, 0.40, 0.47),
    rim=(190, 204, 196),
    rimdir=(0.85, -0.5, 2.6),
    ink=(22, 30, 34),
    inklit=(44, 46, 46),
    inkgreen=(18, 40, 36),
    leafrnd=0.5,
    leafrim=False,
    fol=(0.80, 0.96, 1.12),
)
LIGHT = dict(  # the sun comes from the upper left of a camera that looks along +Y, unless said
    dawn=_D,
    ray=dict(
        _D,
        sun=(0.55, 0.80, -0.15),
        key=(1.20, 1.0, 0.68),
        sky=(0.66, 0.77, 0.78),
        skydir=(-0.8, 0.25, -0.55),
        term=0.02,
        fol=(0.84, 0.98, 1.06),
        inklit=(96, 58, 38),
        soft=3.0,
    ),
    gold=dict(
        sun=(0.80, 0.24, -0.50),
        key=(1.14, 1.01, 0.78),
        sky=(0.70, 0.72, 0.80),
        skydir=(-0.2, 0.1, -1),
        amb=(0.53, 0.57, 0.69),
        dark=(0.35, 0.40, 0.52),
        rim=(255, 234, 182),
        rimdir=(-0.8, -0.6, 3.0),
        ink=(38, 30, 40),
        inklit=(96, 58, 40),
        inkgreen=(34, 52, 40),
        fol=(1.0, 1.0, 0.92),
        leafrnd=0.55,
        leafrim=False,
    ),
    noon=dict(
        sun=(0.52, 0.48, -0.70),
        key=(1.08, 1.05, 0.97),
        sky=(0.74, 0.80, 0.92),
        skydir=(-0.2, 0.1, -1),
        amb=(0.62, 0.68, 0.84),
        dark=(0.46, 0.52, 0.70),
        rim=(255, 252, 238),
        rimdir=(-0.7, -0.7, 2.4),
        ink=(44, 38, 52),
        inklit=(92, 62, 52),
        inkgreen=(36, 66, 48),
        fol=(1.0, 1.02, 0.94),
        leafrnd=0.5,
        leafrim=False,
    ),
    cloudy=dict(  # no sun, so nothing throws a shadow. Clothes still have a side away from the light, or the figures would look pasted in; faces are left clean, where it would look like dirt
        sun=(0.42, 0.28, -0.86),
        cast=0.0,
        key=(0.94, 0.95, 0.94),
        amb=(0.76, 0.78, 0.82),  # little contrast: an arm in the shade is still the arm of that sweater
        dark=(0.64, 0.67, 0.73),
        deep=-0.75,
        rim=None,
        ink=(44, 42, 50),
        inklit=(70, 60, 60),
        inkgreen=(38, 60, 50),
        fol=(0.92, 0.98, 0.98),
        leafrnd=0.45,
        leafrim=False,
        term={"": -0.4, "skin": -0.5, "hair": -0.5, "shine": -0.5, "knot": -0.5},
    ),
    dusk=dict(
        sun=(0.86, 0.30, -0.22),
        key=(1.16, 0.82, 0.62),
        sky=(0.62, 0.58, 0.78),
        skydir=(-0.2, 0.1, -1),
        amb=(0.46, 0.44, 0.64),
        dark=(0.32, 0.31, 0.50),
        rim=(255, 196, 140),
        rimdir=(-0.9, -0.4, 3.2),
        ink=(34, 26, 44),
        inklit=(110, 52, 44),
        inkgreen=(30, 42, 48),
        fol=(0.98, 0.90, 0.92),
        leafrnd=0.5,
        leafrim=False,
    ),
    night=dict(
        sun=(0.55, 0.45, -0.70),
        key=(0.50, 0.62, 0.80),
        amb=(0.25, 0.32, 0.48),
        dark=(0.16, 0.21, 0.35),
        rim=(150, 178, 214),
        rimdir=(-0.7, -0.7, 2.2),
        ink=(14, 16, 30),
        inklit=(30, 36, 56),
        inkgreen=(14, 28, 36),
        fol=(0.80, 0.95, 1.10),
        leafrnd=0.45,
        leafrim=False,
    ),
)
FIRE = ((1.18, 0.96, 0.62), (0.98, 0.66, 0.40), (0.62, 0.40, 0.34))  # lamp light in three flat steps, near to far


NAMES = {}


def leafy(c):
    k = KIND[c]
    return (k == 4) | (k == 5)


# lines --------------------------------------------------------------------------------
@njit(cache=True, parallel=True, fastmath=True)
def _edges(z, n, cls, pid, oid, fol, soft, zthr, crease, leaf):
    """weight map: 0 none, else line strength .3...1, painted on the nearer side"""
    h, w = z.shape
    E = np.zeros((h, w), np.float32)
    for y in prange(1, h - 2):
        for x in range(1, w - 2):
            c0 = cls[y, x]
            for d in range(2):
                y1, x1 = (y, x + 1) if d == 0 else (y + 1, x)
                c1 = cls[y1, x1]
                if c0 == 0 and c1 == 0:
                    continue
                z0, z1 = z[y, x], z[y1, x1]
                e = 0.0
                near0 = True
                if c0 == 0 or c1 == 0:
                    e = 1.0
                    near0 = c0 != 0
                else:
                    f0, f1 = fol[c0], fol[c1]
                    zm = min(z0, z1)
                    dz = abs(z0 - z1)
                    if d == 0:
                        zz0 = z[y, x - 1]
                        zz1 = z[y, x + 2]
                    else:
                        zz0 = z[y - 1, x]
                        zz1 = z[y + 2, x]
                    # jump not explained by the slope on either side
                    s = max(abs(z0 - zz0), abs(z1 - zz1))
                    s = min(s, dz)
                    jump = dz - 1.5 * s if (abs(z0 - zz0) < dz * 0.5 and abs(z1 - zz1) < dz * 0.5) else 0.0
                    near0 = z0 <= z1
                    if f0 and f1:
                        if jump > zthr * zm * 9 * leaf:
                            e = 0.5
                    elif f0 != f1:
                        e = 0.55 if jump < zthr * zm else 0.75
                    elif oid[y, x] != oid[y1, x1]:
                        e = 0.92 if jump > zthr * zm * 2.5 else 0.72
                    elif jump > zthr * zm:
                        e = 0.85
                    elif abs(pid[y, x] - pid[y1, x1]) > 0.3:  # a number that grows slowly along the form draws no line
                        e = 0.55
                    else:
                        dt = n[y, x, 0] * n[y1, x1, 0] + n[y, x, 1] * n[y1, x1, 1] + n[y, x, 2] * n[y1, x1, 2]
                        if dt < crease and not soft[c0]:
                            e = 0.45
                if e > 0:
                    if near0:
                        yy, xx = y, x
                    else:
                        yy, xx = y1, x1
                    if e > E[yy, xx]:
                        E[yy, xx] = e
    return E


@njit(cache=True)
def _trace(sk, maxn):
    """skeleton -> polylines. returns pts (y,x), start offsets, closed flags"""
    h, w = sk.shape
    pts = np.empty((maxn, 2), np.int32)
    off = [0]
    closed = [False]
    off.pop()
    closed.pop()
    off.append(0)
    n = 0
    dy = np.array([0, 0, 1, -1, 1, 1, -1, -1])
    dx = np.array([1, -1, 0, 0, 1, -1, 1, -1])
    deg = np.zeros((h, w), np.uint8)
    ys, xs = np.nonzero(sk)
    for i in range(len(ys)):
        y, x = ys[i], xs[i]
        c = 0
        for k in range(8):
            yy, xx = y + dy[k], x + dx[k]
            if 0 <= yy < h and 0 <= xx < w and sk[yy, xx]:
                if k >= 4 and (sk[y, xx] or sk[yy, x]):
                    continue  # diagonal already 4-connected
                c += 1
        deg[y, x] = c
    used = np.zeros((h, w), np.uint8)
    for phase in range(2):
        for i in range(len(ys)):
            y, x = ys[i], xs[i]
            if phase == 0 and deg[y, x] == 2:
                continue
            if phase == 1 and used[y, x]:
                continue
            for k0 in range(8):
                yy, xx = y + dy[k0], x + dx[k0]
                if not (0 <= yy < h and 0 <= xx < w) or not sk[yy, xx]:
                    continue
                if k0 >= 4 and (sk[y, xx] or sk[yy, x]):
                    continue
                if used[yy, xx] and deg[yy, xx] == 2:
                    continue
                if deg[yy, xx] != 2 and (yy * w + xx) < (y * w + x):
                    continue
                s = n
                if n + 4 >= maxn:
                    break
                pts[n, 0], pts[n, 1] = y, x
                n += 1
                py, px, cy, cx = y, x, yy, xx
                isc = False
                while True:
                    if n + 4 >= maxn:
                        break
                    pts[n, 0], pts[n, 1] = cy, cx
                    n += 1
                    if deg[cy, cx] != 2:
                        break
                    if used[cy, cx]:
                        break
                    used[cy, cx] = 1
                    fnd = False
                    for k in range(8):
                        ny, nx = cy + dy[k], cx + dx[k]
                        if not (0 <= ny < h and 0 <= nx < w) or not sk[ny, nx]:
                            continue
                        if ny == py and nx == px:
                            continue
                        if k >= 4 and (sk[cy, nx] or sk[ny, cx]):
                            continue
                        if ny == y and nx == x and phase == 1:
                            isc = True
                            break
                        if used[ny, nx] and deg[ny, nx] == 2:
                            continue
                        py, px, cy, cx = cy, cx, ny, nx
                        fnd = True
                        break
                    if isc or not fnd:
                        break
                if phase == 1:
                    used[y, x] = 1
                if n - s >= 2:
                    off.append(n)
                    closed.append(isc)
                else:
                    n = s
                if phase == 1:
                    break
    return pts[:n], np.array(off), np.array(closed)


def _join(segs, closed, maxang=38):
    """link strokes that meet and carry on in the same direction"""
    ends = {}
    for i, s in enumerate(segs):
        if closed[i]:
            continue
        ends.setdefault((int(s[0][0]) >> 1, int(s[0][1]) >> 1), []).append((i, 0))
        ends.setdefault((int(s[-1][0]) >> 1, int(s[-1][1]) >> 1), []).append((i, 1))
    link = {}

    def out(i, e):
        s = segs[i]
        k = min(9, len(s) - 1)
        v = (s[0] - s[k]) if e == 0 else (s[-1] - s[-1 - k])
        return v / (np.linalg.norm(v) + 1e-6)

    cm = -math.cos(math.radians(maxang))
    for c, L in ends.items():
        if len(L) < 2 or len(L) > 8:
            continue
        cand = []
        D = [out(i, e) for i, e in L]
        for a in range(len(L)):
            for b in range(a + 1, len(L)):
                if L[a][0] == L[b][0]:
                    continue
                d = float(D[a] @ D[b])
                if d < cm:
                    cand.append((d, a, b))
        took = set()
        for d, a, b in sorted(cand):
            if a in took or b in took:
                continue
            took |= {a, b}
            link[L[a]] = L[b]
            link[L[b]] = L[a]
    seen, res = set(), []
    for i in range(len(segs)):
        if i in seen:
            continue
        if closed[i]:
            res.append((segs[i], True))
            seen.add(i)
            continue
        # walk to one end
        cur, e = i, 0
        guard = 0
        loop = False
        while (cur, e) in link and guard < 500:
            nx, ne = link[(cur, e)]
            cur, e = nx, 1 - ne
            guard += 1
            if cur == i:
                loop = True
                break
        chain = []
        c2, e2 = cur, e
        guard = 0
        while guard < 500:
            if c2 in seen:
                break
            seen.add(c2)
            s = segs[c2]
            chain.append(s if e2 == 0 else s[::-1])
            o = (c2, 1 - e2)
            if o not in link:
                break
            nx, ne = link[o]
            c2, e2 = nx, ne
            guard += 1
        if chain:
            res.append((np.concatenate([chain[0]] + [c[1:] for c in chain[1:]]), loop and len(chain) > 1))
    return res


@njit(cache=True, fastmath=True)
def _raster(A, S, W, a0, grain, seed):
    """A alpha image; S (N,4) segments y0 x0 y1 x1; W (N,2) widths"""
    h, w = A.shape
    for i in range(S.shape[0]):
        y0, x0, y1, x1 = S[i]
        r = max(W[i, 0], W[i, 1]) * 0.5 + 1.2
        ya, yb = int(max(0, min(y0, y1) - r)), int(min(h - 1, max(y0, y1) + r + 1))
        xa, xb = int(max(0, min(x0, x1) - r)), int(min(w - 1, max(x0, x1) + r + 1))
        dy, dx = y1 - y0, x1 - x0
        L2 = dy * dy + dx * dx + 1e-6
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                t = ((y - y0) * dy + (x - x0) * dx) / L2
                t = 0.0 if t < 0 else (1.0 if t > 1 else t)
                ex, ey = x - x0 - t * dx, y - y0 - t * dy
                rr = (W[i, 0] * (1 - t) + W[i, 1] * t) * 0.5
                if grain > 0:
                    rr += grain * (_vn(x * 0.33, y * 0.33, 0.0, seed) - 0.5)
                v = (rr + 0.5 - math.sqrt(ex * ex + ey * ey)) * min(1.0, a0[i])
                if v > A[y, x]:
                    A[y, x] = min(1.0, v)


@njit(cache=True, fastmath=True)
def n1(s, seed):
    """smooth 1-D noise -1..1"""
    o = np.empty(len(s))
    y = seed * 7.13 % 1000
    for i in range(len(s)):
        o[i] = ((0.5 * _vn(s[i], y, 0.0, 77) + 0.25 * _vn(s[i] * 2.03 + 17.3, y * 2.03 - 9.1, 4.7, 78)) / 0.75 - 0.5) * 2.6
    return o


def ink(E, d, scale, weight=1.0, boil=0, light2d=(0.6, -0.8), minlen=7, wob=0.45, shade=None):
    """E edge weights -> dict of alpha layers. scale: pass pixels per final pixel."""
    sk = skeletonize(E > 0)
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return np.zeros(E.shape, np.float32), np.zeros(E.shape, np.float32)
    pts, off, clo = _trace(sk, len(ys) * 3 + 1000)
    segs = [pts[off[i] : off[i + 1]].astype(np.float64) for i in range(len(off) - 1)]
    st = _join(segs, clo)
    h, w = E.shape
    Ew = cv2.dilate(E, np.ones((3, 3), np.uint8))
    AI = np.zeros(E.shape, np.float32)
    AG = np.zeros(E.shape, np.float32)
    fol = leafy(d["cls"])
    folD = cv2.dilate(fol.astype(np.uint8), np.ones((3, 3), np.uint8))
    SI, WI, OI, SG, WG, OG = [], [], [], [], [], []
    rng = np.random.default_rng(1234 + boil)
    for q, (p, cl) in enumerate(st):
        # length along the line, even resampling
        dl = np.hypot(*np.diff(p, axis=0).T)
        L = dl.sum()
        if L < minlen * scale and not cl:
            continue
        if L < 4 * scale:
            continue
        s = np.concatenate([[0], np.cumsum(dl)])
        step = 1.6 * scale
        m = max(4, int(L / step))
        t = np.linspace(0, L, m)
        P = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
        # iron out the pixel staircase, ends stay put
        sg = 2.1 if L > 30 * scale else 1.2
        k = int(3 * sg)
        g = np.exp(-0.5 * (np.arange(-k, k + 1) / sg) ** 2)
        g /= g.sum()
        if cl:
            Q = np.concatenate([P[-k - 1 : -1], P, P[1 : k + 1]]) if m > k + 2 else np.pad(P, ((k, k), (0, 0)), "wrap")
        else:
            Q = np.concatenate([2 * P[0] - P[min(k, m - 1) : 0 : -1], P, 2 * P[-1] - P[-2 : -k - 2 : -1]]) if m > k + 1 else None
        if Q is not None and len(Q) == m + 2 * k:
            P = np.stack([np.convolve(Q[:, 0], g, "valid"), np.convolve(Q[:, 1], g, "valid")], 1)
        iy = np.clip(P[:, 0].astype(int), 0, h - 1)
        ix = np.clip(P[:, 1].astype(int), 0, w - 1)
        e = Ew[iy, ix]
        e = np.convolve(np.pad(e, 4, "edge"), np.ones(9) / 9, "valid")
        green = folD[iy, ix].mean() > 0.5
        sd = int(P[0, 0] * 3 + P[0, 1] * 7) % 997
        tg = np.gradient(P, axis=0)
        tg /= np.hypot(*tg.T)[:, None] + 1e-6
        nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
        # pressure: slow swell + faster tremor, thinner toward the light
        base = (0.55 + 2.15 * np.clip(e, 0, 1) ** 1.6) * weight
        pr = 0.92 + 0.26 * n1(t / (95 * scale), sd) + 0.10 * n1(t / (22 * scale), sd + 5)
        if shade is not None:
            pr *= 0.84 + 0.34 * shade[iy, ix]
        if not cl:
            r = min(26 * scale, L * 0.42)
            a = np.clip(t / r, 0, 1)
            b = np.clip((L - t) / r, 0, 1)
            pr *= (0.28 + 0.72 * np.sin(a * np.pi / 2)) * (0.28 + 0.72 * np.sin(b * np.pi / 2))
        W_ = np.maximum(base * pr, 0.5) * scale
        P = (
            P
            + nr
            * (wob * scale * n1(t / (60 * scale), sd + 11 + boil * 13) + 0.18 * scale * n1(t / (15 * scale), sd + 3 + boil * 7))[:, None]
        )
        op = np.full(m, 1.0)
        S = np.concatenate([P[:-1], P[1:]], 1)
        Wd = np.stack([W_[:-1], W_[1:]], 1)
        if green:
            SG.append(S)
            WG.append(Wd)
            OG.append(op[:-1])
        else:
            SI.append(S)
            WI.append(Wd)
            OI.append(op[:-1])
    if SI:
        _raster(AI, np.concatenate(SI), np.concatenate(WI), np.concatenate(OI), 0.55 * scale, 3 + boil)
    if SG:
        _raster(AG, np.concatenate(SG), np.concatenate(WG) * 0.8, np.concatenate(OG), 0.7 * scale, 5 + boil)
    return AI, AG


# marks painted on a model ------------------------------------------------------------------
@njit(cache=True, parallel=True)
def _pen(x, z, P, W, out):
    for i in prange(len(x)):
        m = 9e9
        for j in range(len(P) - 1):
            a, b = P[j + 1, 0] - P[j, 0], P[j + 1, 1] - P[j, 1]
            u, v = x[i] - P[j, 0], z[i] - P[j, 1]
            t = min(max((u * a + v * b) / (a * a + b * b + 1e-12), 0.0), 1.0)
            m = min(m, math.sqrt((u - t * a) ** 2 + (v - t * b) ** 2) - (W[j] + (W[j + 1] - W[j]) * t) * 0.5)
        out[i] = m


def pen(x, z, P, W):
    """signed distance to a line through the points P whose width changes along W: negative inside. For M.brush: mouths, seams, emblems, writing"""
    x, z = (np.ascontiguousarray(q, float) for q in np.broadcast_arrays(x, z))
    out = np.empty(x.size)
    _pen(x.ravel(), z.ravel(), np.asarray(P, float), np.broadcast_to(np.asarray(W, float), (len(P),)).copy(), out)
    return out.reshape(x.shape)


def dab(C, d, px, col, lum=1.0, op=1.0):
    """paint colour col where the signed distance d is negative, with one pixel of soft edge"""
    a = np.clip(0.5 - d / px, 0, 1)[:, None] * op
    return C * (1 - a) + np.float32(col) * lum * a


# fill ------------------------------------------------------------------------------------
def nblur(m, v, s):
    """blur inside the valid area only"""
    k = (0, 0)
    a = cv2.GaussianBlur(m * v, k, s)
    b = cv2.GaussianBlur(v, k, s)
    return a / np.maximum(b, 1e-4)


def calm(m, v, a):
    """a mask without its small islands, light or dark: a painter would not stop for them. Those at the edge of the figure stay. v: the figure, a: smallest area that counts"""
    out = m.copy()
    for on in (m & v, ~m & v):
        n, lab, st, _ = cv2.connectedComponentsWithStats(on.astype(np.uint8), connectivity=4)
        for i in np.flatnonzero(st[1:, 4] < a) + 1:
            x, y, w, h = st[i, :4]
            q = np.s_[max(y - 1, 0) : y + h + 1, max(x - 1, 0) : x + w + 1]
            isle = lab[q] == i
            ring = (cv2.dilate(isle.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~isle
            if v[q][ring].mean() > 0.7:
                out[q] ^= isle
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _weather(cls, kind, oid, op, up, ed, out, amt, moss, old=0.0):
    """wear from noise fixed to the object: chips and rust gather at rims and seams, runs hang below them, moss film sits where rain used to stand.
    Without the pull of seams and sky it would look like camouflage"""
    h, w = cls.shape
    for y in prange(h):
        for x in range(w):
            c = kind[cls[y, x]]
            if c != 1 and c != 2:
                continue
            o = oid[y, x]
            X, Y, Z = op[y, x, 0] + o * 3.17, op[y, x, 1] - o * 1.73, op[y, x, 2] + o * 0.91
            e1, e2 = math.exp(-ed[y, x] / 0.07), math.exp(-ed[y, x] / 0.34)
            r = 0
            if c == 1:
                a = (
                    _vn(X * 1.3, Y * 1.3, Z * 1.3, 11) * 0.42
                    + _vn(X * 3.1, Y * 3.1, Z * 3.1, 12) * 0.30
                    + _vn(X * 7.3, Y * 7.3, Z * 7.3, 13) * 0.19
                    + _vn(X * 15.0, Y * 15.0, Z * 15.0, 14) * 0.09
                )
                lim = 0.775 - old - 0.20 * e1 * amt - 0.045 * e2
                run = _vn(X * 6.2, Y * 6.2, Z * 0.42, 21) * 0.60 + _vn(X * 14.5, Y * 14.5, Z * 1.1, 22) * 0.40
                big = _vn(X * 0.75, Y * 0.75, Z * 0.75, 23)
                if a > lim:
                    r = CHIP if a < lim + 0.030 else RUST
                elif run > 0.80 - old * 0.7 - 0.16 * e2 * amt - 0.10 * (big - 0.5):
                    r = RUSTL
                elif _vn(X * 0.62, Y * 0.62, Z * 0.62, 31) * 0.72 + _vn(X * 2.6, Y * 2.6, Z * 2.6, 32) * 0.28 > 0.585:
                    r = PAINT2
                elif _vn(X * 1.0, Y * 1.0, Z * 0.45, 41) * 0.6 + _vn(X * 3.9, Y * 3.9, Z * 1.5, 42) * 0.4 > 0.70 - 0.08 * e2:
                    r = GRIME
            elif _vn(X * 1.9, Y * 1.9, Z * 1.9, 51) * 0.6 + _vn(X * 6.1, Y * 6.1, Z * 6.1, 52) * 0.4 > 0.70 - 0.07 * e1 * amt:
                r = RUST
            if moss > 0:
                g = (
                    _vn(X * 1.2, Y * 1.2, Z * 1.2, 61) * 0.5
                    + _vn(X * 3.7, Y * 3.7, Z * 3.7, 62) * 0.3
                    + _vn(X * 11.0, Y * 11.0, Z * 11.0, 63) * 0.2
                )
                if g + 0.42 * (up[y, x] - 0.5) + 0.05 * e1 > 0.74 - 0.16 * moss:
                    r = MOSSF
            out[y, x] = r


def tidy(cc, ids, s):
    """round off every colour patch the way a loaded brush would"""
    pres = [k for k in ids if (cc == k).any()]
    if not pres:
        return cc, np.zeros(cc.shape, bool)
    best = np.full(cc.shape, -1.0, np.float32)
    out = cc.copy()
    rest = cv2.GaussianBlur((~np.isin(cc, pres) & (cc > 0)).astype(np.float32), (0, 0), s) * 0.6
    for k in pres:
        b = cv2.GaussianBlur((cc == k).astype(np.float32), (0, 0), s)
        m = b > best
        best[m] = b[m]
        out[m] = k
    return out, best > rest


def _bark(C, d, cls, sn, scale):
    """old bark: ridges and crevices inked along the grain, pale worn ridges, moss on the upper side"""
    m = (cls == BARK) & (d["ed"] > 15)
    if m.sum() < 400:
        return
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    B = m[y0:y1, x0:x1]
    s, g, o = d["ed"][y0:y1, x0:x1], d["up"][y0:y1, x0:x1], d["oid"][y0:y1, x0:x1].astype(np.float64)
    e = np.abs(np.diff(g, axis=1, prepend=0))[B]
    px = float(np.median(e)) + 1e-6  # girth per pixel: too far away, no lines
    P = np.stack([g[B], s[B], o[B] * 1.3], 1).astype(np.float64)
    wv = (fbm(P * [1.4, 1.4, 1], 1.0, 2, 41) - 0.5)[:, None] * [0.16, 0, 0]

    def F(ks, oc, sd):
        f = np.full(B.shape, 0.5, np.float32)
        f[B] = fbm((P + wv) * ks, 1.0, oc, sd)
        return f

    n2 = F([5.0, 0.75, 1], 2, 43)
    up = sn[y0:y1, x0:x1, 2]
    c = C[y0:y1, x0:x1]
    soft = lambda q: cv2.GaussianBlur(q.astype(np.float32), (0, 0), 1.1 * scale) > 0.5
    if px < 0.02:
        c[soft((n2 > 0.60) & B) & B] *= np.float32([1.22, 1.20, 1.16])
        c[soft((n2 < 0.385) & B) & B] *= np.float32([0.74, 0.75, 0.80])
    n3 = F([1.9, 1.5, 1], 3, 47)
    c[soft((n3 + 0.20 * up > 0.63) & B) & B] = np.float32([112, 136, 70])
    if px < 0.012:
        l = np.zeros(B.shape, np.float32)
        for ks, sd, w in (([7.5, 0.62, 1], 44, 1.0), ([15.0, 1.5, 1], 45, 0.62)):
            n = F(ks, 2, sd)
            gy, gx = np.gradient(cv2.GaussianBlur(n, (0, 0), 0.8 * scale))
            q = np.abs(n - 0.5) / np.maximum(np.hypot(gx, gy), 1e-5)
            pr = np.clip((F([2.6, 1.7, 1], 2, sd + 5) - 0.40) * 5, 0, 1.25)
            l = np.maximum(l, np.clip(w * 1.5 * scale * pr - q + 0.5, 0, 1) * (pr > 0.12))
        l = l * cv2.erode(B.astype(np.uint8), np.ones((3, 3), np.uint8))
        c[...] = c * (1 - 0.74 * l[..., None]) + np.float32([44, 36, 36]) * 0.74 * l[..., None]


def gloss(d, which, sun):
    """what polished and clear things mirror -> g: -1 at the edge of the form away from the light, 0 in its middle, 1 at the edge towards it, measured across the form whichever way it runs, so that
    bands of g follow a wall, a neck, a handle; inner: not at its rim; pane: what is flat, there g runs over it on the slant; facing: 1 where it looks at us"""
    R, v = d["eye"], which.astype(np.float32)
    n = d["n"] / np.maximum(np.linalg.norm(d["n"], axis=-1, keepdims=True), 1e-6)
    to = np.float32([-1 if R[0] @ -np.asarray(sun, float) <= 0 else 1, 1]) * 0.7071  # the light in the picture, always from above
    N = np.stack([n @ np.float32(R[0]), n @ np.float32(R[1])], -1)
    g, inner, pane = np.zeros(v.shape, np.float32), np.zeros(v.shape, bool), np.zeros(v.shape, bool)
    for i in np.unique(d["oid"][which]):
        o = which & (d["oid"] == i)
        ys, xs = np.nonzero(o)
        q = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        o, M = o[q], N[q]
        inner[q] |= o & (d["ed"][q] > 0.07 * np.ptp(d["op"][q][o], 0).max())
        w, thick = cv2.erode(o.astype(np.float32), np.ones((3, 3), np.uint8)), o.sum() / max(o.shape)
        s, pot = max(0.30 * thick, 2.0), float(np.clip((thick / max(o.shape) - 0.30) / 0.25, 0, 1))  # a pot: across its own upright axis. A bent spout: across it, wherever it goes
        X, Y = np.gradient(M, axis=1), np.gradient(M, axis=0)
        k, full = max(1, int(s / 6)), o.shape[::-1]
        small = (max(full[0] // k, 2), max(full[1] // k, 2))
        xx, yy, xy = (cv2.resize(cv2.GaussianBlur(cv2.resize(np.float32(np.minimum((a * b).sum(-1), 4e-3) * w), small, interpolation=cv2.INTER_AREA), (0, 0), s / k), full) for a, b in ((X, X), (Y, Y), (X, Y)))
        t, c = 0.5 * np.arctan2(2 * xy, xx - yy), np.clip((np.hypot(xx - yy, 2 * xy) / np.maximum(xx + yy, 1e-9) - 0.12) / 0.33, 0, 1)
        e = np.stack([np.cos(t), -np.sin(t)], -1)  # across the form: where the normal turns fastest
        e *= np.where(e @ to + 0.2 * e[..., 1] < 0, -1, 1)[..., None]
        e = e * c[..., None] + to * (1 - c[..., None])
        a = [np.median(np.gradient(d["op"][q][..., 2], axis=i)[w > 0]) if (w > 0).any() else 0.0 for i in (0, 1)]
        a = np.float32([-a[0], -a[1]]) / max(np.hypot(*a), 1e-9)
        e = e * (1 - pot) + (a * (1 if a @ to >= 0 else -1) if a.any() else to) * pot
        h = (M * e).sum(-1) / np.maximum(np.linalg.norm(e, axis=-1), 1e-6)
        for k in np.unique(d["pid"][q][o]):
            m = o & (d["pid"][q] == k)
            level = m & (np.abs(M - np.median(M[m], 0)).max(-1) < 0.02)
            if level.sum() > 0.8 * m.sum():
                m = level
                y, x = np.nonzero(m)
                pane[q] |= m
                h[m] = (((x - x.min()) * (-1 if to[0] < 0 else 1) + 0.5 * (y - y.min())) / (np.ptp(x) + 0.5 * np.ptp(y) + 1)) % 1.0
        g[q][o] = h[o]
    return g, inner, pane, n @ np.float32(R[2])


def paint(d, scene, scale, boil=0):
    """flat colour. returns RGB 0..255 and alpha at pass resolution, plus masks"""
    NAMES.update((k, n) for n, k in geo.NAMES.items())
    cls, oid = d["cls"], d["oid"]
    h, w = cls.shape
    A = cls > 0
    v = A.astype(np.float32)
    kind = KIND[cls]
    fol = leafy(cls)
    L = np.asarray(scene["sun"], np.float32)
    L = -L / np.linalg.norm(L)
    sn = d["sn"]
    sn = sn / np.maximum(np.linalg.norm(sn, axis=-1, keepdims=True), 1e-6)
    ndl = sn @ L
    # the border of the shade wanders a little, as if painted by hand
    P = d["op"].reshape(-1, 3).astype(np.float64) + oid.reshape(-1, 1) * 1.37
    ii = np.flatnonzero(A.ravel())
    wv = np.zeros(h * w, np.float32)
    wv[ii] = fbm(P[ii] / scene.get("unit", 1.0), 1.7, 2, 5) - 0.5
    wv = wv.reshape(h, w)
    s = scene.get("soft", 3.2) * scale
    term = scene.get("term", 0.12)  # one number, or by what it is, the last word of the material's name: {"skin": -.5, "": -.1}
    if isinstance(term, dict):
        term = np.float32([term.get(NAMES.get(i, "").split(" ")[-1], term.get("", 0.12)) for i in range(geo.MATS)])[cls]
    key = ((ndl + wv * scene.get("wander", 0.22)) > term) & ((d["lit"] > 1e-4) | (scene.get("cast", 1.0) < 0.5))
    B, isle = A & ~fol, min((scene.get("isle", 8.0) * s) ** 2, 0.01 * v.sum())
    key = np.where(fol, key, calm(nblur(key.astype(np.float32), v, s) > 0.5, B, isle))
    deep = calm(nblur(((ndl + wv * 0.25) < scene.get("deep", -0.62)).astype(np.float32), v, s) > 0.5, B, isle)
    # colour patches: wear, and materials that lie on others. Borders come out round, as a loaded brush leaves them
    base = np.where(ON[cls] > 0, ON[cls], cls)
    wear = np.zeros(cls.shape, np.int32)
    if scene.get("wear", 1.0) > 0 and np.isin(kind, (1, 2)).any():
        _weather(
            cls.astype(np.int32),
            KIND,
            oid.astype(np.int32),
            d["op"] * np.float32(scene.get("wk", 1.0)),
            d["up"],
            d["ed"],
            wear,
            scene.get("wear", 1.0),
            scene.get("moss", 0.0),
            scene.get("old", 0.0),
        )
    cc = np.where(wear > 0, wear, cls)
    ids = [int(k) for k in np.unique(cc) if k >= RUST or ON[k] > 0]
    if ids:
        r = scene.get("clean", 0.95) * scale
        t, wins = tidy(cc, ids, r)
        worn = np.isin(cc, ids)
        cc = np.where(~fol & wins & (cv2.GaussianBlur(worn.astype(np.float32), (0, 0), r) > 0.5), t, np.where(worn, base, cc))
    C, worn = RGB[cc], cc >= RUST
    if worn.any():
        C[worn] = RGB[base[worn]] * WMUL[cc[worn]][:, None] + WADD[cc[worn]]
    flat = C.copy()
    if fol.any():  # leaves: three or four tones by form and luck
        r, lr = d["rnd"], scene.get("leafrnd", 0.75)
        f = np.clip(ndl * (0.55 + 0.5 * (0.75 - lr)) + (r - 0.5) * lr + 0.18, -1, 1)
        mass = fol & (np.abs(d["ed"] - 5) < 0.5)  # turf and the hearts of crowns: patches from noise
        if mass.any():
            q = P[mass.ravel()] / scene.get("unit", 1.0)
            f[mass] = np.clip(ndl[mass] * 0.55 - 0.12 + (fbm(q, 5.5, 2, 71) - 0.5) * 1.5 + (fbm(q, 1.6, 2, 72) - 0.5) * 1.2, -1, 1)
        tone = np.where(f > 0.62, 1.24, np.where(f > 0.22, 1.04, np.where(f > -0.18, 0.84, 0.66)))
        k = kind == 4
        C[k] *= np.stack([tone * (1 + 0.06 * (r - 0.5)), tone, tone * (1 - 0.10 * (r - 0.5))], -1)[k] * np.float32(
            scene.get("fol", (1, 1, 1))
        )
    _bark(C, d, cls, sn, scale)
    clear = None
    for k, which in ((8, kind == 8), (9, kind == 9)):  # glass; polished metal, glaze, lacquer: known by what they mirror, a window, the dark of the room behind us
        if not which.any():
            continue
        g, inner, pane, facing = gloss(d, which, scene["sun"])
        g = g + 0.10 * wv
        area = lambda m, r=1.2: nblur((m & which).astype(np.float32), which.astype(np.float32), r * scale) > 0.5
        band = lambda a, b: (g > a) & (g < b)
        shine = calm(area(np.where(pane, band(0.30, 0.42) | band(0.46, 0.49), inner & band(0.50, 0.68))), which, 5 * isle)
        if k == 9:
            C[area(np.where(pane, False, band(-0.72, -0.26)), 3) & which] *= 0.76
            C[area(np.where(pane, band(0.20, 0.56), band(0.30, 0.84)), 3) & which] *= 1.20
            C[shine & which] = C[shine & which] * 0.16 + np.float32([255, 250, 238]) * 0.84
            continue
        thin = scene.get("glass", 0.15)
        clear = np.where(which, thin, 1).astype(np.float32)
        clear[which & ~pane & area(facing < 0.40)] = min(2.2 * thin, 1)
        faint = area(~pane & inner & (band(0.76, 0.82) | band(-0.82, -0.72)))
        clear[which & faint], clear[which & shine] = 0.50, np.where(pane, 0.34, 0.84)[which & shine]
        C[which & (shine | faint)] = 255
    K, S, D = np.float32(scene["key"]), np.float32(scene["amb"]), np.float32(scene.get("dark", np.array(scene["amb"]) * 0.72))
    S = np.broadcast_to(S, C.shape)
    if "sky" in scene:
        q = -np.asarray(scene["skydir"], np.float32)
        q /= np.linalg.norm(q)
        up = nblur(((sn @ q + wv * 0.22) > scene.get("skyterm", 0.30)).astype(np.float32), v, s) > 0.5
        up = np.where(key, up, calm(up & ~key, B & ~key, 4 * isle))  # only broad patches
        S = np.where((up & ~deep)[..., None], np.float32(scene["sky"]), S)
    G, S_ = np.float32([0.3, 0.59, 0.11]), np.where(deep[..., None], D, S) * SHADE[base]
    S_ = S_ * np.minimum(1, 0.92 * (K @ G) / np.maximum(S_ @ G, 1e-3))[..., None]  # warm skin under a grey sky: its shade must not outshine its light
    lum = np.where(key[..., None], K, S_)
    ins = kind == 6
    if ins.any():
        lum = np.where(ins[..., None], np.where(key[..., None], S * 1.05, D), lum)
    glow = np.zeros((h, w), np.float32)
    for q in scene.get("lamps", ()):  # flat rings of lamplight with an uneven edge, only on what faces the lamp
        dv = np.float32(q["at"]) - d["wp"]
        r = np.linalg.norm(dv, axis=-1)
        on = A & ((sn * dv).sum(-1) > -0.12 * r)
        r = r * (1 + 0.7 * wv) / q["r"]
        for lim, col in zip((1.0, 0.62, 0.34), reversed(q.get("cols", FIRE))):
            m = nblur((on & (r < lim)).astype(np.float32), v, s) > 0.5
            col = np.float32(col) * q.get("power", 1.0)  # the brighter of the two lights wins whole: mixed by channel, fire on a blue night turns pink
            lum = np.where((m & (lum @ np.float32([0.3, 0.59, 0.11]) < col @ np.float32([0.3, 0.59, 0.11])))[..., None], col, lum)
    C = C * lum
    m = kind == 3
    if m.any():
        C[m & (ndl + wv * 0.15 > 0.93) & key] = np.float32([255, 240, 200]) * K
    m = kind == 7
    if m.any():
        g = scene.get("glow", 1.0)
        # one strength, or {"lamp": .4, "": 1}
        g = (
            np.full(cls.shape, g, np.float32)
            if np.isscalar(g)
            else np.float32([g.get(n, g.get("", 1.0)) for n in (NAMES.get(i, "") for i in range(geo.MATS))])[cls]
        )
        q = g[..., None]
        C = np.where(m[..., None], flat * (0.42 * lum) * (1 - q) + flat * q, C)
        glow = np.where(m, g, 0).astype(np.float32)
    for i, f in d.get("brush", {}).items():  # eyes, mouths, emblems
        m = (oid == i) & A
        if m.any():
            C[m] = f(d["op"][m], C[m], lum[m], d["z"][m] * d["px"], {**scene, "at": d.get("at")})
    return C, A.astype(np.float32), dict(key=key, deep=deep, ndl=ndl, cc=cc, fol=fol, glow=glow, flat=flat, clear=clear)


@njit(cache=True, parallel=True, fastmath=True)
def _rim(z, cls, fol, dx, dy, wpx, zt, seed, op):
    """a band of light along the edges that face (dx, dy), of uneven width"""
    h, w = z.shape
    R = np.zeros((h, w), np.float32)
    for y in prange(h):
        for x in range(w):
            if cls[y, x] == 0:
                continue
            k = wpx * (0.35 + 1.1 * _vn(op[y, x, 0] * 1.1, op[y, x, 1] * 1.1, op[y, x, 2] * 1.1, seed))
            if fol[cls[y, x]]:
                k *= 0.7
            xx, yy = int(x + dx * k), int(y + dy * k)
            if xx < 0 or yy < 0 or xx >= w or yy >= h:
                continue
            if cls[yy, xx] == 0 or z[yy, xx] > z[y, x] * (1 + zt):
                R[y, x] = 1
    return R


HANDS = dict(
    water=dict(wet=1.0, pale=0.07, mild=0.45, sat=1.1, weight=0.62, wob=1.1, soft=5.0),
    wash=dict(wet=1.1, pale=0.20, mild=0.30, sat=0.55, weight=1.5, wob=1.7, soft=6.0, line=(30, 28, 32)),
    flat=dict(weight=0.42, soft=6.0, isle=12.0),
)


def hand(kind, light, **more):
    """the light for figures that are not anime cels, to go with paintings of the same kind: water, a picture book in watercolour; wash, brush and ink, little colour; flat, a poster without lines.
    SUN = hand("water", lit("hill", (.55, .45, -.62))). Single things can be changed: hand("wash", LIGHT["noon"], sat=.6)
     wet   0..1 the pigment runs to the borders and dries unevenly    pale  how much paper shines through    sat  how much colour is left
     mild  how much the shade comes near the light    line  one colour for all the lines"""
    H = {**HANDS[kind], **more}
    m, k = H.pop("mild", 0.0), np.float32(light["key"])
    q = {n: tuple(map(float, np.float32(light[n]) * (1 - m) + k * m)) for n in ("amb", "dark", "sky") if n in light}
    line = lambda n, c: tuple(float(v) for v in np.float32(light.get(n, c)) * 0.45 + np.float32(c) * 0.55)
    if kind == "water":
        q.update(ink=line("ink", (120, 92, 82)), inklit=line("inklit", (160, 122, 100)))
    return {**light, **q, "rim": None, **H}


def _wash(C, A, d, zone, scale, k, paper=(250, 245, 234)):
    """watercolour instead of cel paint: in every patch the pigment has run to the border and lies there darker, a wet spot dried with a thin rim, here and there the paper comes through.
    The spots are as large on the picture whatever is drawn, and go along with the part of the figure they are on; where a face is drawn they are faint, or it looks dirty"""
    h, w = A.shape
    b = np.zeros((h, w), np.uint8)
    b[:, 1:] |= zone[:, 1:] != zone[:, :-1]
    b[1:] |= zone[1:] != zone[:-1]
    ii = np.flatnonzero((d["cls"] > 0).ravel())
    far = cv2.distanceTransform(1 - b, cv2.DIST_L2, 3).ravel()[ii] / scale
    o = d["oid"].ravel()[ii].astype(np.int64)
    n = np.maximum(np.bincount(o), 1)
    P = d["op"].reshape(-1, 3)[ii].astype(np.float64)
    pix = np.bincount(o, d["z"].ravel()[ii]) / n * d["px"] * scale  # how large one pixel of the picture is there
    mid = np.stack([np.bincount(o, P[:, i]) / n for i in range(3)], 1)
    P = (P - mid[o]) / (110 * pix[o])[:, None] + ((zone.ravel()[ii] % 97) * 0.37 + o * 1.7)[:, None]
    u, v, g = fbm(P, 0.9, 2, 91), fbm(P, 1.5, 3, 92), fbm(P, 34.0, 2, 93)
    C = C.copy()
    c = C.reshape(-1, 3)
    lum = c[ii] @ np.float32([0.3, 0.59, 0.11]) / 255
    k = np.where(np.isin(o, list(d.get("brush", {}))), 0.3 * k, k).astype(np.float32)
    pool = np.exp(-far / 2.6)
    wet = np.clip((v - 0.55) / 0.035, 0, 1)
    rim = np.exp(-(((v - 0.55) / 0.010) ** 2))
    f = 1 - k * (0.26 * pool + 0.45 * (u - 0.5) + 0.06 * rim + 0.16 * (g - 0.5))
    thin = k * (0.22 * wet + 0.5 * np.clip(0.5 - u, 0, 0.3)) * (1 - pool) * (0.30 + 0.70 * lum)
    c[ii] = (c[ii] * f[:, None]) * (1 - thin[:, None]) + np.float32(paper) * thin[:, None]
    return C


def crumbs(d, scale):
    """takes out what peeps past a silhouette as a few loose pixels, the tip of a lock behind a cheek: it would flicker beside the figure. Small things that stand alone, and the dashes of a thin string, stay"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((d["cls"] > 0).astype(np.uint8), connectivity=8)
    m = int(6 * scale)
    for i in np.flatnonzero(st[1:, 4] < 10 * scale * scale) + 1:
        x, y, w, h = st[i, :4]
        q = np.s_[max(y - m, 0) : y + h + m, max(x - m, 0) : x + w + m]
        f = lab[q] == i
        o = d["oid"][q][f][0]
        if not ((d["oid"][q] == o) & (d["cls"][q] > 0) & ~f).any() and ((d["oid"] == o) & (d["cls"] > 0)).sum() > 60 * st[i, 4]:
            d["cls"][q][f] = 0


def dirt(E, scale):
    """takes out the short line that hangs free inside a form, where a fold is just deep enough at one spot. A chin is drawn or it is not: two dashes on the throat are dirt"""
    n, lab, st, _ = cv2.connectedComponentsWithStats((E > 0).astype(np.uint8), connectivity=8)
    short = np.hypot(st[:, 2], st[:, 3]) < 16 * scale
    short[0] = False
    short[lab[(E > 0) & (np.abs(E - 0.85) > 0.01) & (np.abs(E - 0.45) > 0.01)]] = False  # a border is a border, however short
    E[short[lab]] = 0


def cel(d, scene, scale, boil=0):
    """the finished drawing: RGB 0..255, alpha, extras, all at pass resolution. scale: pass pixels per picture pixel"""
    crumbs(d, scale)
    d["pid"] = d["pid"].astype(np.float32)
    for i, f in d.get("skin", {}).items():
        m = d["oid"] == i
        if m.any():
            d["cls"][m], d["pid"][m] = f(d["op"][m].astype(np.float64), d["cls"][m], d["pid"][m])
    fol = np.isin(KIND, (4, 5))
    cls = d["cls"].astype(np.int32)
    one, first = d["oid"].astype(np.int32), {}
    for i, k in d.get("flesh", {}).items():
        one[d["oid"] == i] = first.setdefault(k, i)
    E = _edges(
        d["z"],
        d["n"],
        cls,
        d["pid"],
        one,
        fol,
        SMOOTH,
        scene.get("zthr", 0.0045),
        scene.get("crease", 0.74),
        scene.get("leafink", 1.0),
    )
    dirt(E, scale)
    C, A, x = paint(d, scene, scale, boil)
    if scene.get("rim") is not None:
        dx, dy, wpx = scene["rimdir"]
        R = nblur(_rim(d["z"], cls, fol, dx, dy, wpx * scale, 0.012, 17, d["op"].astype(np.float32)), A, 0.9 * scale) > 0.5
        if not scene.get("leafrim", True):
            R &= ~x["fol"]
        R &= ~NORIM[cls]
        C = np.where(R[..., None], np.minimum(C * 0.35 + np.float32(scene["rim"]) * (0.35 + 0.65 * (x["flat"] / 235.0)), 255), C)
        x["rim"] = R
        if x["clear"] is not None:
            x["clear"] = np.where(R, np.maximum(x["clear"], 0.62), x["clear"])
    if scene.get("sat", 1) != 1:
        C = (C * scene["sat"] + (C @ np.float32([0.3, 0.59, 0.11]))[..., None] * (1 - scene["sat"])).clip(0)
        C = C / np.maximum(C.max(-1, keepdims=True) / 252, 1)  # cut off at the top, a peach skin would turn yellow
    if scene.get("pale", 0) > 0:
        C = C + (np.float32([250, 245, 234]) * np.float32(scene["key"]).clip(0, 1) - C) * scene["pale"]
    if scene.get("wet", 0) > 0:
        C = _wash(C, A, d, x["cc"] * 4 + x["key"] * 2 + x["deep"] + 4000 * d["pid"].astype(np.int64), scale, scene["wet"])
    sh = cv2.GaussianBlur(1 - x["key"].astype(np.float32), (0, 0), 3 * scale)
    w = scene.get("weight", 1.0)
    I, G = ink(E, d, scale, w, boil, wob=scene.get("wob", 0.45), shade=sh) if w > 0 else (np.zeros(cls.shape, np.float32),) * 2
    ic, il, gc = (np.float32(scene.get(k, q)) for k, q in (("ink", (44, 32, 32)), ("inklit", (92, 58, 44)), ("inkgreen", (40, 58, 36))))
    line = ic * sh[..., None] + il * (1 - sh[..., None])
    own = INKS[cls]
    m = own[..., 0] >= 0
    if "line" in scene:
        line = np.broadcast_to(np.float32(scene["line"]), C.shape)
    elif m.any():  # skin and pale cloth are outlined in their own darker colour
        a = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.6 * scale)
        b = cv2.GaussianBlur(np.where(m[..., None], own, 0), (0, 0), 1.6 * scale) / np.maximum(a, 1e-3)[..., None]
        k = np.clip(a / np.maximum(cv2.GaussianBlur((cls > 0).astype(np.float32), (0, 0), 1.6 * scale), 1e-3) * 2 - 0.6, 0, 1)[..., None]
        line = line * (1 - k) + (b * (0.55 + 0.45 * (1 - sh[..., None]))) * k
    C = C * (1 - I[..., None]) + line * I[..., None]
    C = C * (1 - 0.85 * G[..., None]) + gc * 0.85 * G[..., None]
    A = np.maximum(A if x["clear"] is None else A * x["clear"], np.maximum(I, G * 0.85))
    x["ink"] = I
    return C, A, x


def down(C, A, size):
    """premultiplied area downsample to (w, h)"""
    P = cv2.resize(C * A[..., None], size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(A, size, interpolation=cv2.INTER_AREA)
    return P / np.maximum(a[..., None], 1e-4), a
