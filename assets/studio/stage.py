"""The set: characters, plants, whatever hangs or falls, a camera. Draws one cel at a time.

    st = Stage(snail(), plants=meadow(...)); st.camera((0, -4, 1), (0, 0, .8), 50)
    for f in range(-30, n):                                   # from before the cut, so that cloth and hair are already moving
        st.pose(pose_at(f)); st.step(1 / 24, wind(f / 24))
        if f >= 0 and f % 2 == 0: hand.draw(st, "snail", f // 2, scene)

Physics runs at 24 fps on every frame, drawings are exposed on twos: weight and overlap stay true however few drawings there are."""

import numpy as np, hashlib, math, cv2, os
from numba import njit
import passes, cel
from fingerprint import engine, inside
from geo import *
from geo import _vn
from comp import W as FW, H as FH
from plants import rock


@njit(cache=True, fastmath=True)
def _relax(P, I, L, K, w, it, A, B, R):
    """strings back to their length, points out of the bodies. w: 0 pinned, 1 free"""
    for _ in range(it):
        for q in range(len(I)):
            i, j = I[q]
            dx, dy, dz = P[j, 0] - P[i, 0], P[j, 1] - P[i, 1], P[j, 2] - P[i, 2]
            l = math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9
            s = w[i] + w[j]
            if s == 0:
                continue
            e = (l - L[q]) / l / s * K[q]
            a, b = e * w[i], e * w[j]
            P[i, 0] += dx * a
            P[i, 1] += dy * a
            P[i, 2] += dz * a
            P[j, 0] -= dx * b
            P[j, 1] -= dy * b
            P[j, 2] -= dz * b
        for c in range(len(A)):
            ux, uy, uz = B[c, 0] - A[c, 0], B[c, 1] - A[c, 1], B[c, 2] - A[c, 2]
            uu = ux * ux + uy * uy + uz * uz + 1e-12
            for i in range(len(P)):
                if w[i] == 0:
                    continue
                px, py, pz = P[i, 0] - A[c, 0], P[i, 1] - A[c, 1], P[i, 2] - A[c, 2]
                t = min(1.0, max(0.0, (px * ux + py * uy + pz * uz) / uu))
                px -= t * ux
                py -= t * uy
                pz -= t * uz
                l = math.sqrt(px * px + py * py + pz * pz) + 1e-9
                if l < R[c]:
                    k = (R[c] - l) / l
                    P[i, 0] += px * k
                    P[i, 1] += py * k
                    P[i, 2] += pz * k


class Hang:
    """points on strings that hang from a joint: a chain (n, 3) for hair, tails, vines, ribbons, or a grid (rows, columns, 3) for cloth.
    P in joint space, or a function of the pose that returns it (a tail that wraps round the sleeper). pin: how many nodes or rows are sewn on. stiff: 0 limp .. 1 rigid, fades to zero at the free end.
    air: how much the wind takes it. fall: its weight, 0 for feelers that stand up. skin(points) -> M. hits: [(joint, a, b, radius)] bodies it may not pass through.
    While animating, h = st.hanging("sheet"); h.cut = True lets it fly, h.wind = (..) gives it a wind of its own, h.short = .3 draws a feeler in"""

    def __init__(s, name, pup, joint, P, skin, pin=1, wrap=False, stiff=0.0, air=2.0, hits=(), loose=0.92, fall=1.0):
        s.form = P if callable(P) else None
        P = P({}) if callable(P) else P
        P = np.asarray(P[0] if isinstance(P, tuple) else P, float)
        s.name, s.pup, s.joint, s.skin, s.air, s.hits, s.shape, s.loose, s.fall, s.cut = (
            name,
            pup,
            joint,
            skin,
            air,
            hits,
            P.shape,
            loose,
            fall,
            False,
        )
        n = P.shape[0]
        c = 1 if P.ndim == 2 else P.shape[1]
        id_ = np.arange(n * c).reshape(n, c)
        E, K = [], []

        def link(a, b, k):
            E.append(np.stack([a.ravel(), b.ravel()], 1))
            K.append(np.full(a.size, k))

        link(id_[:-1], id_[1:], 1.0)
        link(id_[:-2], id_[2:], 0.25)
        if c > 1:
            r = np.roll(id_, -1, 1) if wrap else id_[:, 1:]
            a = id_ if wrap else id_[:, :-1]
            link(a, r, 0.9)
            link(a[:-1], r[1:], 0.3)
            link(r[:-1], a[1:], 0.3)
            if c > 3:
                r2 = np.roll(id_, -2, 1) if wrap else id_[:, 2:]
                link(id_ if wrap else id_[:, :-2], r2, 0.15)
        s.X = P.reshape(-1, 3)
        s.I = np.concatenate(E).astype(np.int32)
        s.K = np.concatenate(K)
        s.L = np.linalg.norm(s.X[s.I[:, 0]] - s.X[s.I[:, 1]], axis=1)
        u = np.repeat(np.arange(n), c) / max(n - 1, 1)
        s.w = (np.repeat(np.arange(n), c) >= pin).astype(float)
        s.st = stiff * np.clip(1 - u, 0, 1) ** 1.5
        s.u = u
        s.P = s.Q = None
        s.grid = c > 1
        s.wrap = wrap
        s.o = s.wind = s.W = None
        s.short = 1.0

    def step(s, W, h, g, wind, t, sub, unit_):
        if s.form:
            X = s.form(s.pup.now or {})  # the points, or the points and how stiff each of them is in this pose
            X, s.st = X if isinstance(X, tuple) else (X, s.st)
            s.X = np.asarray(X, float).reshape(-1, 3)
        X = (s.X[0] + (s.X - s.X[0]) * s.short) @ W[:3, :3].T + W[:3, 3]
        size = np.linalg.norm(W[:3, 0])  # of a puppet whose joints are drawn larger or smaller
        if s.P is None:
            s.P, s.Q = X.copy(), X.copy()
        v = (s.P - s.Q) * (1 - (1 - s.loose) * h * 24)
        a = np.tile([0, 0, -g * s.fall], (len(X), 1))
        q = s.P / unit_
        gust = np.array(
            [0.45 + 1.1 * _vn(p[0] * 2.3 - t * 3.1, p[1] * 2.3 + 7, p[2] * 2.3 - t * 1.3, 5) for p in q[:: max(1, len(q) // 40)]]
        )
        gust = np.interp(np.arange(len(q)), np.arange(len(gust)) * max(1, len(q) // 40), gust)[:, None]
        f = np.asarray(wind, float) * gust - v / h
        if s.grid:
            G = s.P.reshape(s.shape)
            n = unit(
                np.cross((np.roll(G, -1, 1) - np.roll(G, 1, 1)) if s.wrap else np.gradient(G, axis=1), np.gradient(G, axis=0))
            ).reshape(-1, 3)
            f = n * (f * n).sum(1, keepdims=True) * 0.85 + f * 0.15
        P = s.P + v + (a + f * s.air) * h * h
        if not s.cut:
            P += (X - P) * (1 - (1 - np.clip(s.st, 0, 0.98)) ** (h * 24 * 2))[:, None]
            P[s.w == 0] = X[s.w == 0]
        A, B, R = (
            np.array([(M_ @ np.append(q, 1))[:3] for M_, q in ((s.pup.W[j], p) for j, p, _, _ in s.hits)]).reshape(-1, 3),
            np.array([(s.pup.W[j] @ np.append(q, 1))[:3] for j, _, q, _ in s.hits]).reshape(-1, 3),
            np.array([r * np.linalg.norm(s.pup.W[j][:3, 0]) for j, _, _, r in s.hits], float),
        )
        _relax(P, s.I, s.L * s.short * size, s.K, np.ones_like(s.w) if s.cut else s.w, 6, A, B, R)
        s.Q, s.P = s.P, P

    def mesh(s):
        return s.skin(s.P.reshape(s.shape))


class Body:
    """a free stiff lump: clods, clumps of moss, hats, letters"""

    def __init__(s, o, T0, v, w, c, g):
        s.o, s.T, s.v, s.w, s.c, s.live, s.g = o, T0.copy(), np.array(v, float), np.array(w, float), np.array(c, float), True, g

    def step(s, dt, floor):
        s.v[2] -= s.g * dt
        s.v *= 1 - 0.10 * dt
        c0 = s.c.copy()
        s.c = s.c + s.v * dt
        a = np.linalg.norm(s.w) * dt
        Rm = np.eye(3)
        if a > 1e-6:
            k = s.w / np.linalg.norm(s.w)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            Rm = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
        s.T[:3, :3] = Rm @ s.T[:3, :3]
        s.T[:3, 3] = s.c + Rm @ (s.T[:3, 3] - c0)
        s.live = s.live and s.c[2] > floor


class Stage:
    """cast: Puppets. plants: an M that sways. res: picture size, larger than the frame if the camera will travel over it. pct 150: drawn half as large again and
    reduced, which is what makes the lines clean. unit: metres per unit (falling speed). floor: where falling things stop being drawn"""

    def __init__(s, *cast, plants=None, res=(FW, FH), pct=150, unit=1.0, floor=-1e9, seed=5):
        passes.reset()
        s.res, s.pct, s.unit, s.g, s.floor, s.t, s.k = res, pct, unit, 9.8 / unit, floor, 0.0, 0
        s.cast, s.rigid, s.live, s.hangs, s.free, s.loose, s.rng = {}, [], [], [], [], {}, np.random.default_rng(seed)
        s.flo = None
        for p in cast:
            s.enter(p)
        if plants is not None:
            s.flo = s.add("plants", plants)
            s.fV = plants.arr()[0]

    def add(s, name, m, W=np.eye(4)):
        """anything that is not a character: rocks, carts, houses. Move it with passes.place(o, matrix)"""
        s.k += 1
        o = passes.add(name, m, s.k)
        passes.place(o, W)
        return o

    def enter(s, pup):
        s.cast[pup.name] = pup
        pup.W = None
        for n, j, m in pup.parts:
            s.rigid.append((s.add(f"{pup.name}.{n}", m), pup, j, n, m.arr()[0].mean(0)))
            s.rigid[-1][0].casts = n not in getattr(pup, "noshade", ())
        for n, f in pup.live.items():
            s.live.append([s.add(f"{pup.name}.{n}", M().add(np.eye(3), np.array([[0, 1, 2]]), DARK)), pup, f])
        for q in getattr(pup, "hangs", ()):
            s.hang(pup, **q)
        return pup

    def hang(s, pup, name, joint, P, skin, **k):
        h = Hang(name, pup, joint, P, skin, **k)
        h.o = s.add(f"{pup.name}.{name}", M().add(np.eye(3), np.array([[0, 1, 2]]), DARK))
        s.hangs.append(h)
        return h

    def obj(s, name):
        return next(o for o in passes.objects() if o.name == name or o.name.endswith("." + name))

    def hanging(s, name):
        return next(h for h in s.hangs if h.name == name)

    def show(s, *names, but=()):
        # layers apart: st.show("snail", but=["sheet"]), st.show("plants"), st.show() for all
        [
            setattr(o, "hidden", not (any(n in o.name for n in names) or not names) or any(n in o.name for n in but))
            for o in passes.objects()
        ]

    def camera(s, loc, look, lens=35, roll=0, shift=(0, 0), crop=None):
        s.cam = (loc, look, lens, roll, s.res, s.pct, shift)
        s.crop = crop
        passes.camera(*s.cam, crop)

    def aim(s, at, scale, lens=50, down=4, **k):
        """the camera set by the painting: the world's origin lies on its pixel `at`, and one unit there is `scale` pixels long, so what stands on
        pixel x stands at (x - at[0]) / scale. down: degrees the ground is looked down upon"""
        (W, H), d = s.res, s.res[0] * lens / 36 / scale
        a = math.radians(down)
        s.camera((0, -d * math.cos(a), d * math.sin(a)), (0, 0, 0), lens, shift=(0.5 - at[0] / W, (at[1] - H / 2) / W), **k)

    # motion ------------------------------------------------------------------------
    def pose(s, pup, pose=None):
        """st.pose(snail, {...}) or st.pose("snail", {...}), or st.pose({...}) if there is only one"""
        if isinstance(pup, dict):
            pup, pose = next(iter(s.cast.values())), pup
        pup = s.cast.get(pup, pup) if isinstance(pup, str) else pup
        pup.W0, pup.now, pup.W = pup.W, pose, pup.world(pose)
        for o, p, j, n, _ in s.rigid:
            if p is pup and n not in s.loose:
                passes.place(o, pup.W[j])

    def at(s, joint, p=(0, 0, 0), pup=None):
        """a point on a joint, in the world. pup: whose joint, itself or its name; left out, of the first one on the stage"""
        pup = s.cast[pup] if isinstance(pup, str) else pup or next(iter(s.cast.values()))
        return (pup.W[joint] @ np.append(p, 1))[:3]

    def px(s, P):
        return passes.proj(P)  # world points -> picture x, y, distance

    def release(s, names, v=(0, 0, 0), spin=1.6, push=0.5):
        """let parts go: they leave with the speed of what they sat on"""
        for o, p, j, n, c in s.rigid:
            if n in names and n not in s.loose:
                T0 = p.W[j].copy()
                cw = (T0 @ np.append(c, 1))[:3]
                vv = np.zeros(3) if p.W0 is None else ((cw - (p.W0[j] @ np.append(c, 1))[:3]) * 12).clip(-3, 3)
                r = s.rng.normal(size=3)
                out = unit(cw - next(iter(p.W.values()))[:3, 3]) * [1, 1, 0]
                b = Body(o, T0, vv * 0.5 + v + out * push + r * 0.25, s.rng.normal(size=3) * spin, cw, s.g)
                s.loose[n] = b
                s.free.append(b)

    def crumble(s, n, where, r=(0.04, 0.16), v=(0, 0, 0), jitter=0.6, spread=0.5):
        """clods from around a point"""
        for _ in range(n):
            q = s.rng.uniform(*r) * s.rng.uniform(0.5, 1.0)
            c = np.asarray(where, float) + s.rng.normal(size=3) * spread
            T0 = np.eye(4)
            T0[:3, 3] = c
            s.free.append(
                Body(
                    s.add("clod", rock(s.rng, q), T0),
                    T0,
                    np.asarray(v, float) + s.rng.normal(size=3) * jitter,
                    s.rng.normal(size=3) * 4,
                    c,
                    s.g,
                )
            )

    def step(s, dt=1 / 24, wind=(0, 0, 0), sub=3):
        """cloth, hair and debris, one frame on"""
        old = [q.pup.W[q.joint] if q.W is None else q.W for q in s.hangs]
        for i in range(sub):
            h = dt / sub
            for b in s.free:
                if b.live:
                    b.step(h, s.floor)
            for q, W0 in zip(s.hangs, old):  # the joint glides to its new place: a jump would crack the string like a whip
                q.W = W0 + (q.pup.W[q.joint] - W0) * (i + 1) / sub
                q.step(q.W, h, s.g, wind if q.wind is None else q.wind, s.t, sub, s.unit)
            s.t += h

    def settle(s, n=40, wind=(0, 0, 0)):
        for _ in range(n):
            s.step(1 / 24, wind)

    def sway(s, t, amp=0.05, wave=0.9, speed=2.4, blast=None):
        """wind through the plants: a wave that travels, more at the tips. blast: (centre, strength) pressed away from a point"""
        if s.flo is None:
            return
        V = s.fV.copy()
        u = s.unit
        h = np.clip(V[:, 2] * u + 0.05, 0, 2.0) ** 1.4
        ph = (V[:, 0] * wave + V[:, 1] * 0.4) * u - t * speed
        d = np.stack([np.sin(ph) + 0.45 * np.sin(ph * 2.3 + 1.1), 0.35 * np.cos(ph * 1.4), -0.15 * np.abs(np.sin(ph))], 1) * amp
        if blast is not None:
            c, k = blast
            o = V[:, :2] - np.asarray(c)[:2]
            r = np.linalg.norm(o, axis=1, keepdims=True) + 1e-6
            q = k * (1 + 0.35 * np.sin(V[:, :1] * 5 + t * 31))
            d[:, :2] += o / r * q
            d[:, 2] -= 0.55 * q[:, 0]
        passes.move(s.flo, V + d * h[:, None])

    # drawing -----------------------------------------------------------------------
    def state(s, scene, boil=0, **k):
        """what a drawing made now would show, without making it -> its fingerprint; word: a fingerprint of all that can only be the same or not; X: where everything is, in pixels.
        While word stays and X hardly moves it is the same drawing. Soft parts are judged by what they are made from, their joints, their pose and their program: to make them takes longer"""
        live, hung, loose = {id(o): (p, f) for o, p, f in s.live}, {id(h.o): h for h in s.hangs}, {id(b.o): b for b in s.free}
        owner = {id(o): p for o, p, *_ in s.rigid}
        loc, look, lens, roll, *_, shift = s.cam
        word, lamp, num, P, who = [engine(), boil, s.res, s.pct, s.crop, repr(shift)], [], [], [], {}
        apart = lambda v, n, own=(): inside(v, word, n, lambda i: passes.looks(i) if isinstance(i, Mat) or i in own else int(i))
        apart([scene, k], lamp)
        word += [np.round(q, 4).tobytes() for q in lamp]  # light is seen at once
        num.append(np.append(unit(np.subtract(look, loc)), [roll / 30, lens / 50]))
        for o in passes.objects():
            q, W = id(o), o.W
            if o.hidden or (q in loose and not loose[q].live):
                continue
            word += [o.name, o.index, o.seen, o.casts]
            if q in live:
                who[live[q][0].name] = live[q][0]
                apart(live[q][1], num)
                continue
            if q in hung:
                P.append(hung[q].P.reshape(-1, 3))
                apart(hung[q].skin, num)
                continue
            if q in owner:
                who[owner[q].name] = owner[q]
            word.append(passes.made_of(o))
            apart([o.skin, o.brush], num, {k for k in np.unique(o.fa[:, 0]) if k > 20} if o.skin or o.brush else ())
            a, b = (o.V.min(0), o.V.max(0)) if len(o.V) else (np.zeros(3),) * 2
            V = np.concatenate([[[x, y, z] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])], o.V[:: max(1, len(o.V) // 400)]])
            W = loose[q].T if q in loose else W
            P.append(V @ W[:3, :3].T + W[:3, 3])
        for p in who.values():
            O = np.array([T_[:3, 3] for T_ in p.W.values()])
            r = max(0.25 * np.ptp(O, 0).max(), 0.05)
            P += [O, *(np.array([T_[:3, 3] + r * unit(T_[:3, i]) for T_ in p.W.values()]) for i in range(3))]
            # what no joint shows: a lid, a jaw, a foot that is lifted, a coat that is put on
            apart({k: v for k, v in p.now.items() if k not in p.W and k not in ("at", "turn", "on")} if isinstance(p.now, dict) else p.now, num)
        P = passes.proj(np.concatenate(P))[:, :2].ravel() if P else np.zeros(0)
        N = np.concatenate(num)
        N = 60 * np.sign(N) * np.where(np.abs(N) < 3, np.abs(N), 3 + 0.035 * (np.abs(N) - 3))  # a fortieth of the way from 0 to 1 counts like 1.5 pixels; large numbers are degrees or colours
        X = np.nan_to_num(np.concatenate([P, N]), posinf=1e6, neginf=-1e6).astype(np.float32)
        word = hashlib.sha1(repr(word).encode()).hexdigest()
        return hashlib.sha1(word.encode() + X.tobytes()).hexdigest()[:16], word, X

    def _tight(s, pad=14):
        """the part of the picture anything can be seen in: a small figure is drawn in a fraction of the time"""
        L = []
        for o in passes.objects():
            if o.hidden or not o.seen or not len(o.V):
                continue
            a, b = o.V.min(0), o.V.max(0)
            c = np.array([[x, y, z, 1] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])]) @ o.W.T
            q = passes.proj(c[:, :3])
            if (q[:, 2] < 0.05).all():
                continue
            if (q[:, 2] < 0.05).any():
                return None
            L += [q[:, :2]]
        if not L:
            return (0, 0, 8, 8)
        q = np.concatenate(L)
        w, h = s.res
        x0, y0 = (max(0, int(v) // 4 * 4) for v in q.min(0) - pad)
        x1, y1 = (min(m, int(v) // 4 * 4 + 4) for v, m in zip(q.max(0) + pad, (w, h)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return (0, 0, 8, 8)
        return None if (x1 - x0) * (y1 - y0) > 0.8 * w * h else (x0, y0, x1 - x0, y1 - y0)

    def draw(s, path, scene, boil=0, tight=True, raw=False):
        """one cel: path.png with its place in the picture in path.crop, and path_g.png where something glows"""
        for h in s.hangs:
            if not h.o.hidden:
                passes.swap(h.o, h.mesh())
        for o, p, f in s.live:
            if not o.hidden:
                passes.swap(o, f(p.W, p.now))
        for b in s.free:
            b.o.hidden |= not b.live
            passes.place(b.o, b.T)
        crop = s.crop or (s._tight() if tight else None)
        passes.camera(*s.cam, crop)
        passes.sun(scene["sun"])
        clear = [(o, o.casts) for o in passes.objects() if not o.hidden and len(o.fa) and (KIND[o.fa[:, 0]] == 8).any()]
        for o, _ in clear:
            o.casts = False
        d = passes.render()
        C, A, x = cel.cel(d, scene, s.pct / 100, boil)
        if clear:  # glass: what is in it and behind it is drawn first, and seen through it
            for o, _ in clear:
                o.hidden = True
            _, B, b, y = None, *cel.cel(passes.render(), scene, s.pct / 100, boil)
            for o, casts in clear:
                o.hidden, o.casts = False, casts
            a, x["glow"] = A + b * (1 - A), np.maximum(x["glow"], y["glow"] * (1 - A))
            C, A = (C * A[..., None] + B * (b * (1 - A))[..., None]) / np.maximum(a, 1e-4)[..., None], a
        out = (crop[2], crop[3]) if crop else s.res
        c, a = cel.down(C, A, out)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = f"{path}.{os.getpid()}.png"
        cv2.imwrite(tmp, np.dstack([c[..., ::-1], a * 255]).clip(0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if crop:
            open(f"{path}.crop", "w").write(" ".join(map(str, crop)))
        elif os.path.exists(f"{path}.crop"):
            os.remove(f"{path}.crop")
        if x["glow"].max() > 0:
            cv2.imwrite(f"{path}_g.png", (cv2.resize(x["glow"], out, interpolation=cv2.INTER_AREA) * 255).clip(0, 255).astype(np.uint8))
        elif os.path.exists(f"{path}_g.png"):
            os.remove(f"{path}_g.png")
        os.replace(tmp, f"{path}.png")
        passes.camera(*s.cam, s.crop)
        return (d, C, A, x) if raw else None
