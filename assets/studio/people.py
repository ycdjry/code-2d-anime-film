"""People that can act, used like animals.py: one soft body over a few joints, made anew for every drawing, clothes over it, a face that is painted on.

  from people import person, GIRL, GRANDPA                     in cast.py
  def girl(): return person("girl", **dict(GIRL, top=("dress", (226, 92, 78)), hair=("braids", (96, 62, 50))))      look at  film.py sheet girl
  import people                                                in cuts.py; its gait, change, POSES .. have the names of those of the animals
  st.pose("girl", people.gait(t, "walk", 1.3, heading=90, stop=2, to=(0, 0, 0)))    walk, run, sneak; the number is how tall she is
  st.pose("girl", people.change(p, people.POSES["wave"], (t - 3) / .5))             stand sit floor kneel crouch sleep wave point hold cheer bow think hide call
  p = people.reach(st.cast["girl"], p, "R", (1.2, 0, .9))                           her right hand goes to this place in the world, as far as it can
Every length is a share of the height; they face -Y, their left is +X. What is far, seen from behind or under a hat looks best: a face is the hardest thing there is."""

import math
import numpy as np
from geo import *
from cel import dab, pen
from motion import ease, lerp, path, sm
from rig import Puppet, aim, ik2, rot, turn

__all__ = "person GIRL BOY WOMAN MAN GRANNY GRANDPA hat on".split()

# fmt: off
GIRL = dict(size=1.28, heads=5.0, build=0.92, hair=("bob", (92, 62, 54)), eye=(0.205, 0.25), iris=(112, 74, 58), top=("dress", (222, 96, 78)), shoes=(112, 66, 54), socks=(250, 246, 238), blush=0.5)
BOY = dict(size=1.25, heads=4.9, build=0.98, hair=("short", (64, 50, 52)), eye=(0.19, 0.22), iris=(78, 62, 60), top=("shirt", (246, 240, 226)), legs=("shorts", (84, 104, 132)), shoes=(206, 92, 70), socks=(250, 246, 238), blush=0.4)
WOMAN = dict(size=1.62, heads=6.3, build=0.95, hair=("pony", (74, 52, 54)), eye=(0.19, 0.19), iris=(98, 74, 66), top=("sweater", (236, 196, 120)), legs=("skirt", (86, 104, 126)), shoes=(92, 60, 54))
MAN = dict(size=1.74, heads=6.7, build=1.1, hair=("short", (58, 46, 48)), eye=(0.165, 0.14), iris=(70, 56, 54), top=("sweater", (110, 132, 128)), legs=("trousers", (88, 78, 84)), shoes=(74, 52, 50), male=1.0)
GRANNY = dict(size=1.50, heads=5.2, build=1.22, hair=("bun", (226, 222, 220)), eye=(0.14, 0.095), iris=(84, 66, 62), top=("sweater", (150, 118, 142)), legs=("skirt", (104, 92, 104)), shoes=(86, 62, 60), age=1.0, stoop=15)
GRANDPA = dict(size=1.60, heads=5.7, build=1.18, hair=("crown", (232, 230, 228)), eye=(0.14, 0.09), iris=(78, 64, 62), top=("sweater", (104, 122, 104)), legs=("trousers", (112, 96, 84)), shoes=(82, 60, 52), age=1.0, stoop=12, beard=1, male=0.6)
# fmt: on


def trim(m, c, d, cap=None, pid=91, only=None, near=1e9, wide=1e9, deep=1e9):
    """a cuff, a hem, a neckline: what of m lies beyond c in the direction d is pressed flat onto that plane, and the flat end is dark inside. only: nothing but this material; near: no further from c; wide: no further from the line through c.
    deep: what hangs further beyond c than this keeps its colour, a web under the arm"""
    c, d = np.asarray(c, float), unit(np.asarray(d, float))
    old = m.skin or (lambda P, cls, pid_: (cls, pid_))
    own = lambda P: (np.linalg.norm(P - c, axis=1) < near) & (np.linalg.norm(np.cross(P - c, d), axis=1) < wide) & (True if only is None else old(P, 0, 0)[0] == only)
    for V in m.V:
        V -= (np.maximum((V - c) @ d, 0) * own(V))[:, None] * d

    def skin(P, cls, pid_):
        cls, pid_ = old(P, cls, pid_)
        f = ((P - c) @ d > -1e-4) & ((P - c) @ d < deep) & own(P)
        return np.where(f, UNDER if cap is None else cap, cls), np.where(f, pid, pid_)

    m.skin = skin
    return m


def person(name, size, heads, build, hair, eye, iris, top, shoes, legs=None, socks=None, skin=(250, 218, 192), ink=(146, 84, 72), blush=0.0, age=0.0, stoop=0.0, male=0.0, beard=0,
           glasses=None, scarf=None, lips=None, brows=None):
    """size: how tall. heads: how many heads that is, 5 a child, 6.5 a grown-up. build: 1.2 is stout. hair: kind (short bob long pony braids bun crown none), colour. eye: half width and
    height, in radii of the head; iris: its colour. top: kind (shirt sweater dress coat), colour. legs: kind (trousers shorts skirt), colour. age: 1 is old: a short neck, the head carried forward, full jaws, tired lids, lines. stoop: degrees.
    male: a wider back, a stronger jaw. beard: 1 full, 2 only over the lip. glasses, scarf: their colours"""
    m = lambda n, c, i=None, **k: mat(f"{name} {n}", c, ink=i or tuple(0.42 * v for v in c), smooth=True, **k)
    SKIN = m("skin", skin, ink, shade=(1.50, 1.34, 1.14))
    HAIR, SHINE = m("hair", hair[1], tuple(0.5 * v for v in hair[1]), rim=False), None
    grey = np.dot(hair[1], (0.30, 0.59, 0.11)) > 185  # light on white hair would be a band of snow: there the strands are darker
    SHINE = m("shine", tuple(v * 0.90 if grey else min(255, v * 1.16 + 16) for v in hair[1]), tuple(0.5 * v for v in hair[1]), rim=False, on=HAIR)
    KNOT = m("knot", tuple(0.97 * v for v in hair[1]), tuple(0.5 * v for v in hair[1]), rim=False)
    TOP, LEGS = m("top", top[1]), m("legs", (legs or top)[1])
    SLEEVE, LEG = ({s: m(f"{n} {s}", c[1]) for s in "LR"} for n, c in (("sleeve", top), ("leg", legs or top)))  # each its own, so that a cuff cuts nothing but its sleeve
    SHOE, SOCK = m("shoes", shoes), m("socks", socks or skin, None if socks else ink)
    TIN, LIN = (m(n + " inside", tuple(0.72 * v for v in c[1]), kind="inside") for n, c in (("top", top), ("legs", legs or top)))
    SCARF, FRAME = m("scarf", scarf or top[1]), m("glasses", glasses or (70, 60, 60))
    r = 0.43 / heads  # of the skull
    leg, nk = 0.395 + 0.016 * heads, (0.022 + 0.004 * heads) * (1 - 0.30 * age)
    chin = 1 - 1.0 / heads
    N = chin - nk + 0.012  # the neck begins
    S = N - 0.052  # height of the shoulders
    sw, hw = (0.060 + 0.0045 * heads + 0.010 * male) * (0.55 + 0.45 * build), (0.046 + 0.002 * heads) * (0.6 + 0.4 * build)
    up = (S - leg + 0.035) / 2  # upper arm, and the forearm a little less
    fore, sole = up * 0.94, 0.040
    th = (leg - sole) / 2 * 1.004
    long = top[0] in ("dress", "coat")
    J = {
        "root": (None, (0, 0, 0)),
        "pelvis": ("root", (0, 0, leg)),
        "waist": ("pelvis", (0, 0, 0.05)),
        "chest": ("waist", (0, 0, (S - leg) * 0.42)),
        "neck": ("chest", (0, 0.004, N - leg - 0.05 - (S - leg) * 0.42)),
        "head": ("neck", (0, -0.004 - 0.016 * age, chin + 0.62 * r - N)),
        **{k + s: v for s, x in (("L", 1), ("R", -1)) for k, v in {
            "ua": ("chest", (x * sw, 0.004, S - leg - 0.05 - (S - leg) * 0.42)), "fa": ("ua" + s, (0, 0, -up)), "ha": ("fa" + s, (0, 0, -fore)),
            "th": ("pelvis", (x * hw, 0, -0.005)), "sn": ("th" + s, (0, 0, -th)), "ft": ("sn" + s, (0, 0, -th))}.items()},
    }  # fmt: skip
    chest0 = np.array([0, 0, leg + 0.05 + (S - leg) * 0.42])
    hands0 = {s: np.array([x * (sw + 0.036 + 0.018 * build * (top[0] in ("sweater", "coat") or long)), -0.018, S - 1.965 * fore - 0.01]) for s, x in (("L", 1), ("R", -1))}
    beside = max(0.0, (hw + 0.048) * {"sweater": 1.06, "coat": 1.14}.get(top[0], 0) * (0.5 + 0.5 * build) + 0.030 * (0.55 + 0.45 * build) + 0.012 - hands0["L"][0])  # an arm that hangs, hangs beside the hem
    ball_, heel = 0.062, 0.028  # from the ankle to the ball of the foot, to the heel

    def sunk(q):
        """0..1: in a skirt, down on a seat or the ground with the knees up. Then they are kept together"""
        kneels = max(f[3] for f in q.get("feet") or ((0, 0, 0, 0),)) > 60
        return 0.0 if kneels or not (long or (legs and legs[0] == "skirt")) else float(np.clip((-q.get("hips", (0, 0, 0))[2] - 0.10) / 0.10, 0, 1))

    def sole_(q, i):
        """-> the ankle over the ground and how the foot is turned, in heights"""
        x, y, z, tip, *out = (*(q.get("feet") or ((0, 0, 0, 0),) * 2)[i],)
        s, g = 1 - 2 * i, math.radians(tip)
        R = rot(0, 0, s * (7 + (out[0] if out else 0)))[:3, :3]
        c, p = math.cos(g), np.array([s * hw * (1 - 0.45 * sunk(q)) + x, y, z])
        a = [0, -ball_ + ball_ * c - sole * math.sin(g), ball_ * math.sin(g) + sole * c] if tip > 0 else [0, heel - heel * c - sole * math.sin(g), -heel * math.sin(g) + sole * c]
        return p + R @ a, R @ rot(tip)[:3, :3], p

    FORE = {}

    def solve(q, pup):
        v = lambda k: q.get(k, (0, 0, 0))
        o = {"root": T(*v("at"), *v("turn"), s=size), "pelvis": T(*v("hips"), *v("pelvis"))}
        a, b, c = v("torso")
        o["waist"], o["chest"] = rot(0.45 * a + 0.4 * stoop, 0.5 * b, 0.4 * c), rot(0.55 * a + 0.6 * stoop, 0.5 * b, 0.6 * c)
        n = v("neck")
        o["neck"], o["head"] = rot(n[0] - 0.35 * stoop + 4, n[1], n[2]), rot(*(np.array(v("head")) - [0.65 * stoop + 4, 0, 0]))
        W, u, apart = pup.fk(o), sunk(q), q.get("apart", 0.0)
        for i, (s, x) in enumerate((("L", 1), ("R", -1))):
            base = W["chest"]
            o0 = (base @ np.append(J["ua" + s][1], 1))[:3]
            far = v("hand_" + s)
            tgt = (base @ np.append(hands0[s] + far + np.array([0.06 * x, 0.02, 0.14]) * u * apart + [x * beside * max(0, 1 - np.linalg.norm(far) / 0.25), 0, 0] - chest0, 1))[:3] if not q.get("hold_" + s) else np.asarray(q["hold_" + s], float)
            pole = q.get("elbow_" + s, (x * 0.35, 1.0, -0.35))
            put(o, W, base, o0, tgt, up * size, fore * size, base[:3, :3] @ pole, ("ua" + s, "fa" + s), None)
            o["ha" + s] = rot(*q.get("palm_" + s, (0, 0, 0)))
            n = np.asarray(q.get("face_" + s, (0, 0, 0)), float)
            k = min(np.linalg.norm(n), 1.0)
            if k > 1e-3:  # the palm looks that way, the fingers go on where the arm points
                n = unit(n) @ (B := FORE[s])  # in the forearm
                d = unit(np.array([0, 0, -1.0]) - n * -n[2] + [0, -1e-3, 0])
                X_ = -x * n
                R_ = np.stack([X_, np.cross(-d, X_), -d], 1)
                R_ = o["ha" + s][:3, :3] * (1 - k) + R_ * k
                u_ = unit(R_[:, 2])
                v_ = unit(R_[:, 0] - u_ * (R_[:, 0] @ u_))
                o["ha" + s][:3, :3] = np.stack([v_, np.cross(u_, v_), u_], 1)
            ank, R, _ = sole_(q, i)
            hip = (W["pelvis"] @ np.append(J["th" + s][1], 1))[:3]
            knee = q.get("knee_" + s, (x * ((0.12 + 0.5 * apart) * (1 - u) - 0.10 * u), -1, 0))
            put(o, W, W["pelvis"], hip, (W["root"] @ np.append(ank, 1))[:3], th * size, th * size, W["pelvis"][:3, :3] @ knee, ("th" + s, "sn" + s), (W["root"][:3, :3] @ R, "ft" + s))
        return o

    def put(o, W, base, a, b, l1, l2, pole, names, end):
        u, v, h = ik2(a, b, l1, l2, pole)
        if (h @ base[:3, 0]) < 0:
            h = -h
        A, B, I = aim(u, h), aim(v, h), np.linalg.inv
        pure = lambda M_: turn(np.diag([1 / size] * 3 + [1]) @ M_)
        o[names[0]], o[names[1]] = turn(I(pure(base)) @ A), turn(I(A) @ B)
        FORE[names[1][2]] = B[:3, :3]
        if end:
            E = np.eye(4)
            E[:3, :3] = end[0] / size
            o[end[1]] = turn(I(B) @ E)

    at = lambda W, j, *p: (W[j] @ np.append(p or (0, 0, 0), 1))[:3]
    X = lambda W, j: W[j][:3, :3] / size
    z = size
    h = 0.0085 * z

    # the head ----------------------------------------------------------------------------------------
    C = np.array([0, 0.10 * r, 0.52 * r])  # middle of the skull, from the joint
    kid = np.clip((6.2 - heads) / 1.2, 0, 1) * (1 - min(age, 1.0))  # the old have big heads too, but not the face and the clothes of a child

    def face(A, s=1.0, jaw=0.0):
        p = lambda *q: (A @ np.append(C + np.array(q) * r, 1))[:3]
        Y = A[:3, :3] / s
        L = [
            ball(p(0, 0.06, 0.10), np.array([0.97, 1.05, 1.0]) * r * s, SKIN, Y, k=0.1 * r * s),
            ball(p(0, -0.30, -0.36), np.array([0.79 + 0.05 * male, 0.70, 0.72]) * r * s, SKIN, Y, k=0.30 * r * s),
            ball(p(0, -0.66, -0.88 - 0.05 * male - 0.10 * jaw), np.array([0.24 + 0.10 * male, 0.22, 0.20]) * r * s, SKIN, Y, k=0.42 * r * s),
            ball(p(0, -1.045, -0.40), np.array([0.075, 0.095, 0.085]) * (1 + 0.5 * male + 0.4 * age) * r * s, SKIN, Y, k=0.10 * r * s),
        ]
        for x in (1, -1):
            L.append(ball(p(x * 0.44, -0.52, -0.48), (0.30 + 0.06 * kid) * r * s, SKIN, k=0.22 * r * s))
            if age:
                L.append(ball(p(x * 0.34, -0.50, -0.80), 0.25 * age * r * s, SKIN, k=0.26 * r * s))
            if hair[0] not in ("bob", "long"):
                L.append(ball(p(x * 0.97, 0.10, -0.20), np.array([0.08, 0.17, 0.25]) * r * s, SKIN, Y, k=0.05 * r * s))
        return L

    F0 = face(np.eye(4))

    del F0[3]  # the features are placed on a face without its nose, or a big one pulls the mouth under it

    def on_face(x, z_):
        """from the front straight onto the face -> that point, and which way the face looks there"""
        P = (C + np.array([x, -1.5, z_]) * r)[None]
        for _ in range(40):
            P = P + [0, 1, 0] * sdf(F0, P)[:, None]
        return P, unit(np.stack([sdf(F0, P + d) - sdf(F0, P - d) for d in np.eye(3) * 1e-3], 1))

    ez = -0.16 - 0.05 * kid
    EYES = [on_face(x * (0.40 + 0.02 * kid), ez) for x in (1, -1)]
    LIPS, CHEEK = on_face(0, -0.74), [on_face(x * 0.56, -0.50) for x in (1, -1)]
    ASIDE = {x: (on_face(x * 0.62, ez), on_face(x * 0.15, -0.74)) for x in (1, -1)}
    NOSE, BROW = on_face(0, -0.43), on_face(0, 0.27)
    line = tuple(0.62 * v for v in ink)
    lash, browc = (52, 36, 40), brows or tuple(0.72 * v for v in hair[1])
    lipc = lips or tuple(0.78 * v for v in ink)

    def frame(q, e, n):
        """tangent coordinates on the face round the point e: sideways to +X, up"""
        n = unit(n[0])
        t = unit(np.cross([0, 0, 1.0], n))
        t = t if t[0] > 0 else -t
        b = np.cross(n, t) * (1 if np.cross(n, t)[2] > 0 else -1)
        d = q - e[0]
        return d @ t, d @ b

    def features(I, scene):
        """-> both eyes, the mouth, 0 from the front .. 1 or -1 from its left or right. Seen from the side they are a sliver, so they move towards whoever looks, as in every drawn film: a profile has a face too"""
        if scene.get("at") is None:
            return EYES, LIPS, 0.0
        c = I[:3, :3] @ scene["at"] + I[:3, 3] - C
        t, s = sm(40, 85, abs(math.degrees(math.atan2(c[0], -c[1])))), 1 if c[0] > 0 else -1
        mix = lambda a, b, t: (lerp(a[0], b[0], t), unit(lerp(a[1], b[1], t)))
        return [mix(e, ASIDE[x][0], t * (x == s)) for e, x in zip(EYES, (1, -1))], mix(LIPS, ASIDE[s][1], t), t * s

    def brow_(k, u, v, px, lum, pose, col=browc, op=1.0):
        w, bw, t = eye[0] * r, float(pose.get("brow", 0.0)), np.linspace(-1, 1, 9)
        y = eye[1] * r + (0.25 + 0.16 * float(pose.get("wide", 0.0))) * r
        P = [((0.06 + 1.04 * i) * w, y + (0.055 * (1 - i * i) + 0.15 * bw * (0.25 + 0.75 * i) - 0.02 * abs(bw)) * r) for i in t]
        return dab(k, pen(u, v, P, np.interp(t, (-1, -0.2, 1), (0.026, 0.033, 0.006)) * r * (1 + 0.8 * male + 0.3 * age)), px, col, lum, op)

    def head(W, pose):
        A = W["head"]
        gap = float(np.clip(pose.get("mouth", 0.0), 0, 1))
        L = face(A, z, gap)
        L.append(limb(at(W, "head", 0, 0.16 * r, 0.10 * r), at(W, "neck", 0, 0.01, -0.02), (0.31 + 0.11 * male) * r * z, (0.35 + 0.14 * male) * r * z, SKIN, k=0.12 * r * z))
        g = soft(L, k=0.1 * r * z, h=min(h, 0.085 * r * z) * pose.get("fine", 1.0), lean=0.45, centre=at(W, "head", *(C + [0, 0.1 * r, -0.1 * r])))
        I = np.linalg.inv(A)
        op, wide, tear = (float(pose.get(k, d)) for k, d in (("eyes", 1.0), ("wide", 0.0), ("tear", 0.0)))
        lx, lz = pose.get("look", (0.0, 0.0))
        smile, glad = float(pose.get("smile", 0.0)), 1 if pose.get("glad") else -1

        def brush(P0, C0, lum0, px, scene):
            i0 = close(P0, at(W, "head", *C), 1.5 * r * z)
            P, K, lum, px = P0[i0], C0[i0], lum0[i0], px[i0] / z
            q = P @ I[:3, :3].T + I[:3, 3]
            f = q[:, 1] < C[1] - 0.2 * r
            i1 = np.flatnonzero(f)
            q, k, lum, px = q[i1], K[i1], lum[i1], px[i1]
            eyes, lips, aside = features(I, scene)
            for (e, n), x in zip(CHEEK, (1, -1)):
                if blush + pose.get("blush", 0.0) > 0:
                    u, v = frame(q, e, n)
                    d = (np.hypot(u / 0.19, v / 0.10) / r - 1) * 0.10 * r
                    k = dab(k, d, np.maximum(px, 0.06 * r), np.array(skin) * [1.0, 0.80, 0.76], lum, min(0.55 * blush + 0.6 * pose.get("blush", 0.0), 0.9))
                if age:  # the forehead, and a fold from the nose towards the corner of the mouth
                    u, v = frame(q, *BROW)
                    for y, w in ((0.0, 0.30), (0.13, 0.24)):
                        k = dab(k, pen(u * x, v, [(i * w * r, (y - 0.16 * i * i * w) * r) for i in (0.0, 0.35, 0.7, 1.0)], np.array((1, 1, 0.8, 0.1)) * 0.012 * r), px, line, lum, 0.45 * age)
                    u, v = frame(q, *lips)
                    k = dab(k, pen(u * x, v, [(0.17 * r, 0.27 * r), (0.28 * r, 0.14 * r), (0.325 * r, -0.03 * r)], np.array((0.2, 1, 0.2)) * 0.020 * r), px, line, lum, 0.7 * age)
            for (e, n), x in zip(eyes, (1, -1)):
                u, v = frame(q, e, n)
                u = u * x  # away from the nose
                w, hh = eye[0] * r, eye[1] * r * (1 + 0.14 * wide)
                lid = lerp(-0.62, 1.0, np.clip(op, 0, 1)) * hh  # height of the upper lid in the middle
                arc = lambda a: np.sqrt(np.clip(1 - (a / w) ** 2, 0, 1))
                g = np.linspace(-1, 1, 11)
                if op < 0.22:  # shut: an arc, down in sleep, up in joy
                    k = dab(k, pen(u, v, [(i * w * 1.06, glad * (1 - i * i) * 0.42 * hh - (0.25 if glad < 0 else 0.30) * hh) for i in g], np.interp(g, (-1, 0, 1), (0.016, 0.062, 0.034)) * r), px, lash)
                else:
                    sink = (1 - min(op, 1.0)) * hh  # its corners come down with it, the outer one further: a straight lid would sneer
                    upper = lambda i: (lid + 0.42 * sink) * np.sqrt(np.clip(1 - i * i, 0, 1)) ** 0.85 - (0.42 + 0.20 * i) * sink + (0.05 * i - age * (0.10 + 0.22 * i)) * hh * min(op, 1.0)  # with the years the outer corner sinks
                    top_, low = upper(u / w), -0.86 * hh * arc(u)
                    white = np.maximum(np.maximum(v - top_, low - v), np.abs(u) - w)
                    k = dab(k, white, px, (255, 252, 246), 0.35 + 0.65 * lum if np.ndim(lum) else lum)
                    a, c = (lx * x * 0.34) * w, (lz * 0.26 + 0.03) * hh
                    s = 1 - 0.28 * wide
                    iw, ih = 0.66 * w * s * (1.0 if eye[1] > 0.17 else 0.86), 0.88 * hh * s if eye[1] > 0.17 else 1.0 * w * 0.66 * s
                    oval = lambda a_, c_, w_, h_: (np.hypot((u - a_) / w_, (v - c_) / h_) - 1) * min(w_, h_)
                    k = dab(k, np.maximum(oval(a, c, iw * 1.08, ih * 1.06), white), px, tuple(0.45 * t for t in iris))
                    k = dab(k, np.maximum(oval(a, c - 0.10 * ih, iw * 0.94, ih * 0.88), white), px, iris)
                    k = dab(k, np.maximum(oval(a, c - 0.50 * ih, iw * 0.62, ih * 0.34), white), px, tuple(min(255, t * 1.35 + 24) for t in iris))
                    k = dab(k, np.maximum(oval(a, c + 0.06 * ih, iw * 0.50, ih * 0.52), white), px, (36, 26, 32))
                    k = dab(k, np.maximum(oval(a - x * 0.36 * iw, c + 0.42 * ih, 0.32 * iw, 0.28 * ih), white), px, (255, 255, 252))
                    k = dab(k, np.maximum(oval(a + x * 0.38 * iw, c - 0.46 * ih, 0.15 * iw, 0.13 * ih), white), px, (250, 246, 244))
                    t_ = np.linspace(-0.93, 0.97, 13)
                    T_ = [(i * w * 1.03, upper(i)) for i in t_]
                    k = dab(k, pen(u, v, [*T_, (1.22 * w, T_[-1][1] - 0.01 * hh)], np.interp(np.r_[t_, 1.2], (-0.93, -0.3, 0.5, 0.97, 1.2), (0.006, 0.044, 0.068, 0.052, 0.004)) * r * (1 - 0.35 * male)), px, lash)
                    k = dab(k, pen(u, v, [(i * w, -0.88 * hh * math.sqrt(max(1 - i * i, 0))) for i in np.linspace(-0.25, 0.92, 7)], np.array((0, 1, 1, 1, 1, 1, 0)) * 0.012 * r), px, lash, 1.0, 0.75)
                if age:  # and the lines that laughing leaves beside the eyes
                    for c_, e_ in ((-0.10, 0.20), (-0.42, -0.52), (-0.74, -1.20)):
                        k = dab(k, pen(u, v, [(1.20 * w, c_ * hh), (1.62 * w, e_ * hh)], np.array((0.016, 0.003)) * r), px, line, lum, 0.6 * age)
                    bag = [(i * 0.86 * w, -(1.62 - 0.30 * i * i) * hh) for i in np.linspace(-0.9, 0.7, 7)]
                    k = dab(k, pen(u, v, bag, np.array((0, 0.6, 1, 1, 1, 0.6, 0)) * 0.014 * r), px, line, lum, 0.5 * age)
                k = brow_(k, u, v, px, lum, pose, op=1 - max(-aside * x, 0))  # the far one is only crumbs on the edge of the hair
                if tear > 0.02:
                    y = -(0.95 * eye[1] + 0.42 * tear) * r
                    d = np.minimum(np.hypot(u - 0.45 * w, v - y) - 0.075 * r, pen(u, v, [(0.45 * w, y), (0.45 * w, y + 0.22 * r)], (0.13 * r, 0.002 * r)))
                    k = dab(dab(k, d - 0.018 * r, px, (126, 152, 190)), d, px, (234, 245, 254))
            u, v = frame(q, *NOSE)
            k = dab(k, pen(u, v, [(0.03 * r, 0.02 * r), (-0.035 * r, -0.055 * r), (0.02 * r, -0.07 * r)], np.array((0.002, 0.016, 0.004)) * r), px, line, lum, 0.8 * (1 - abs(aside)))
            u, v = frame(q, *lips)
            w = (0.20 - 0.03 * min(gap, 0.6) + 0.05 * abs(smile)) * r
            bow = lambda s: 0.34 * smile * w * s * s  # the corners go up or down
            if gap < 0.05:
                k = dab(k, pen(u, v, [(s * w, bow(s) + 0.012 * r * math.cos(3 * s)) for s in np.linspace(-1, 1, 9)], np.interp(np.linspace(-1, 1, 9), (-1, 0, 1), (0.010, 0.019, 0.010)) * r), px, lipc, lum)
            else:
                o = float(np.clip((0.35 - smile) / 0.6 + 0.5 * wide, 0, 1))  # a laugh is flat above and round below, fright and wonder are round all over
                w *= 1 - 0.30 * o
                s = np.clip(u / w, -1, 1)
                y = v - bow(s) - 0.05 * r  # from the line between the corners
                hh = np.where(y > 0, max(o * (0.02 + 0.16 * gap), 0.012), (0.10 + 0.34 * gap) * (1 - 0.25 * o)) * r
                e = np.hypot(u / w, y / hh)
                hole = np.maximum((e - 1) * e / np.maximum(np.hypot(u / w**2, y / hh**2), 1e-9), np.abs(u) - 1.06 * w)
                k = dab(k, hole - 0.016 * r, px, lipc, lum)
                k = dab(k, hole, px, (134, 52, 58), lum)
                k = dab(k, np.maximum(hole, np.hypot(u / 1.3, v - (0.02 - 0.34 * gap * (1 - 0.1 * o)) * r) - (0.13 - 0.05 * o) * r), px, (232, 126, 118), lum)
                if gap > 0.3 and smile > 0.3:  # teeth belong to a laugh
                    k = dab(k, np.maximum(hole, -0.055 * r - y), px, (255, 252, 244), lum)
            K[i1] = k
            C0[i0] = K
            return C0

        g.brush = brush
        return g

    # hair ------------------------------------------------------------------------------------------
    style = hair[0]
    TEETH = np.array([0, 0.03, 0.10, 0.02, 0.07, 0.01, 0.0, 0.05, 0.16, 0.03, 0.09, 0.03, 0.14, 0.05, 0.02, 0.12, 0.04, 0.08, 0.02, 0.0, 0.01, 0.06, 0.02, 0.09, 0.03, 0.0])  # the light breaks on the strands
    hz = lambda *q: C + np.array(q, float) * r  # a place on the head, in radii from the middle of the skull
    BUN = 0, 0.60, 1.17  # high enough to be seen from the front

    def mop(W, pose):
        p, Y = lambda *q: at(W, "head", *hz(*q)), X(W, "head")
        R = r * z
        L = [ball(p(0, 0.10, 0.16), np.array([1.09, 1.14, 1.09]) * R, HAIR, Y, k=0.05 * R)]
        if style != "crown":
            L.append(ball(p(0, 0.34, -0.30), np.array([0.98, 0.84, 0.80]) * R, HAIR, Y, k=0.16 * R) if style in ("bob", "long") else ball(p(0, 0.40, -0.24), np.array([0.90, 0.72, 0.60]) * R, HAIR, Y, k=0.16 * R))
        if style == "bob":
            L += [ball(p(x * 0.62, 0.34, -0.66), np.array([0.50, 0.66, 0.62]) * R, HAIR, Y, k=0.2 * R) for x in (1, -1)]
            L += [limb(p(x * a, b, -0.70), p(x * a * 1.04, b - 0.08, -1.34), 0.30 * R, 0.03 * R, HAIR, k=0.08 * R) for x in (1, -1) for a, b in ((0.92, 0.10), (0.80, 0.56), (0.34, 0.86))]
        if style == "bun":
            L.append(ball(p(*BUN), 0.46 * R, HAIR, k=0.02 * R))
        # the face is left free, and the ears when the hair is up
        L.append(ball(p(0, -1.02, -0.62), np.array([0.80 if style != "short" else 0.90, 0.74, 1.02 + 0.11 * age]) * R, HAIR, Y, k=0.05 * R, cut=True))
        if style != "crown":  # the temples too: from the side a face reaches halfway to the ear
            L += [ball(p(x * 0.92, -0.80, -0.44), np.array([0.50, 0.40, 0.62]) * R, HAIR, Y, k=0.05 * R, cut=True) for x in (1, -1)]
        if style in ("short", "bun", "pony", "crown", "braids"):
            L += [ball(p(x * 1.10, 0.02, -0.66), np.array([0.42, 0.50, 0.62]) * R, HAIR, Y, k=0.05 * R, cut=True) for x in (1, -1)]
        if style == "crown":
            L += [ball(p(0, 0.40, -0.10), np.array([1.10, 0.86, 0.62]) * R, HAIR, Y, k=0.05 * R), ball(p(0, -0.42, 0.90), np.array([1.05, 1.28, 0.78]) * R, HAIR, Y, k=0.06 * R, cut=True)]
        # the fringe: a few pointed locks of different length, never a comb. Old hair is combed back, and the forehead tells the years
        fringe = {"short": ((-0.66, 0.10, 0.30), (-0.34, 0.02, 0.34), (0.0, 0.12, 0.34), (0.32, -0.02, 0.36), (0.64, 0.14, 0.28)), "crown": ()}.get(
            style, ((-0.74, -0.06, 0.28), (-0.44, 0.00, 0.32), (-0.12, -0.02, 0.34), (0.22, 0.06, 0.34), (0.52, -0.04, 0.30), (0.78, -0.08, 0.24)))
        for x, low, w in fringe if not age else ():
            a, mid, b = p(x * 0.50, -0.38, 0.76), p(x * 0.88 + 0.03, -0.78 + 0.34 * x * x, 0.56), p(x * 1.02 + 0.10, -1.08 + 0.46 * x * x, low - 0.06)
            L += [limb(a, mid, 0.26 * R, w * 0.74 * R, HAIR, k=0.12 * R), limb(mid, b, w * 0.72 * R, 0.012 * R, HAIR, k=0.05 * R)]
        for x in (1, -1) if style not in ("crown", "none") else ():  # before the ears
            n = {"bob": -0.98, "short": -0.34, "bun": -0.40}.get(style, -0.86)
            L += [limb(p(x * 0.84, -0.30, 0.34), p(x * 0.94, -0.26, (n - 0.1) / 2), 0.24 * R, 0.15 * R, HAIR, k=0.06 * R), limb(p(x * 0.94, -0.26, (n - 0.1) / 2), p(x * 0.86, -0.36, n), 0.15 * R, 0.012 * R, HAIR, k=0.04 * R)]
        if beard:
            L2 = [limb(p(x * 0.04, -1.02, -0.585), p(x * 0.35, -0.95, -0.71), 0.10 * R, 0.035 * R, HAIR, k=0.04 * R) for x in (1, -1)]
            if beard == 1:
                L2 += [limb(p(x * 0.95, -0.17, 0.06), p(x * 0.88, -0.22, -0.50), 0.08 * R, 0.13 * R, HAIR, k=0.05 * R) for x in (1, -1)]  # it begins at the hair
                L2 += [limb(p(x * 0.84, -0.20, -0.50), p(x * 0.44, -0.66, -1.00), 0.14 * R, 0.24 * R, HAIR, k=0.1 * R) for x in (1, -1)] + [ball(p(0, -0.72, -1.19), np.array([0.42, 0.30, 0.30]) * R, HAIR, Y, k=0.10 * R)]
            L += L2
        if "hat" in pose:  # what would stand out through the crown goes inside: a bun, a thick mop (see on)
            H_ = W["head"] @ pose["hat"]
            H_ = H_ / np.linalg.norm(H_[:3, 0])
            L.append(ball(H_[:3, 3] + H_[:3, 2] * 2.9 * R, np.array([4.0, 4.0, 3.0]) * R, HAIR, H_[:3, :3], k=0.04 * R, cut=True))
        g = soft(L, k=0.05 * R, h=min(h, 0.085 * R) * pose.get("fine", 1.0), lean=0.35, centre=p(0, 0.1, 0))
        I = np.linalg.inv(W["head"])

        def shine(P, cls, pid):
            """the band of light round the crown, torn by the strands"""
            q = (P @ I[:3, :3].T + I[:3, 3] - C) / r
            a = np.arctan2(q[:, 0], -q[:, 1])
            tooth = np.interp(a, np.linspace(-1.7, 1.7, len(TEETH)), TEETH)
            f = (q[:, 2] > 0.60 - 0.9 * tooth) & (q[:, 2] < 0.69 + 0.25 * tooth) & (tooth > 0.02)
            k = np.linalg.norm(q - BUN, axis=1) < 0.48 if style == "bun" else np.zeros(len(q), bool)  # a part of its own, with a line round it
            return np.where(k & (cls == HAIR), KNOT, np.where(f & (cls == HAIR), SHINE, cls)), np.where(k, 77, pid)

        if style == "crown":
            return g
        near, g.skin = g.skin, shine

        def brush(P0, C0, lum0, px, scene):
            """the brows show through the fringe, as they do in every cartoon: without them nobody can frown"""
            i = close(P0, p(0, 0, 0), 1.6 * R)
            q = P0[i] @ I[:3, :3].T + I[:3, 3]
            i, q = i[q[:, 1] < C[1] - 0.5 * r], q[q[:, 1] < C[1] - 0.5 * r]
            k = C0[i]
            eyes, _, aside = features(I, scene)
            for (e, n), x in zip(eyes, (1, -1)):
                u, v = frame(q, e, n)
                k = brow_(k, u * x, v, px[i] / z, lum0[i], pose, tuple(0.58 * v_ for v_ in hair[1]), 1 - max(-aside * x, 0))
            C0[i] = k
            return C0

        g.brush = brush
        return g

    # body and clothes ------------------------------------------------------------------------------
    b = build
    bust = np.array([0.061 + 0.013 * male, 0.054, 0.066]) * (0.5 + 0.5 * b) * (1 + 0.05 * male)
    over_ = {"shirt": 1.0, "dress": 1.0, "sweater": 1.06, "coat": 1.14}[top[0]]
    sleeve = {"shirt": 0.52, "dress": 0.50, "sweater": 1.0, "coat": 1.0}[top[0]]  # how far down the arm
    arm = np.array([0.0270, 0.0230, 0.0175]) * (0.55 + 0.45 * b) * (1 + 0.15 * male)

    wool = top[0] in ("sweater", "coat")  # hangs straight, it has no waist
    out_ = legs and legs[0] in ("trousers", "shorts") and top[0] in ("sweater", "shirt")  # worn over them

    def trunk(W, pose):
        """the top, its sleeves in one piece with it: a shoulder has no seam that could open"""
        n, kid_ = over_ * z, 1 + 0.16 * kid
        hang = 0.052 if out_ else 0.020  # as wide at the waist as at the hem, or tucked in
        L = [
            ball(at(W, "chest", 0, 0.004, 0.026), bust * n * [1, 1, 1.15], TOP, X(W, "chest"), k=0.05 * z),
            *(limb(at(W, "waist", x, 0, 0.03 - 0.03 * wool), at(W, "chest", x, 0, 0.0), 0.052 * n * kid_ * (0.3 + 0.7 * b), 0.058 * n * kid_ * (0.4 + 0.6 * b), TOP, k=(0.06 - 0.02 * wool) * z) for x in ((-hang, hang) if wool else (0,))),
            ball(at(W, "pelvis", 0, 0.006, 0.006), np.array([hw + (0.052 if out_ else 0.040), 0.070 if out_ else 0.056, 0.064 if out_ else 0.050]) * n * (0.5 + 0.5 * b), TOP, X(W, "pelvis"), k=0.05 * z),
            *(limb(at(W, "th" + s), at(W, "th" + s, 0, 0, -0.24 * th), 0.058 * (0.5 + 0.5 * b) * z, 0.057 * (0.5 + 0.5 * b) * z, TOP, k=0.03 * z) for s in "LR" * bool(out_)),  # lies over the thighs, or they look out above the hem
            limb(at(W, "chest", 0, 0.004, 0.04), at(W, "neck", 0, 0, -0.004), 0.046 * n, 0.030 * n * (1 + 0.2 * male), TOP, k=0.05 * z),
        ]
        cuffs, arms = [], []
        for i, s in enumerate("LR", 1):
            a, e, w = (at(W, k + s) for k in ("ua", "fa", "ha"))
            arms.append((a, e - a))
            L.append(limb(at(W, "neck", 0.25 * J["ua" + s][1][0], 0.002, -0.020), a, 0.026 * n, arm[0] * 1.16 * n, TOP, k=0.04 * z))
            if sleeve < 1:
                c = a + (e - a) * 1.45 * sleeve
                L.append(limb(a, c, arm[0] * 1.16 * n, arm[0] * 1.42 * n, SLEEVE[s], k=0.02 * z, pid=i))  # no longer than that: what hangs over would stick to the ribs
                cuffs.append((c, e - a, SLEEVE[s], 1.5 * arm[0] * n))
            else:
                c, rm = a + (e - a) * 0.16, arm[0] * 1.14 * n
                L += [limb(a, c, arm[0] * 1.16 * n, rm, TOP, k=0.02 * z), limb(c, e, rm, arm[1] * 1.24 * n, TOP, k=0.004 * z, pid=i)]
                if top[0] == "sweater":  # wide down to a narrow cuff
                    L += [limb(e, e + (w - e) * 0.78, arm[1] * 1.26 * n, arm[2] * 1.72 * n, SLEEVE[s], k=0.008 * z, pid=i), limb(e + (w - e) * 0.84, w + (w - e) * 0.25, arm[2] * 1.42 * n, arm[2] * 1.36 * n, SLEEVE[s], k=0.006 * z, pid=10 + i)]
                else:
                    L.append(limb(e, w + (w - e) * 0.25, arm[1] * 1.24 * n, arm[2] * 1.58 * n, SLEEVE[s], k=0.008 * z, pid=i))
                cuffs.append((w - (w - e) * 0.02, w - e, SLEEVE[s], 1e9))
        g = soft(L, k=0.05 * z, h=h * 0.85 * pose.get("fine", 1.0), lean=0.10)
        if out_:
            trim(g, at(W, "pelvis", 0, 0, -0.036 if wool else -0.030), -X(W, "pelvis")[:, 2], TIN, only=TOP, near=0.17 * z)
        for c in cuffs:
            trim(g, *c[:2], TIN, only=c[2], wide=c[3], deep=0.0015 * z)
        trim(g, at(W, "neck", 0, 0, 0.000 if top[0] != "sweater" else 0.016), X(W, "neck")[:, 2], SKIN if top[0] in ("shirt", "dress") else None, only=TOP, near=0.066 * z)  # no further: a raised arm is above the neck too
        near = g.skin

        def skin(P, cls, pid):
            """an arm that lies against the body: the cloth has no seam there, yet the pen draws the inner edge of the arm, from a little under the armpit to the cuff.
            Of an arm that is folded before the body it draws the forearm, and not the upper arm behind it as well"""
            c, q = near(P, cls, pid)
            q = np.array(np.broadcast_to(q, len(P)), float)
            for i, ((a, d), (end, way, *_)) in enumerate(zip(arms, cuffs), 1):
                f = q == i
                v = sm(0.10, 0.45, (P[f] - a) @ d / (d @ d))
                if sleeve == 1:
                    o = sm(-0.2, 0.6, unit(d) @ unit(way))
                    v = np.where(np.asarray(c)[f] == SLEEVE["LR"[i - 1]], o + (1 - o) * sm(0.0, 0.35, (P[f] - a - d) @ way / (way @ way)), o * v)
                q[f] = (0.98, 0.65)[i - 1] * v * ((P[f] - end) @ way < 0)
            return np.where((c == SLEEVE["L"]) | (c == SLEEVE["R"]), TOP, c), q

        g.skin = skin
        return g

    def bare_(s):
        def f(W, pose):
            a, e, w = (at(W, k + s) for k in ("ua", "fa", "ha"))
            g = soft([limb(a, e, arm[0] * z, arm[1] * z, SKIN, k=0.02 * z), limb(e, w, arm[1] * z, arm[2] * z, SKIN, k=0.012 * z)], h=h * 0.72 * pose.get("fine", 1.0), lean=0)
            g.flesh = f"{name} {s}"  # no line at the wrist
            return g

        return f

    def hand(s):
        x = 1 if s == "L" else -1

        def f(W, pose):
            """thumb to the front, palm to the body, as it hangs. grip: -1 spread wide, 0 at rest, 1 a fist"""
            G, H_ = float(pose.get("grip_" + s, 0.0)), W["ha" + s]
            p = lambda *q: (H_ @ np.append(np.array(q) * [x, 1, 1], 1))[:3]
            u = (0.0115 + 0.001 * male) * (0.6 + 0.4 * b) * (5.6 / heads) ** 0.4 * 1.06  # a finger's half width times two
            L = [limb(p(0, 0, 0.012), p(0, 0, -0.010), arm[2] * z * 0.96, arm[2] * z * 0.92, SKIN, k=0.01 * z), ball(p(0, 0.001, -2.3 * u), np.array([0.78, 1.72, 1.9]) * u * z, SKIN, H_[:3, :3] / size @ np.diag([x, 1, 1]), k=0.008 * z)]
            bend = np.interp(G, (-1, 0, 1), (-4, 20, 86))
            for i in range(4):
                y0 = (-1.15 + 0.77 * i) * u
                l = (1.55, 1.75, 1.65, 1.30)[i] * u
                a, fan = np.radians(bend + 5 * i * (G > -0.5)), np.radians((i - 1.5) * np.interp(G, (-1, 0, 1), (13, 2, 0)))
                P, d = np.array([0, y0, -3.7 * u]), 0.0
                for j, k_ in enumerate((1.0, 0.95, 0.8)):
                    d += a * (0.75 if j == 0 else 1.0)
                    Q = P + l * k_ * np.array([-math.sin(d), math.sin(fan) * math.cos(d), -math.cos(d) * math.cos(fan)])
                    L.append(limb(p(*P), p(*Q), 0.50 * u * z * (1 - 0.06 * j), 0.45 * u * z * (1 - 0.08 * j), SKIN, k=0.0022 * z, pid=i + 1))
                    P = Q
            o, t = np.radians(np.interp(G, (-1, 0, 1), (52, 26, 34))), np.interp(G, (-1, 0, 1), (0.1, 0.25, 1.0))
            P = np.array([-0.2 * u, -1.35 * u, -1.5 * u])
            Q = P + 1.9 * u * np.array([-0.35 * t, -math.sin(o), -math.cos(o)])
            R_ = Q + 1.6 * u * np.array([-0.75 * t, -math.sin(o) * (1 - 0.9 * t), -math.cos(o)])
            L += [limb(p(*P), p(*Q), 0.66 * u * z, 0.52 * u * z, SKIN, k=0.006 * z, pid=6), limb(p(*Q), p(*R_), 0.52 * u * z, 0.44 * u * z, SKIN, k=0.002 * z, pid=6)]
            g = soft(L, k=0.004 * z, h=0.0030 * z, lean=0.0)
            g.flesh = f"{name} {s}"
            return g

        return f

    low = {"trousers": 1.0, "shorts": 0.50, "skirt": 0.0}[legs[0]] if legs else 0.0

    def leg_(s):
        def f(W, pose):
            a, k_, e = (at(W, n + s) for n in ("th", "sn", "ft"))
            bb = 0.5 + 0.5 * b
            t = np.array([0.044, 0.030, 0.026, 0.0185]) * bb
            L = [limb(a, k_, t[0] * z, t[1] * z, SKIN, k=0.02 * z), limb(k_ + (e - k_) * 0.02, k_ + (e - k_) * 0.35, t[1] * 0.96 * z, t[2] * 1.06 * z, SKIN, k=0.02 * z), limb(k_ + (e - k_) * 0.35, e, t[2] * z, t[3] * z, SKIN, k=0.015 * z)]
            g = soft(L, h=h * 0.72, lean=0)
            if socks:
                d = unit(k_ - e)
                near, edge = g.skin or (lambda P, cls, pid: (cls, pid)), 0.085 * z
                g.skin = lambda P, cls, pid: (lambda c, q, f_: (np.where(f_, SOCK, c), np.where(f_, 5, q)))(*near(P, cls, pid), (P - e) @ d < edge)
            return g

        return f

    def pants(W, pose):
        """seat and legs in one piece"""
        t = np.array([0.050, 0.039, 0.036, 0.034]) * (0.5 + 0.5 * b) * z
        L, cuffs = [ball(at(W, "pelvis", 0, 0.006, 0.002), np.array([hw + 0.046, 0.064, 0.056]) * (0.5 + 0.5 * b) * z, LEGS, X(W, "pelvis"))], []
        for s in "LR":
            a, k_, e = (at(W, n + s) for n in ("th", "sn", "ft"))
            if low < 1:
                c = a + (k_ - a) * 0.86
                L += [limb(a, a + (c - a) * 0.5, t[0], t[0], LEGS, k=0.03 * z), limb(a + (c - a) * 0.5, a + (c - a) * 1.2, t[0], t[1] * 1.28, LEG[s], k=0.008 * z)]
                cuffs.append((c, k_ - a, LEG[s]))
            else:
                L += [limb(a, k_, t[0], t[1], LEGS, k=0.03 * z), limb(k_, e + (e - k_) * 0.2, t[2], t[3], LEG[s], k=0.02 * z)]
                cuffs.append((e, e - k_, LEG[s]))
        g = soft(L, h=h * 0.85, lean=0)
        for c in cuffs:
            trim(g, *c[:2], LIN, only=c[2])
        if not out_:
            trim(g, at(W, "pelvis", 0, 0, 0.034), X(W, "pelvis")[:, 2], TOP, only=LEGS, near=0.13 * z)
        near = g.skin
        g.skin = lambda P, cls, pid: (lambda c, q: (np.where((c == LEG["L"]) | (c == LEG["R"]), LEGS, c), q))(*near(P, cls, pid))
        return g

    def shoe(s):
        i = 0 if s == "L" else 1

        def f(W, pose):
            (*_, tip), A = (pose.get("feet") or ((0, 0, 0, 0),) * 2)[i][:4], W["ft" + s]
            zf = (pose.get("feet") or ((0, 0, 0, 0),) * 2)[i][2]
            p = lambda *q: (A @ np.append(q, 1))[:3]
            k_ = (0.55 + 0.45 * b) * (5.6 / heads) ** 0.5
            Y = A[:3, :3] / size
            B = Y @ rot(-tip if tip > 0 and zf < 0.01 else -0.4 * tip)[:3, :3]  # the toes stay on the ground while the heel rises
            w = 0.0245 * k_
            c = p(0, -ball_, -sole + w * 0.66)
            L = [
                ball(p(0, heel * 0.25, -sole + w * 0.78), np.array([0.84, 1.15, 0.80]) * w * z, SHOE, Y, k=0.02 * z),
                limb(p(0, 0, -sole + w * 1.0), c, 0.84 * w * z, 0.74 * w * z, SHOE, k=0.02 * z),
                ball(c + B @ [0, -0.55 * w * z, 0], np.array([1.0, 1.28, 0.66]) * w * z, SHOE, B, k=0.02 * z),
                limb(p(0, 0.002, -0.014), p(0, 0, 0.004), 0.021 * k_ * z, 0.021 * k_ * z, SHOE, k=0.012 * z),
            ]
            return soft(L, h=0.0062 * z, lean=0)

        return f

    live = {"head": head}
    if style != "none":
        live["hair"] = mop
    live["trunk"] = trunk
    for s in "LR":
        if sleeve < 1:
            live["arm" + s] = bare_(s)
        live["hand" + s], live["shoe" + s] = hand(s), shoe(s)
        if low < 1 or socks:
            live["leg" + s] = leg_(s)
    if low:
        live["pants"] = pants

    if glasses:

        def rims(W, pose):
            g = M()
            for (e, n), x in zip(EYES, (1, -1)):
                c, n = e[0] + unit(n[0]) * 0.10 * r, unit(n[0] + [0, -0.5, 0])
                t = unit(np.cross([0, 0, 1.0], n)) * x
                v = np.cross(n, t) * np.sign(np.cross(n, t)[2])
                a = np.linspace(0, 2 * np.pi, 25)
                g.join(tube(c + np.outer(np.cos(a), t) * 0.27 * r + np.outer(np.sin(a), v) * 0.25 * r, 0.020 * r, FRAME, 1, 6, False))
                g.join(tube(np.array([c + t * 0.27 * r * x * (1 if t[0] * x > 0 else -1), hz(x * 1.02, 0.0, -0.10)]), 0.018 * r, FRAME, 2, 6))
            return M().join(g, W["head"])

        live["glasses"] = rims

    p = Puppet(name, J, [], live, solve)
    p.hangs = []

    def skirt():
        c, lining = (TOP, m("lining", tuple(0.60 * v for v in top[1]))) if long else (LEGS, m("lining", tuple(0.60 * v for v in legs[1])))
        SHUT = m("shut", tuple(0.42 * v for v in (top if long else legs)[1]), kind="inside")
        d = (1.25 * th if top[0] == "coat" else (1.02 if kid > 0.58 else 1.26 + 0.24 * age) * th)
        q, a = np.linspace(0, 1, 9)[:, None], np.linspace(0, 2 * np.pi, 22, endpoint=False)
        ring, flare = np.stack([-np.sin(a), -np.cos(a), 0 * a], 1), 0.36 if top[0] == "coat" else 0.60 + 0.45 * kid - 0.24 * age  # to the front at 0
        bb, top_ = (0.5 + 0.5 * b) * over_, 0.026 + 0.02 * kid
        wide = bb * np.stack([(hw + 0.040) * (1 + flare * q**0.8), 0.056 * (1 + (flare + 0.45) * q**0.8)], -1) * (1 + 0.09 * q * np.cos(7 * a))[..., None]
        r_ = np.hypot(wide[..., 0] * ring[:, 0], wide[..., 1] * ring[:, 1])[..., None]
        side = np.stack([np.clip(0.5 + x * 0.8 * ring[:, 0], 0, 1) for x in (1, -1)])
        sq = lambda v: np.sign(v) * np.abs(v) ** 0.7
        D, U_ = lambda f: np.stack([0 * f, -np.sin(f), -np.cos(f)], -1), lambda f: np.stack([0 * f, -np.cos(f), np.sin(f)], -1)

        def cone(pose):
            """the skirt as it wants to hang. Legs that stand or walk: a bell that the forward thigh pushes in front and the other one behind. Thighs that are lifted: its front lies on the lap
            and falls from the knees, its back lies under them, and nothing of it goes into the ground"""
            W = p.W if getattr(p, "W", None) else p.world(pose or p.rest)
            A = W["pelvis"]
            I = np.linalg.inv(A)
            kn = [(I @ W["sn" + s][:, 3])[:3] for s in "LR"]
            u = np.array([unit(k_ - J["th" + s][1]) for k_, s in zip(kn, "LR")])
            fwd, upw = unit(I[:3, :3] @ -W["root"][:3, 1]), unit(I[:3, :3] @ [0, 0, 1.0])
            level = math.atan2(-fwd[1], -fwd[2])  # the angle, from straight down towards the front, at which a thigh lies level
            f = np.arctan2(-u[:, 1], -u[:, 2])
            w = side * np.exp(4 * np.outer(f, 1.0 * (ring[:, 1] < 0) - 1.0 * (ring[:, 1] >= 0)) * np.abs(ring[:, 1]))
            along = unit((w[0, :, None] * u[0] + w[1, :, None] * u[1]) / w.sum(0)[:, None])
            s_ = d * q[..., None]
            line_ = along * np.minimum(s_, 0.96 * th) - upw * np.maximum(s_ - 0.96 * th, 0)
            t = np.cross([0, 0, -1.0], along)  # the ring turns as the cloth does, from straight down to where it goes
            e = ring + np.cross(t, ring) + np.cross(t, np.cross(t, ring)) / np.maximum(1 - along[:, 2:], 0.05)
            k_ = np.clip(3 * q, 0, 1)[..., None]
            P = unit(ring * (1 - k_) + e * k_) * r_ + line_ + [0, 0.006, top_]
            wf, wb = side * np.exp(4 * f)[:, None], side * np.exp(-4 * f)[:, None]
            ff, fb = (wf * f[:, None]).sum(0) / wf.sum(0), np.minimum((wb * f[:, None]).sum(0) / wb.sum(0), level)
            L = np.clip((ff - level + math.radians(62)) / math.radians(48), 0, 1)
            L = (L * L * (3 - 2 * L))[None, :, None]
            if L.max() > 0:
                hip, rho, s_ = np.array([0, 0, -0.005]), 0.050 * bb, s_ + 0.02
                lap = hip + D(ff) * np.minimum(s_, th) + U_(ff) * rho - upw * np.maximum(s_ - th, 0) + D(ff) * np.clip(s_ - th, 0, rho)
                v = np.clip(s_ / 0.11, 0, 1)
                seat = (np.array([0, wide[0, 0, 1], top_]) * (1 - v) + (hip + [0, 0.02, 0] - U_(fb) * rho) * v) + D(fb) * np.clip(s_ - 0.11, 0, th - 0.06) - upw * np.maximum(s_ - th - 0.05, 0)
                m = (0.5 - 0.5 * sq(-ring[:, 1]) + 0.10 * np.abs(ring[:, 0]) ** 2)[None, :, None]
                x = sq(ring[:, 0]) * ((hw + 0.046) * bb + (max(abs(kn[0][0]), abs(kn[1][0])) - hw) * np.clip(s_[..., 0] / th, 0, 1))
                P = P * (1 - L) + (lap * (1 - m) + seat * m + x[..., None] * [1, 0, 0]) * L
            low_ = (P @ A[:3, :3].T)[..., 2] + A[2, 3] - W["root"][2, 3] - 0.005 * z
            P = P - upw * np.minimum(low_, 0)[..., None] / z
            return P, (0.45 * (1 - q) ** 1.5 * (1 - L[..., 0]) + (0.6 - 0.35 * q) * L[..., 0]).ravel()

        def rest_on(Q):
            """sitting, the cloth beside the thighs lies spread on the seat and close to them, it does not sag through it like a bag"""
            W, Q = p.W, np.array(Q, float)
            a, b_ = (np.mean([W[k + s][:3, 3] for s in "LR"], 0) for k in ("th", "sn"))
            right, h = W["root"][:3, 0] / np.linalg.norm(W["root"][:3, 0]), (b_ - a) * [1, 1, 0]
            up = math.degrees(math.atan2(np.linalg.norm(h), a[2] - b_[2]))  # 90: the thighs lie level
            on_ = float(np.interp(up, (55, 78, 104, 122), (0, 1, 1, 0)))
            if on_ > 0:
                t = ((Q - a) @ h) / (h @ h)
                on_ = on_ * np.clip((1.12 - t) / 0.14, 0, 1)
                side_, lim = (Q - a) @ right, (hw + 0.052) * bb * z
                Q += ((np.sign(side_) * np.maximum(np.abs(side_) - lim, 0) * -0.62) * on_)[..., None] * right
                low = a[2] + (b_[2] - a[2]) * np.clip(t, 0, 1.1) - 0.050 * bb * z
                Q[..., 2] += np.maximum(low - Q[..., 2], 0) * on_
            g, e = sheet(Q, c, 0, lining, True, th=0.004 * z), 0.35 * Q[-2] + 0.65 * Q[-1]
            n = unit(np.cross(np.roll(e, -1, 0) - e, e - e.mean(0)).sum(0))  # shut from inside, near the hem: whatever she does, all there is to see is dark
            n = n if n @ (Q[-1].mean(0) - Q[0].mean(0)) > 0 else -n
            e = np.vstack([e, 0.55 * e.mean(0) + 0.45 * Q[0].mean(0)])
            g.add(e, np.array([[i, (i + 1) % 22, 22] for i in range(22)]), SHUT, 90, np.repeat(n[None], 23, 0))
            return g

        return dict(name="skirt", joint="pelvis", P=cone, pin=2, wrap=True, stiff=0.45, air=2.0, fall=0.6, skin=rest_on,
                    hits=[("th" + s, (0, 0, 0), (0, 0, -th), 0.050 * (0.5 + 0.5 * b)) for s in "LR"])

    if long or (legs and legs[0] == "skirt"):
        p.hangs.append(skirt())
    bare = [("head", tuple(hz(0, 0.1, 0.0)), tuple(hz(0, 0.1, 0.1)), 1.12 * r), ("chest", (0, 0.004, -0.02), (0, 0.004, 0.05), bust[1] * 1.15 * over_)]

    def strand(n, a, d, w, tip=0.02, thick=0.5, bumps=0, hat=None, **k):
        """hair that swings: from a down along d, w wide. hat: from where it hangs under a hat"""
        q = np.linspace(0, 1, 9)[:, None]
        P = np.asarray(hz(*a)) + q * np.asarray(d, float) * r
        place = (lambda pose: np.asarray(hz(*hat)) + q * np.asarray(d, float) * r if "hat" in pose else P) if hat else P

        def f(Q):
            e = np.linspace(0, 1, 25)
            g = np.stack([np.interp(e, q[:, 0], Q[:, i]) for i in range(3)], 1)
            fat = np.interp(e, (0, 0.15, 0.6, 1), (0.7, 1, 0.85, tip)) * (1 + 0.16 * np.cos(e * bumps * 2 * np.pi) * (e < 0.9) if bumps else 1)
            return tube(g, fat * w * r * z, HAIR, 7, 12)

        p.hangs.append(dict(name=n, joint="head", P=place, pin=1, stiff=0.30, air=1.6, fall=0.8, hits=bare, skin=f, **k))

    if style == "pony":
        strand("pony", (0, 1.06, 0.52), (0, 1.0, -2.6), 0.34, hat=(0, 1.04, -0.06))
    if style == "braids":
        for s, x in (("L", 1), ("R", -1)):
            strand("braid" + s, (x * 0.92, 0.42, -0.55), (x * 0.45, 0.10, -2.5), 0.22, 0.25, bumps=5)
    if style == "long":
        for i, x in enumerate((-0.86, -0.46, 0.0, 0.46, 0.86)):
            strand(f"long{i}", (x * 0.92, 0.98 - 0.62 * x * x, -0.10), (x * 0.25, 0.30, -3.0 - 0.2 * (i % 2)), 0.36)
    if scarf:
        live["scarf"] = lambda W, pose: M().join(tube(np.array([[math.cos(t) * 0.058 * (0.6 + 0.4 * b), 0.004 + math.sin(t) * 0.050, 0.014 + 0.006 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 21)]), 0.021, SCARF, 1, 10, False), W["neck"])
        u_, v_ = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-1, 1, 5), indexing="ij")
        p.hangs.append(dict(name="tail", joint="neck", P=np.stack([0.045 + 0.02 * v_ + 0.03 * u_, 0.052 + 0.10 * u_, 0.01 - 0.17 * u_ + 0 * v_], -1), pin=1, stiff=0.12, air=3.2, fall=0.7, skin=lambda Q: sheet(Q, SCARF, 0, SCARF, th=0.006 * z)))

    def feet(W, pose):
        """where each foot is, in the world, and whether it stands on the ground"""
        return [((W["root"] @ np.append(sole_(pose, i)[2], 1))[:3], (q := (pose.get("feet") or ((0, 0, 0, 0),) * 2)[i])[2] + q[1] * pose.get("climb", 0.0) < 0.006) for i in (0, 1)]

    p.feet, p.rest = feet, dict(STAND)
    p.poses = [POSES[k] for k in ("sit", "wave", "hold", "crouch", "floor", "sleep")] + [dict(gait(t, k, size), at=(0, 0, 0)) for k, t in (("walk", 0.30), ("run", 0.20))]
    p.close = ("head", tuple(hz(0, -0.3, -0.18)), 4.2 * r * size)
    p.crown, p.mouth = ("head", tuple(hz(0, 0.06, 1.27))), ("head", tuple(hz(0, -1.06, -0.74)))
    p.palm = {s: ("ha" + s, (-x * 0.013, -0.010, -0.034)) for s, x in (("L", 1), ("R", -1))}  # st.at(*girl.palm["R"], "girl"): what the hand holds is here
    p.scene, p.K = dict(old=0.0), dict(r=r, size=size, heads=heads, leg=leg, shoulder=S, arm=up + fore, chest0=chest0, hands0=hands0)
    return p


# hips: the pelvis moved (left, back, up). pelvis torso neck head: (down, tilt, to its left) in degrees. feet: left and right, each (sideways, back, up, heel lifted in degrees), counted from where
# it stands. hand_L hand_R: how far the hand is from where it hangs, (left, back, up), as if the body stood straight; it goes with the chest. hold_R: a place in the world instead (see reach).
# palm: turns of the wrist, grip: -1 spread, 0, 1 a fist. elbow_L: which way it points. The face: eyes brow wide look tear glad as the animals have them, smile -1..1, mouth 0..1 open, blush
STAND = dict(hips=(0, 0, 0), eyes=1.0, brow=0.0, wide=0.0, look=(0.0, 0.0), tear=0.0, smile=0.2, mouth=0.0, blush=0.0, grip_L=0.0, grip_R=0.0, feet=((0.0, 0.0, 0.0, 0.0),) * 2, apart=0.0,
             elbow_L=(0.35, 1.0, -0.35), elbow_R=(-0.35, 1.0, -0.35))  # fmt: skip
STAND.update({k: (0.0, 0.0, 0.0) for k in ("pelvis", "torso", "neck", "head", "hand_L", "hand_R", "palm_L", "palm_R")})
# fmt: off
POSES = {k: {**STAND, **p} for k, p in dict(
    stand=dict(),
    sit=dict(hips=(0, 0.02, -0.205), torso=(4, 0, 0), feet=((0, -0.19, 0, 0), (0, -0.19, 0, 0)), hand_L=(-0.07, -0.13, 0.085), hand_R=(0.07, -0.13, 0.085), palm_L=(-60, 0, 0), palm_R=(-60, 0, 0)),
    floor=dict(hips=(0, 0.10, -0.415), pelvis=(-14, 0, 0), torso=(26, 0, 0), head=(-8, 0, 0), feet=((0, -0.14, 0, 0), (0, -0.14, 0, 0)), hand_L=(-0.10, -0.21, 0.13), hand_R=(0.10, -0.21, 0.13), grip_L=0.3, grip_R=0.3),
    kneel=dict(hips=(0, 0.02, -0.365), torso=(2, 0, 0), feet=((0.0, 0.13, 0.02, 86), (0.0, 0.13, 0.02, 86)), hand_L=(-0.07, -0.12, 0.05), hand_R=(0.07, -0.12, 0.05), palm_L=(-50, 0, 0), palm_R=(-50, 0, 0)),
    crouch=dict(hips=(0, 0.04, -0.33), pelvis=(10, 0, 0), torso=(26, 0, 0), head=(-16, 0, 0), feet=((0.01, -0.02, 0, 22), (-0.01, 0.03, 0, 34)), hand_L=(-0.06, -0.19, 0.06), hand_R=(0.06, -0.19, 0.06), apart=0.6),
    sleep=dict(hips=(0, 0.06, -0.405), pelvis=(-6, 0, 0), torso=(34, 0, 0), neck=(26, 0, 0), head=(16, 8, 0), eyes=0.0, feet=((0, -0.12, 0, 0), (0, -0.12, 0, 0)), hand_L=(-0.14, -0.20, 0.17), hand_R=(0.14, -0.20, 0.17), grip_L=0.4, grip_R=0.4),
    wave=dict(hand_R=(-0.10, -0.05, 0.43), elbow_R=(-1.0, 0.3, -0.8), palm_R=(0, 0, 80), grip_R=-1.0, head=(-4, 6, 0), smile=0.8, mouth=0.35),
    point=dict(hand_R=(-0.02, -0.34, 0.33), elbow_R=(-0.6, 0.4, -0.8), torso=(0, 0, 12), grip_R=0.25, head=(-4, 0, 0)),
    hold=dict(hand_L=(-0.075, -0.17, 0.155), hand_R=(0.075, -0.17, 0.155), palm_L=(-20, 0, 0), palm_R=(-20, 0, 0), elbow_L=(0.7, 0.8, -0.6), elbow_R=(-0.7, 0.8, -0.6), grip_L=0.3, grip_R=0.3, head=(12, 0, 0)),
    cheer=dict(hand_L=(0.07, -0.03, 0.54), hand_R=(-0.07, -0.03, 0.54), elbow_L=(1, 0.2, -0.3), elbow_R=(-1, 0.2, -0.3), grip_L=-0.8, grip_R=-0.8, head=(-14, 0, 0), torso=(-6, 0, 0), smile=1.0, mouth=0.8),
    bow=dict(hips=(0, 0.05, -0.004), pelvis=(24, 0, 0), torso=(22, 0, 0), neck=(6, 0, 0), eyes=0.0, hand_L=(-0.045, -0.172, 0.04), hand_R=(0.045, -0.172, 0.04)),
    think=dict(hand_R=(0.13, -0.10, 0.34), elbow_R=(-0.5, 0.2, -1), palm_R=(-30, 0, 20), grip_R=0.6, hand_L=(-0.15, -0.14, 0.16), elbow_L=(0.6, 0.5, -1), head=(6, 8, -6), look=(0.3, 0.6)),
    hide=dict(hand_L=(-0.08, -0.13, 0.38), hand_R=(0.08, -0.13, 0.38), elbow_L=(0.5, -0.4, -1), elbow_R=(-0.5, -0.4, -1), palm_L=(0, 0, 70), palm_R=(0, 0, -70), head=(22, 0, 0), torso=(12, 0, 0), eyes=0.0, brow=-0.9),
    call=dict(hand_L=(-0.06, -0.12, 0.37), hand_R=(0.06, -0.12, 0.37), elbow_L=(1, 0.1, -0.5), elbow_R=(-1, 0.1, -0.5), palm_L=(0, 0, 40), palm_R=(0, 0, -40), head=(-10, 0, 0), torso=(-4, 0, 0), mouth=0.9, brow=-0.2),
).items()}
# fmt: on

# one full round of both legs: its length in heights at a middling size, how long a foot is down, seconds, lift of the foot, bounce, lean
GAITS = dict(walk=(0.84, 0.60, 1.02, 0.045, 0.012, 3), run=(1.75, 0.34, 0.64, 0.13, 0.030, 15), sneak=(0.56, 0.68, 1.70, 0.075, 0.010, 16))


def add(pose, **more):
    """a little on top of a pose: add(p, head=(0, 0, -40), smile=.5). Only eyes are set, not added: 0 shuts them, 1 is open, -.3 narrows them"""
    p = dict(pose)
    for k, v in more.items():
        p[k] = tuple(np.add(p.get(k, (0, 0, 0)), v)) if np.ndim(v) else v if k == "eyes" and v >= 0 else p.get(k, float(k == "eyes")) + v
    return p


def mirror(pose):
    """the same pose the other way round"""
    q = {}
    for k, v in pose.items():
        n = k[:-1] + {"L": "R", "R": "L"}[k[-1]] if k[-2:] in ("_L", "_R") else k
        q[n] = (v[0], -v[1], -v[2]) if k in ("turn", "pelvis", "torso", "neck", "head") or k.startswith("palm") else (-v[0], *v[1:]) if k in ("hips", "look") or k.startswith(("hand", "elbow", "knee")) else v
    if "feet" in q:
        q["feet"] = tuple((-f[0], *f[1:]) for f in q["feet"][::-1])
    return q


def gait(t, kind="walk", size=1.5, speed=None, at=(0, 0, 0), heading=0.0, slope=0.0, stop=None, to=None, phase=0.0, swing=1.0, beat=None):
    """the pose at second t of somebody who goes along -Y, turned by heading degrees (90: to the right). speed in units a second; left out, the one that suits the size.
    stop: from this second on they slow down, and the last step closes beside the other foot; to: the place where they then stand, instead of at, where they are at second 0.
    slope: degrees uphill. swing: of the arms, 0 for hands that are busy. beat: seconds from one step to the next, to walk with music: a foot comes down at second 0 and on every beat
    after it, and stop moves by up to half a step for that"""
    far, duty, T_, lift, bounce, lean = GAITS[kind]
    own = far * size / (T_ * math.sqrt(size / 1.6))
    v = (far * size / (2 * beat) if beat else own) if speed is None else speed
    far = 2 * beat * v if beat and v > 0 else far * (v / own) ** 0.6 * size if v > 0 else far * size  # faster: longer steps and more of them
    end, q = 0.55 if kind != "run" else 0.75, 0.0
    if beat and stop is not None:
        stop = max(round((stop + end / 2) / beat - duty) + duty, duty) * beat - end / 2
    d = v * t
    if stop is not None:
        q = min(max((t - stop) / end, 0), 1)
        d = v * min(t, stop) + v * end * (q - q * q / 2)
        last = v * stop + v * end / 2
        phase = duty / 2 - last / far  # so that it ends with one foot under the body and the other passing it
    a = math.radians(heading)
    way = np.array([math.sin(a), -math.cos(a), climb := math.tan(math.radians(slope))])
    here = np.asarray(at, float) + way * d if stop is None or to is None else np.asarray(to, float) - way * (last - d)
    go = (1 - q) ** 0.7 if stop is not None else 1.0
    n, feet, c = d / far + phase, [], []
    for o in (0.0, 0.5):
        u = (n + o) % 1
        if u < duty:  # on the ground: the body goes over it
            f = (duty / 2 - u) * far
            heel_ = np.interp(u / duty, (0, 0.16, 0.62, 1), (-22, 0, 0, 46 if kind != "run" else 58)) if kind != "sneak" else np.interp(u / duty, (0, 0.7, 1), (10, 0, 34))
            z = 0.0
        else:
            w = (u - duty) / (1 - duty)
            f = (-duty / 2 + w * (w * (3 - 2 * w)) ** 0.15 * duty + 0.0) * far
            heel_ = np.interp(w, (0, 0.45, 1), (46, 20, -22)) if kind == "walk" else np.interp(w, (0, 0.35, 0.8, 1), (58, 78, 6, -14)) if kind == "run" else np.interp(w, (0, 0.4, 1), (34, 24, 10))
            z = lift * math.sin(math.pi * min(w, 1)) ** 0.9 * (1 + 0.6 * (kind == "run") * (1 - w)) * (go if stop is not None else 1)
        feet.append((0.0, -f / size, z + f / size * climb, heel_ * go))
        c.append(f / size)
    # c: how far each foot is in front; the arms go the other way round
    w = c[0] / max(duty * far / size / 2, 1e-6)  # +1 left foot in front
    w = float(np.clip(w, -1.1, 1.1)) * go
    bob = bounce * math.cos(4 * math.pi * (n - duty / 2)) * (1 if kind != "run" else -1)
    p = dict(STAND, at=tuple(here), turn=(0, 0, heading), feet=tuple(feet), climb=climb)
    side = math.cos(2 * math.pi * (n - duty / 2)) * go  # 1 on the left foot, -1 on the right: the weight goes over it, the other hip sinks, the shoulders make up for it
    p["hips"] = (0.014 * side, 0.0, (bob - bounce * 1.2) * go - 0.012 * (kind == "sneak") * 4 * go)
    p["pelvis"] = (lean * 0.35 * go, -3.0 * side, -7 * w)
    p["torso"] = (lean * 0.65 * go, 4.0 * side, 15 * w if kind != "sneak" else 6 * w)
    p["head"] = (-lean * 0.55 * go, 0, -7 * w)
    s = swing * (1.0 if kind != "sneak" else 0.35)
    for k, x, g in (("L", 1, -w), ("R", -1, w)):
        if kind == "run":
            p["hand_" + k] = (-x * 0.045 * max(g, 0) * s, lerp(0, -0.055 - 0.13 * g, go) * s, lerp(0, 0.150 + 0.085 * g, go) * s)
            p["elbow_" + k], p["grip_" + k] = (x * 0.35, 1.0, -0.2), 0.75 * go
        else:
            p["hand_" + k] = (-x * (0.045 * max(g, 0) + 0.02 * min(g, 0)) * s, (-0.02 - 0.115 * g) * s * go, (0.012 + 0.030 * g * g + 0.016 * g) * s * go)
    return p


def change(a, b, u, size=1.5):
    """from pose a to pose b while u goes 0..1: the body eases over, the feet step one after the other instead of sliding. If b has a place or a turn of its own it goes there, turning the short way"""
    u = min(max(u, 0.0), 1.0)
    e = u * u * (3 - 2 * u)
    q = {**a, **{k: lerp(a.get(k, STAND.get(k, v)), v, e) if not isinstance(v, bool) else v if u > 0.5 else a.get(k, False) for k, v in b.items() if k not in ("feet", "at", "turn")}}
    A, B = a.get("feet", STAND["feet"]), b.get("feet", STAND["feet"])
    at, t0 = np.array(a.get("at", (0, 0, 0)), float), np.array(a.get("turn", (0, 0, 0)), float)
    t1 = t0 + (np.array(b.get("turn", t0), float) - t0 + 180) % 360 - 180
    go = np.array(b.get("at", at), float) - at
    R0, R1, R = (rot(*t)[:3, :3] for t in (t0, t1, t0 + (t1 - t0) * e))
    P = [0, 0]
    far = [np.linalg.norm(R1 @ np.array([(1 - 2 * i) * 0.055 + B[i][0], B[i][1], 0]) * size + go - R0 @ np.array([(1 - 2 * i) * 0.055 + A[i][0], A[i][1], 0]) * size) for i in (0, 1)]
    for n, i in enumerate(sorted((0, 1), key=lambda i: -far[i])):
        s = min(max((u - 0.36 * n) / 0.60, 0.0), 1.0)
        s = s * s * (3 - 2 * s)
        x = (1 - 2 * i) * 0.055
        p, r_ = R0 @ np.array([x + A[i][0], A[i][1], A[i][2]]) * size, R1 @ np.array([x + B[i][0], B[i][1], B[i][2]]) * size + go
        f = R.T @ (p + (r_ - p) * s - go * e) / size
        P[i] = (f[0] - x, f[1], f[2] + min(0.3 * far[i] / size, 0.05) * math.sin(math.pi * s), lerp(A[i][3], B[i][3], s) + 30 * min(far[i] / size * 6, 1) * math.sin(math.pi * s) * (s < 1))
    return dict(q, feet=tuple(P), at=tuple(at + go * e), turn=tuple(t0 + (t1 - t0) * e))


def reach(pup, pose, side, where, u=1.0, palm=None, grip=None, elbow=None):
    """the hand goes to a place in the world: at u 0 it is where the pose has it, at 1 it is there, and it is the palm that lies on it, not the wrist. palm: the way the palm looks, (0, 0, -1) to
    lay it on a head, (0, 0, 1) to hold something out. elbow: the way it points; by itself it is behind a hand that hangs, under one that is held out, in front under one that is up, and out to the side when the arm is folded: a cup, a lamp, an
    umbrella before the chest. Behind the forearm the rest of the arm would be lost.
    Only the arm moves: whoever stands too far away has to step nearer or bend first"""
    q, K, h, e = dict(pose), pup.K, "hand_" + side, "elbow_" + side
    if palm is not None:
        q["face_" + side] = tuple(np.array(palm, float) * u)
    if grip is not None:
        q["grip_" + side] = lerp(pose.get("grip_" + side, 0.0), grip, u)
    j, off = pup.palm[side]
    full, out = dict(q, **{"face_" + side: palm} if palm is not None else {}), 0.35 if side == "L" else -0.35
    for _ in range(4):  # the palm turns with the arm, so step by step
        d = K["hands0"][side] + full.get(h, (0, 0, 0)) - K["chest0"] - pup.J["ua" + side][1]
        far = np.linalg.norm(d)
        d = d / far
        full[e] = elbow or (out * (2.2 - 1.2 * sm(0.55, 0.95, far / K["arm"])), 0.3 - d[2], d[1] - 0.5)
        W = pup.world(full)
        d = np.asarray(where, float) - (W[j] @ np.append(off, 1))[:3]
        a = (np.linalg.inv(W["chest"]) @ np.append(W[j][:3, 3] + d, 1))[:3]
        full[h] = tuple(a + K["chest0"] - K["hands0"][side])
    q[h], q[e] = tuple(lerp(pose.get(h, (0, 0, 0)), full[h], u)), tuple(lerp(pose.get(e, (out, 1.0, -0.35)), full[e], u))
    return q


# things they wear or lose ---------------------------------------------------------------------------
def hat(name="hat", kind="straw", col=None, band=None, r=0.115):
    """a hat by itself: on a head, in a hand, in the wind. kind: straw, cap. band: its ribbon, or the peak of a cap. r: whom it fits, hat(r=girl()), or the radius of a head.
    st.pose("hat", on(st.cast["girl"]))  or a place of its own, dict(at=.., turn=..)"""
    c = lambda n, v: mat(f"{name} {n}", v, ink=tuple(0.45 * t for t in v), smooth=True)
    own = dict(straw=((236, 206, 138), (196, 74, 62)), cap=((74, 100, 146), (60, 82, 124)))[kind]
    STRAW, BAND = c("straw", col or own[0]), c("band", band or own[1])
    q = 1.24 * (r.K["r"] * r.K["size"] if hasattr(r, "K") else r)
    if kind == "straw":
        g = M().join(lathe([(0.001, 0.86 * q), (0.55 * q, 0.84 * q), (0.86 * q, 0.62 * q), (1.0 * q, 0.10 * q), (1.10 * q, 0.02 * q), (1.78 * q, -0.10 * q), (1.82 * q, -0.13 * q), (1.74 * q, -0.14 * q), (1.0 * q, -0.02 * q), (0.9 * q, 0.02 * q)], 72, STRAW))
        g.skin = lambda P, cls, pid: (lambda f: (np.where(f, BAND, cls), np.where(f, 3, pid)))((P[:, 2] > 0.05 * q) & (P[:, 2] < 0.27 * q) & (np.hypot(P[:, 0], P[:, 1]) < 1.07 * q))
    else:
        g = M().join(lathe([(0.001, 0.74 * q), (0.5 * q, 0.69 * q), (0.88 * q, 0.44 * q), (1.0 * q, 0.06 * q), (1.02 * q, -0.20 * q), (0.98 * q, -0.22 * q), (0.92 * q, -0.16 * q)], 64, STRAW))
        g.join(sphere(0.07 * q, BAND, 5), T(0, 0, 0.75 * q))
        a = np.linspace(-1.15, 1.15, 15)
        rim = [(0.90 * q * math.sin(t), -0.90 * q * math.cos(t)) for t in a] + [(1.02 * q * math.sin(t) * 1.02, -1.02 * q * math.cos(t) - 0.62 * q * math.cos(t / 1.15 * np.pi / 2) ** 0.7) for t in a[::-1]]
        g.join(plate(rim, 0.05 * q, BAND, 4), T(0, 0.04 * q, 0.07 * q, rx=-76))  # its inner edge inside the crown, or a slit stays open

    def place(s, pup):
        H_ = s["M"] if "M" in s else T(*s.get("at", (0, 0, 0)), *s.get("turn", (0, 0, 0)))
        if "on" in s and isinstance(s["on"].now, dict):  # the hair of whoever wears it goes inside
            s["on"].now = dict(s["on"].now, hat=np.linalg.inv(s["on"].W["head"]) @ H_)
        return {"root": H_}

    p = Puppet(name, {"root": (None, (0, 0, 0))}, [("body", "root", g)], {}, place)
    p.rest = dict(at=(0, 0, 0), turn=(0, 0, 0))
    return p


def on(pup, tilt=(-10, 0, 0), up=0.0):
    """the pose of a hat that sits on this head, pushed back by tilt; the hair is tucked in while it does. Off it goes: dict(M=rig.between(on(girl)["M"], on(crow)["M"], u, high=.6, spin=(0, 0, 360)))"""
    K = pup.K
    A = pup.W["head"]
    R = np.eye(4)
    R[:3, :3] = A[:3, :3] / np.linalg.norm(A[:3, 0])
    R[:3, 3] = (A @ np.array([0, 0.14 * K["r"], (0.52 + 0.46 + up) * K["r"], 1]))[:3]
    return dict(M=R @ rot(*tilt), on=pup)
