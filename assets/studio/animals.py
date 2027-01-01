"""Animals that can act. beast() goes on four legs: one soft skin over a few joints, made anew for every drawing. Birds are in birds.py.

  from animals import *                                        in cast.py
  def fox(): return beast("fox", **FOX)                        take the nearest animal, change its numbers, look at  film.py sheet fox
  def kitten(): return beast("kitten", **dict(CAT, size=.16, skull=.27, coat=(96, 90, 104)))
  st.pose(gait(t, "walk", .42, stop=2, to=(0, 0, 0)))          walk, trot, run, hop (rabbits). Feet stay where they land; the number is the size
  st.pose(jump(t, (0, 0, 0), (1, 0, .5), .42))                 from a stand to a stand, up on a wall as well; gait(.., "run", leap=(1, .4)) clears a brook
  st.pose(change(POSES["stand"], POSES["sit"], (t - 3) / .7))  the feet step, they do not slide
  st.pose(dict(POSES["sit"], head=(0, 0, 40), eyes=.1))        stand sit lie sleep curl tuck graze stalk leap, howl snarl cower bow; motion.at blends them, mirror() turns them round
Lengths are in shoulder heights, `size` is that height in units. It faces -Y."""

import math
import numpy as np
from geo import *
from cel import pen, dab
from rig import Puppet, rot, ik2
from motion import lerp, path, sm

__all__ = "beast gait jump change add mirror POSES STAND GAITS FOX CAT DOG DEER SHEEP RABBIT BEAR WOLF FAWN".split()

# fmt: off
FOX = dict(size=0.42, long=0.98, chest=0.215, belly=0.175, rump=0.19, neck=(0.33, 40), skull=0.215, snout=(0.2, 0.06), cheeks=0.62, bib=1,
    ears=('point', 0.115, 0.3, 24), eye=(0.034, 0.046), sock=0.36, tail=('bush', 0.95, 0.14), nose=((58, 42, 46), 0.028),
    coat=(222, 126, 66), under=(250, 238, 214), socks=(84, 58, 58), tip=(250, 240, 222), ink=(96, 46, 36), white=0.55)
CAT = dict(size=0.26, long=0.92, chest=0.2, belly=0.19, rump=0.2, neck=(0.24, 52), skull=0.235, snout=(0.04, 0.08), cheeks=0.1, bib=0,
    ears=('point', 0.105, 0.2, 20), eye=(0.044, 0.056), iris=(206, 196, 96), sock=0.13, tail=('rope', 1.05, 0.048),
    nose=((206, 132, 126), 0.023), coat=(104, 98, 112), under=(246, 240, 232), socks=(246, 240, 232), ink=(48, 40, 54), white=0.35)
DOG = dict(size=0.48, long=0.9, chest=0.25, belly=0.205, rump=0.215, neck=(0.28, 55), skull=0.235, snout=(0.14, 0.088), cheeks=0.25,
    bib=0, ears=('point', 0.085, 0.16, 26), eye=(0.03, 0.034), sock=0.17, tail=('curl', 0.62, 0.095), nose=((58, 42, 46), 0.036),
    coat=(224, 160, 92), under=(252, 242, 222), socks=(252, 242, 222), ink=(104, 62, 40), white=0.62)
DEER = dict(size=0.95, long=0.86, chest=0.185, belly=0.15, rump=0.17, neck=(0.46, 62), skull=0.135, snout=(0.17, 0.062), cheeks=0, bib=0,
    ears=('leaf', 0.06, 0.19, 62), eye=(0.024, 0.03), sock=0, tail=('stub', 0.2, 0.055), slim=0.72, hoof=(84, 66, 64),
    antlers=(214, 190, 150), nose=((62, 46, 48), 0.03), coat=(190, 130, 86), under=(246, 232, 208), ink=(88, 54, 42), white=0.3,
    spots=(244, 226, 196))
SHEEP = dict(size=0.62, long=0.78, chest=0.25, belly=0.285, rump=0.255, neck=(0.25, 44), skull=0.15, snout=(0.125, 0.074), cheeks=0,
    bib=0, ears=('leaf', 0.055, 0.16, 96), eye=(0.022, 0.026), sock=0, tail=('stub', 0.16, 0.075), slim=0.8, hoof=(66, 56, 60),
    wool=(250, 244, 230), nose=((170, 126, 126), 0.026), coat=(96, 82, 86), under=(96, 82, 86), ink=(104, 92, 92), white=0)
RABBIT = dict(CAT, size=0.2, long=0.66, chest=0.215, belly=0.255, rump=0.295, neck=(0.15, 62), snout=(0.045, 0.088), cheeks=0.15,
    ears=('leaf', 0.078, 0.5, 9), eye=(0.042, 0.05), iris=None, sock=0, tail=('stub', 0.12, 0.095), nose=((196, 124, 120), 0.022),
    coat=(188, 160, 134), under=(250, 242, 228), socks=None, ink=(96, 70, 58), low=0.2)
BEAR = dict(DOG, size=0.95, long=0.86, chest=0.345, belly=0.3, rump=0.3, neck=(0.24, 24), skull=0.25, snout=(0.12, 0.1), cheeks=0.2,
    ears=('round', 0.085, 0.125, 40), eye=(0.023, 0.027), sock=0, tail=('stub', 0.1, 0.075), nose=((52, 40, 44), 0.044),
    coat=(126, 88, 66), under=(176, 132, 98), socks=None, ink=(58, 38, 34), white=0.18, slim=1.8)
WOLF = dict(FOX, size=0.75, chest=0.235, belly=0.18, snout=(0.205, 0.072), cheeks=0.55, ears=('point', 0.085, 0.2, 22),
    eye=(0.024, 0.028), sock=0, tail=('bush', 0.78, 0.105), coat=(128, 132, 146), under=(232, 230, 226), socks=None, tip=(92, 94, 108),
    ink=(48, 48, 60))
FAWN = dict(DEER, size=0.55, neck=(0.36, 66), skull=0.165, snout=(0.13, 0.062), eye=(0.034, 0.04), antlers=None, coat=(204, 142, 92),
    white=0.35)
# fmt: on

H = 0.80  # the spine's joints over the ground


def ear(kind, w, h, cls, inner):
    """a cup that opens to the front, its root at 0, its tip up"""
    u, v = np.meshgrid(np.linspace(0, 1, 12), np.linspace(-1, 1, 11), indexing="ij")
    f = (
        w
        * {"point": 1 - u**1.5, "round": np.sqrt(np.maximum(1 - u**2.4, 0)), "leaf": np.sin(np.pi * np.clip(u * 0.86 + 0.16, 0, 1)) ** 0.7}[
            kind
        ]
    )
    m = M()
    for k, c, pid in ((1.0, cls, 0), (0.80, inner, 1)):
        P = np.stack([f * k * v, 0.55 * f * (1 - v * v) - (0.012 if k < 1 else 0) + 0.10 * h * u * u, h * u * (1 if k == 1 else 0.93)], -1)
        n = unit(np.stack([v * 0.9 * (k == 1), np.full_like(v, 1.0), 0 * v + 0.2], -1)) * (1 if k == 1 else -1)
        m.add(P.reshape(-1, 3), np.array(grid_faces(12, 11, False)), c, pid, n.reshape(-1, 3))
    return m


def beast(name, size, long, chest, belly, rump, neck, skull, snout, coat, under, ink, ears, eye, nose, tail, cheeks=0.0, bib=0, sock=0.0, white=0.0,
          socks=None, tip=None, inner=(226, 160, 140), iris=None, slim=1.0, low=0.0, hoof=None, antlers=None, wool=None, spots=None):
    """long: shoulder to hip. chest, belly, rump: how thick. neck: length, angle up. skull: its radius. snout: length, thickness. ears: kind (point round
    leaf), half width, length, degrees outwards. eye: half width and height. tail: kind (bush rope curl stub), length, thickness. cheeks: round, above .2 with tufts of fur, bib: a
    ruff. nose: colour, half width. white: how far up the pale belly and cheeks reach, sock: how far up the socks. slim: legs. low: how far it crouches
    on bent legs. hoof, antlers, wool, spots: their colours"""
    m = lambda n, c, **k: mat(f"{name} {n}", c, ink=ink, smooth=True, **k)
    COAT, FACE, THIGH, LEG = m("coat", coat), m("face", coat), m("thighs", coat), m("legs", coat)
    UNDER, TUFT = m("under", under, on=COAT), m("tufts", under, on=COAT)
    SOCK, TIP = m("socks", socks or coat, on=COAT), m("tip", tip or coat, on=COAT)
    NOSE, INNER = m("nose", nose[0], on=COAT), m("inner ear", inner, on=COAT)
    HOOF, WOOL = m("hoof", hoof or coat), m("wool", wool or coat)
    SPOT, HORN = m("spots", spots or coat, on=COAT), m("antlers", antlers or coat)
    MOUTH, TONGUE, TOOTH = m("mouth", (132, 52, 60), kind="inside"), m("tongue", (232, 132, 126)), m("teeth", (252, 246, 232))
    r, (sl, st) = skull, snout
    a = math.radians(neck[1])
    J = {
        "root": (None, (0, 0, 0)),
        "mid": ("root", (0, 0, H)),
        "chest": ("mid", (0, -long / 2, 0)),
        "hips": ("mid", (0, long / 2, 0)),
        "tail": ("hips", (0, rump * 0.80, 0.04)),
        "neck": ("chest", (0, -0.08, 0.06)),
        "head": ("neck", (0, -neck[0] * math.cos(a), neck[0] * math.sin(a))),
        **{
            "ear" + s: ("head", (x * r * (0.84 if wool else 0.50), r * 0.18, r * (0.36 if wool else 0.62)))
            for s, x in (("L", 1), ("R", -1))
        },
    }
    stub, ground = tail[0] in ("stub", "curl"), [0.0]

    def solve(q, pup):
        v = lambda k: q.get(k, (0, 0, 0))
        b, c, e = q.get("arch", 0.0), q.get("bend", 0.0), q.get("ears", 0.0)
        z = q.get("z", 0.0)
        z, ground[0] = z - low * min(max(1 + z / 0.3, 0), 1), v("at")[2]  # sitting or lying it is low already
        o = {"root": T(*v("at"), *v("turn"), s=size), "mid": T(0, 0, z, *v("mid"))}
        o["chest"] = T(0.26 * long * c, 0.10 * b + 0.20 * long * c, -0.07 * b) @ rot(0, 0, 70 * c) @ rot(*v("chest")) @ rot(14 * b)
        o["hips"] = T(0.26 * long * c, -0.10 * b - 0.20 * long * c, -0.07 * b) @ rot(0, 0, -70 * c) @ rot(*v("hips")) @ rot(-22 * b)
        o.update({k: rot(*v(k)) for k in ("neck", "head", "tail")})
        lean = v("mid")[0]
        z = H + z - math.sin(math.radians(lean)) * long / 2
        # the neck goes down as far as this animal needs: the mouth in the grass, or the chin on the paws
        for g, down, high in ((q.get("graze", 0.0), 72, 0.95 * (0.92 * r + sl + st)), (q.get("rest", 0.0), 14, 0.80 * r + 0.08)):
            if g:
                n = neck[1] - lean + math.degrees(math.asin(np.clip((z - high) / neck[0], -0.6, 0.98)))
                o["neck"], o["head"] = rot(g * n) @ o["neck"], rot(g * (down - lean - n)) @ o["head"]
        for k, x in (("earL", 1), ("earR", -1)):  # ears: 0 up, 1 laid back
            o[k] = rot(0, 0, x * 34) @ rot(-8 - 62 * e, x * (ears[3] + 18 * e), 0)
        return o

    hinge, reach = np.array([0, -0.22 * r, -0.44 * r]), 0.70 * r + 0.90 * sl  # of the lower jaw, and how long it is

    def chin(jaw, d, up=0.0, x=0.0):
        """a place on the open lower jaw: d along it, 0..1, up from its middle"""
        g = math.radians(40 * jaw) + math.atan2(0.42 * st - 0.04 * r, reach)
        return hinge + [x, -d * reach * math.cos(g) - up * math.sin(g), -d * reach * math.sin(g) + up * math.cos(g)]

    def face(A, s=1.0, jaw=0.0):
        """the head: A places it, s is its scale"""
        p = lambda *q: (A @ np.append(q, 1))[:3]
        X = A[:3, :3] / s
        S = [
            ball(p(0, 0, 0), np.array([1.0, 1.02, 0.90]) * r * s, FACE, X, k=0.05 * s),
            limb(p(0, -0.45 * r, -0.24 * r), p(0, -0.92 * r - sl, (0.24 * st if jaw else 0) - 0.40 * r), 0.56 * r * s, st * s * (0.76 if jaw else 1), FACE, k=0.06 * s),
            ball(p(0, -0.92 * r - sl - st * 0.80, -0.40 * r + st * 0.62), np.array([1, 0.74, 0.70]) * nose[1] * s, NOSE, X, k=0.006 * s),
        ]
        if jaw:
            S.append(limb(p(*hinge), p(*chin(jaw, 1)), 0.32 * r * s, 0.50 * st * s, FACE, k=0.018 * s))
        for x in (1, -1):
            if cheeks:
                S.append(ball(p(x * 0.50 * r, -0.30 * r, -0.34 * r), 0.50 * r * s, FACE, k=0.05 * s))
                for dy, dz, l in ((0.10, -0.30, 1.0), (0.02, -0.62, 0.72)) * (cheeks > 0.2):
                    d = np.array([x * 0.92, 0.30, dz])
                    c = np.array([x * 0.52 * r, (dy - 0.10) * r, (dz * 0.4 - 0.16) * r])
                    S.append(limb(p(*c), p(*(c + unit(d) * r * (0.50 + cheeks * l))), 0.34 * r * s, 0.012 * s, FACE, k=0.02 * s))
        return S

    I4 = np.eye(4)
    F0 = face(I4)

    def stick(P):
        """points near the face -> onto it, and which way it looks there"""
        P = np.atleast_2d(np.array(P, float))
        for _ in range(8):
            g = unit(np.stack([sdf(F0, P + d) - sdf(F0, P - d) for d in np.eye(3) * 1e-3], 1))
            P = P - sdf(F0, P)[:, None] * g
        return P, g

    flat = sl < 0.1  # a cat's face: the eyes look forward
    E = [stick((x * r * (0.46 if flat else 0.50), -r * (0.90 if flat else 0.78), r * (0.10 if flat else 0.14))) for x in (1, -1)]
    tipz, gape = -0.40 * r, 0.5 if hoof else 1.0
    lips = ink if np.mean(ink) < 0.75 * np.mean(coat) else tuple(0.45 * v for v in coat)
    lid = tuple(0.45 * v for v in ink) if np.mean(coat) > 120 else tuple(1.5 * v + 40 for v in coat)  # a shut eye on a dark face is drawn pale
    y0 = -0.92 * r - sl - st * 0.92
    # the mouth: down from the nose, back along the jaw; laid on the face at many points, or it dives under the skin between them
    grin = np.array([(0, 0, 0.10, 0), (0, 0, -0.45, 0), (0.55, 0.5, -0.62, 0), (0.95, 0.4, -0.42, 0.62), (1.2, 0.7, -0.16, 0.95)])
    grin = np.stack([np.interp(np.linspace(0, 4, 29), range(5), c) for c in grin.T])
    grin = [stick(np.stack([x * grin[0] * st, y0 + grin[1] * st + grin[3] * gape * sl, tipz + grin[2] * st], 1))[0] for x in (1, -1)]
    corner = min(hinge[1] - y0 - 0.95 * gape * sl, 0.62 * reach)  # how far in front of the hinge the lips part

    def inside(h, jaw):
        """which points of the head lie between the open jaws"""
        u, w = hinge[1] - h[:, 1], h[:, 2] - hinge[2]
        d, a = np.hypot(u, w), np.arctan2(w, u)
        k = np.clip(d / reach, 0.05, 1.1)
        top = np.arctan2(-0.40 * r + 0.24 * st - hinge[2], reach) - 0.60 * np.arcsin(np.clip(lerp(0.40 * r, 0.76 * st, k) / np.maximum(d, 1e-3), 0, 0.9))
        low = -math.radians(40 * jaw) - math.atan2(0.42 * st - 0.04 * r, reach) + 0.35 * np.arcsin(np.clip(lerp(0.32 * r, 0.50 * st, k) / np.maximum(d, 1e-3), 0, 0.9))
        back = (d > corner) | (d > corner * (1 - 0.6 * jaw)) & (np.abs(h[:, 0]) < lerp(0.42 * r, 0.80 * st, k))  # seen from the front it goes deeper
        return (u > 0) & back & (a < top) & (a > low)

    def mouth(W, pose):
        """tongue and teeth, when it opens"""
        g, jaw = M(), max(pose.get("jaw", 0.0), 0.0)
        if jaw < 0.03:
            return g.add(np.full((3, 3), W["head"][:3, 3]), np.array([[0, 1, 2]]), TONGUE)
        d = np.linspace(0.30, 0.93, 9)
        g.join(tube(np.array([chin(jaw, x, 0.34 * st) for x in d]), np.interp(d, (0.3, 0.6, 0.85, 0.93), (0.30, 0.42, 0.34, 0.06)) * st, TONGUE, 41, 10))
        if not hoof and sl > 0.02 and low == 0:
            f = min(st, 0.064)
            for x in (1, -1):
                a, b = np.array([x * 0.44 * st, hinge[1] - 0.90 * reach, -0.40 * r - 0.30 * st]), chin(jaw, 0.97, 0.30 * st, x * 0.30 * st)
                g.join(tube(np.array([a, a + [0, 0.02 * f, -0.46 * f], a + [0, 0.12 * f, -0.86 * f]]), np.array([0.21, 0.14, 0.01]) * f, TOOTH, 42, 8))
                g.join(tube(np.array([b, b + [0, 0, 0.32 * f], b + [0, 0.02 * f, 0.56 * f]]), np.array([0.13, 0.09, 0.01]) * f, TOOTH, 43, 8))
        return M().join(g, W["head"])

    sw, hw = chest * 0.58, rump * 0.60
    i = np.arange(64) + 0.5
    g, i = math.pi * (1 + 5**0.5) * i, np.arccos(1 - i / 32)
    tufts = np.stack([np.cos(g) * np.sin(i), np.cos(i), np.sin(g) * np.sin(i)], 1) if wool else ()
    BODY = WOOL if wool else COAT

    def feet(W, pose):
        """where each foot is, in the world, and whether it stands on the ground"""
        q = enumerate((pose.get("paws") or ((0, 0, 0, 0),) * 4)[: int(pose.get("legs", 4) + 0.5)])
        q = [((1 - 2 * (i % 2)) * (sw * 0.92 if i < 2 else hw) + x, (-long / 2 + 0.01 if i < 2 else long / 2 + 0.09) + dy, dz) for i, (x, dy, dz, _) in q]
        return [((W["root"] @ np.append(p, 1))[:3], p[2] < 0.01) for p in q]

    def legs(W, pose):
        """every leg from the top: front or not, shoulder, elbow, wrist, ankle, the way up from the ground to the wrist, lean, how high the foot is"""
        R, z = W["root"][:3, :3] / size, size
        for i, ((p, _), (x, dy, dz, lean)) in enumerate(zip(feet(W, pose), pose.get("paws") or ((0, 0, 0, 0),) * 4)):
            s, fore = 1 - 2 * (i % 2), i < 2
            o = (W["chest" if fore else "hips"] @ [s * (sw if fore else hw), -0.02 + 0.22 * dy if fore else 0.01, -0.07, 1])[:3]  # the shoulder blade slides along
            up = unit(R.T @ (o - p)) * [1, 1, 1] * 0.55 + [0, 0.0 if fore else 0.26, 0.45]
            up = rot(lean)[:3, :3] @ unit(up)
            l, l1, l2 = (0.13, 0.29, 0.32) if fore else (0.27, 0.31, 0.32)
            w = p + R @ up * l * z
            u, v, _ = ik2(o, w, l1 * z, l2 * z, R @ [0, 1.0 if fore else -1.0, 0.05])
            yield fore, o, o + u * l1 * z, w, p + R @ [0, 0, (0.028 if hoof else 0.040) * z], up, lean, dz

    def bones(W, pose):
        """the legs have no joints, but label.dye has to know where they are"""
        B, x = {}, W["root"][:3, 0] / size
        for i, (_, *L, _, _, _) in enumerate(legs(W, pose)):
            for n, a, b in zip(("upper", "lower", "foot"), L, L[1:]):
                c, m = unit(a - b), np.eye(4)
                q = unit(x - c * (x @ c))
                m[:3, :3], m[:3, 3] = np.stack([q, np.cross(c, q), c], 1) * size, a
                B[f"{n} {i}"] = m, (0, 0, -np.linalg.norm(a - b) / size)
        return B

    def body(W, pose):
        at = lambda j, *p: (W[j] @ np.append(p, 1))[:3]
        X = lambda j: W[j][:3, :3] / size
        R, z, mid = X("root"), size, -0.04 + 0.08 * pose.get("arch", 0.0)
        # fmt: skip
        S = [
            ball(at("chest", 0, 0.03, -0.05), np.array([0.86, 1.22, 1.10]) * chest * z, BODY, X("chest"), k=0.14 * z),
            limb(at("chest", 0, 0.03, -0.05), at("mid", 0, 0, mid), chest * 0.80 * z, belly * 0.95 * z, BODY, k=0.12 * z),
            limb(at("mid", 0, 0, mid), at("hips", 0, -0.02, -0.05), belly * 0.95 * z, rump * 0.85 * z, BODY, k=0.12 * z),
            ball(at("hips", 0, -0.02, -0.05), np.array([0.90, 1.14, 1.04]) * rump * z, BODY, X("hips"), k=0.14 * z),
            limb(
                at("chest", 0, -0.04, 0.0),
                at("head", 0, 0.20 * r, -0.10 * r),
                chest * 0.74 * z,
                r * (0.74 if cheeks else 0.66) * z,
                BODY,
                k=0.09 * z,
            ),
        ]
        for dx, dy, dz in tufts:  # wool: a crowd of small clouds
            y = dy * (long / 2 + 0.17)
            c, g, y = (
                ("chest", chest, y + long / 2) if y < -long / 3 else ("hips", rump, y - long / 2) if y > long / 3 else ("mid", belly, y)
            )
            S.append(ball(at(c, dx * g, y, dz * g - 0.04), 0.118 * z, WOOL, k=0.02 * z))
        if wool:
            S += [
                ball(at("head", *(np.array(q) * r)), r * 0.46 * z, WOOL, k=0.02 * z)
                for q in ((0, -0.18, 0.86), (0.42, 0.18, 0.70), (-0.42, 0.18, 0.70), (0, 0.45, 0.92))
            ]
        for q in range(3 * bool(bib) * (pose.get("bib", 1) > 0.5)):
            x = (q - 1) * 0.42
            S.append(limb(at("chest", x * chest, -0.62 * chest, 0.02), at("chest", x * chest * 1.3, -1.42 * chest, -0.62 * chest - 0.03 * (q == 1)), 0.42 * chest * z, 0.01 * z, TUFT, k=0.03 * z))  # fmt: skip
        ends = [p for p, _ in feet(W, pose)]
        for fore, o, k, w, e, up, lean, dz in legs(W, pose):
            q = slim * z
            c = HOOF if hoof else LEG
            if fore:
                S += [
                    limb(o, k, 0.105 * q, 0.070 * q, WOOL if wool else THIGH, k=0.07 * z),
                    limb(k, w, 0.068 * q, 0.050 * q, LEG, k=0.03 * z),
                ]
            else:
                S += [
                    limb(o, k, 0.150 * q, 0.090 * q, WOOL if wool else THIGH, k=0.09 * z),
                    limb(k, w, 0.082 * q, 0.047 * q, LEG, k=0.03 * z),
                ]
            S.append(limb(w, e, 0.047 * q, 0.046 * q, LEG, k=0.03 * z))
            toe = rot(np.clip(-lean * 0.6 - (up[1] - (0 if fore else 0.4)) * 30 * (dz > 0.02), -80, 80))[:3, :3]
            S.append(
                ball(
                    e + R @ toe @ [0, -0.030 * z, -0.004 * z],
                    np.array([0.058, 0.084, 0.044] if not hoof else [0.040, 0.050, 0.040]) * z,
                    c,
                    R @ toe,
                    k=0.022 * z,
                )
            )
        gap = pose.get("jaw", 0.0)
        gap = gap if gap > 0.03 else 0.0
        S += face(W["head"], size, gap)
        if stub:
            b = at("tail", 0, 0, 0)
            if tail[0] == "stub":
                S.append(limb(b, at("tail", 0, tail[1] * 0.8, -tail[1] * 0.35), tail[2] * z, tail[2] * 0.45 * z, BODY, k=0.03 * z))
            else:  # rolled up over the back
                q = [
                    at("tail", 0.035 * i, *(np.array([0.10, 0.12]) + tail[1] * 0.26 * np.array([math.cos(g), math.sin(g)])))
                    for i, g in enumerate(np.linspace(-1.9, 3.0, 9))
                ]
                S += [limb(c, d, tail[2] * z * e, tail[2] * z * f, UNDER if i > 5 else COAT, k=0.02 * z) for i, (c, d, e, f) in enumerate(zip([b, *q], q, np.r_[0.8, np.linspace(1, 0.55, 9)], np.linspace(1, 0.45, 9)))]  # fmt: skip
        body.shapes = S
        mesh = soft(S, k=0.05 * z, h=0.021 * z * pose.get("fine", 1.0), lean=0.22)  # fine=.5: a smoother skin for a close-up
        near = mesh.skin or (lambda P, cls, pid: (cls, pid))
        inv = {j: np.linalg.inv(W[j]) for j in ("chest", "mid", "hips", "head")}
        loc = lambda j, P: P @ inv[j][:3, :3].T + inv[j][:3, 3]
        ends = np.array(ends or [(9e9, 0, 0)])
        c0 = at("chest", 0, 0, 0)
        along = unit(at("head", 0, 0, 0) - c0)
        throat, side = X("head") @ [0, -1, -0.5], X("chest")[:, 0] + X("head")[:, 0]
        for q in (along, unit(side - along * (side @ along))):  # square to the neck, and midway between its two sides when the head is turned
            throat = throat - q * (throat @ q)
        throat = unit(throat)

        def skin(P, cls, pid):
            cls, pid = near(P, cls, pid)
            cls = np.where(cls == NOSE, FACE, cls)  # its edge is found per pixel, further down
            i = np.flatnonzero(cls == TUFT)
            cls[i] = np.where((P[i] - c0) @ throat / z > 0.35 * chest, UNDER, COAT)  # where a lowered neck bares the root of a tuft it is coat
            i = np.flatnonzero(cls == COAT)
            b, c, q = loc("mid", P[i]), loc("chest", P[i]), P[i] - c0
            y = np.clip(b[:, 1] / long * 2, -1, 1)
            wave = 0.08 * np.sin(b[:, 1] * 15 / long) + 0.04 * np.sin(b[:, 1] * 37 / long + 1)
            under = np.interp(y, (-1, 0, 1), (chest, belly, rump)) * (white - 1.10 + wave * white) - 0.05
            under -= 0.55 * belly * max(pose.get("arch", 0.0), 0.0)  # gathered in the run: no white may look out between shoulder and thigh
            within = lambda *e: -np.log(sum(np.exp(np.clip(-5 * x, -40, 40)) for x in e)) / 5  # all of these borders, and round where two of them meet
            pale = within((under - b[:, 2]) / chest, (long * 0.56 - np.abs(b[:, 1])) / chest)
            if white > 0:  # the bib
                u = q @ along / z
                bibbed = within(
                    q @ throat / z / chest - (0.52 - 0.35 * white + 0.10 * np.sin(u * 19) + 0.05 * np.sin(u * 47)),
                    0.45 - c[:, 1] / chest,
                    0.64 + np.maximum(-c[:, 1] / chest - 0.25, 0) - np.abs(c[:, 0]) / chest,  # not over the shoulders when the neck is lowered
                )
                pale = -within(-pale, -bibbed)  # either of the two, with the notch between them filled
            pale = pale > 0
            cls[i[pale]] = UNDER
            j = np.flatnonzero(cls == FACE)
            h = loc("head", P[j])
            if white > 0:
                x = np.abs(h[:, 0]) / r
                jaw = h[:, 2] / r < -0.62 + white * (0.62 * np.clip(-h[:, 1] / r, -0.2, 1.0) + 0.42 * np.clip(x, 0, 1.0)) - 0.30 * np.exp(
                    -((x / 0.24) ** 2)
                ) * (h[:, 1] > -1.0 * r) - 0.8 * np.maximum(h[:, 1] / r - 0.1, 0)
                gorge = (h[:, 2] / r < -0.45) & (x < 0.80) & (h[:, 1] / r < 0.95)  # or a sliver of coat shows under the jaw when the head goes up
                cls[j[jaw | gorge]] = UNDER
            if gap:
                f = j[inside(h, gap)]
                cls[f], pid = MOUTH, np.array(pid)
                pid[f] = 40
            if sock:
                f = np.flatnonzero(cls == LEG)
                q = P[f, None] - ends[None]
                d = np.linalg.norm(q, axis=2)
                q = q[np.arange(len(f)), d.argmin(1)]  # the edge waves with the way round the leg: by place it would make islands at some headings
                cls[f[d.min(1) / z < sock * (1 + 0.05 * np.sin(3 * np.arctan2(q[:, 1], q[:, 0])))]] = SOCK
            if spots is not None and white:
                R = 0.5 * (chest + belly)  # rows along the spine, measured round the body; every spot belongs to one joint and is there whole or not at all
                f = ~pale
                for q, off, y0_, y1_ in ((c[f], -0.5, -0.36, -0.2), (b[f], 0.0, -0.2, 0.2), (loc("hips", P[i[f]]), 0.5, 0.2, 0.68)):
                    g = np.stack([(q[:, 1] + off * long) * 9.5, np.arctan2(np.abs(q[:, 0]), q[:, 2]) * R * 11], 1)
                    n = np.floor(g)
                    o = np.stack([np.sin(n[:, 0] * 12.99 + n[:, 1] * 78.2) * 0.22, np.sin(n[:, 0] * 39.3 + n[:, 1] * 11.1) * 0.22], 1)
                    y, a = ((n + 0.5 + o) / [9.5 * long, 11 * R]).T
                    cls[i[f][(np.linalg.norm(g - n - 0.5 - o, axis=1) < 0.24) & (a < 1.35) & (y > y0_) & (y <= y1_)]] = SPOT
            tip, q = np.array([0, -0.92 * r - sl - st * 0.80, -0.40 * r + st * 0.62]), np.array([1, 0.74, 0.70]) * nose[1]
            f = close(h, tip, 1.2 * q.max())
            d = np.linalg.norm((h[f] - tip) / q, axis=1)
            cls[j[f[(d < 1.04) | (d < 1.12) & (cls[j[f]] != UNDER)]]] = NOSE
            return np.where((cls == LEG) | (cls == THIGH) | (cls == FACE), COAT, cls), pid

        mesh.skin = skin
        A = inv["head"]
        op = float(pose.get("eyes", 1.0))
        glad = 1 if pose.get("glad") else -1

        def brush(P0, C0, lum0, px, scene):
            reach = max(1.3 * r + 4.5 * max(eye), math.hypot(y0, tipz) + sl + 3 * st)
            i0 = close(P0, W["head"][:3, 3], reach * z)  # only the head is painted on
            P, C, lum, px = P0[i0], C0[i0], lum0[i0], px[i0] / z
            q = P @ A[:3, :3].T + A[:3, 3]
            wide, bw, tear = (pose.get(k, 0.0) for k in ("wide", "brow", "tear"))
            lx, lz = pose.get("look", (0.0, 0.0))
            for x, (e, n) in zip((1, -1), E):
                e, n = e[0], unit(n[0] + [0, -0.35, 0.05])
                t = unit(np.cross([0, 0, 1.0], n))
                b = np.cross(n, t)
                f = np.linalg.norm(q - e, axis=1) < 4.5 * max(eye)
                if not f.any():
                    continue
                d = q[f] - e
                u, v = d @ t, d @ b
                w, h, out = eye[0], eye[1] * max(op, 0.0), x * u * (1 if t[0] > 0 else -1)  # out: away from the nose
                oval = lambda a, c, w, h: (np.hypot((u - a) / w, (v - c) / h) - 1) * min(w, h)
                if op < 0.22:  # shut: an arc, down in sleep, up in joy
                    g = np.linspace(-1.15, 1.15, 9)
                    C[f] = dab(C[f], pen(u, v, [(i * w, glad * (1 - i * i) * w * 0.62) for i in g], np.interp(g, (-1.15, 0, 1.15), (0.004, 0.012, 0.004))), px[f], lid)
                else:
                    g = 1 - 0.36 * wide  # fright: white all round, and a small pupil
                    a, c = lx * w * (0.3 + 0.3 * wide), lz * h * (0.2 + 0.3 * wide)
                    if wide > 0.02:
                        k = 1 + 0.34 * wide
                        C[f] = dab(C[f], oval(0, 0, w * k * 1.16, h * k * 1.12), px[f], (52, 36, 40))
                        C[f] = dab(C[f], oval(0, 0, w * k, h * k), px[f], (255, 253, 246))
                    elif iris:
                        C[f] = dab(C[f], oval(0, 0, w * 1.28, h * 1.22), px[f], (52, 40, 50))
                    if iris:
                        C[f] = dab(C[f], oval(a * (wide > 0.02), c * (wide > 0.02), w * 1.05 * g, h * 1.04 * g), px[f], iris)
                    C[f] = dab(C[f], oval(a, c, w * (0.60 if iris else 1) * g, h * (0.96 if iris else 1) * g), px[f], (36, 28, 40) if iris else (46, 34, 40))
                    C[f] = dab(C[f], oval(a - 0.32 * w * g, c + 0.40 * h * g, 0.34 * w * g, 0.30 * h * g), px[f], (255, 254, 250))
                    C[f] = dab(C[f], oval(a + 0.36 * w * g, c - 0.42 * h * g, 0.15 * w * g, 0.14 * h * g), px[f], (226, 214, 214))
                if abs(bw) > 0.05:  # one stroke over the eye: down to the nose in anger, down to the ear in grief
                    y, k = eye[1] * (1.45 + 0.5 * wide), 0.55 * eye[1] * bw
                    C[f] = dab(C[f], pen(out, v, [(-1.15 * w, y - k), (0, y + 0.16 * eye[1]), (1.25 * w, y + 0.8 * k)], (0.010, 0.017, 0.004)), px[f], lips)
                if tear > 0.02:  # runs down as it goes from 0 to 1
                    y = -eye[1] * (1.15 + 1.6 * tear)
                    g = np.minimum(np.hypot(out - 0.35 * w, v - y) - 0.40 * w, pen(out, v, [(0.35 * w, y), (0.35 * w, y + 1.1 * w)], (0.5 * w, 0.002)))
                    C[f] = dab(dab(C[f], g - 0.1 * w, px[f], (126, 152, 190)), g, px[f], (232, 244, 254))
            f = (np.linalg.norm(q - [0, y0, tipz], axis=1) < sl + 3 * st) & (q[:, 1] < -0.2 * r)
            if f.any():
                C[f] = dab(C[f], np.minimum(*(string(q[f], L[: 8 if gap else 29]) for L in grin)) - 0.0055, px[f], lips, lum[f])
            C0[i0] = C
            return C0

        mesh.brush = brush
        return mesh

    parts = [("ear" + x, "ear" + x, ear(*ears[:3], COAT, INNER)) for x in "LR"]
    if antlers:
        parts.append(("antlers", "head", rack(r, HORN, m("antler tips", tuple(lerp(np.array(antlers), np.array((255, 246, 226)), 0.6)), on=HORN))))
    p = Puppet(name, J, parts, {"body": body, "mouth": mouth}, solve)
    p.hangs, p.bones = [], bones
    p.thick = dict(chest=0.9 * chest, mid=0.9 * belly, hips=0.85 * rump, neck=0.8 * r, head=0.9 * r, upper=0.09 * slim, lower=0.06 * slim, foot=0.05 * slim)
    if not stub:
        L, w = tail[1], tail[2]
        lift = (-62, -44, -14, 24, 30, 26, 22) if tail[0] == "bush" else (10, 34, 66, 76, 66, 28, -20)  # how steep each piece is

        def shape(pose):
            """wrap: laid round the body along the ground, 1 all the way to its left, -1 to its right. wag: degrees to its left. flat: stretched
            out behind, 1 all the way. up: degrees higher"""
            k, w = abs(pose.get("wrap", 0.0)), pose.get("wag", 0.0)
            a = np.radians((np.array(lift) * (1 - pose.get("flat", 0.0)) + pose.get("up", 0.0)) * (1 - k) - 12 * k)
            b = np.radians(np.linspace(0.3, 1.0, 7) * w + np.linspace(30, 185, 7) * pose.get("wrap", 0.0))
            d = np.stack([np.sin(b) * np.cos(a), np.cos(b) * np.cos(a), np.sin(a)], 1) * L / 7
            return np.vstack([np.zeros(3), np.cumsum(d, 0)])

        def brushtail(Q):
            Q = smooth(Q, 26)
            g = np.linspace(0, 1, 26)
            k = (
                np.interp(g, (0, 0.18, 0.5, 0.78, 0.93, 1), (0.34, 0.62, 1, 0.92, 0.48, 0.04))
                if tail[0] == "bush"
                else np.interp(g, (0, 0.9, 1), (1.15, 0.9, 0.5))
            )
            Q[:, 2] = np.maximum(Q[:, 2], ground[0] + k * w * size)  # it lies on the ground, not in it
            t = tube(Q, k * w * size, COAT, 3, 16)
            if tip:
                d = unit(np.gradient(Q, axis=0))
                side = unit(np.cross(d, [0, 0, 1.0]) + 1e-9)

                def dipped(P, cls, pid):  # a ragged edge that stays where it is on the tail
                    i = np.linalg.norm(P[:, None] - Q[None], axis=2).argmin(1)
                    o = P - Q[i]
                    a = np.arctan2(o[:, 2], (o * side[i]).sum(1))
                    u = i + (o * d[i]).sum(1) / (L * size / 25) + 1.5 * np.sin(4 * a + 1) + 0.9 * np.sin(9 * a)
                    return np.where(u > 17.5, TIP, COAT), pid

                t.skin = dipped
            return t

        p.hangs.append(dict(name="tail", joint="tail", P=shape, pin=2, stiff=0.6, fall=0.0, air=0.8, loose=0.88, skin=brushtail))
    p.rest = dict(STAND)
    p.poses = [POSES[k] for k in ("graze" if hoof else "sit", "lie", "sleep", "tuck" if hoof else "curl", "stalk", "leap")] + [dict(gait(t, k, size), at=(0, 0, 0)) for k, t in (("walk", 0.36), ("run", 0.375))]
    p.close = ("head", (0, -0.5 * r - sl * 0.3, 0.12 * r), 4.6 * r * size)
    # st.at(*fox.crown, fox): where a bird or a hat sits; what it carries in its mouth; what rides on its back
    p.crown, p.mouth, p.back = ("head", (0, -0.10 * r, 0.90 * r)), ("head", (0, y0 + 0.4 * st, tipz - 0.45 * st)), ("mid", (0, 0, belly * 0.95 - 0.04))
    p.crook = ("head", tuple(np.array((-1.33, 0.36, 2.98)) * r)) if antlers else p.crown  # the fork of its right antler: a leaf, a lantern, a bird
    p.feet, p.scene, p.K = feet, dict(old=0.0), dict(r=r, size=size, long=long, chest=chest, belly=belly, rump=rump, eyes=E)  # its measures, for clothes
    return p


def rack(r, HORN, PALE):
    """two antlers on a head of radius r: a beam that sweeps back, out and forward again, three tines that leave it and run out in points, rubbed pale"""
    beam = ((0.30, 0.02, 0.70), (0.60, 0.44, 1.42), (1.06, 0.55, 2.30), (1.30, 0.22, 3.15), (1.16, -0.26, 3.90))
    tines = (
        ((0.42, 0.18, 1.00), (0.50, -0.30, 1.16), (0.56, -0.78, 1.74)),
        ((0.84, 0.54, 1.86), (1.02, 0.02, 2.02), (1.12, -0.36, 2.62)),
        ((1.24, 0.40, 2.80), (1.62, 0.42, 3.16), (1.86, 0.20, 3.78)),
    )
    g, k = M(), np.linspace(0, 1, 26)
    for x in (1, -1):
        for P, a, b in [(beam, 0.165, 0.085)] + [(t, 0.095, 0.070) for t in tines]:
            g.join(tube(smooth(np.array(P) * [x, 1, 1], 26) * r, np.interp(k, (0, 0.6, 0.9, 1), (a, b, b * 0.55, 0.010)) * r, HORN, 0, 12))
    ends = np.array([np.array(t[-1]) * [x, 1, 1] * r for t in (beam, *tines) for x in (1, -1)])

    def skin(P, cls, pid):
        d = np.linalg.norm(P[:, None] - ends[None], axis=2).min(1) / r
        return np.where(d < 0.62 + 0.06 * np.sin(P[:, 0] * 300) + 0.05 * np.sin(P[:, 2] * 170), PALE, HORN), pid

    g.skin = skin
    return g


def smooth(P, n=20):
    from scipy.interpolate import make_interp_spline

    P = np.asarray(P, float)
    return make_interp_spline(np.linspace(0, 1, len(P)), P, min(3, len(P) - 1))(np.linspace(0, 1, n))


# paws: fore left, fore right, hind left, hind right, each (sideways, back, up, lean of the ankle), counted from where it stands.
# head and neck and the rest: (down, tilt, to its left) in degrees. z: body higher. jaw: 0 shut, .3 a bark, 1 a yawn. Every pose names every channel, so motion.at can blend any two.
# The face acts: brow -1 grief .. 1 anger, wide 0..1 fright, look (to its left, up) -1..1, tear 0..1, glad=1 with shut eyes is joy. bib=0 takes the ruff away, under clothes
STAND = dict(
    z=0.0, arch=0.0, bend=0.0, graze=0.0, rest=0.0, ears=0.0, eyes=1.0, jaw=0.0, brow=0.0, wide=0.0, look=(0.0, 0.0), tear=0.0, wrap=0.0, wag=0.0, flat=0.0, up=0.0, legs=4,
    paws=((0.0, 0.0, 0.0, 0.0),) * 4,
)
STAND.update({k: (0.0, 0.0, 0.0) for k in ("mid", "chest", "hips", "neck", "head", "tail")})
# fmt: off
POSES = {k: {**STAND, **p} for k, p in dict(
    stand=dict(),
    sit=dict(z=-0.31, mid=(-40, 0, 0), neck=(26, 0, 0), head=(14, 0, 0), tail=(40, 0, 0), wrap=-0.9, paws=((0, 0.13, 0, 0), (0,
        0.13, 0, 0), (0.05, -0.57, 0, -46), (-0.05, -0.57, 0, -46))),
    lie=dict(z=-0.56, mid=(-6, 0, 0), neck=(4, 0, 0), wrap=-0.4, paws=((0, -0.26, 0, -58), (0, -0.2, 0, -58), (0.08, -0.47, 0, -46),
        (-0.08, -0.47, 0, -46))),
    sleep=dict(z=-0.56, rest=1.0, mid=(-3, 0, 0), neck=(0, 0, -12), head=(0, 0, -20), tail=(0, 0, 40), wrap=-0.9, eyes=0.0, ears=0.35, paws=((0, -0.26, 0, -58), (0, -0.2, 0, -58), (0.08,
        -0.47, 0, -46), (-0.08, -0.47, 0, -46))),
    curl=dict(z=-0.58, bend=-1.0, neck=(44, 0, -62), head=(-4, 0, -30), tail=(0, 0, 40), wrap=-1.0, eyes=0.0, ears=0.35, legs=2,
        paws=((-0.62, 0.34, 0, -70), (-0.42, 0.3, 0, -70), (0, 0, 0, 0), (0, 0, 0, 0))),
    tuck=dict(z=-0.56, mid=(-6, 0, 0), bend=-0.4, neck=(70, 0, -75), head=(-54, 0, -42), wrap=-0.4, eyes=0.0, ears=0.35, paws=((0, -0.26, 0, -58), (0, -0.2, 0, -58),
        (0.08, -0.47, 0, -46), (-0.08, -0.47, 0, -46))),
    graze=dict(graze=1.0, z=-0.1, mid=(9, 0, 0), paws=((0, -0.16, 0, 0), (0, 0.1, 0, 0), (0, 0.04, 0, 0), (0, -0.1, 0, 0))),
    stalk=dict(z=-0.2, mid=(4, 0, 0), neck=(34, 0, 0), head=(-26, 0, 0), ears=0.15, paws=((0, -0.22, 0, 0), (0, 0.14, 0, 0), (0,
        -0.16, 0, 0), (0, 0.2, 0, 0))),
    howl=dict(neck=(-30, 0, 0), head=(-34, 0, 0), ears=0.7, eyes=0.0, jaw=0.55, paws=((0, 0.06, 0, 0), (0, -0.04, 0, 0), (0, 0.04, 0, 0), (0, -0.05, 0, 0))),
    snarl=dict(z=-0.13, mid=(6, 0, 0), neck=(30, 0, 0), head=(-24, 0, 0), ears=0.9, eyes=0.62, jaw=0.32, brow=0.9, up=10, paws=((0, -0.16, 0, 0), (0, 0.02, 0, 0),
        (0, 0.06, 0, 0), (0, 0.16, 0, 0))),
    cower=dict(z=-0.26, mid=(-4, 0, 0), arch=0.35, neck=(26, 0, 0), head=(-14, 0, 0), ears=1.0, brow=-0.8, wide=0.7, up=-58, paws=((0, 0.1, 0, 0), (0, 0.02, 0, 0), (0, -0.16, 0, 0),
        (0, -0.1, 0, 0))),
    bow=dict(z=-0.24, mid=(22, 0, 0), neck=(-26, 0, 0), head=(-8, 0, 0), ears=0.05, jaw=0.22, up=34, paws=((0.03, -0.34, 0, -58), (-0.03, -0.28, 0, -58),
        (0, 0.1, 0, 0), (0, 0.06, 0, 0))),
    leap=dict(z=0.1, mid=(-10, 0, 0), neck=(10, 0, 0), ears=0.5, flat=0.7, up=8, paws=((0, -0.44, 0.42, -20), (0, -0.36, 0.36, -10),
        (0, 0.46, 0.26, 58), (0, 0.38, 0.22, 58))),
).items()}
# fmt: on

# one full round of the legs: its length, how long a foot is down, when each lands, seconds, lift, bounce
GAITS = dict(
    walk=(1.20, 0.64, (0.25, 0.75, 0.0, 0.5), 1.00, 0.13, 0.012),
    trot=(2.00, 0.46, (0.5, 0.0, 0.0, 0.5), 0.50, 0.20, 0.040),
    run=(3.60, 0.27, (0.50, 0.60, 0.0, 0.10), 0.42, 0.24, 0.085),
    hop=(2.10, 0.40, (0.50, 0.57, 0.0, 0.03), 0.60, 0.17, 0.060),
)


def add(pose, **more):
    """a little on top of a pose: add(p, head=(0, 0, -40), z=.01, ears=.5). Only eyes are set, not added: 0 shuts them, 1 is open, -.3 narrows them"""
    p = dict(pose)
    for k, v in more.items():
        p[k] = tuple(np.add(p.get(k, (0, 0, 0)), v)) if np.ndim(v) else v if k == "eyes" and v >= 0 else p.get(k, float(k == "eyes")) + v
    return p


def mirror(pose):
    """the same pose the other way round"""
    q = {
        k: (v[0], -v[1], -v[2])
        if k in ("turn", "mid", "chest", "hips", "neck", "head", "tail")
        else -v
        if k in ("bend", "wrap", "wag")
        else (-v[0], v[1])
        if k == "look"
        else v
        for k, v in pose.items()
    }
    if "paws" in q:
        q["paws"] = tuple((-x, *r) for x, *r in (q["paws"][i] for i in (1, 0, 3, 2)))
    return q


def gait(t, kind="walk", size=0.5, speed=None, at=(0, 0, 0), heading=0.0, slope=0.0, stop=None, to=None, phase=None, leap=None, beat=None):
    """the pose at second t of an animal that goes along -Y, turned by heading degrees (90: to the right). speed in units a second; left out, the one that
    suits the size: small ones patter, large ones swing. slope: degrees uphill. at: where it is at second 0. stop: from this second on it brakes and comes to
    a stand, every foot in a last step of its own; to: the place where it then stands, instead of at. phase: rounds of the legs already done at second 0; left out,
    they are counted back from the stop, so that it brakes on planted forefeet and never hangs with a paw in the air.
    leap: (second, height) a run clears a brook, a log: it takes off at this second, or as near to it as the stop allows, and runs on.
    beat: seconds from one step to the next, to go with music: this sets the speed, feet come down at second 0 and on every beat after it, and stop moves by up to half a step for that"""
    C, D, off, T0, lift, bob = GAITS[kind]
    k = math.sqrt(size / 0.42)
    v = size * C / (2 * beat) if beat else speed or size * C / (T0 * k)
    turn = (-slope, 0, heading)
    ahead, r = rot(*turn)[:3, :3] @ [0, -1, 0], v / size / C
    slow = 1.0 if kind == "walk" else min(1.0, 0.7 * size / k / v)
    brake, last = 0.7 * k * (1 - slow), 0.8 * k
    air = 0.0
    if leap:
        if kind != "run":
            raise ValueError("only a run can leap. From a stand: jump()")
        t0, air = leap[0], 2 * math.sqrt(2 * leap[1] / 9.8)
        wait = r * air - 0.13  # the legs hardly go round while it flies: from the push of the hind feet to the forefeet reaching out
    if stop is not None:
        end = stop + brake * (1 + slow) / 2
        if beat and not leap:
            first = dict(walk=0.22, trot=0.44, run=0.68, hop=0.66)[kind]
            d = (round((end * r - first) * 2) / 2 + first) / r - end
            stop, end = stop + d, end + d
        if to is not None:
            at = np.subtract(to, (v * end + slow * v * last / 2) * ahead)
        if phase is None:
            phase = dict(walk=0.22, trot=0.44, run=0.68, hop=0.66)[kind] - r * end + (wait if leap else 0)
            if leap:
                t0 += ((0.27 - r * t0 - phase + 0.5) % 1 - 0.5) / r
    elif leap and phase is None:
        phase = 0.27 - r * t0
    s = t  # first it brakes, then the last steps
    if stop is not None and t > stop:
        u = min(t - stop, brake)
        s = stop + u - (1 - slow) * u * u / (2 * brake + 1e-9)
    n, fly = r * s + (phase or 0.0), 0.0
    if air and s > t0:
        fly = min((s - t0) / air, 1.0)
        n -= wait * fly if s < t0 + air else wait
    p = dict(_round(kind, n), at=tuple(np.add(at, v * s * ahead)), turn=turn)
    if 0 < fly < 1:
        w, m = math.sin(math.pi * fly) ** 0.6, math.degrees(math.atan2(4 * leap[1] * (1 - 2 * fly), v * air))
        for c, x in dict(POSES["leap"], neck=(6, 0, 0)).items():
            p[c] = tuple(tuple(lerp(np.array(f), np.array(g), w)) for f, g in zip(p[c], x)) if c == "paws" else tuple(lerp(np.array(p[c]), np.array(x), w)) if np.ndim(x) else lerp(p[c], x, w)
        p = add(p, at=(0, 0, 4 * leap[1] * fly * (1 - fly)), mid=(-0.8 * m, 0, 0), neck=(0.5 * m, 0, 0))
    return change(p, STAND, (t - stop - brake) / last, slow * v * last / 2, size) if stop is not None and t - stop >= brake else p


def _round(kind, n):
    """the legs and what goes with them after n rounds"""
    C, D, off, _, lift, bob = GAITS[kind]
    w, bound = 2 * math.pi, kind in ("run", "hop")
    paws = []
    for i, o in enumerate(off):
        u = (n + o) % 1
        if u < D:  # on the ground: the world stands still under it
            paws.append((0, (u / D - 0.5) * D * C, 0, 26 * max(0.0, u / D - 0.72) / 0.28))
        else:
            q = (u - D) / (1 - D)
            up = lift * math.sin(math.pi * q) ** 0.8 * (1.15 - 0.4 * q) * (0.7 if i > 1 and bound else 1)
            paws.append((0, (0.5 - q * q * (3 - 2 * q)) * D * C, up, 26 + 44 * math.sin(math.pi * min(1, q * 1.25)) - 26 * q))
    p = dict(STAND, paws=tuple(paws))
    if kind == "walk":
        s = math.sin(w * (n + 0.12))
        p.update(z=bob * math.cos(2 * w * (n - 0.10)), hips=(0, 4 * s, 5 * s), chest=(0, -3 * s, -4 * s))
        p.update(neck=(2.5 * math.sin(2 * w * (n - 0.05)), 0, 3 * s))
    elif kind == "trot":
        b = math.cos(2 * w * (n - 0.48))
        p.update(z=bob * b, mid=(1.5 * math.sin(w * 2 * n), 0, 0), hips=(0, 0, 3 * math.sin(w * n)), neck=(-3 * b, 0, 0), ears=0.12)
    else:
        q = math.cos(w * (n - 0.43))
        b = 0.5 - 0.5 * q  # 0 stretched out in the air, 1 gathered under itself
        tilt = (-7 if kind == "run" else -12) * math.cos(w * (n - 0.36))
        p.update(z=bob * (q + 0.35 * math.cos(2 * w * (n - 0.43))), mid=(tilt, 0, 0), arch=b, neck=(12 - 0.8 * tilt - 6 * b, 0, 0))
        p.update(head=(-6, 0, 0), ears=0.55, flat=0.8, up=22 * b - tilt)
        if kind == "hop":
            p.update(neck=(-0.8 * tilt, 0, 0), head=(0, 0, 0), ears=0.25 + 0.2 * q)
    return p


FEET = np.array([(0.12, -0.45), (-0.12, -0.45), (0.12, 0.55), (-0.12, 0.55)])  # about where they stand: to the side, back


def change(a, b, u, way=0.0, size=0.5):
    """from pose a to pose b while u goes 0..1: the body eases over, the feet step one after the other instead of sliding. If b has a place or a turn of its own, as what gait() gives,
    it goes there, turning the short way round. way: how far it still travels ahead meanwhile, in units, for an animal of this size"""
    u = min(max(u, 0.0), 1.0)
    e = u * u * (3 - 2 * u)
    q = {**a, **{k: lerp(a.get(k, STAND.get(k, v)), v, e) for k, v in b.items() if k not in ("paws", "at", "turn")}}
    A, B, P = a.get("paws", STAND["paws"]), b.get("paws", STAND["paws"]), [0] * 4
    at, t0 = np.array(a.get("at", (0, 0, 0)), float), np.array(a.get("turn", (0, 0, 0)), float)
    t1 = t0 + (np.array(b.get("turn", t0), float) - t0 + 180) % 360 - 180
    go = way * (rot(*t0)[:3, :3] @ [0, -1, 0]) if "at" not in b else np.array(b["at"], float) - at
    R0, R1, R = (rot(*t)[:3, :3] for t in (t0, t1, t0 + (t1 - t0) * e))
    gone = go * ((1 - (1 - u) ** 2) if "at" not in b else e)
    here = lambda k, M: M @ np.array([FEET[k[0]][0] + k[1], FEET[k[0]][1] + k[2], k[3]]) * size  # of a foot, from where the animal was
    for n, i in enumerate(sorted(range(4), key=lambda i: (A[i][2] < 0.01, B[i][1] - A[i][1]))):  # a foot in the air first, then the one left furthest behind
        s = min(max((u - 0.17 * n) / 0.49, 0.0), 1.0)
        s = s * s * (3 - 2 * s)
        p, r = here((i, *A[i][:3]), R0), here((i, *B[i][:3]), R1) + go
        far = np.abs(R0.T @ (r - p))[:2].sum() / size
        x, y, z = R.T @ (p + (r - p) * s - gone) / size
        P[i] = (x - FEET[i][0], y - FEET[i][1], z + min(0.35 * far, 0.12) * math.sin(math.pi * s), lerp(A[i][3], B[i][3], s))
    return dict(q, paws=tuple(P), at=tuple(at + gone), turn=tuple(t0 + (t1 - t0) * e))


def jump(t, a, b, size=0.5, high=None, g=9.8):
    """the pose at second t of a leap from a standstill at a to a standstill at b, on the ground or up on a wall: it gathers itself, pushes off, flies as
    a thrown thing flies, lands on its forefeet, brings the hind feet up behind them and stands. high: over the higher of the two ends.
    jump(None, a, b, size) gives the seconds of push-off, take-off, touch-down and rest, for the sound and for what is hit"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    k, D = math.sqrt(size / 0.42), math.hypot(d[0], d[1])
    head = math.degrees(math.atan2(d[0], -d[1])) if D > 1e-6 else 0.0
    up, down, back, reach, low = 0.12, 0.10, 0.10, 0.30, 0.25  # the trunk over its usual height when the hind feet leave, when the forefeet touch
    z0, z1 = a[2] + up * size, b[2] + down * size
    top = max(z0, z1) + (0.16 * D + 0.18 * size if high is None else high)
    T0, T1 = math.sqrt(2 * (top - z0) / g), math.sqrt(2 * (top - z1) / g)
    T = T0 + T1
    ready, land, last = 0.40 * k, 0.17 * k, 0.55 * k
    push = min(max(2 * (low + up) * size / (g * T0), 0.08 * k), 0.16 * k)  # until it is as fast as the flight begins
    v = (D + back * size) / (T + push / 2 + 0.175 * last + 0.675 * land)
    w = np.cumsum([ready, push, T, land, last])
    if t is None:
        return dict(push=w[0], off=w[1], down=w[2], rest=w[4])
    s0 = v * push / 2 - back * size
    s1 = s0 + v * T
    fore = s1 + reach * size  # where the forefeet touch
    steep = lambda y: math.degrees(math.atan2(g * y, v + 0.6 * size / k))
    fold = lambda q, *K: path([(x, [y]) for x, y in K], q)[0]

    def pose(t):
        """-> how far it is, how high, and the rest"""
        u = min(max(t / ready, 0), 1)
        if t < w[0]:  # down and back, slow to go, then still for a moment
            e = sm(0, 0.72, u)
            return -back * size * e, a[2], dict(z=-low * e, mid=(-3 * e, 0, 0), neck=(20 * e, 0, 0), head=(-16 * e, 0, 0), ears=0.0, up=8 * e), [(0, 0, 0, 0)] * 4
        if t < w[1]:
            u = (t - w[0]) / push
            e = u * u
            s, z = -back * size + (s0 + back * size) * e, a[2] + up * size * e
            tilt = lerp(-3, -0.85 * min(steep(T0), 62), sm(0, 1, u))
            f = (-back, 0.34 * u, 50 * u)
            return s, z, dict(z=-low * (1 - e), mid=(tilt, 0, 0), neck=(lerp(20, -0.55 * tilt, u), 0, 0), head=(-16 * (1 - u), 0, 0), ears=0.3 * u, flat=0.5 * u, up=8), [f, f, None, None]
        if t < w[2]:
            q = t - w[1]
            u, y = q / T, T0 - q
            s, z = s0 + v * q, top - g * y * y / 2
            m = 0.85 * min(steep(abs(y)), 62) * math.copysign(1, y)
            tilt, tuck = -m, math.sin(math.pi * u)
            G = (b[2] - z) / size  # the ground it is going to, from here
            f = (fold(u, (0, -back), (0.35, -0.30), (0.8, -0.38), (1, -reach)), lerp(0.34, 0.30, u) * (1 - sm(0.62, 1, u)) + G * sm(0.62, 1, u), fold(u, (0, 50), (0.4, 10), (1, -6)))
            h = (fold(u, (0, s0 / size), (0.25, 0.44), (0.7, 0.10), (1, -0.10)), lerp((a[2] - z) / size, 0.26 + 0.10 * tuck, sm(0, 0.4, u)), fold(u, (0, 40), (0.25, 62), (0.7, 40), (1, 16)))
            return s, z, dict(mid=(tilt, 0, 0), arch=0.55 * sm(0.55, 1, u), neck=(-0.55 * tilt, 0, 0), head=(-0.15 * tilt, 0, 0), ears=0.45, flat=0.7, up=8 + 0.9 * max(tilt, 0)), [f, f, h, h]
        u = min((t - w[2]) / land, 1)
        r = 1 - (1 - u) ** 2
        s = s1 + v * land * (u - 0.325 * u * u)
        z = b[2] + down * size * (1 - r)
        tilt = lerp(0.85 * min(steep(T1), 62), 4, sm(0, 1, u))
        h = (fold(u, (0, -0.10), (1, -0.34)), 0.26 * (1 - sm(0.25, 1, u)), 16 * (1 - u))
        return s, z, dict(z=-0.17 * r, mid=(tilt, 0, 0), arch=0.55 * (1 - 0.3 * u), neck=(-0.55 * tilt, 0, 0), head=(-0.15 * tilt, 0, 0), ears=0.45 * (1 - u), flat=0.7 * (1 - u), up=8 + 0.9 * max(tilt, 0)), [None, None, h, h]

    s, z, more, P = pose(min(t, w[3] - 1e-9))
    planted = lambda at, h: (0, (s - at) / size, (h - z) / size, 0)  # a foot that stays where it is in the world
    P = [q if q is not None else planted(fore, b[2]) if t >= w[2] else planted(0, a[2]) for q in P]
    if t < w[0]:
        P = [planted(0, a[2])] * 4
    n = unit([d[0], d[1], 0]) if D > 1e-6 else np.zeros(3)
    p = dict(STAND, **more, at=tuple(np.append((a + n * s)[:2], z)), turn=(0, 0, head), paws=tuple((0, *q) if len(q) == 3 else q for q in P))
    return p if t < w[3] else change(p, STAND, (t - w[3]) / last, 0.175 * v * last, size)
