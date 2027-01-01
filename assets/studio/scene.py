"""A film said in places and cuts. A place is a painting measured once: where its horizon lies, where the ground is, how long a metre is there. A cut says how near it
looks, who is there and what they do. All that every cut needs besides is done here: the run-up of the physics, drawings of their own for everybody, shadows that follow
the light, the grass round their feet, wind, a slow move of the lens, bloom.

  from scene import *                                 also brings cut, cel, bg, kept, Stage, LIGHT, motion.py and comp.py
  class Hill(Scene):                                  a place. Its pixels are those of film.py grid hill, in every cut of it
      PIC, HORIZON, GROUND = "hill", 700, "grass"
      AT, M = (900, 905), 420                         the world's origin lies on this pixel, and one metre there is 420 pixels long
      CAST = fox, robin                               makers from cast.py
  @cut("c02", 72)
  class C02(Hill):
      '''it comes running and stops short'''
      LOOK = (1130, 720, 1.5)                         one and a half times as near, round this pixel. Left out: all of the painting. Who stands at (1, 2) stands on the same tuft in every cut
      def play(s, st, f):                             everybody's pose at frame f; it begins at -24, so that cloth and tails are already moving
          st.pose("fox", gait(f / 24, "trot", .42, heading=90, stop=1, to=(0, 0, 0)))
          st.pose("robin", dict(at=tuple(st.at(*st.cast["fox"].crown, "fox")), turn=(0, 0, -82), **perk(f)))

Everything else has a value below; a cut names only what is different in it. SUN = (.62, .25, -.5), the way the light goes, or SUN = None, clouds, rain, fog, deep shade: its colours are taken from the
painting of the cut, so that nobody looks pasted in. lit("hill", ..) is the same as a dict, to be changed further:
hand("water", lit(..)) draws them in watercolour, "wash" with brush and ink, "flat" like a poster, to go with paintings of that kind.
class Night(Hill): SUN, TINT = LIGHT["night"], (.28, .36, .6) is the same hill by moonlight; THEN = dict(SUN=.., TINT=..) in a cut: the light changes before our eyes.
under() between() over() after() lay smoke, rain, a lamp behind everybody, behind one layer, in front of all; lettering where the lens does not move it.
A cut that fits into none of this is written out with cels() and shoot(), like cuts.py of the sample."""

import functools, math, os
import cv2, numpy as np
from cel import LIGHT, hand
from comp import *
from comp import H, W
from film import PAINT, bg, cel, cut, glow, kept
from motion import at, blink, breath, ease, flutter, lerp, path, snap, walk
from stage import Stage
import fx, passes


@functools.lru_cache(8)
def picture(name, w, look, blur, tint):
    """a painting as a cut sees it, before anything moves in it"""
    a = bg(name, w, H)
    a = a * np.float32(tint) if tint else a
    a = view(a, *look, w=w) if look != (w / 2, H / 2, 1.0) else a
    return (cv2.GaussianBlur(a, (0, 0), blur) if blur else a).astype(np.float32)


def lit(pic, sun=(0.55, 0.45, -0.62), tint=None, **more):
    """the light of a painting, for those who stand in it: lit parts take the colour of its bright places, shaded ones that of its dark places. sun: the way the light goes, to the right, away
    from us, down; it has to agree with the painting's own shadows. None: there is no sun, clouds, rain, fog, deep shade. tint: the same as TINT. Until the painting is there it is noon"""
    dull = 0.0 if sun else 0.4  # without a sun there is less between light and shade
    if sun is None:
        sun, more = LIGHT["cloudy"]["sun"], {**{k: LIGHT["cloudy"][k] for k in ("cast", "term", "rim", "deep")}, **more}
    if not any(os.path.exists(f"{PAINT}/{pic.lstrip('-')}.{e}") for e in ("png", "jpg")):
        return {**LIGHT["noon"], "sun": sun, **more}
    a = cv2.resize(bg(pic) * np.float32(tint or 1), (192, 108), interpolation=cv2.INTER_AREA)[38:].reshape(-1, 3).clip(1e-3, 1)
    G = np.float32([0.30, 0.59, 0.11])
    a = a[np.argsort(a @ G)]
    b, d = (a[int(u * len(a)) : int(v * len(a))].mean(0) for u, v in ((0.80, 0.98), (0.05, 0.35)))
    Lb, Ld = b @ G, d @ G
    hue = np.clip(b / Lb, 0.68, 1.34)
    hue[1] = min(hue[1], max(hue[0], hue[2]), (hue[0] + hue[2]) / 2 + 0.12)  # a meadow is green, the light on it is not
    hue /= hue @ G
    key = hue**0.9 * np.interp(Lb, (0.15, 0.35, 0.55, 0.75, 0.95), (0.45, 0.62, 0.84, 1.0, 1.04))
    amb = np.clip(d / Ld, 0.4, 2.2) ** 0.2 * [0.935, 0.976, 1.195] * (key @ G) * (0.42 + 0.35 * Ld / Lb)
    amb += (key - amb) * dull
    key, amb = (v * (0.95 if dull else 1) for v in (key, amb))  # under clouds nothing is brighter than the sky, not even a white shirt
    u = float(np.clip((key @ G - 0.55) / 0.40, 0, 1))  # 0 at night, 1 by day
    mix = lambda n, m: tuple(float(x) for x in np.array(n) + (np.array(m) - n) * u)
    t = lambda v: tuple(round(float(x), 3) for x in v)
    return {**dict(sun=sun, key=t(key), sky=t(amb * [1.25, 1.22, 1.13]), skydir=(-0.2, 0.1, -1), amb=t(amb), dark=t(amb * [0.69, 0.73, 0.78]), rim=t(255 * hue / hue.max() * mix((0.84,) * 3, (1,) * 3)),
                   rimdir=(-1.2 * sun[0], -0.6, 2.6), ink=mix((14, 16, 30), (42, 34, 48)), inklit=mix((32, 36, 56), (96, 58, 46)), inkgreen=mix((14, 28, 36), (35, 58, 44)), fol=t(hue**0.4), leafrnd=0.5, leafrim=False), **more}  # fmt: skip


_lit = functools.lru_cache(16)(lit)


class Scene:
    # the place, in pixels of the painting
    PIC, HORIZON, DOWN = None, None, None  # HORIZON: how high the eye of the painter is: where level ground would end; in a room, where the edges that run away from us would meet.
    # DOWN: degrees the ground is looked down upon; it goes before HORIZON, 4 if there is neither. 30-50 for a close look from above, with BLUR: out of focus no painting looks wrong
    AT, M, LENS = (W / 2, 0.82 * H), 0.27 * W, 50
    GROUND, EDGE, BLADE = "floor", None, 20  # floor, grass or snow. EDGE: where the ground ends, ((x, y), ..), if that is not the horizon: a hill. All stand parallel to it
    SLOPE = 0.0  # degrees the ground climbs to the right. Then at=(x, y, s.floor(x, y)) or at=s.on(pixel), and gait(slope=s.SLOPE)
    MIRROR = 0.0  # how much of those who stand there the ground gives back: .2 a wet road, .12 a polished floor, .6 still water
    WIDE = W  # bg() width of a painting that is wider than the frame, for LOOK and MOVE to travel over
    TINT, SUN, DARK = None, LIGHT["noon"], 0.42  # TINT: times the painting. SUN: one of LIGHT; (to the right, away from us, down), the way the light goes; None, no sun. DARK: how dark the shadows are
    WIND = (-0.9, 0.3, 0.0)
    # the cut
    LOOK, FACE = None, None  # FACE: ("fox", 40, (960, 430), 4): four times as near, and at frame 40 the head of the fox lies on this pixel of the picture. Or a place of the world, (x, y, z), for "fox"
    THEN = None  # the other light of a cut in which it changes, a sunrise, a lamp, a cloud: what is different in it, dict(SUN=.., TINT=.., PIC=.., DARK=..). LAYERS=("granny", ..): it falls on these alone,
    # as the lamps of a car do that is itself in the picture. Where then() is above 0 they are drawn twice
    BLUR, SOFT = 0.0, {}  # pixels out of focus: the painting, and {layer: pixels}
    CAST = ()
    LAYERS = ()  # far to near. "fox robin" in one string: they touch, and are drawn together. Left out: each by itself, the nearer in front
    FLY = ()  # layers with no ground under them: no shadow, no grass
    MOVE = ()  # [(frame, (centre x, y, times larger)), ..]: the lens goes over the finished picture
    TRACK = ()  # the same, but only for the painting: the lens goes along with somebody who walks on the spot, and what lies behind him grows, or falls back
    FLIP = False  # the finished picture turned left to right, the cheap cure when two cuts disagree on who stands on which side. Lettering belongs in after() then, and the light comes from the other side
    PRE, ON = 24, 2  # frames before the cut, frames to a drawing: 1 for what is very fast

    def play(s, st, f):
        """everybody's pose at frame f"""

    def then(s, f):
        """how much of THEN there is at frame f: 0..1, or for every pixel of the picture: light that comes in from one side has an edge, slant((1, .4), u) makes one"""
        return ease(f / s.n)

    def lighting(s, other=None):
        """SUN as a dict for cel, whatever way it was written. other: THEN"""
        pic, sun, tint = ((other or {}).get(k, getattr(s, k)) for k in ("PIC", "SUN", "TINT"))
        return sun if isinstance(sun, dict) else _lit(pic, sun and tuple(sun), tint and tuple(tint))

    def wind(s, t):
        return np.array(s.WIND) * (1 + 0.45 * math.sin(t * 1.9) + 0.25 * math.sin(t * 4.3 + 1))

    def seen(s, name, f):
        """False while a layer is not there"""
        return True

    def floor(s, x, y):
        """how high the ground is there. Write your own for a step, a bank, a roof"""
        return x * math.tan(math.radians(s.SLOPE))

    # the set ---------------------------------------------------------------------------------------
    def set(s):
        """the stage with everybody on it. More of a set: st = super().set(); st.add("cart", cart()); return st"""
        for k, good, what in (("WIDE", lambda v: v >= W, f"how many pixels wide the painting is laid out, {W} or more"), ("ON", lambda v: 0 < v < 7, "how many frames a drawing stays: 1, 2 or 3")):
            v = getattr(s, k)
            if not (isinstance(v, int) and good(v)):
                raise ValueError(f"{s.name}: {k} = {v}, but that is {what}. Words in capitals are the engine's: call your own something else")
        cast = type(s).CAST
        st = s.st = Stage(*[make() for make in (cast if isinstance(cast, (tuple, list)) else (cast,))], res=(s.WIDE, H))
        if s.FACE:
            n, s.f, to, z = s.FACE
            s.near = (s.WIDE / 2, H / 2, 1.0)
            s.aim(st)
            s.play(st, s.f)
            p = st.cast[n] if isinstance(n, str) else None
            x, y = st.px(n if p is None else st.at(*(getattr(p, "crown", None) or ("head" if "head" in p.W else next(iter(p.W)), (0, 0, 0))), p))[0, :2]
            s.near = x - (to[0] - s.WIDE / 2) / z, y - (to[1] - H / 2) / z, float(z)
        s.aim(st)
        return st

    def aim(s, st):
        z = s.nearness()[2]
        st.aim(s.seat(*s.AT), s.M * z, s.LENS * z * W / s.WIDE, s.down())

    def nearness(s):
        """centre x, y and times larger: the part of the painting that is the picture"""
        if s.FACE and not hasattr(s, "near"):
            s.near = tuple(kept(s.name, "set")["near"])
        return s.near if s.FACE else tuple(map(float, s.LOOK or (s.WIDE / 2, H / 2, 1)))

    def seat(s, x, y):
        """a pixel of the painting -> where it lies in the picture"""
        a, b, z = s.nearness()
        return (x - a) * z + s.WIDE / 2, (y - b) * z + H / 2

    def down(s):
        return s.DOWN if s.DOWN is not None else 4 if s.HORIZON is None else math.degrees(math.atan2(s.AT[1] - s.HORIZON, W * s.LENS / 36))

    def px(s, x, y=0.0, z=0.0):
        """a place of the world -> its pixel in the picture, for under() and over()"""
        a, d, (u, v), m = math.radians(s.down()), W * s.LENS / 36 / s.M, s.seat(*s.AT), s.M * s.nearness()[2]
        k = m * d / (d + y * math.cos(a) - z * math.sin(a))
        return u + x * k, v - (y * math.sin(a) + z * math.cos(a)) * k

    def on(s, x, y):
        """a pixel of the painting, on the ground -> that place in the world: at=s.on(1320, 760)"""
        a, d, t = math.radians(s.down()), W * s.LENS / 36 / s.M, math.tan(math.radians(s.SLOPE))
        p, q = (x - s.AT[0]) / s.M, (s.AT[1] - y) / s.M
        b = (q - t * p * math.cos(a)) / (d * math.sin(a)) if a > 1e-3 else 0.0  # seen edge on, all ground is at depth 0
        k = 1 / (1 - b * math.cos(a) + t * p / d * math.sin(a))  # so much farther than the origin
        return p * k, b * d * k, t * p * k

    def note(s, name, P):
        """in play(): remembers where a place of the world is in the picture, a mouth, a lamp: s.note("lamp", st.at("hand", p, "girl"))"""
        s.notes.setdefault(name, {})[s.f] = s.st.px(P)[0].round(1).tolist()

    def noted(s, name, f):
        """in under() and over(): where it was at frame f -> x, y, distance; None if it was not there"""
        return kept(s.name, "notes").get(name, {}).get(str(f))

    def layers(s):
        return tuple(L for L in ((s.LAYERS,) if isinstance(s.LAYERS, str) else s.LAYERS) if L)

    # drawing ---------------------------------------------------------------------------------------
    def cels(s, h):
        s.notes, feet = {}, {}
        st = s.set()
        light = s.lighting(), s.lighting(s.THEN)
        named, here = {n for L in s.layers() for n in L.split()}, {o.name.split(".")[0] for o in passes.objects()}
        if named - here:
            raise ValueError(f"{s.name}: LAYERS names {', '.join(sorted(named - here))}, who is not in this cut. There are: {', '.join(sorted(here))}")
        if named and set(st.cast) - named:
            print(f"! {s.name}: {', '.join(sorted(set(st.cast) - named))} is in CAST but in none of the LAYERS, so nobody will see it", flush=True)
        for f in range(-s.PRE, s.n):
            s.f = f
            s.play(st, f)
            st.step(1 / 24, s.wind(f / 24))
            if f < 0 or f % s.ON:
                continue
            own = lambda o: o.name.split(".")[0]
            for L in s.layers() or dict.fromkeys(own(o) for o in passes.objects()):
                name, who = L.replace(" ", "+"), L.split()
                if not s.seen(name, f):
                    continue
                for o in passes.objects():
                    o.hidden = own(o) not in who
                h.draw(st, name, f // s.ON, light[0])
                s._two(f, name) and h.draw(st, name + ".then", f // s.ON, light[1])
                W_ = [next(iter(st.cast[n].W.values())) if n in st.cast else st.obj(n).W for i, n in enumerate(who) if not i or hasattr(st.cast.get(n), "feet")]  # a cup, a hat: whoever carries it stands
                feet.setdefault(name, {})[f] = np.ravel([st.px((*w[:2, 3], s.floor(*w[:2, 3])))[0].round(1) for w in W_]).tolist()  # x, y, distance, one after the other
            st.show()
        h.keep("feet", feet)
        h.keep("notes", {k: {f: p for f, p in v.items() if f >= 0} for k, v in s.notes.items()})
        h.keep("set", dict(near=s.nearness()))

    # shooting --------------------------------------------------------------------------------------
    def back(s, f):
        """the painting as the cut sees it, with the wind in its grass"""
        x, y, z = s.nearness()
        if s.FACE:  # a close-up of somebody at the edge: the painting stays inside itself, out of focus nobody sees that
            x, y = (min(max(v, q / 2 / z), q - q / 2 / z) for v, q in ((x, s.WIDE), (y, H)))
        a = picture(s.PIC, s.WIDE, (x, y, z), s.BLUR, s.TINT)
        if s.THEN:
            a = over(a, picture(s.THEN.get("PIC", s.PIC), s.WIDE, (x, y, z), s.BLUR, s.THEN.get("TINT", s.TINT)), s.share(f))
        a = view(a, *path(s.TRACK, f), w=s.WIDE) if s.TRACK else a
        if s.GROUND != "grass":
            return a
        xs, ys = s.edge()
        y = np.interp(np.arange(s.WIDE), xs, ys)[None]
        return a * (1 + (gusts(f / 24, 0.11, s.to, w=s.WIDE) - 1) * sm(y, y + 70, np.arange(H)[:, None])[..., None].astype(np.float32))

    to = property(lambda s: 1 if s.WIND[0] > 0 else -1)

    def edge(s):
        """where the ground ends, in the picture: xs, ys"""
        y = s.AT[1] - math.tan(math.radians(s.down())) * W * s.LENS / 36
        P = np.array([s.seat(*p) for p in s.EDGE or ((0, y), (s.WIDE, y))]).T
        return P[0], np.maximum(P[1], -200.0)

    def soles(s, P, xs, ys):
        """on which lines a layer stands. Of several in it, P = x, y, distance, x, .., each has its own: the line of the whole layer, which goes from one to the next, and [(from x, to x, line, height of the feet), ..]"""
        low = lambda d, ys: np.maximum(ys + d, ys + 7.0 * (s.EDGE is not None))
        foot = lambda x, line: float(np.interp(x, xs, line))
        P = [(x, y - np.interp(x, xs, ys)) for x, y, _ in np.reshape(P, (-1, 3))]
        if np.ptp([d for _, d in P]) < 3:
            one = low(P[0][1], ys)
            return (xs, ys, one), [(0, s.WIDE, one, foot(P[0][0], one))]
        P = sorted(P)
        m = [0, *(int((a + b) / 2) for (a, _), (b, _) in zip(P, P[1:])), s.WIDE]
        X = np.union1d(xs, np.linspace(0, s.WIDE, 121))
        d = np.interp(X, *np.array([(a + (b - a) * u, v) for (a, p), (b, q) in zip(P, P[1:]) for u, v in ((0.35, p), (0.65, q))]).T)
        return (X, Y := np.interp(X, xs, ys), low(d, Y)), [(a, b, q := low(d, ys), foot(x, q)) for a, b, (x, d) in zip(m, m[1:], P)]

    def share(s, f, name=None):
        """how much of THEN every pixel has, or a layer there, which may be one it does not fall on"""
        who = (s.THEN or {}).get("LAYERS", name)
        on = s.THEN and (name is None or name in [n.replace(" ", "+") for n in ((who,) if isinstance(who, str) else who)])
        return np.broadcast_to(np.float32(s.then(f) if on else 0), (H, s.WIDE)).copy()

    def _two(s, f, name):
        """is anything of THEN to be seen while the drawing of frame f stays?"""
        try:
            return bool(s.THEN) and any(s.share(i, name).max() > 0 for i in range(f, min(f + s.ON, s.n)))
        except FileNotFoundError:  # then() goes by s.noted(), and that is only known when all is drawn
            return True

    def layer(s, name, f):
        C, A = cel(s.name, name, f // s.ON, s.WIDE, H)
        if (u := s.share(f, name)).max() > 0:
            D, B = cel(s.name, name + ".then", f // s.ON, s.WIDE, H)
            C, A = over(C, D, u), np.maximum(A, B)
        k = s.SOFT.get(name)
        if k:
            B = cv2.GaussianBlur(np.dstack([C * A[..., None], A]), (0, 0), k)
            C, A = B[..., :3] / np.maximum(B[..., 3:], 1e-3), B[..., 3]
        return C, A

    def under(s, a, f):
        """something behind everybody"""
        return a

    def between(s, a, name, f):
        """something behind this layer, in front of those before it"""
        return a

    def over(s, a, f):
        """something in front of everybody"""
        return a

    def after(s, a, f):
        """last of all, when the lens has moved: lettering, a fade. It stays where it is"""
        return a

    def shoot(s, f):
        d, (xs, ys), snow = f - f % s.ON, s.edge(), s.GROUND == "snow"
        L = [(name, q[str(d)]) for name, q in kept(s.name, "feet").items() if str(d) in q]
        order = [n.replace(" ", "+") for n in s.layers()]
        L = sorted(L, key=(lambda q: order.index(q[0])) if order else lambda q: -q[1][2])
        lights = []
        for q in (None, s.THEN) if s.THEN else (None,):
            sun = s.lighting(q)
            x, y, z = sun["sun"]  # the shadows lie where the light goes: long in the evening, towards us when it comes from behind
            lean, flat = max(min(-0.85 * x / z, 1.5), -1.5), math.copysign(max(0.12, min(abs(y / z), 2.5) * math.sin(math.radians(s.down() + 6))), y)
            lights.append((0.75 if snow else (q or {}).get("DARK", s.DARK), lean, flat, sun.get("cast", 1.0)))
        a = g = s.under(s.back(f), f)
        out, gone, glass = [], np.zeros((H, s.WIDE), np.float32), []
        for name, P in L:  # all the shadows first: they fall on the ground, not on those who stand there, and one on another is no darker
            (C, A), u = s.layer(name, f), s.share(f, name)
            foot, each = (None, ()) if name in s.FLY else s.soles(P, xs, ys)
            for p, q, line, y in each:
                B = A if q - p == s.WIDE else np.where((np.arange(s.WIDE) >= p) & (np.arange(s.WIDE) < q), A, 0)
                for k, (dark, lean, flat, cast) in zip((1 - u, u), lights):  # while the light changes, both shadows are there
                    gone = np.maximum(gone, dark * k * fall(B, xs, ys, line, lean, flat, cast)) if k.max() > 0 else gone
                s.MIRROR and 0 < y < H - 4 and glass.append((C, B, y + 4))
            out.append((name, C, A, foot))
        g = g * (1 - gone[..., None] * (1 - np.float32((0.60, 0.70, 0.92) if snow else (0, 0, 0))))
        for q in glass:
            g = over(g, *fx.mirror(*q, f / 24, calm=0.5, op=s.MIRROR, fade=1.1 * s.M * s.nearness()[2]))
        a = g
        for i, (name, C, A, foot) in enumerate(out):
            a = over(s.between(a, name, f), C, A)
            a = a if foot is None else cover(a, g, *foot, s.GROUND, s.BLADE * s.nearness()[2] ** 0.8, 3 + i, f / 24, s.to)
        a = s.over(a, f)
        if s.MOVE or s.WIDE != W:
            a = view(a, *(path(s.MOVE, f) if s.MOVE else (s.WIDE / 2, H / 2, 1.0)))
        return s.after(bloom(np.ascontiguousarray(a[:, ::-1]) if s.FLIP else a, 0.86, 0.2), f)
