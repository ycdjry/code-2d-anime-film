"""The sample film, 10.5 seconds: a gust takes the washing of a snail that carries its house. Three cuts, two paintings, one light."""

import numpy as np, math, cv2
import fx
from film import cut, cel, bg, kept
from stage import Stage
from cast import snail
from cel import LIGHT
from motion import ease, path
from plants import meadow
from comp import W, H, over, view, stand, gusts, grassline, below, shadow, bloom

TITLE, LANG, POSTER = "The Washing", "en", ("c01", 60)
ALT = "A snail as large as a cart carries its house over a hill. A gust takes the washing."
SUN = dict(LIGHT["noon"], key=(1.10, 1.05, 0.94), wk=1.6, glow=0.75)
# warmer and darker than the painted clouds, or it is lost among them
SMOKE = [
    (0.99, 0.965, 0.92),
    (0.90, 0.875, 0.86),
    (0.76, 0.75, 0.78),
    (0.62, 0.63, 0.70),
]
GREEN = dict(fol=(0.74, 0.92, 0.84), leafrnd=0.62)  # cel grass takes the painted grass's green


def breeze(t, gust=None, depth=1.0):
    """the wind of the film: toward the left, so smoke, washing, grass and feelers all agree. gust: (time, length)"""
    k = 1 + 0.40 * math.sin(t * 1.7) + 0.22 * math.sin(t * 3.9 + 1)
    if gust:
        u = (t - gust[0]) / gust[1]
        k += 3.4 * max(0.0, math.sin(math.pi * min(max(u, 0), 1))) ** 0.7
    return np.array([-1.1 * k, depth * k, 0.12 * k])  # depth: across the washing line, blown along it the washing only folds up


def climb(t, x0, speed, slope=0.0):
    """glides, never stops dead: the shell rocks half a beat behind the pull of the foot, the head behind the shell"""
    p = t * 0.8
    x = x0 + speed * (t + 0.10 * math.sin(p * 2 * math.pi))
    return dict(
        at=(x, 0, x * math.tan(math.radians(slope))),
        turn=(-slope, 0, 90),
        phase=p,
        stretch=1 + 0.025 * math.sin(p * 2 * math.pi),
        shell=(-8 + 2.6 * math.sin(p * 2 * math.pi - 1.1), 2.2 * math.sin(p * math.pi - 0.5), 0),
        neck=(3 * math.sin(p * 2 * math.pi - 1.9), 0, 5 * math.sin(p * math.pi - 1)),
        head=(-3 * math.sin(p * 2 * math.pi - 2.6), 0, 7 * math.sin(p * math.pi - 1.5)),
    )


@cut("c01", 96)
class C01:
    """over the hill it comes"""

    CAM = ((0, -14, 1.65), (0, 0, 1.65), 40)
    # the painted crest, measured with film.py grid; the camera is set so that world x = 0, z = 0 lands on it
    CREST = np.array([(0, 940), (400, 895), (700, 838), (1000, 785), (1267, 740), (1500, 698), (1750, 672), (1920, 652)], float)

    def cels(s, h):
        st = Stage(p := snail())
        st.camera(*s.CAM)
        top = []
        for f in range(-40, s.n):
            st.pose(climb(f / 24, -1.35, 0.42, 9.8))
            st.step(1 / 24, breeze(f / 24))
            top.append(st.at(*p.chimney))
            if f >= 0 and f % 2 == 0:
                h.draw(st, "snail", f // 2, SUN)
        h.keep("chimney", top)
        st = Stage(
            plants=meadow(-2.6, -9.6, 2.6, -8.4, 420, (0.30, 0.74), 0.021, seed=5, lean=(-0.22, 0), flowers_=0.03, clear=[(0.1, -9, 1.5)])
        )
        st.camera(*s.CAM)  # a few blades close to the lens
        for f in range(0, s.n, 2):
            st.sway(f / 24, 0.10, 0.9, -3.0)
            h.draw(st, "near", f // 2, dict(SUN, **GREEN))

    def __init__(s):
        s.fr = None

    def smoke(s):
        """in the world, seen through the same camera. Few large puffs, born small inside the chimney"""
        import passes

        passes.camera(*s.CAM, res=(W, H))
        c = fx.Cloud3(3)
        s.fr = []
        g = np.random.default_rng(2)
        for f, P in zip(range(-40, s.n), kept("c01", "chimney")):
            if f % 2 == 0:
                c.emit(
                    1,
                    P - [0, 0, 0.06],
                    (-0.25 + g.normal() * 0.08, 0, 0.80),
                    (0.105, 0.15),
                    (1.7, 2.9),
                    0.015,
                    0.10,
                    3.3,
                    1.0,
                    0.05,
                    0,
                    f / 24,
                )
            c.step(1 / 24, breeze(f / 24) * [0.62, 0, 0.3])
            f % 2 == 0 and f >= 0 and s.fr.append(c.draw(f / 24, passes.proj, W * 40 / 36))

    def shoot(s, f):
        if s.fr is None:
            s.smoke()
            xs, ys = s.CREST.T
            s.low = grassline(xs, ys - 4, 5, 20, 0.2)
        d = f // 2
        a = bg("hill") * (1 + (gusts(f / 24, 0.15, -1) - 1) * s.low[..., None])  # wind runs over the painted grass as light
        a = over(a, *fx.smoke(s.fr[d], SMOKE, light=(-0.55, -0.70, 0.45)), 0.93)
        a = stand(a, *cel("c01", "snail", d), *s.CREST.T, t=f / 24)
        C, A = cel("c01", "near", d)
        a = over(a, cv2.GaussianBlur(C, (0, 0), 1.6), cv2.GaussianBlur(A, (0, 0), 1.6))
        z = 1 + 0.045 * ease(f / s.n)
        return bloom(view(a, 960 + 30 * (z - 1) / 0.045, 540 - 6 * (z - 1) / 0.045, z), 0.86, 0.22)


@cut("c02", 60)
class C02:
    """the gust"""

    CAM = ((0, -6.2, 1.30), (0.05, 0, 1.84), 45)
    GUST = (16 / 24, 1.5)

    def cels(s, h):
        st = Stage(snail())
        st.camera(*s.CAM)
        for f in range(-40, s.n):
            t = f / 24
            p = climb(t, -0.95, 0.10)
            p["turn"] = (0, 0, 52)
            k = ease((f - 22) / 7, "out") * (1 - ease((f - 40) / 10))
            p["neck"] = (p["neck"][0] + 13 * k, 0, p["neck"][2] * 0.6)
            p["head"] = (
                p["head"][0] + 9 * k,
                0,
                path([(-40, [0]), (4, [-6]), (15, [10]), (22, [6]), (32, [-4]), (44, [-16]), (60, [-20])], f)[0],
            )
            st.hanging("eyeR").short = path([(-40, [1]), (23, [1]), (27, [0.34]), (39, [0.40]), (46, [1.10]), (52, [1]), (60, [1])], f)[0]
            st.hanging("eyeL").short = path([(-40, [1]), (25, [1]), (30, [0.74]), (40, [0.78]), (47, [1.06]), (53, [1]), (60, [1])], f)[0]
            st.pose(p)
            st.step(1 / 24, breeze(t, s.GUST, -0.9))
            f >= 0 and f % 2 == 0 and h.draw(st, "snail", f // 2, SUN)

    def shoot(s, f):
        t = f / 24
        a = view(bg("hill"), 1130 + 10 * t, 420 - 6 * t, 1.42)
        a = cv2.GaussianBlur(a, (0, 0), 3.2)
        if 14 <= f < 54:
            a = over(
                a,
                *fx.windlines(
                    (f // 2) / 12 - 0.5, 12, 7, speed=-2600, length=(500, 1100), wd=4.6, op=0.9 * math.sin(math.pi * (f - 14) / 40)
                ),
            )
        return bloom(over(a, *cel("c02", "snail", f // 2)), 0.86, 0.20)


@cut("c03", 96)
class C03:
    """there it goes"""

    CAM = ((-0.6, -9.0, 3.3), (-1.25, 0, 2.55), 30)

    def cels(s, h):
        st = Stage(snail())
        st.camera(*s.CAM)
        sh = st.hanging("sheet")
        eyes = [(e, e.X.copy()) for e in (st.hanging("eyeL"), st.hanging("eyeR"))]
        for f in range(-40, s.n):
            t = f / 24
            p = climb(t, 0, 0.03)
            p["at"] = (1.55, 0.1, 0)
            p["turn"] = (0, 0, 68)
            u = ease((f - 14) / 26)
            p["neck"] = (-16 * u, 0, -6 * u)
            p["head"] = (-6 * u, 0, -14 * u)
            st.pose(p)
            for (e, X), lean in zip(eyes, (-0.04, -0.24)):
                v = ease((f - 20) / 14, "over")
                e.X = X + np.outer(np.linspace(0, 1, 4) ** 1.6, st.cast["snail"].W["head"][:3, :3].T @ [lean, 0.1, 0.10]) * v
                e.short = 1 + 0.34 * v  # the snail goes on, only its eyes stand up and look back
            if f >= 9:
                sh.cut, sh.fall = True, 0.10
                g = 1 + 0.35 * math.sin(t * 5.1)
                # free, and lifted out over the valley
                sh.wind = np.array([-3.5 * g, 1.5, 2.4 - 1.7 * ease((f - 16) / 34) + 0.8 * math.sin(t * 3.3)]) * ease((f - 5) / 14)
            st.step(1 / 24, breeze(t, (0.1, 1.2)))
            if f >= 0 and f % 2 == 0:
                st.show(but=["sheet"])
                h.draw(st, "snail", f // 2, SUN)
                st.show("sheet")
                h.draw(st, "sheet", f // 2, SUN)

    def __init__(s):
        s.g = None

    def ground(s):
        """the grass of the other painting, sheared until its slope lies flat: one hand painted both"""
        M = np.float32([[-1.35, 0, 2200], [0.213, 1.42, -497]])
        xs, ys = (C01.CREST[::-1] @ M[:, :2].T + M[:, 2]).T
        s.g = below(cv2.warpAffine(bg("hill"), M, (W, H), borderMode=cv2.BORDER_REFLECT), xs, ys)
        s.m = grassline(xs, ys + 4, 7, 34, 1.4, lean=0.4, thick=3.6)
        s.b = grassline([0, 1330, 1560, 1920], [1200, 1100, 1010, 985], 9, 60, 1.6, lean=0.5, thick=4.4)

    def shoot(s, f):
        if s.g is None:
            s.ground()
        d, t = f // 2, f / 24
        u = ease(f / s.n)
        a = view(bg("valley"), 985 - 50 * u, 548 - 26 * u, 1.10)
        a = over(a, *cel("c03", "sheet", d))
        C, A = cel("c03", "snail", d)
        g = s.g * gusts(t, 0.13, -1)
        a = over(a, g * (1 - 0.42 * shadow(A, 1010)[..., None]), s.m)
        if f < 40:
            a = over(a, *fx.windlines(d / 12, 9, 3, speed=-2400, length=(500, 1100), wd=4.2, op=0.85 * (1 - f / 40)))
        a = over(a, C, A)
        a = over(a, g * 0.94, s.b)
        return bloom(a, 0.86, 0.22)
