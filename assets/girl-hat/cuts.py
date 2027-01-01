"""Three cuts, 11 seconds: the wind takes a girl's hat and gives it to a scarecrow. What people can do: walk and stop, grab at something, lose a hat, show what they think, wave. Uses the painting of the snail film."""

from geo import T
from scene import *
from cast import crow, girl, straw
from people import POSES, STAND, add, change, gait, mirror, on, reach
from rig import between

TITLE, LANG, POSTER = "The Hat", "en", ("a3", 104)
ALT = "The wind takes a girl's straw hat and puts it on a scarecrow. She lets it keep the hat."
up = lambda f, a, b: ease((f - a) / (b - a))  # 0 until frame a, 1 from frame b on


class Hill(Scene):
    PIC, EDGE = "hill", ((0, 940), (400, 895), (700, 838), (1000, 785), (1267, 740), (1500, 698), (1750, 672), (1920, 652))  # the painted crest
    AT, M, LENS, DOWN, SLOPE = (960, 793), 330, 40, 0, 9.8
    SUN = dict(LIGHT["noon"], key=(1.10, 1.05, 0.94), wk=1.6)
    CAST, LAYERS, GROUND = (girl, crow, straw), "crow girl straw", "grass"  # they touch: one layer
    GUST = 99.0  # the second it blows
    HERE, POST = property(lambda s: s.on(722, 834)), property(lambda s: s.on(1340, 727))  # where she stops, where it stands

    def wind(s, t):
        return np.array([1.0 + 0.3 * math.sin(t * 2.1) + 4.5 * math.exp(-(((t - s.GUST) / 0.45) ** 2)), 0.5, 0.1])


@cut("a1", 120)
class A1(Hill):
    """the hat changes heads"""

    GUST = 1.95

    def play(s, st, f):
        t = f / 24
        p = gait(t, "walk", 1.28, heading=90, slope=s.SLOPE, stop=1.15, to=s.HERE)
        p = change(p, dict(STAND, turn=(0, 0, 62)), up(f, 48, 62))
        p = add(p, head=(-20 * up(f, 47, 53) + 8 * up(f, 74, 90), 0, 18 * up(f, 60, 84)), look=(0.5 * up(f, 47, 52), 0.6 * up(f, 47, 52) - 0.3 * up(f, 74, 90)))
        p.update(wide=0.9 * up(f, 46, 49), mouth=0.55 * up(f, 47, 51) - 0.3 * up(f, 92, 104), brow=-0.5 * up(f, 47, 51), smile=0.3 - 0.5 * up(f, 46, 50), eyes=blink(f, 20, 100), blush=0.3)
        st.pose("girl", p)
        nod = math.exp(-max(f - 88, 0) / 7) * math.cos((f - 88) * 0.9) * (f >= 88)
        st.pose("crow", dict(at=s.POST, head=(7 * nod, 0, 0)))
        A, B = on(st.cast["girl"])["M"], on(st.cast["crow"])["M"]
        C = T(-0.05, 0, 0.34) @ B  # first over his head, then down on it: from the side it would go through him
        u = np.clip((f - 47) / 36, 0, 1) ** 0.85
        M_ = between(A, C, u, high=0.42, spin=(0, 0, -360)) if u < 1 else between(C, B, ((f - 83) / 5) ** 2)
        M_[2, 3] += 0.10 * math.sin(u * 2 * math.pi) * math.sin(u * math.pi)  # the wind lets go of it once and takes it up again
        st.pose("straw", dict(M=M_))
        grab = up(f, 49, 55) * (1 - up(f, 66, 80))  # too late
        if grab:
            st.pose("girl", reach(st.cast["girl"], p, "R", A[:3, 3] + [0.16, -0.05, 0.24], grab, grip=-0.8))


@cut("a2", 54)
class A2(Hill):
    """she looks at it: it suits him"""

    FACE, BLUR, CAST, LAYERS = ("girl", 30, (900, 190), 4.6), 5, girl, ()

    def play(s, st, f):
        p = dict(STAND, at=s.HERE, turn=(0, 0, 52), head=(-9, 6 * up(f, 20, 32), 8), look=(0.45, 0.35), blush=0.3)
        p.update(wide=0.7 * (1 - up(f, 14, 22)), brow=-0.5 * (1 - up(f, 14, 22)), mouth=0.3 * (1 - up(f, 12, 20)) + 0.3 * up(f, 30, 36), smile=lerp(-0.2, 1.0, up(f, 18, 30)))
        st.pose("girl", dict(p, eyes=blink(f, 14), glad=f > 34, torso=(breath(f / 24), 0, 0)))


@cut("a3", 108)
class A3(Hill):
    """he may keep it"""

    LOOK, GUST = (1180, 520, 1.45), 3.3

    def play(s, st, f):
        t = f / 24
        st.pose("crow", dict(at=s.POST))
        st.pose("straw", on(st.cast["crow"]))
        for n, k in ("sleeveL", 1.0), ("sleeveR", 0.25):  # and he waves back
            st.hanging(n).wind = s.wind(t) + k * up(f, 74, 80) * np.array([3.0, 0, 9 + 7 * math.sin(t * 13)])
        p = gait(t + 0.5, "walk", 1.28, heading=90, slope=s.SLOPE, stop=0.75, to=s.on(1165, 757))
        p = change(p, dict(STAND, at=s.on(1060, 775), turn=(0, 0, 64)), (f - 52) / 16)
        p = change(p, dict(mirror(POSES["wave"]), turn=(0, 0, 50)), (f - 62) / 10)
        w = up(f, 66, 72)
        p = add(p, head=(-14, 0, 6), look=(0.3, 0.5), hand_L=(0.09 * math.sin(t * 11) * w, -0.05 * w, 0.05 * w), palm_L=(0, 0, 30 * math.sin(t * 11 - 0.5) * w))
        p.update(smile=0.5 + 0.5 * up(f, 40, 52), eyes=blink(f, 46), blush=0.3)
        st.pose("girl", p)
        u = up(f, 14, 28) * (1 - up(f, 40, 52))  # almost
        if u:
            brim = on(st.cast["crow"])["M"][:3, 3] + [-0.20, -0.06, 0.0]
            st.pose("girl", reach(st.cast["girl"], p, "R", brim, u, grip=0.1))
