"""One cut, 6 seconds: a fox trots up a hill and sits down to look out. A robin takes its head for a post. Uses the painting of the snail film."""

from scene import *
from cast import fox, robin
from animals import *
from birds import wings, perk

TITLE, LANG, POSTER = "The Post", "en", ("a1", 118)
ALT = "A fox sits on a hill. A robin lands on its head."


@cut("a1", 144)
class A1(Scene):
    """somebody takes its head for a post"""

    PIC, EDGE = "hill", ((0, 940), (400, 895), (700, 838), (1000, 785), (1267, 740), (1500, 698), (1750, 672), (1920, 652))  # the painted crest
    AT, M, LENS, DOWN, SLOPE = (960, 793), 609, 40, 0, 9.8
    SUN = dict(LIGHT["noon"], key=(1.10, 1.05, 0.94), wk=1.6)
    CAST, LAYERS, GROUND = (fox, robin), "fox robin", "grass"
    MOVE = [(60, (960, 540, 1.0)), (120, (1020, 530, 1.1)), (144, (1020, 530, 1.1))]
    DOWN_AT = 94  # the robin has landed

    def play(s, st, f):
        t = f / 24
        p = gait(t, "trot", 0.42, heading=90, slope=s.SLOPE, stop=0.95, to=(-0.05, 0, 0))
        u = (t - 2.35) / 0.7
        if u > 0:
            p = change(p, dict(POSES["sit"], turn=(-4, 0, 90)), u)  # it sits more upright than the hill
        dip = path([(66, [0]), (76, [-8]), (92, [-6]), (95, [9]), (101, [2]), (110, [3])], f)[0]
        look = path([(64, [0, 0, 0]), (74, [-10, 0, -20]), (92, [-6, 0, -26]), (112, [-6, 0, -26]), (122, [4, 10, -52])], f)
        p = add(p, neck=(dip, 0, 0), head=look)
        p["ears"] = path([(88, [0]), (94, [0.7]), (106, [0.55]), (120, [0.15])], f)[0]
        p["eyes"] = 0.0 if s.DOWN_AT < f < s.DOWN_AT + 7 or 128 <= f < 132 else 1.0
        st.pose("fox", p)
        L = st.at(*st.cast["fox"].crown, "fox")
        if f >= s.DOWN_AT:
            return st.pose("robin", dict(at=tuple(L), turn=(0, 0, -82), **{**perk(f - s.DOWN_AT, seed=4), "bob": -0.05 * (f < s.DOWN_AT + 4)}))
        P = path([(70, (1.9, -0.5, 1.75)), (84, L + [0.45, -0.10, 0.34]), (91, L + [0.06, 0, 0.09]), (s.DOWN_AT, L)], f)
        brake = ease((f - 82) / 7)
        q = dict(wings(f, off=0 if f > 80 else 5), tuck=float(f < 90), spread=0.2 + 0.7 * brake)
        st.pose("robin", dict(q, at=tuple(P), turn=(12 - 58 * brake * (1 - ease((f - 91) / 3)), 0, -82)))
