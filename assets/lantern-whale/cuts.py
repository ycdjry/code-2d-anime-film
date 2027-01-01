"""The Lantern Whale, 18 seconds, four cuts. A whale made of a paper lantern swims over a snow town at night and leaves one small lamp by a dark window.

One beat is half a second, a bar three beats = 36 frames; every cut is whole bars (3 + 2 + 4 + 3), so the music can lie on the picture.
The one prop to follow is the small lamp: on the pole in c01 and c02, handed to the hook in c03, alone in c04."""

import functools
import numpy as np, math, cv2
import fx
from film import cut, cel, bg, kept, glow
from stage import Stage
from cast import whale, lamp, hook
from cel import LIGHT, FIRE
from motion import ease, path, sm
from comp import H, W, bloom, over, patch, screen, streaks, view
from light import halo, lamplight, night, pool, snowfall, stars, strokes

TITLE, LANG, POSTER = "灯鲸", "zh", ("c02", 40)
ALT = "一头纸灯笼做的鲸鱼，夜里从雪山脚下的小镇上空游过，把一盏小灯挂在一户人家黑着的窗外；它往雪山游去时，那扇窗也亮了。"

MOON = dict(
    LIGHT["night"], key=(0.62, 0.74, 0.92), amb=(0.34, 0.41, 0.58), dark=(0.22, 0.27, 0.43), rimdir=(-0.7, -0.7, 1.8), glow=1.0, wear=0
)
BPS = 0.5  # beats of the tail a second: slow, it is seven metres long


def lit(st, w, l=None, r=3.4):
    """the moon outside, and the whale's own flame on whatever hangs near it"""
    q = [dict(at=st.at("root", (0, -0.6, -0.2), w), r=r, cols=FIRE)] if w else []
    if l:
        q.append(dict(at=st.hanging("light").P[-1] - [0, 0, 0.2], r=0.9, cols=FIRE))
    return dict(MOON, lamps=q)


def swim(t, x=0.0, y=0.0, z=0.0, yaw=68.0, pitch=0.0, roll=0.0, amp=1.0, ph0=0.0, **k):
    """one pose of the swimming whale. The beat drives all: the body heaves against the tail, the fins row half a beat behind"""
    ph = ph0 + 2 * math.pi * BPS * t
    return dict(
        at=(x, y, z + 0.10 * amp * math.sin(ph - 0.9)),
        turn=(pitch + 2.6 * amp * math.sin(ph + 0.5), roll + 2.0 * math.sin(ph * 0.5 + 1), yaw),
        phase=ph,
        amp=amp,
        fin_R=46 + 13 * math.sin(ph - 1.3),
        fin_L=46 + 13 * math.sin(ph - 1.3),
        fin_R_tip=-13 * math.sin(ph - 2.2),
        fin_L_tip=-13 * math.sin(ph - 2.2),
        tip=16 * math.sin(ph - 2.3 - 1.4),
        flame=0.05 * math.sin(t * 5.3) + 0.03 * math.sin(t * 11.7 + 1),
        **k,
    )


def surge(t, k=0.10):
    """how far it has come after t seconds at speed 1: it gathers way on every beat and glides after"""
    w = 2 * math.pi * BPS
    return t + k * (math.sin(w * t - 2.0) - math.sin(-2.0))


def breeze(t):
    return np.array([-0.9 - 0.35 * math.sin(t * 1.7), 0.25, 0.08 * math.sin(t * 2.9)])


def not_sky(day, *boxes):
    """1, but 0 where one of the boxes (x0, y0, x1, y1) shows blue sky: an outline drawn by hand always takes in a little of it, and that gets the wrong light"""
    m = np.zeros((H, W), np.float32)
    for x0, y0, x1, y1 in boxes:
        q = day[y0:y1, x0:x1]
        m[y0:y1, x0:x1] = sm(0.20, 0.29, q[..., 2] - q[..., 0])
    return 1 - np.clip(cv2.GaussianBlur(cv2.dilate(m, np.ones((3, 3))), (0, 0), 0.8), 0, 1)


def mirror(a, glass, panes, C, A, lx, ly, dx=92, dy=12, op=0.50, room=1.0):
    """the lamp a second time in the panes, dimmer; old glass, so every pane shows it a little out of place. And some of its light gets into the room"""
    a = a.copy()
    r = np.hypot(np.arange(W, dtype=np.float32)[None] - lx - 0.75 * dx, np.arange(H, dtype=np.float32)[:, None] - ly - 30)
    a += (glass * np.exp(-((r / 300) ** 2)))[..., None] * np.float32([0.20, 0.105, 0.035]) * room
    for q, (ex, ey) in zip(panes, ((0, -2), (7, 6), (-2, 0), (-4, 4), (4, -3), (11, 2))):
        x0, y0, x1, y1 = min(v[0] for v in q) - 3, min(v[1] for v in q) - 3, max(v[0] for v in q) + 3, max(v[1] for v in q) + 3
        c, m = (cv2.GaussianBlur(v[y0 - dy - ey : y1 - dy - ey, x0 - dx - ex : x1 - dx - ex], (0, 0), 1.6) for v in (C, A))
        a[y0:y1, x0:x1] = over(a[y0:y1, x0:x1], c * np.float32([0.95, 0.80, 0.62]), m * glass[y0:y1, x0:x1], op)
    return a


def spout(a, t, V, f0, size=1.0, seed=3):
    """what a lantern whale blows: three puffs of sparks out of the vent, each from where the vent is by then (V: its place at every frame). They shoot up, open like a fan and go out one by one"""
    E = 0
    for k, (df, n, h) in enumerate(((0, 300, 1.0), (4, 220, 0.85), (9, 140, 0.62))):
        u = t - (f0 + df) / 24
        if 0 <= u < 2.6:
            x, y = V[min(f0 + df, len(V) - 1)][:2]
            E = E + fx.embers(
                u + 1.6,
                x,
                y,
                n,
                (170 * size * h, 520 * size * h),
                120 * size * h,
                (0.8, 2.1),
                -14,
                size=(1.6 * size + 0.6, 3.6 * size + 1.0),
                seed=seed + k,
                t0=1.6,
                t1=1.86,
            )
    if isinstance(E, int):
        return a
    E = E * np.float32([1.0, 0.88, 0.62])
    return screen(a, E * 1.05 + cv2.GaussianBlur(E, (0, 0), 6) * 0.9 + cv2.GaussianBlur(E, (0, 0), 30) * 1.6)


def wisps(a, t, g, v=700.0, op=0.55, box=(600, 900), seed=2):
    """chimney smoke and mist that slide past close to the lens, low in the picture. Blue in the dark, gold where the light g gets to them"""
    A, S = streaks(180, v, 640, 120, t, 0.52, 4.2, seed)
    l = cv2.resize(
        cv2.GaussianBlur(cv2.resize(g, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 17), (W, H), interpolation=cv2.INTER_LINEAR
    )
    l = sm(0.10, 0.55, l).astype(np.float32)[..., None]
    c = np.float32([0.36, 0.46, 0.70]) * (1 - l) + np.float32([1.0, 0.74, 0.45]) * l
    return over(a, c * (1 - 0.22 * S[..., None]), A * sm(*box, np.arange(H, dtype=np.float32))[:, None], op)


@cut("c01", 108)
class C01:
    """over the town it comes"""

    CAM = ((0, -19.0, 0.6), (0, 0, 0), 40)

    def pose(s, f):
        t = f / 24
        d = surge(t - 0.5) * 3.35
        k = math.radians(73)
        return swim(
            t,
            -12.4 + d * math.sin(k),
            3.6 - d * math.cos(k),
            -0.55 + 0.75 * ease((t - 0.4) / 4.2),
            71,
            -5 * math.sin(math.pi * min(max((t - 0.3) / 4.4, 0), 1)),
            -6,
        )

    def cels(s, h):
        st = Stage(w := whale(), l := lamp())
        st.camera(*s.CAM)
        at = []
        for f in range(-30, s.n):
            st.pose(w, s.pose(f))
            st.pose(l, dict(at=st.at("mouth", pup=w)))
            st.step(1 / 24, breeze(f / 24))
            if f >= 0:
                at.append(st.px([st.at("root", (0, -0.6, 0), w)])[0])
                if f % 2 == 0:
                    h.draw(st, "whale", f // 2, lit(st, w, l))
        h.keep("whale", at)

    def shoot(s, f):
        d, t = f // 2, f / 24
        x, y, z = kept("c01", "whale")[f]
        a = stars(night("town"), t, 90, (0, 0, W, 560))
        p = pool(x + 40, 985, 720, t, 2.5, 1, strokes("town")) * s.TOWN
        a = lamplight(a, 0.95 * p)
        C, A = cel("c01", "whale", d)
        g = glow("c01", "whale", d)
        a = halo(snowfall(a, t), g, 1.0, 0.22, 0.45, 0.75)
        a = snowfall(over(a, C, A), t, True)
        u = f / s.n
        return bloom(view(a, 960 + 14 * u, 548 - 14 * u, 1.055 - 0.035 * ease(u)), 0.80, 0.30)

    # the roofs and the snow before them, not the hills behind (measured with film.py grid)
    TOWN = sm(872, 905, np.arange(H, dtype=np.float32))[:, None]


@cut("c02", 72)
class C02:
    """beside it, and it has seen something"""

    def pose(s, f):
        t = f / 24
        d = surge(t) * 3.0
        k = math.radians(74)
        down = ease((f - 38) / 30)
        return swim(
            t,
            d * math.sin(k),
            -d * math.cos(k),
            0.10 - 0.55 * down,
            66 + 3 * down,
            9 * down,
            -8,
            ph0=2.4,
            look=path([(0, [0.3, 0.1]), (24, [0.3, 0.1]), (31, [0.9, -1.0]), (72, [0.9, -1.0])], f),
            eye=path([(0, [1]), (22, [1]), (25, [0.10]), (30, [0.95]), (37, [0.74]), (72, [0.74])], f)[0],
        )

    def cam(s, f):
        t = f / 24
        k = math.radians(74)
        d = 3.0 * t
        return (0.55 + d * math.sin(k), -12.4 - d * math.cos(k), 1.1), (0.55 + d * math.sin(k), -d * math.cos(k), 0.05), 40

    def cels(s, h):
        st = Stage(w := whale(), l := lamp())
        for f in range(-30, s.n):
            st.camera(*s.cam(f))
            st.pose(w, s.pose(f))
            st.pose(l, dict(at=st.at("mouth", pup=w)))
            st.step(1 / 24, breeze(f / 24))
            if f >= 0 and f % 2 == 0:
                h.draw(st, "whale", f // 2, lit(st, w, l))

    def shoot(s, f):
        d, t = f // 2, f / 24
        c = (1010 + 8.2 * f, 560 + 22 * ease((f - 38) / 34), 1.12)
        a = stars(view(night("roofs", (0.62, 0.72, 1.10), (0.80, 0.78, 0.96), 2592), *c), t, 50, (0, 0, W, 300), 5)
        p = pool(1000 + 40 * t, 1000, 860, t, 2.2, 3, view(strokes("roofs", 2592), *c))
        edge = np.interp(np.arange(W) / c[2] + c[0] - 960 / c[2], *zip(*s.ROOFS))
        a = lamplight(a, 0.95 * p * sm(-6, 26, np.arange(H)[:, None] - ((edge - c[1]) * c[2] + 540)[None]).astype(np.float32))
        C, A = cel("c02", "whale", d)
        g = glow("c02", "whale", d)
        a = halo(snowfall(a, t, False, -230, 8), g, 1.0, 0.22, 0.45, 0.75)
        a = wisps(over(a, C, A), t, g)
        a = snowfall(a, t, True, -300, 8)
        return bloom(a, 0.82, 0.28)

    ROOFS = ((0, 745), (2592, 745))


@cut("c03", 144)
class C03:
    """a dark window; it hangs the lamp there"""

    CAM = ((0, -10.7, 0.0), (0, 0, 0.0), 60)
    HOOK = np.array([0.62, 0.0, 0.62])
    TAKEN = 72  # the frame the cord lies on the hook: a downbeat
    COMES, STOPS = 12, 66  # the pole comes into the picture at the speed it had over the town, and is still by then

    def __init__(s):
        s.w = whale()

    def tip(s, f):
        """the end of the pole is what we animate, the body follows it: in, over the hook, down on it, under it and away"""
        u = (f - s.COMES) / (s.STOPS - s.COMES)
        off = 4.1 * (1 - 1.9 * u if u < 0 else max(1 - u, 0) ** 1.9)
        lift = 0.17 * (1 - ease((f - 58) / (s.TAKEN - 58))) - 0.13 * ease((f - s.TAKEN - 2) / 12)
        back = 0.46 * ease((f - s.TAKEN - 9) / 38)
        return s.HOOK + [
            -off - back,
            0,
            lift + 0.05 * math.sin(f / 24 * 2.3) * ease((f - 96) / 20) + 0.10 * math.sin(math.pi * min(max(u, 0), 1)),
        ]

    def pose(s, f):
        t = f / 24
        calm = ease((f - 14) / 50)
        q = swim(t, 0, 0, 0, 79, -2.0 * (1 - calm), -7, 1 - 0.70 * calm, ph0=0.4)
        q["turn"] = (q["turn"][0] + 2.6 * ease((f - s.TAKEN - 10) / 36), q["turn"][1] * (1 - 0.6 * calm), 79)
        q["look"] = path([(0, [0.6, 0.1]), (54, [0.8, 0.1]), (74, [0.95, 0.1]), (90, [0.95, -0.30]), (144, [0.95, -0.30])], f)
        q["eye"] = path([(0, [1]), (102, [1]), (109, [0.08]), (114, [0.0]), (123, [0.90]), (144, [0.94])], f)[0]
        q["mouth"] = path([(0, [0]), (62, [0]), (70, [0.7]), (80, [0.6]), (90, [0]), (144, [0])], f)[0]
        q["at"] = tuple(s.tip(f) - s.w.world(q)["mouth"][:3, 3])
        return q

    def cels(s, h):
        st = Stage(w := whale(), l := lamp(), k := hook())
        st.camera(*s.CAM)
        L, B = [], []
        st.pose(k, dict(at=tuple(s.HOOK)))
        light = st.hanging("light")
        for f in range(-30, s.n):
            st.pose(w, s.pose(f))
            u = ease((f - s.TAKEN + 4) / 4)
            st.pose(l, dict(at=tuple(st.at("mouth", pup=w) * (1 - u) + s.HOOK * u)))
            # the pole slips out from under the cord and sets it swinging
            light.wind = np.array([-8.5, 0.6, 0]) if s.TAKEN + 1 <= f < s.TAKEN + 6 else np.array([-0.4, 0, 0])
            st.step(1 / 24, breeze(f / 24) * 0.4)
            if f >= 0:
                L.append(st.px([light.P[-1] - [0, 0, 0.24]])[0])
                B.append(st.px([st.at("root", (0, -1.2, 0), w)])[0])
                if f % 2 == 0:
                    h.draw(st, "all", f // 2, lit(st, w, l))
        h.keep("lamp", L)
        h.keep("whale", B)

    def shoot(s, f):
        d, t = f // 2, f / 24
        own, wall, ground, snowcap, glass = s.place()
        a = stars(own["night"], t, 40, (0, 0, 600, 470), 12)
        lx, ly, _ = kept("c03", "lamp")[f]
        bx, by, _ = kept("c03", "whale")[f]
        gr = strokes("window")
        p = 0.95 * pool(lx, ly, 640, t, 1.0, 5, gr) + 0.50 * pool(bx - 60, by, 1050, t, 1.0, 7, gr)
        p = p * (1 + 0.035 * math.sin(t * 9.1) * math.sin(t * 3.7))
        a = lamplight(a, p * (wall * (1 - 0.65 * snowcap) + 0.55 * ground) * (1 - 0.80 * glass), (1.0, 0.61, 0.28), own=own["day"])
        C, A = cel("c03", "all", d)
        g = glow("c03", "all", d)
        a = mirror(a, glass, s.PANES, C, A, lx, ly)
        a = halo(snowfall(a, t, False, -16, 11, 120), g, 0.9, 0.22, 0.45, 0.70)
        a = snowfall(over(a, C, A), t, True, -16, 11, 20)
        z = 1.0 + 0.05 * ease(f / s.n)
        return bloom(view(a, 960 + 30 * (z - 1) / 0.05, 540, z), 0.82, 0.28)

    # measured with  film.py grid window
    PANES = (
        ((1097, 340), (1248, 325), (1248, 450), (1097, 463)),
        ((1097, 483), (1248, 470), (1248, 595), (1097, 600)),
        ((1097, 620), (1248, 612), (1248, 738), (1097, 748)),
        ((1288, 318), (1453, 303), (1453, 435), (1288, 445)),
        ((1288, 465), (1453, 455), (1453, 583), (1288, 592)),
        ((1288, 612), (1453, 605), (1453, 733), (1288, 742)),
    )
    HOUSE = ((622, 1090), (622, 206), (500, 256), (372, 275), (330, 198), (420, 88), (520, 8), (560, -9), (1930, -9), (1930, 1090))
    CAP = (
        (903, 236),
        (925, 185),
        (1050, 150),
        (1290, 128),
        (1500, 80),
        (1605, 105),
        (1638, 165),
        (1560, 160),
        (1450, 152),
        (1300, 182),
        (1030, 218),
    )

    @staticmethod
    @functools.lru_cache(1)
    def place():
        """the painting taken apart: the wall goes cold and dark, for only the lamp is to make it warm again"""
        day = bg("window")
        wall, glass = (
            patch(*C03.HOUSE) * not_sky(day, (334, 205, 626, 300), (610, 200, 632, 1080)),
            np.clip(sum(patch(*q) for q in C03.PANES), 0, 1),
        )
        l = sm(0.30, 0.62, day @ np.float32([0.30, 0.59, 0.11])).astype(np.float32)[..., None]
        k = np.float32([0.44, 0.62, 1.02]) * (1 - l) + np.float32([0.58, 0.70, 0.92]) * l
        w = wall[..., None]
        night = day * (np.float32([0.82, 0.96, 1.02]) * (1 - w) + k * w)
        ground = (1 - wall) * sm(850, 905, np.arange(H, dtype=np.float32))[:, None]
        return dict(day=day, night=night), wall, ground, patch(*C03.CAP, soft=5), glass


@cut("c04", 108)
class C04:
    """the lamp stays, the whale goes home to the mountain, and in the house somebody lights a lamp too"""

    CAM = ((0, -20.0, 0.0), (0, 0, 0.0), 40)
    NAIL = (2.67, -12.745, 0.418)  # below the ledge of the painted window, at the size it had in c03
    SPOUT, GUST, LIT = 40, 14, 72
    yaw = staticmethod(lambda t: 221 + 20 * (1 - ease((t + 0.4) / 2.8)))
    START = np.array([1.30, -9.6])

    def __init__(s):
        # it goes where its nose points (and drifts a little to the right of that, as things do that float): the path is the sum of small steps
        p, s.way = s.START, {}
        for i in range(-30 * 8, s.n * 8 + 8):
            t = i / 192
            k, v = math.radians(s.yaw(t) - 12 - 8 * ease(t / 2)), (2.9 + 0.22 * t) * (1 + 0.26 * math.cos(2 * math.pi * BPS * t + 1.3))
            p = p + np.array([math.sin(k), -math.cos(k)]) * v / 192
            if i % 8 == 0:
                s.way[i // 8] = p
        s.way = {f: q + s.START - s.way[0] for f, q in s.way.items()}

    def pose(s, f):
        t = f / 24
        x, y = s.way[f]
        up = ease((t - 0.2) / 4.6)
        return swim(
            t,
            x,
            y,
            -0.15 + 2.75 * up,
            s.yaw(t),
            -3 - 9 * math.sin(math.pi * min(max((t + 0.2) / 5.8, 0), 1)),
            5,
            1.15,
            ph0=2.7,
            side=0.7 * (1 - ease((t + 0.3) / 2.6)),
            twist=-8,
            tail=30 + 26 * ease(t / 1.6),
        )

    def cels(s, h):
        st = Stage(w := whale(), l := lamp(), k := hook())
        st.camera(*s.CAM)
        V, B, L = [], [], []
        st.pose(k, dict(at=s.NAIL))
        light = st.hanging("light")
        for f in range(-30, s.n):
            st.pose(w, s.pose(f))
            st.pose(l, dict(at=s.NAIL))
            # the tail sweeps past, and its draught takes the lamp along
            light.wind = np.array([-12.0, 2.0, 0]) if s.GUST <= f < s.GUST + 7 else np.array([-0.3, 0, 0])
            st.step(1 / 24, breeze(f / 24) * (0.5 if f > 0 else 1.5))
            if f >= 0:
                L.append(st.px([light.P[-1] - [0, 0, 0.24]])[0])
                V.append(st.px([st.at("cap", (0, 0, 2.6), w)])[0])
                B.append(st.px([st.at("root", (0, 0, 0), w)])[0])
                if f % 2 == 0:
                    st.show("whale")
                    h.draw(st, "whale", f // 2, lit(st, w))
                    st.show("lamp", "hook")
                    h.draw(st, "lamp", f // 2, lit(st, None, l))
                    st.show()
        h.keep("vent", V)
        h.keep("lamp", L)
        h.keep("whale", B)

    def shoot(s, f):
        d, t = f // 2, f / 24
        own, house, town, glass, snowcap = s.place()
        on = float(np.interp(2 * d, (s.LIT - 1, s.LIT, s.LIT + 2, s.LIT + 4, s.LIT + 6, s.LIT + 10), (0, 0.30, 0.18, 0.55, 0.80, 1.0)))
        a = own["night"]
        if on:  # the wick catches, sinks, and then burns
            a = a * (1 - on * glass[..., None]) + own["lit"] * (on * glass)[..., None]
        a = stars(a, t, 80, (0, 0, 1540, 430), 9)
        gr = strokes("leave")
        bx, by, bd = kept("c04", "whale")[f]
        lx, ly, _ = kept("c04", "lamp")[f]
        near = 10.4 / bd  # 1 close by .. 0.45 far off
        a = lamplight(a, 0.62 * near * pool(bx, 905, 700 * near, t, 2.4, 3, gr) * town)
        p = (
            0.95 * pool(lx, ly, 430, t, 1.0, 5, gr)
            + 0.75 * near**3 * pool(bx, by, 1150 * near, t, 1.0, 7, gr)
            + 0.40 * on * pool(1795, 700, 260, t, 1.0, 9, gr)
        )
        p = p * (1 + 0.035 * math.sin(t * 9.1) * math.sin(t * 3.7))
        a = lamplight(a, p * house * (1 - 0.65 * snowcap) * (1 - 0.80 * glass), (1.0, 0.61, 0.28), 2.0, own=own["day"])
        C, A = cel("c04", "lamp", d)
        g = glow("c04", "lamp", d)
        a = mirror(a, glass, s.PANES, C, A, lx, ly, 66, 5, 0.50 * (1 - 0.7 * on), 0.7)
        # the hook is screwed to the wall, so whatever passes in front of the wall passes in front of the lamp as well: the tail uncovers it
        a = over(halo(snowfall(a, t, False, -24, 9), g, 1.15, 0.25, 0.70, 1.5), C, A)
        Cw, Aw = cel("c04", "whale", d)
        a = over(halo(a, glow("c04", "whale", d), 1.1, 0.22, 0.45, 0.75), Cw, Aw)
        a = snowfall(spout(a, d / 12, kept("c04", "vent"), s.SPOUT, 0.88), t, True, -24, 9, 20)
        z = 1.0 + 0.045 * ease(f / s.n)
        return bloom(view(a, 960 + 40 * (z - 1) / 0.045, 540, z), 0.82, 0.28)

    # measured with  film.py grid leave
    PANES = (
        ((1711, 366), (1779, 338), (1779, 460), (1711, 481)),
        ((1711, 498), (1780, 481), (1780, 603), (1712, 611)),
        ((1712, 627), (1781, 617), (1781, 745), (1712, 743)),
        ((1795, 334), (1871, 303), (1871, 435), (1795, 457)),
        ((1797, 475), (1871, 456), (1871, 589), (1797, 600)),
        ((1797, 615), (1872, 606), (1872, 732), (1845, 740), (1806, 752), (1797, 752)),
    )
    HOUSE = (
        (1347, 243),
        (1363, 217),
        (1360, 188),
        (1366, 149),
        (1394, 114),
        (1469, 54),
        (1522, -9),
        (1930, -9),
        (1930, 1090),
        (1549, 1090),
        (1549, 1057),
        (1527, 1046),
        (1526, 989),
        (1547, 980),
        (1547, 209),
        (1469, 246),
        (1409, 278),
        (1384, 269),
        (1382, 228),
        (1356, 247),
    )
    CAPS = (
        (
            (1625, 325),
            (1632, 290),
            (1690, 255),
            (1770, 235),
            (1810, 190),
            (1870, 170),
            (1930, 185),
            (1930, 215),
            (1870, 212),
            (1790, 250),
            (1700, 290),
        ),
        ((1355, 240), (1358, 180), (1395, 110), (1520, -5), (1665, -5), (1600, 50), (1510, 125), (1440, 170), (1385, 210)),
    )

    @staticmethod
    @functools.lru_cache(1)
    def place():
        day = bg("leave")
        house, glass = (
            patch(*C04.HOUSE) * not_sky(day, (1396, 200, 1556, 300), (1538, 200, 1556, 980)),
            np.clip(sum(patch(*q) for q in C04.PANES), 0, 1),
        )
        l = (day @ np.float32([0.30, 0.59, 0.11]))[..., None]
        hi = sm(0.30, 0.62, l).astype(np.float32)
        k = np.float32([0.80, 0.68, 0.84]) * (1 - hi) + np.float32([0.58, 0.66, 0.92]) * hi
        w, g = house[..., None], glass[..., None]
        cold = night("leave", (0.42, 0.62, 0.91), (0.58, 0.64, 0.86)) * (1 - w) + day * k * w
        Y = np.clip((np.arange(H, dtype=np.float32)[:, None, None] - 300) / 450, 0, 1)
        pane = np.float32([0.045, 0.080, 0.190]) * (1 - Y) + np.float32([0.090, 0.150, 0.310]) * Y + (l - 0.66) * 0.30
        cold = cold * (1 - g) + np.clip(pane, 0, 1) * g
        lit_ = day * np.float32([1.12, 0.80, 0.46])
        town = (1 - house) * (sm(770, 815, np.arange(H, dtype=np.float32)))[:, None]
        return dict(day=day, night=cold, lit=lit_), house, town, glass, np.clip(sum(patch(*q, soft=5) for q in C04.CAPS), 0, 1)
