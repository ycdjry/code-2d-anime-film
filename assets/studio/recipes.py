"""Every effect at settings that have been judged good, each as short as it can be. Copy from here, then change place and timing, not the nature of it.

  python recipes.py [name ..]      draws them over the sample's paintings -> work/look/recipes.png

a is the picture so far, f the frame. The places are those of a frame of 1920 x 1080: give your own. A cut runs its simulation once and keeps p.draw(..) of every second frame."""

import functools, math, os, sys
import cv2, numpy as np
import fx
from comp import H, R, W, Track, _fld, beams, bloom, over, patch, screen, shadow, sm, streaks, view
from film import bg
from light import halo, lamplight, pool, strokes
from motion import ease

# dust, steam, blast in sunlight: four flat tones, light to dark
SUNLIT = [
    (1.0, 0.95, 0.83),
    (0.95, 0.84, 0.73),
    (0.80, 0.745, 0.72),
    (0.655, 0.64, 0.685),
]
# chimney smoke: warmer and darker than painted clouds, or it is lost among them
SMOKE = [
    (0.99, 0.965, 0.92),
    (0.90, 0.875, 0.86),
    (0.76, 0.75, 0.78),
    (0.62, 0.63, 0.70),
]
NIGHT = np.float32([0.20, 0.27, 0.46])  # times a day painting = that place at night
HILL = (
    (0, 940),
    (400, 895),
    (700, 838),
    (1000, 785),
    (1267, 740),
    (1500, 698),
    (1920, 652),
    (1920, 1080),
    (0, 1080),
)  # the crest of its hill, measured with film.py grid


def grass(a):
    """what the light may fall on: the hill, and along its crest only what has the colour of grass. A straight edge there would give everything away"""
    hill = lambda d: patch(*[(x, y + d * (y < 1080)) for x, y in HILL])
    return np.maximum(hill(26), hill(-44) * sm(0.14, 0.24, a[..., 1] - a[..., 2]))


def run(p, f, emit, wind=0.0, pre=0):
    for i in range(-pre, f + 1):
        emit(i, i / 24)
        p.step(1 / 24, wind)
    return p.draw(f // 2 / 12)


def landing(a, f, x=960, y=930):
    """a great weight comes down, or a blast hits the ground: a low wave runs out to both sides. few big puffs, flat ones"""
    p = fx.Plume(1)

    def emit(i, t):
        k = math.exp(-i / 6)
        for d in (-1, 1) * (0 <= i < 12):
            p.emit(4, x + d * 130, y, d * 1050 * k, -26 * k, (62, 128), (1, 2.1), 120, 9, 2.2, 2.2, 12, 0.08, t, 0.55, flat=(0.48, 0.76))
            p.emit(
                2, x + d * 60, y - 10, d * 300 * k, -190 * k, (60, 120), (0.9, 1.8), 90, 12, 1.9, 2.4, 16, 0.08, t, 0.5, flat=(0.62, 0.88)
            )

    return over(a, *fx.smoke(run(p, f, emit), SUNLIT, soft=2.8, calm=0.75))


def steam(a, f, x=1000, y=800):
    """a chimney, an engine, a warm spring: one puff a drawing, born small and out of sight, it climbs, swells and leans with the wind"""
    p = fx.Plume(2)
    g = np.random.default_rng(3)
    emit = lambda i, t: (
        i % 2 == 0
        and p.emit(1, x, y, 10 + g.normal() * 14, -260 - 60 * g.random(), (30, 46), (2.4, 3.8), 7, 5, 3.0, 0.55, 6, 0.06, t, 0.10)
    )
    return over(a, *fx.smoke(run(p, f, emit, 110, 80), SMOKE, soft=1.8, calm=0.7), 0.95)


def wisp(a, f, x=960, y=700, high=420, wide=34, seed=0, tint=(1, 1, 1), op=1.0, since=None):
    """a cup, a bowl, a bath: a thin ribbon that curls and tears, in two flat tones you can see through. Two or three side by side, each with its own high, wide and seed.
    tint: the light it hangs in, (.7, .78, .92) before dawn. since: the frame at which it begins"""
    t = f // 2 / 12
    x0, x1, y0, y1 = (int(v) for v in (max(x - 5 * wide, 0), min(x + 5 * wide, W), max(y - high, 0), min(y + 4, H)))
    if x1 - x0 < 8 or y1 - y0 < 8 or op <= 0 or (since is not None and f <= since):
        return a
    X, Y = np.meshgrid(np.arange(x0, x1, dtype=np.float32), np.arange(y0, y1, dtype=np.float32))
    h = (y - Y) / high
    c = x + wide * h * (1.5 * np.sin(h * 4.6 - t * 2.1 + seed) + 0.5 * np.sin(h * 10 - t * 3.3 + 2 * seed) + 0.9)
    n = _fld(y1 - y0, x1 - x0, wide * 1.3, high * 0.24, 700.0 * seed, 5000 + y0 - y + t * high * 0.62, t * 0.5, 3, 11 + seed, 1)[: y1 - y0, : x1 - x0]
    v = 0.92 - np.abs(X - c) / (wide * (0.30 + 1.35 * np.clip(h, 0, 1))) + 1.5 * (n - 0.5) - 0.75 * np.clip(h, 0, 1) ** 1.5
    if since is not None:
        v = v - 4 * np.clip(h - (f - since) / 24 * 0.62 + 0.3, 0, 1)
    m = (0.42 * sm(0.12, 0.19, v) + 0.34 * sm(0.50, 0.57, v)) * sm(0.0, 0.05, h) * sm(1.0, 0.75, h) * op
    a = a.copy()
    a[y0:y1, x0:x1] = over(a[y0:y1, x0:x1], np.float32(tint), m.astype(np.float32))
    return a


def _ribbon(P, l, r):
    """a band along the points P, from l pixels on its left to r on its right, as a mask"""
    d = np.gradient(P, axis=0)
    n = np.stack([d[:, 1], -d[:, 0]], 1) / (np.hypot(*d.T)[:, None] + 1e-6)
    n *= np.where(n[:, :1] < 0, 1, -1)
    m = np.zeros((H, W), np.float32)
    q = np.concatenate([P + n * np.broadcast_to(l, len(P))[:, None], (P - n * np.broadcast_to(r, len(P))[:, None])[::-1]])
    cv2.fillPoly(m, [np.int32(q * 16)], 1.0, cv2.LINE_AA, 4)
    return m


def _oval(x, y, p, q, line=-1):
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (int(x * 16), int(y * 16)), (max(int(p * 16), 1), max(int(q * 16), 1)), 0, 0, 360, 1, line, cv2.LINE_AA, 4)
    return m


WATER = (0.38, 0.48, 0.58), (0.80, 0.90, 0.95), (1.0, 1.0, 0.98)  # edge, body, light. Coffee: (.16, .08, .06), (.36, .17, .10), (.80, .48, .26). Milk: (.70, .66, .66), (.97, .95, .92), (1, 1, 1)


def pour(a, f, P=((700, 300), (716, 420), (722, 560), (724, 720)), wide=14, tones=WATER, flat=0.35, into=True):
    """a thin stream from a kettle, a jug, a tap. P: its points in the picture, from the spout down; for a spout that moves out of motion.stream(..). into: it has come down on something wet,
    rings at its last point, as flat as that is seen"""
    d = f - f % 2
    P = np.asarray(P, float)
    if len(P) < 3:
        return a
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    P = np.stack([np.interp(np.linspace(0, u[-1], 90), u, P[:, i]) for i in (0, 1)], 1)
    u = np.linspace(0, u[-1], 90)
    w = wide / 2 * np.interp(u / u[-1], (0, 0.12, 0.6, 1), (1.25, 0.95, 0.74, 0.66)) * (1 + 0.09 * np.sin(u / 23 - d * 1.9) + 0.07 * np.sin(u / 9.5 - d * 2.7))
    edge, body, light = np.float32(tones)
    a = over(a, edge, _ribbon(P, w + 0.16 * wide, w + 0.16 * wide), 0.9)
    a = over(a, body, _ribbon(P, w, w))
    a = over(a, 0.55 * body + 0.45 * edge, _ribbon(P, -0.30 * w, w), 0.8)
    on = np.sin(u / 31 - d * 1.3) > -0.55  # the light on it runs down with the water
    a = over(a, light, _ribbon(P, 0.74 * w * on, -0.20 * w * on))
    for i in range(2 * into):
        q = (d / 10 + i / 2) % 1
        a = over(a, light * 0.94, _oval(*P[-1], wide * (0.8 + 2.9 * q), flat * wide * (0.8 + 2.9 * q), 3), (1 - q) * 0.75)
    return a


def drops(a, f, x=960, top=420, low=800, hits=(-9, 4, 17, 29, 44), fall=8, size=1.0, tones=WATER, flat=0.3, wide=270):
    """drop by drop: a tap, eaves, a filter. Each gathers at top and hangs there, lets go at its frame in hits, falls, and where it meets the surface at low a ring runs out, wide pixels at most.
    hits: unevenly, with those just before and after the cut, or it looks like a loop. No two drops are alike"""
    edge, body, light = np.float32(tones)
    for n, hit in enumerate(hits):
        e, own, X = f - hit, (0.95, 1.12, 0.84, 1.18, 0.9, 1.04)[n % 6], x + (-3, 2, 0, 4, -2, 1)[n % 6] * size
        m = None
        if -9 <= e < 0:
            u = ease((e + 10) / 10) * size * own
            m = _oval(X, top + 13 * u, 15 * u, 21 * u)
        elif 0 <= e < fall:
            y, c, t = top + 24 * size + (low - top - 24 * size) * ((e + 0.5) / fall) ** 1.8, 14 * size * own, (32 + 4 * e) * size * own
            b = np.linspace(0, 2 * math.pi, 48)
            k = np.clip((np.cos(b) - 0.45) / 0.55, 0, 1)  # round below, drawn out to a point above
            q = np.stack([X + c * np.sin(b) * np.where(k > 0, np.sqrt(1 - k) * 0.98, 1), y - c * np.cos(b) - t * k], 1)
            m = np.zeros((H, W), np.float32)
            cv2.fillPoly(m, [np.int32(q * 16)], 1.0, cv2.LINE_AA, 4)
        if m is not None:
            i = np.ones((3, 3) if size < 0.8 else (5, 5))
            a = over(over(a, edge, cv2.dilate(m, i)), body, m)
            a = over(a, light, cv2.erode(m, i) * (1 - np.roll(cv2.erode(m, i), (round(5 * size), round(8 * size)), (0, 1))))
        for lag, g in ((0, 1.0), (5, 0.7)):
            u = (e - fall - lag) / 20
            if 0 <= u < 1:
                r = 16 * size + wide * size * own * (1 - (1 - u) ** 1.7)
                a = over(a, light, _oval(X, low, r, r * flat, 5 if u < 0.4 else 3), (1 - u) ** 0.8 * g * 0.9)
        if 0 <= e - fall < 7:
            r = np.random.default_rng(40 + n)
            for dx, hh in zip(r.uniform(-48, 48, 2 + n % 3), r.uniform(38, 96, 4) * own):
                u = (e - fall + 1) / 8
                a = over(a, body, _oval(X + dx * (0.5 + u) * size, low - 4 * hh * size * u * (1 - u), (8 - 3 * u) * own * size, (8 - 3 * u) * own * size))
    return a


def splash(a, f, x=960, y=820, hit=0, size=220, tall=1.0, tones=WATER, flat=0.3, side=None, seed=0):
    """into the water with both feet, a stone into a pond, a fish that comes down: a wall of water with a torn rim stands up in a ring, its points throw off drops, it falls back and rings run out.
    hit: the frame in which it begins; it is over after 24. size: pixels from the middle to the wall. tall: times as high. side: "back" the half behind whoever jumped, in under(), "front" the half before
    them, in over(); left out, both"""
    d = f - f % 2 - hit
    if not 0 <= d < 24:
        return a
    g, (edge, body, light), t, n = np.random.default_rng(97 * seed + 5), np.float32(tones), (d + 1.5) / 24, 11
    at, high = 2 * math.pi * (np.arange(n) + g.uniform(-0.38, 0.38, n)) / n, np.resize((0.55, 1.0, 0.3, 1.25, 0.45, 0.8), n) * g.uniform(0.8, 1.2, n)
    bent = g.uniform(-0.16, 0.16, n) + 0.05 * np.cos(at)
    wide = lambda t: size * (0.55 + 0.75 * (1 - math.exp(-6 * t)))
    wall, jet, w = tall * size * np.interp(t, (0, 0.10, 0.18, 0.38), (0.10, 0.36, 0.32, 0)), tall * size * np.interp(t, (0, 0.10, 0.20, 0.40), (0.10, 0.75, 0.95, 0)), np.interp(t, (0.05, 0.38), (0.20, 0.07))
    k = max(round(size / 70), 1)
    fat = lambda m, q: cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2))
    thin = lambda m, q: cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * q + 1,) * 2))

    def foam(a, front):
        """its foot, which runs out over the water"""
        for lag, op in ((0, 1.0), (6, 0.6)):
            u = (d - lag + 1) / 24
            if 0 < u < 1:
                r, q = wide(t) * (0.96 + 1.2 * max(u - 0.25, 0) ** 0.8), np.zeros((H, W), np.float32)
                for b in range(0 if front else 180, 180 if front else 360, 45):  # a ring with gaps, as a pen leaves them
                    cv2.ellipse(q, (int(x * 16), int(y * 16)), (int(r * 16), int(r * flat * 16)), 0, b + 3, b + 44 - 20 * u, 1, 2 * k + 1, cv2.LINE_AA, 4)
                a = over(a, light, q, op * (1 - u))
        return a

    for front in (False, True):
        if side and front != (side == "front"):
            continue
        a, m = a if front else foam(a, False), np.zeros((H, W), np.float32)
        if t < 0.38:  # the wall: between its points it hangs in bows, as a cloth does
            th = np.linspace(0, math.pi, 361) + math.pi * (not front)
            far = np.abs((th[:, None] - at + math.pi) % (2 * math.pi) - math.pi)
            point = high * np.exp(-far / (w * (0.7 + 0.5 * high)))
            up = wall * (1 + 0.16 * np.sin(5 * th + seed) + 0.10 * np.sin(13 * th)) + jet * point.max(1)
            r = wide(t) * (1 + 0.34 * up / (tall * size))
            rim = np.stack([x + r * np.cos(th) + size * bent[point.argmax(1)] * point.max(1) ** 2 * jet / size, y + flat * r * np.sin(th) - up], 1)
            low = np.stack([x + 0.94 * wide(t) * np.cos(th), y + 0.94 * wide(t) * flat * np.sin(th)], 1)
            cv2.fillPoly(m, [np.int32(np.vstack([rim, low[::-1]]) * 16)], 1.0, cv2.LINE_AA, 4)
        for i in range(n):
            for j in range(3):  # drops off every point, the first ones fly the furthest
                u = (t - 0.10 - 0.045 * j) / (0.34 + 0.16 * high[i] * tall**0.5 * g.uniform(0.8, 1.1))
                q, out, thick = at[i] + g.uniform(-0.12, 0.12), g.uniform(0.35, 0.95), size * g.uniform(0.020, 0.046) * (1 - 0.12 * j)
                if u < 0 or (math.sin(q) > 0) != front:
                    continue
                r, rise = wide(0.14) * 1.3 + size * out * u, lambda u: tall * size * high[i] * (0.95 * (1 - u) + 2.0 * u * (1 - u))
                px, py = x + r * math.cos(q), y + flat * r * math.sin(q)
                if u < 1:
                    v = (rise(u - 0.05) - rise(u + 0.05)) / (0.1 * size)  # a drop that flies fast is long
                    m = np.maximum(m, _oval(px, py - rise(u), thick, thick * (1 + 0.28 * min(abs(v), 2.0))))
                elif u < 1.4:
                    ring = np.zeros((H, W), np.float32)
                    cv2.ellipse(ring, (int(px * 16), int(py * 16)), (int(size * 0.35 * (u - 0.8) * 16), int(size * 0.35 * flat * (u - 0.8) * 16)), 0, 0, 360, 1, k, cv2.LINE_AA, 4)
                    a = over(a, light, ring, 0.8 * (1.4 - u) / 0.4)
        a = over(over(a, edge, fat(m, k), 0.7), body * (1 if front else 0.55) + edge * (0 if front else 0.45), m, 0.9)
        inner = thin(m, k)
        a = over(a, light, inner * (1 - np.roll(inner, (2 * k, 2 * k), (0, 1))), 1.0 if front else 0.55)
        a = foam(a, True) if front else a
    return a


def launch(a, f, x=960, y=430, r=62):
    """an engine: the flame begins inside the mouth and is white there, the lip is drawn over it, the smoke is born where the flame ends. r: radius of the mouth"""
    p = fx.Plume(4)

    def emit(i, t):
        p.emit(3, x, y + r * 8, 0, 560, (0.8 * r, 1.5 * r), (0.5, 1.0), r * 0.8, r * 0.5, 1.9, 2.4, 60, 0.06, t, 0.35)
        [
            p.emit(2, x + d * r * 2, 960, d * 760, -34, (60, 120), (0.8, 1.7), 90, 8, 2.3, 2.7, 10, 0.10, t, 0.5, flat=(0.50, 0.78))
            for d in (-1, 1)
        ]

    a = over(a, *fx.smoke(run(p, f, emit, 0, 20), SUNLIT, soft=2.6, calm=0.75))
    C, A = fx.jet(x, y - r * 0.5, 0, 1, r * 8.5, r * 0.92, r * 1.5, f // 2 / 12, hot=r * 1.8)
    a = over(a, C, A)
    a = screen(a, cv2.GaussianBlur(A, (0, 0), 60)[..., None] * np.float32([1, 0.62, 0.26]) * 0.8)
    m = np.zeros(a.shape[:2], np.float32)
    cv2.fillPoly(
        m, [np.int32([(x - r * 0.62, y - r * 2.2), (x + r * 0.62, y - r * 2.2), (x + r * 1.12, y), (x - r * 1.12, y)])], 1, cv2.LINE_AA
    )
    return over(a, np.float32([0.27, 0.25, 0.29]), m)


def soil(a, f, x0=560, x1=1360, y=250):
    """earth runs off an edge that lifts: chips and dashes, uneven along the edge, a thin veil of dust. never drops, never even rows"""
    p = fx.Soil(3)
    emit = lambda i, t: p.emit(150 + 110 * math.sin(i * 0.5), (x0, y), (x1, y - 40), (0, 40), (0.9, 6.5), t, 5, 0, 0.5)
    a = over(a, *run(p, f, emit, 0, 40))
    m = np.zeros(a.shape[:2], np.float32)
    X = np.arange(x0 - 60, x1 + 61, 12)
    cv2.fillPoly(
        m,
        [
            np.int32(
                np.r_[
                    np.c_[X, y - 40 * (X - x0) / (x1 - x0) + 14 * np.sin(X * 0.05) + 7 * np.sin(X * 0.17)], [(x1 + 60, 120), (x0 - 60, 160)]
                ]
            )
        ],
        1,
        cv2.LINE_AA,
    )
    return over(a, np.float32([0.30, 0.24, 0.22]), m)


def gust(a, f):
    """wind: a few long lines, some with a loop, and leaves that go the same way. two seconds of it, not a whole cut"""
    t = f // 2 / 12
    L = fx.Leaves(60, 5, (0, -200, W, H), (14, 34), (10, 90), (420, 760))
    a = over(a, *fx.windlines(t, 11, 3, speed=2400, length=(600, 1200), wd=5, op=0.9))
    return over(a, *L.draw(t, wrap=True))


def rain(a, f):
    """new strokes on every drawing. wash the colour out of the painting, the ground shines and splashes"""
    t = f // 2 / 12
    g = a.mean(2, keepdims=True)
    a = (a * 0.45 + g * 0.55) * np.float32([0.62, 0.70, 0.78])
    return over(
        over(a, *fx.ripples(t, [(300 + i * 170 % 1500, 900 + i * 53 % 160, i * 0.21 % 1.6, 0.8) for i in range(14)])),
        *fx.rain(t, floor=(0.7 * H, H)),
    )


def snow(a, f):
    g = a.mean(2, keepdims=True)
    return over((a * 0.4 + g * 0.6) * np.float32([0.80, 0.86, 0.95]), *fx.snow(f // 2 / 12))


def campfire(a, f, x=960, y=930):
    """a small flame is a jet that points up. It lights the ground, not the sky"""
    t = f // 2 / 12
    p = pool(x, y, 760, t, 1.9, brush=strokes(a)) * grass(a)
    a = lamplight(a * NIGHT, 0.85 * p, own=a)
    for d, z in ((-40, 0.62), (38, 0.74), (-4, 1.0)):
        a = over(a, *fx.jet(x + d, y + 6, d * 0.003, -1, 210 * z, 46 * z, 15 * z, t + d, seed=d))
    E = fx.embers(t, x, y - 60, 46)
    a = screen(a, E + cv2.GaussianBlur(E, (0, 0), 7) * 1.4)
    m = np.zeros(a.shape[:2], np.float32)
    for u, v, q, w in ((-96, 26, 60, -2), (96, 26, -60, -2), (-80, 34, 84, 36)):
        cv2.line(m, (x + u, y + v), (x + q, y + w), 1, 26, cv2.LINE_AA)
    return bloom(over(a, np.float32([0.20, 0.12, 0.11]), m), 0.8, 0.3)


def lantern(a, f, x=1180, y=600, r=30):
    """a lamp in the dark: nearly white itself, light on the ground below, warm air round it, breathing a little. For a glowing part of a character take film.glow() in place of m"""
    m = np.zeros(a.shape[:2], np.float32)
    cv2.ellipse(m, (x, y), (r, int(r * 1.35)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    k = 1 + 0.05 * math.sin(f * 0.7) * math.sin(f * 0.23)
    p = pool(x, y + 330, 640, f / 24, 2.2, brush=strokes(a)) * grass(a)
    a = lamplight(a * NIGHT, 0.7 * k * p, own=a)
    pole = np.zeros(a.shape[:2], np.float32)
    cv2.polylines(
        pole, [np.int32([(x + 72, 1010), (x + 66, y - 110), (x + 40, y - 134), (x, y - 122), (x, y - r)])], False, 1, 7, cv2.LINE_AA
    )
    a = over(a, np.float32([0.13, 0.10, 0.14]), pole)
    return over(halo(a, m * k, 1, 0.6, 1.5, 5.0), np.float32([1, 0.93, 0.70]), m)


def fireflies(a, f):
    return screen(a * NIGHT, fx.fireflies(f // 2 / 12, 40, (0, 0.35 * H, W, 0.96 * H), (3.0, 7.0)))


def sunbeams(a, f):
    t = f / 24
    b = beams((260, -200), 58, 34, t, soft=14)
    return screen(
        screen(a * 0.82, b[..., None] * np.float32([1, 0.92, 0.66]) * 0.55),
        fx.motes(t, 120)[..., None] * b[..., None] * np.float32([1, 0.95, 0.8]) * 1.6,
    )


def flight(a, f):
    """torn cloud rushes past the lens: speed without a single line"""
    A, S = streaks(172, 2600, 900, 150, f / 24, 0.54, 5.0)
    return over(a, np.float32([0.98, 0.98, 1.0]) - S[..., None] * np.float32([0.20, 0.16, 0.08]), A, 0.92)


@functools.lru_cache(4)
def track(**k):
    return Track(bg("hill"), *np.array(HILL[:7], float).T, **k)


def alongside(a, f, C=None, A=None, foot=850, pace=2450, slope=0.05):
    """the camera runs beside an animal: the land behind it drifts, the ground tears past under its feet, the grass at the lens faster still.
    C, A: its cel, running on the spot: dict(gait(t, "run", size, heading=90), at=(0, 0, 0)). pace: its speed in units a second times the pixels of a unit"""
    gone, edge = pace * f / 24, foot - 36 - slope * W / 2
    a = cv2.GaussianBlur(view(a, 760 + 9 * f, 470, 1.5), (0, 0), 5, sigmaY=3)
    a = track()(a, gone, edge, 1.5, slope)
    if A is not None:
        s = shadow(A, foot + 6, 1.0, 0.10, 6) * (np.arange(len(a))[:, None] > edge + slope * np.arange(a.shape[1]) + 8)
        a = over(a * (1 - 0.42 * s[..., None]), C, A)
        a = track(seed=8, blade=40)(a, gone + 700, edge + 34, 1.5, slope)
    return track(blur=121, seed=11, blade=60, thick=6.0)(a, gone * 1.9, foot + 160, 3.0, slope)


def lake(a, f, C=None, A=None, y=600, foot=886, sun=1450, rings=()):
    """all below y becomes water and mirrors what is above it: any painting gets a lake. C, A: the cel of somebody standing in it, soles a little below foot.
    rings: [(x, y, second, strength)], one for every step"""
    t = f // 2 / 12
    a = fx.water(a, y, t, sun=sun)
    if A is not None:
        a = over(over(a, *fx.mirror(C, A, foot, t)), C, A * np.clip((foot - np.arange(len(a))[:, None]) / 2, 0, 1))
    return over(a, *fx.ripples(t, list(rings))) if len(rings) else a


ALL = dict(
    landing=("hill", 14),
    steam=("hill", 60),
    wisp=("hill", 60),
    pour=("hill", 20),
    drops=("hill", 27),
    splash=("valley", 5),
    launch=("valley", 40),
    soil=("valley", 40),
    gust=("hill", 30),
    rain=("valley", 20),
    snow=("valley", 20),
    campfire=("hill", 20),
    lantern=("hill", 20),
    fireflies=("hill", 40),
    sunbeams=("valley", 20),
    flight=("valley", 20),
    alongside=("hill", 20),
    lake=("valley", 20),
)
if __name__ == "__main__":
    out = []
    for n in sys.argv[1:] or ALL:
        a_name, f = ALL[n]
        a = lake(bg(a_name), f) if n == "splash" else bg(a_name).copy()
        a = np.clip(globals()[n](a, f), 0, 1)
        q = np.ascontiguousarray((cv2.resize(a, (960, 540), interpolation=cv2.INTER_AREA)[..., ::-1] * 255 + 0.5).astype(np.uint8))
        print(n, flush=True)
        for c, w in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(q, n, (16, 520), 0, 0.8, c, w, cv2.LINE_AA)
        out.append(q)
    c = 1 if len(out) == 1 else 2 if len(out) < 5 else 3
    out += [np.full_like(out[0], 238)] * (-len(out) % c)
    os.makedirs(f"{R}/look", exist_ok=True)
    cv2.imwrite(p := f"{R}/look/recipes.png", np.vstack([np.hstack(out[i : i + c]) for i in range(0, len(out), c)]))
    print(p)
