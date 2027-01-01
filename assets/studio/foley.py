"""Sounds made of numbers, the rooms they stand in, and the mix. The film's own sounds are placed in sound.py.

  at("c02", 18)                               a frame of a cut in film seconds; every sound is placed with it, so it hits the drawing
  near, air = Bus(), Bus("wood", .34)         a bus is a distance: dry in front of us, in a wood, across a valley, in a hall, in a room
  air.add(at("c02", 18), pop(), -22, -.3)     time, sound, level, place (-1 left .. 1 right); a fifth number is where it ends up
  near.bed(0, 4, lambda s: wind(4, 320, s), -34)   what is always there: from, to, a maker of noise, level
  mix([near, air], music={"wind": 1.2})       -> work/snd/film.wav at -14 LUFS, and prints the loudness of every cut
  python sound.py each                        also lists every single sound: how far it rises out of all the others, or that it is lost under them
Levels are LUFS, how loud it is to the ear: the same number is equally loud for every sound. The music plays at -16.
Nobody here can listen. Judge by the printed tables and the spectrogram (work/look/sound.png), and tell the user it was not heard."""

import glob, linecache, math, os, sys
import numpy as np, soundfile as sf
from numba import njit
from scipy.signal import butter, fftconvolve, lfilter, sosfilt
import film
from comp import R, FPS

SR = 48000
film.modules("cuts")
S0, _n = {}, 0
for _c, _k in film.CUTS.items():
    S0[_c] = _n
    _n += _k.n
DUR = _n / FPS
N = int((DUR + 0.5) * SR)
g = np.random.default_rng(12)


def at(c, f=0):
    if c not in S0:
        raise SystemExit(f"there is no cut {c} in cuts*.py, only {' '.join(S0)}. This music or sound was written for another film")
    if not 0 <= f <= film.CUTS[c].n:
        print(f"! {_who()}: {c} has {film.CUTS[c].n} frames, at({c!r}, {f}) lands in another cut")
    return (S0[c] + f) / FPS


# tools ------------------------------------------------------------------------------------
def T_(d):
    return np.arange(int(d * SR)) / SR


def noise(d, lo=20, hi=20000, tilt=0.0):
    n = int(d * SR)
    F = np.fft.rfftfreq(n, 1 / SR)
    X = np.exp(2j * np.pi * g.random(len(F)))
    k = (
        np.exp(-np.clip(lo - F, 0, None) / (lo * 0.18 + 1))
        * np.exp(-np.clip(F - hi, 0, None) / (hi * 0.18 + 1))
        * (np.maximum(F, 20) / 1000.0) ** tilt
    )
    x = np.fft.irfft(X * k, n)
    return x / (x.std() + 1e-9)


def shape(y, *pts):
    """a sound under a loudness curve: (seconds, gain) points"""
    return y * np.interp(np.arange(len(y)) / SR, [p[0] for p in pts], [p[1] for p in pts])


def lfo(d, rate, seed=0):
    """slow random wander 0..1"""
    r = np.random.default_rng(seed)
    n = max(4, int(d * rate) + 4)
    x = r.random(n)
    t = T_(d) * rate
    i = t.astype(int)
    u = t - i
    u = u * u * (3 - 2 * u)
    return x[np.minimum(i, n - 1)] * (1 - u) + x[np.minimum(i + 1, n - 1)] * u


@njit(cache=True, fastmath=True)
def _svf(x, fc, q, mode):
    y = np.empty_like(x)
    a = b = 0.0
    for i in range(len(x)):
        k = math.tan(math.pi * min(fc[i], 20000.0) / 48000.0)
        r = 1 / q[i]
        h = (x[i] - (r + k) * a - b) / (1 + r * k + k * k)
        v = k * h + a
        a = k * h + v
        l = k * v + b
        b = k * v + l
        y[i] = v * r if mode == 0 else (l if mode == 1 else h)
    return y


def _f(x, fc, q, m):
    x = np.asarray(x, float)
    return _svf(x, np.broadcast_to(np.asarray(fc, float), x.shape).copy(), np.broadcast_to(np.asarray(q, float), x.shape).copy(), m)


def bp(x, fc, q=2.0):
    return _f(x, fc, q, 0)  # the corner may be an array: filters that move are what makes noise alive


def lp(x, fc, q=0.7):
    return _f(x, fc, q, 1)


def hp(x, fc, q=0.7):
    return _f(x, fc, q, 2)


@njit(cache=True, fastmath=True)
def _modal(x, f, d, a):
    y = np.zeros_like(x)
    for m in range(len(f)):
        r = math.exp(-1 / (d[m] * 48000.0))
        w = 2 * math.pi * f[m] / 48000.0
        c1 = 2 * r * math.cos(w)
        c2 = -r * r
        y1 = y2 = 0.0
        k = a[m] * math.sin(w)
        for i in range(len(x)):
            v = k * x[i] + c1 * y1 + c2 * y2
            y2 = y1
            y1 = v
            y[i] += v
    return y


def modal(x, f, d, a):
    """a struck body: x hits resonances at f, each ringing d seconds, as loud as a"""
    return _modal(*(np.asarray(v, float) for v in (x, f, d, a)))


def norm(y):
    return y / (np.abs(y).max() + 1e-9)


# air and water ---------------------------------------------------------------------------------
def wind(d, f=320, seed=0):
    return bp(noise(d, 60, 3000, -0.4), f * (0.65 + lfo(d, 0.22, seed)), 0.8) * (0.35 + 0.9 * lfo(d, 0.3, seed + 1)) + 0.22 * leaves(
        d, seed + 2
    )


def leaves(d, seed=0):
    return hp(noise(d, 1800, 9000, -0.5), 1800) * (0.12 + 0.9 * lfo(d, 0.42, seed) ** 2.2)


def rainfall(d, seed=0):
    return noise(d, 700, 9000, -0.2) * 0.30 * (0.8 + 0.4 * lfo(d, 0.5, seed)) + grains(d, 900, 1500, 9000, (0.001, 0.004), seed=seed)


def whoosh(d, f0=200, fm=2600, f1=240, peak=0.5, q=1.1, seed=0):
    """something passes: the noise climbs to fm at peak and falls again"""
    t = T_(d)
    u = t / d
    f = np.where(u < peak, f0 + (fm - f0) * (u / peak) ** 1.6, f1 + (fm - f1) * (1 - (u - peak) / (1 - peak)) ** 1.8)
    e = np.where(u < peak, (u / peak) ** 2.2, (1 - (u - peak) / (1 - peak)) ** 1.7)
    return (bp(noise(d, 60, 9000, -0.35), f, q) + 0.4 * noise(d, 40, 300, -0.3)) * e


def drip(f=1200):
    q = T_(0.22)
    return np.sin(2 * np.pi * f * q * (1 + q * 1.6)) * np.exp(-q * 38)


def plop(f=950, seed=0):
    """one drop into a glass, a sink, a pool: the tick, the bubble that closes over it, and the glass that answers"""
    y = np.zeros(int(0.8 * SR))
    for at_, q in ((0, 0.3 * np.hanning(int(0.004 * SR))), (0.018, drip(f)), (0.09, 0.4 * drip(f * 1.42))):
        i = int(at_ * SR)
        y[i : i + len(q)] += q
    x = np.zeros(len(y))
    x[:40] = np.hanning(40)
    return y + 0.14 * norm(modal(x, [f * 2.1 + 30 * seed, f * 3.4, f * 5.1], [0.30, 0.18, 0.10], [1, 0.5, 0.25]))


def pour(d, seed=0):
    """a thin stream into a cup or wet ground: small bubbles close together and a soft hiss; it climbs a little as the vessel fills. brook() is a brook"""
    r = np.random.default_rng(seed)
    t = T_(d)
    y = 0.10 * bp(noise(d, 400, 7000, -0.5), (1300 + 900 * t / d) + 800 * lfo(d, 5, seed), 1.1)
    for s in np.cumsum(r.exponential(1 / 55, int(60 * d))):
        if s < d:
            q = drip(r.uniform(560, 1700) * (1 + 0.25 * s / d))[: int(0.10 * SR)]
            i = int(s * SR)
            n = min(len(q), len(y) - i)
            y[i : i + n] += q[:n] * r.lognormal(-1.7, 0.6)
    return shape(y, (0, 0), (0.06, 1), (d - 0.12, 1), (d, 0))


def brook(d, seed=0):
    r = np.random.default_rng(seed)
    y = bp(noise(d, 200, 5000, -0.4), 700 + 500 * lfo(d, 2.5, seed), 0.9) * 0.16
    m = int(0.22 * SR)
    for i in r.integers(0, max(1, len(y) - m), int(26 * d)):
        y[i : i + m] += drip(r.uniform(380, 1500))[: len(y) - i][:m] * r.lognormal(-1.9, 0.6)
    return y


# earth, metal, cloth -------------------------------------------------------------------------------
METAL = np.array([61, 97, 143, 208, 291, 377, 512, 689, 905, 1240, 1610.0])


def rumble(d, lo=22, hi=95, seed=0):
    return noise(d, lo, hi) * (0.55 + 0.9 * lfo(d, 7, seed)) * 0.5


def boom(d=3.2, f0=78, f1=27, click=0.5):
    """a great weight comes down; boom(.35, 120, 60, .2) is a footstep"""
    t = T_(d)
    k = 3.2 / d
    f = f1 + (f0 - f1) * np.exp(-t * 7 * k)
    y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 2.0 * k)
    return np.tanh((y * 1.3 + noise(d, 40, 700, -0.6) * np.exp(-t * 6.5 * k) * 0.5 + noise(d, 300, 5000) * np.exp(-t * 34) * click) * 1.25)


def grains(d, rate, lo=900, hi=6500, size=(0.0015, 0.010), e=None, seed=0):
    """falling earth, leaves, gravel, rain: many tiny scraps of noise, rate a second, e = [(time, how dense)]"""
    r = np.random.default_rng(seed)
    n = int(d * SR)
    y = np.zeros(n + SR // 8)
    B = noise(2.0, lo, hi)
    t = 0.0
    while t < d:
        k = rate if e is None else rate * max(0.02, float(np.interp(t, [p[0] for p in e], [p[1] for p in e])))
        t += r.exponential(1 / k)
        i = int(t * SR)
        if i >= n:
            break
        m = int(r.uniform(*size) * SR * (1 + 2 * (r.random() < 0.08))) + 8
        j = r.integers(0, len(B) - m)
        y[i : i + m] += B[j : j + m] * np.hanning(m) * r.lognormal(-1.1, 0.75)
    return y[:n]


def stones(d, rate, seed=0, e=None):
    r = np.random.default_rng(seed)
    y = np.zeros(int((d + 1) * SR))
    t = 0.0
    q = T_(0.22)
    m = len(q)
    while t < d:
        k = rate if e is None else rate * max(0.02, float(np.interp(t, [p[0] for p in e], [p[1] for p in e])))
        t += r.exponential(1 / k)
        i = int(t * SR)
        if i + m >= len(y):
            break
        f = r.uniform(70, 190)
        y[i : i + m] += (
            np.sin(2 * np.pi * f * q * (1 - q * 1.2)) * np.exp(-q * r.uniform(18, 40)) + noise(0.22, 200, 2200) * np.exp(-q * 60) * 0.35
        ) * r.lognormal(-1.0, 0.7)
    return y


def groan(d, f0=52, f1=38, bright=1.0, seed=0, rough=0.5):
    """a voice made of plate or timber: slow stick-slip under load, through moving resonances"""
    t = T_(d)
    u = t / d
    r = np.random.default_rng(seed)
    w = lfo(d, 5, seed) - 0.5
    w2 = lfo(d, 17, seed + 1) - 0.5
    f = (f0 + (f1 - f0) * u) * (1 + 0.16 * w + 0.05 * w2 * rough * 2)
    ph = np.cumsum(f) / SR
    saw = 2 * (ph % 1) - 1
    saw2 = 2 * ((ph * 1.503 + 0.3) % 1) - 1
    x = np.tanh((saw + 0.55 * saw2) * 1.5) * (1 + rough * 0.8 * (lfo(d, 34, seed + 2) - 0.5)) + 0.10 * r.normal(size=len(t))
    y = 0
    for k, (a, b, q, m) in enumerate(
        (
            (150, 105, 5, 1.0),
            (330, 240, 7, 0.8),
            (610, 760, 9, 0.42 * bright),
            (1250, 980, 11, 0.22 * bright),
            (2300, 2700, 12, 0.07 * bright),
        )
    ):
        y = y + bp(x, (a + (b - a) * u) * (1 + 0.22 * (lfo(d, 2.2, seed + 5 + k) - 0.5)), q) * m
    return (
        y * (np.minimum(1, t / (0.16 * d + 0.05)) * np.minimum(1, (d - t) / (0.30 * d + 0.05))) ** 1.3 * (0.6 + 0.5 * lfo(d, 3, seed + 9))
    )


def creak(d, r0=9, r1=30, pitch=1.0, seed=0, decay=0.05):
    """a dry joint, a hinge, a branch: slips per second from r0 to r1; pitch 3 is a small thing"""
    r = np.random.default_rng(seed)
    n = int(d * SR)
    x = np.zeros(n)
    t = 0.0
    while t < d:
        u = t / d
        x[int(t * SR)] += r.choice([-1, 1]) * r.uniform(0.35, 1.0) * (0.4 + 0.6 * math.sin(math.pi * min(1, u * 1.05)) ** 0.6)
        t += 1 / (r0 + (r1 - r0) * math.sin(u * math.pi * 0.62) ** 2) * r.uniform(0.55, 1.6)
    f = METAL[3:] * pitch * r.uniform(0.96, 1.05, len(METAL) - 3)
    return norm(modal(x, f, np.linspace(decay * 1.6, decay * 0.35, len(f)), np.linspace(1, 0.55, len(f))))


def clank(pitch=1.0, d=1.4, seed=0, soft=1.0):
    """plate on plate; pitch 3, d .4 is a latch"""
    r = np.random.default_rng(seed)
    x = np.zeros(int(d * SR))
    k = int(0.0022 * SR * soft)
    x[:k] = np.hanning(k) * r.uniform(0.7, 1, k)
    f = METAL * pitch * r.uniform(0.95, 1.06, len(METAL))
    return norm(modal(x, f, np.linspace(0.42, 0.05, len(f)) * d / 1.4, np.linspace(1, 0.35, len(f))))


def bell(f=1400, d=2.0):
    x = np.zeros(int(d * SR))
    n = max(4, round(28000 / f))  # the blow gets shorter with the pitch, or it cancels the very note it should wake
    x[:n] = np.hanning(n)
    k = np.array([1, 2.0, 2.76, 4.07, 5.4, 6.8])
    return norm(modal(x, f * k, d * 0.35 / k**0.8, 0.9 ** np.arange(6) / k**0.5))


def cloth(d, rate=8, seed=0, big=1.0):
    """washing, a flag, a sail in the wind: irregular claps with a soft body. rate a second"""
    r = np.random.default_rng(seed)
    y = np.zeros(int((d + 0.3) * SR))
    t = 0.0
    q = T_(0.16)
    while t < d:
        i = int(t * SR)
        y[i : i + len(q)] += (
            noise(0.16, 140 / big, 2800 / big, -0.5) * np.exp(-q * 34) * np.minimum(1, q / 0.005)
            + np.sin(2 * np.pi * 90 / big * q) * np.exp(-q * 40) * 0.8
        ) * r.lognormal(-0.9, 0.55)
        t += r.uniform(0.55, 1.6) / rate
    return y


# small lives, fire ------------------------------------------------------------------------------
def pop(f0=260, f1=900, d=0.09):
    t = T_(d)
    return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** (t / d)) / SR) * np.sin(np.pi * t / d) ** 0.6


def slide(d, seed=0):
    return bp(noise(d, 150, 4000, -0.3), 420 + 900 * lfo(d, 3.1, seed), 2.4) * lfo(d, 4.3, seed + 1) ** 2


def chirp(kind=0, seed=0):
    """a small bird, four calls"""
    r = np.random.default_rng(seed)
    o = np.zeros(int(0.9 * SR))
    L = (
        ((0, 0.075, 5200, 6900), (0.11, 0.10, 6400, 4800)),
        ((0, 0.05, 4300, 5600), (0.075, 0.05, 5600, 4500), (0.15, 0.055, 4700, 6200), (0.23, 0.12, 6300, 4400)),
        ((0, 0.045, 3300, 2800), (0.09, 0.045, 3300, 2800)),
        ((0, 0.10, 4100, 6000), (0.14, 0.07, 6100, 5200), (0.24, 0.07, 5200, 6500), (0.34, 0.16, 6700, 4600)),
    )[kind]
    for a, d, f0, f1 in L:
        t = T_(d)
        u = t / d
        p = 2 * np.pi * np.cumsum((f0 + (f1 - f0) * u + 180 * np.sin(2 * np.pi * 34 * t)) * r.uniform(0.98, 1.02)) / SR
        i = int(a * SR)
        o[i : i + len(t)] += (np.sin(p) + 0.13 * np.sin(2 * p)) * np.sin(np.pi * u) ** 1.1
    return o


def voice(d, pts, seed=0, bright=1.0):
    """an animal's call: one breath that glides through pts = (seconds, Hz), hollow, with a slow tremble. A whale 110-300 Hz, small things higher. Take the notes from the music"""
    t = T_(d)
    f = np.exp(np.interp(t, [p[0] for p in pts], np.log([p[1] for p in pts])))
    k = int(0.09 * SR)
    f = np.convolve(np.pad(f, k // 2, "edge"), np.hanning(k) / np.hanning(k).sum(), "same")[k // 2 : k // 2 + len(t)]
    f = f * (1 + 0.006 * np.sin(2 * np.pi * 4.6 * t) * np.clip(t / d * 2, 0, 1) + 0.010 * (lfo(d, 2.0, seed) - 0.5))
    p = 2 * np.pi * np.cumsum(f) / SR
    y = sum(a * np.sin(n * p + n) for n, a in ((1, 1.0), (2, 0.42 * bright), (3, 0.20 * bright), (4, 0.07 * bright), (5, 0.03 * bright)))
    y = y + 0.05 * bp(noise(d, 100, 2400, -0.5), f * 2.0, 3.0)
    return y * np.sin(np.pi * np.clip(t / d, 0, 1)) ** 0.8 * (0.8 + 0.4 * lfo(d, 1.6, seed + 3))


def paper(d, seed=0, rate=170):
    """a fin, a page, a thin wing takes the air: a dry crackle under one swell"""
    e = ((0, 0.05), (d * 0.35, 1), (d * 0.6, 0.6), (d, 0.02))
    a = shape(grains(d, rate, 1800, 8500, (0.0012, 0.006), e, seed), (0, 0.2), (d * 0.4, 1), (d, 0.0))
    b = shape(cloth(d, 7, seed, 0.6)[: int(d * SR)], (0, 0), (d * 0.4, 1), (d, 0))
    n = min(len(a), len(b))
    return a[:n] + 0.35 * b[:n]


def flutter(d, rate=13.5, seed=0, lo=260, hi=3200):
    ph = np.cumsum(rate * (1 + 0.12 * (lfo(d, 6, seed) - 0.5))) / SR
    return (
        noise(d, lo, hi, -0.4)
        * (np.maximum(0, np.sin(2 * np.pi * ph)) ** 3 + 0.35 * np.maximum(0, np.sin(2 * np.pi * ph + 2.4)) ** 6)
        * 0.5
    )


def cicadas(d, seed=0):
    t = T_(d)
    return (
        sum(
            bp(noise(d, 3000, 8000), f, 9) * (0.55 + 0.45 * np.sin(2 * np.pi * r * t + k)) * lfo(d, 0.35, seed + k) ** 1.5
            for k, (f, r) in enumerate(((4300, 88), (5100, 61), (6200, 104)))
        )
        * 0.5
    )


def crickets(d, seed=0):
    r = np.random.default_rng(seed)
    y = np.zeros(int((d + 0.3) * SR))
    q = T_(0.017)
    t = r.uniform(0, 0.4)
    while t < d:
        [np.add.at(y, np.arange(len(q)) + int((t + k * 0.026) * SR), np.sin(2 * np.pi * 4400 * q) * np.hanning(len(q))) for k in range(3)]
        t += r.uniform(0.38, 0.52)
    return y


def crackle(d, rate=16, seed=0):
    r = np.random.default_rng(seed)
    x = np.zeros(int(d * SR))
    i = r.integers(0, len(x), int(rate * d))
    x[i] = r.normal(size=len(i)) * r.lognormal(0, 0.8, len(i))
    return bp(x, 1700, 0.8) * 2.4 + noise(d, 40, 420, -0.5) * (0.3 + 0.7 * lfo(d, 9, seed)) * 0.30


def roar(d, seed=0, body=1.0):
    """burning engines, a furnace, a waterfall: torn low noise, a hollow tone, crackle"""
    a = noise(d, 28, 260, -0.55) * (0.7 + 0.6 * lfo(d, 24, seed))
    b = noise(d, 260, 2400, -0.5) * (0.45 + 0.8 * lfo(d, 41, seed + 1)) * 0.42
    c = bp(noise(d, 60, 900), 118 * (1 + 0.03 * (lfo(d, 9, seed + 2) - 0.5)), 9) * 0.55 + bp(noise(d, 60, 900), 191, 11) * 0.30
    return np.tanh(
        (a * 0.8 + b + c + crackle(d, 90, seed + 3) * 0.4 + np.sin(2 * np.pi * np.cumsum(41 + 5 * (lfo(d, 5, seed + 4) - 0.5)) / SR) * 0.55)
        * 0.8
        * body
    )


# rooms and the mix -----------------------------------------------------------------------------------
ROOMS = dict(
    hall=(2.7, 1.5, 0.022, 3.6, ((0.019, 0.30), (0.031, 0.24), (0.043, 0.2), (0.061, 0.15)), 1.0),
    wood=(1.15, 0.55, 0.010, 1.8, ((0.023, 0.4), (0.037, 0.3), (0.071, 0.22)), 0.8),
    valley=(3.2, 0.7, 0.055, 4.4, ((0.21, 0.5), (0.47, 0.34), (0.83, 0.2)), 0.5),
    room=(0.45, 0.30, 0.004, 0.8, ((0.007, 0.5), (0.013, 0.4), (0.019, 0.3)), 1.0),
)


def ir(name, seed=4):
    lo_, hi_, pre, d, early, dark = ROOMS[name]
    r = np.random.default_rng(seed)
    n = int(d * SR)
    t = np.arange(n) / SR
    o = np.zeros((n, 2))
    for c in (0, 1):
        for lo, hi, rt in ((20, 250, lo_ * 1.08), (250, 1000, lo_), (1000, 4000, (lo_ + hi_) / 2 * dark), (4000, 14000, hi_ * 0.7 * dark)):
            o[:, c] += sosfilt(butter(2, [lo / (SR / 2), hi / (SR / 2)], "band", output="sos"), r.normal(size=n)) * 10 ** (-3 * t / rt)
        o[:, c] *= 1 - np.exp(-t * 90)
        o[:, c] = np.roll(o[:, c], int(pre * SR))
        o[: int(pre * SR), c] = 0
        for a, k in early:
            o[int((a + r.uniform(-0.002, 0.002)) * SR), c] += k * r.choice([-1, 1]) * 6
    return o / np.sqrt((o**2).sum(0).mean())


def room(x, name):
    h = ir(name)
    return np.stack([fftconvolve(x[:, c], h[:, c])[: len(x)] for c in (0, 1)], 1)


def _who():
    """the line of sound.py that asks for a sound"""
    f = sys._getframe(2)
    while f and not os.path.basename(f.f_code.co_filename).startswith("sound"):
        f = f.f_back
    return f"{f.f_lineno:4d}  {linecache.getline(f.f_code.co_filename, f.f_lineno).strip()[:110]}" if f else ""


class Bus:
    """a place, near or far. Sounds are put into it at a level in LUFS (their loudest 0.4 s), so the same number is equally loud for every sound. The music plays at -16"""

    def __init__(s, room=None, wet=0.34):
        s.x, s.room, s.wet, s.log = np.zeros((N, 2)), room, wet, []

    def put(s, t, y, g):
        """g: gains for left and right"""
        i = int(t * SR)
        j, i = max(0, -i), max(0, i)
        n = min(len(y) - j, N - i)
        if n > 0:
            s.x[i : i + n] += (y[:, None] * g)[j : j + n]

    def add(s, t, y, level=-26, pan=0.0, to=None):
        """a sound at second t. pan: -1 left .. 1 right, and where it has moved to by its end"""
        if level > -6 or abs(pan) > 1:
            raise ValueError(f"add(second, sound, level in LUFS, about -34 .. -13, pan -1 .. 1): got level {level}, pan {pan}")
        y = np.asarray(y, float)
        y = y * 10 ** ((level - loud(y * 1.3)) / 20)
        a = (np.linspace(pan, pan if to is None else to, len(y)) + 1) * math.pi / 4
        s.put(t, y, 1.3 * np.stack([np.cos(a), np.sin(a)], 1))
        s.log.append((t, y * 1.3, _who()))

    def bed(s, t0, t1, make, level=-34, fade=0.6):
        """a wide bed, a different noise in each ear: bed(0, 4, lambda seed: wind(4, 320, seed), -34). fade: seconds, in and out; a bed has no pan"""
        if level > -6 or fade <= 0:
            raise ValueError(f"bed(from, to, make, level in LUFS, fade in seconds): got level {level}, fade {fade}")
        k = None
        for c, sd in ((0, 1), (1, 31)):
            y = np.asarray(make(sd), float)[: int((t1 - t0) * SR)]
            k = k or 10 ** ((level - loud(y * 2**0.5)) / 20)
            c or s.log.append((t0, y * k * 2**0.5, _who()))
            y = y * k * np.minimum(1, np.minimum(np.arange(len(y)), np.arange(len(y))[::-1]) / (fade * SR))
            s.put(t0, y, np.eye(2)[c])

    def out(s):
        return s.x if not s.room else s.x + room(s.x, s.room) * s.wet


@njit(cache=True)
def _limit(x, thr, look, rel):
    n = len(x)
    o = np.empty(n)
    e = 1.0
    for i in range(n - 1, -1, -1):
        m = max(abs(x[i, 0]), abs(x[i, 1]))
        e = min(thr / m if m > thr else 1.0, e + (1 - e) * look)
        o[i] = e
    e = 1.0
    for i in range(n):
        e = min(o[i], e + (1 - e) * rel)
        o[i] = e
    return o


def _heard(x):
    """what the ear makes of 0.4 s windows, ten a second (K weighting, ITU-R BS.1770)"""
    y = lfilter(
        [1.0, -2.0, 1.0],
        [1, -1.99004745483398, 0.99007225036621],
        lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x, axis=0),
        axis=0,
    )
    c = np.concatenate([[0], np.cumsum((y**2).sum(1))])
    w, h = int(0.4 * SR), int(0.1 * SR)
    return (c[w::h] - c[:-w:h][: len(c[w::h])]) / w if len(x) >= w else np.zeros(0)


def loud(y):
    """the loudest 0.4 s of a single sound"""
    return float(-0.691 + 10 * np.log10(_heard(np.concatenate([y, np.zeros(SR // 2)])[:, None]).max() + 1e-10))


def stands(t, y, x):
    """how far a sound rises out of all the others (x: the whole mix), in dB, in the third of an octave where it does so most, at its loudest moment"""
    w, i0 = int(0.4 * SR), int(t * SR)
    y = np.concatenate([np.zeros(max(0, i0)), y[max(0, -i0) :], np.zeros(w)])[: len(x)]
    i = min(int(_heard(y[:, None]).argmax()) * int(0.1 * SR), len(x) - w)
    f, h = np.fft.rfftfreq(w, 1 / SR), np.hanning(w) / w * 2
    power = lambda v: np.add.reduceat(abs(np.fft.rfft(v * h)) ** 2, np.searchsorted(f, 100 * 2 ** (np.arange(22) / 3)))[:-1]
    a, b = power(y[i : i + w]), sum(power(x[i : i + w, c]) for c in (0, 1))
    return float(10 * np.log10((a / (np.maximum(b - a, b * 0.01) + 1e-6)).max() + 1e-6))


def lufs(x):
    """integrated loudness"""
    p = _heard(x)
    p = p[p > 10 ** ((-70 + 0.691) / 10)]
    if not len(p):
        return -99.0
    p = p[p > p.mean() * 0.1]
    return float(-0.691 + 10 * np.log10(p.mean()))


def mix(buses, music=None, send=None, duck=((0, 1),), fx=((0, 1),), level=-14.0, hall="hall", music_level=-16.0):
    """music: gain per stem (default 1), send: how much of a stem goes into the hall (default .42, none for a finished song). duck and fx: (time, gain) curves over music and effects; let the music step back under a big blow, by a fifth, not more"""
    [os.makedirs(f"{R}/{d}", exist_ok=True) for d in ("look", "snd")]
    tt = np.arange(N) / SR
    dry, wet = np.zeros((N, 2)), np.zeros((N, 2))
    cur = lambda c: np.interp(tt, [p[0] for p in c], [p[1] for p in c])[:, None]
    for p in sorted(glob.glob(f"{R}/snd/*.wav")):
        k = os.path.basename(p)[:-4]
        if k in ("film", "fx", "music"):
            continue
        a, _ = sf.read(p)
        n = min(N, len(a))
        a = a[:n] * (music or {}).get(k, 1.0)
        dry[:n] += a
        wet[:n] += a * (send or {}).get(k, 0.0 if k == "song" else 0.42)  # a finished song (record.py) has its own room
    m = (dry * 0.86 + room(wet, hall) * 0.92) * cur(duck)
    if np.abs(m).max() > 1e-6:
        m *= 10 ** ((music_level - lufs(m)) / 20)
    else:
        print("no music yet: python score.py writes it")
    e = sum(b.out() for b in buses) * cur(fx)
    hz = butter(2, 24 / (SR / 2), "high", output="sos")
    m, e = (sosfilt(hz, v, axis=0) for v in (m, e))
    gain = 1.0
    ends = np.interp(tt, [0, 0.05, DUR - 0.4, DUR], [0, 1, 1, 0])[:, None]
    for _ in range(4):
        x = np.tanh((m + e) * gain / 1.35) * 1.35
        x = x * _limit(x, 0.84, 0.004, 0.00012)[:, None] * ends
        gain *= 10 ** ((level - lufs(x[: int(DUR * SR)])) / 20)
    sf.write(f"{R}/snd/film.wav", x[: int(DUR * SR)].astype(np.float32), SR, subtype="PCM_24")
    print(
        f"{DUR:.2f} s   {lufs(x):.1f} LUFS   peak {20 * np.log10(np.abs(x).max()):.1f} dB\n  cut    whole  music effects   (LUFS; effects within 6 of the music are clearly heard, 15 under are lost)"
    )
    for c, f0 in S0.items():
        a, b = int(f0 / FPS * SR), int((f0 + film.CUTS[c].n) / FPS * SR)
        print(f"  {c:6s}" + "".join(f"{lufs(v[a:b]):7.1f}" for v in (x, m * gain, e * gain)))
    rows = [
        (t, stands(t, y, m + e), loud(y), who) for t, y, who in sorted((q for b in buses for q in b.log), key=lambda q: q[0]) if t < DUR
    ]
    lost = sum(r[1] < -6 for r in rows)
    print(f"\n{lost} of {len(rows)} sounds are lost under the others" + (": python sound.py each" if lost else ""))
    if "each" in sys.argv:
        print("   time  level  stands out by (dB; over 6 clear, under 0 faint, under -6 lost)   line of sound.py")
        for t, o, v, who in rows:
            print(f"{t:7.2f}{v:7.1f}{o:7.1f} {'lost ' if o < -6 else 'faint' if o < 0 else '     '}  {who}")
    picture(x)


def picture(x):
    """the sound as an image: time to the right, 40 Hz to 16 kHz upwards, white lines are the cuts"""
    import cv2

    m = x.mean(1)
    w, h = 2048, SR // 60
    F = np.abs(np.stack([np.fft.rfft(m[i : i + w] * np.hanning(w)) for i in range(0, len(m) - w, h)], 1))
    q = np.geomspace(40, 16000, 420) / (SR / w)
    a = np.stack([F[int(k)] * (1 - k % 1) + F[int(k) + 1] * (k % 1) for k in q])[::-1]
    a = np.clip((20 * np.log10(a + 1e-6) + 40) / 80, 0, 1)
    a = cv2.applyColorMap(cv2.resize((a * 255).astype(np.uint8), (1600, 420)), cv2.COLORMAP_INFERNO)
    for c, f0 in S0.items():
        u = int((f0 / FPS * SR - w / 2) / (F.shape[1] * h) * 1600)
        cv2.line(a, (u, 0), (u, 420), (255, 255, 255), 1)
        cv2.putText(a, c, (u + 4, 14), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f"{R}/look/sound.png", a)
