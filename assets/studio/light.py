"""Night, lamps and what they do to a painting. All of it in flat steps with a wandering edge, never a smooth spotlight.

  a = night("town")                              a night painting pushed further down, all but its lit windows: now the lantern is the brightest thing
  p = pool(x, y, 640, t, brush=strokes("town"))  how far the light of a lamp at x, y gets: three steps whose edges follow the brush marks
  a = lamplight(a, p * ground)                   it falls on the painting: snow turns gold, wood brown, nothing turns white. ground: what it can reach (patch())
  a = halo(a, glow("c01", "whale", d))           the air round everything that glows

Order: night, stars, lamplight, far snow, halo, the character, a few near flakes, bloom(a, .82, .28). The lamp has to light the character too:
scene["lamps"] = [dict(at=.., r=.., cols=cel.FIRE)]."""

import functools
import cv2, numpy as np
from comp import W, H, field, over, screen, sm
from film import bg

WARM = np.float32([1.0, 0.55, 0.22])
LUM = np.float32([0.30, 0.59, 0.11])


@functools.lru_cache(12)
def night(name, shade=(0.62, 0.68, 0.82), snow=None, w=W, h=H):
    """shade: the factor for dark parts, snow: another one for light parts, if they should stay bluer or brighter. Tune the two until all paintings of a film share one blue"""
    a = bg(name, w, h)
    lit = cv2.GaussianBlur(np.clip((a[..., 0] - a[..., 2]) * 4.0 - 0.2, 0, 1), (0, 0), 2.0)[..., None]
    k = np.float32(shade)
    if snow is not None:
        l = sm(0.28, 0.62, a @ LUM).astype(np.float32)[..., None]
        k = k * (1 - l) + np.float32(snow) * l
    return a * k * (1 - lit) + np.clip(a * 1.04, 0, 1) * lit


def alike(a, like, k=0.8):
    """a painting brought to the colours of another: darks to its darks, lights to its lights. Paintings of one film never come out in quite the same blue"""
    l, m = a @ LUM, like @ LUM
    q = sm(*np.percentile(l, (20, 80)), l).astype(np.float32)[..., None]
    lo, hi = (
        like[f(m, np.percentile(m, p))].mean(0) / np.maximum(a[f(l, np.percentile(l, p))].mean(0), 1e-3)
        for f, p in ((np.less_equal, 30), (np.greater_equal, 70))
    )
    return np.clip(a * (1 + k * (lo * (1 - q) + hi * q - 1)).astype(np.float32), 0, 1)


def strokes(a, w=W, h=H):
    """how each brush mark stands out from what is round it. a: a picture, or the name of a painting (kept then)"""
    if isinstance(a, str):
        return _strokes(a, w, h)
    l = a @ LUM
    return np.clip(cv2.GaussianBlur(l, (0, 0), 2.5) - cv2.GaussianBlur(l, (0, 0), 34), -0.2, 0.2)


@functools.lru_cache(8)
def _strokes(name, w, h):
    return strokes(bg(name, w, h))


def pool(x, y, r, t, squash=1.0, seed=1, brush=None):
    """0 .. 1. squash: 2 to 2.5 on ground seen from the side, 1 on a wall"""
    X, Y = np.arange(W, dtype=np.float32)[None] - x, (np.arange(H, dtype=np.float32)[:, None] - y) * squash
    an, q = np.arctan2(Y, X), np.hypot(X, Y) / r
    q = q * (1 + 0.035 * np.sin(an * 3 + t * 0.9 + seed) + 0.025 * np.sin(an * 7 - t * 1.6))
    q = q + 0.16 * (field(120, 60, seed * 900, 0, t * 0.15, 3, 20 + seed) - 0.5) - (0 if brush is None else 0.75 * brush)
    return sum(k * sm(l + 0.045, l - 0.045, q) for l, k in ((1.0, 0.24), (0.66, 0.32), (0.36, 0.44)))


def lamplight(a, p, hue=(1.0, 0.68, 0.33), power=1.75, own=None):
    """own: the painting as it was before you darkened it, for its true colours"""
    b = a if own is None else own
    q = np.clip(p, 0, 1)[..., None]
    lit = np.maximum(np.clip((b @ LUM)[..., None] * power, 0, 1) * np.float32(hue), b * np.float32([1.15, 0.80, 0.48]))
    return a * (1 - q) + lit * q


def halo(a, g, k=1.0, near=0.22, mid=0.40, far=0.55, hue=WARM):
    """the smaller the lamp, the more mid and far: a whale .22 .45 .75, a lamp the size of its eye .3 .8 1.6"""
    s = cv2.resize(g, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    l = sum(cv2.GaussianBlur(s, (0, 0), q / 4) * v for q, v in ((9, near), (55, mid), (170, far))) * k
    return screen(a, cv2.resize(l, (W, H), interpolation=cv2.INTER_LINEAR)[..., None] * np.float32(hue))


def stars(a, t, n=80, box=(0, 0, W, H // 2), seed=4, op=0.8):
    """a few, small, most of them still, and only where the painting is blue"""
    g = np.random.default_rng(seed)
    m = np.zeros((H, W), np.float32)
    x, y, r = g.uniform(box[0], box[2], n), g.uniform(box[1], box[3], n), 0.7 + 1.5 * g.random(n) ** 3
    b = (0.35 + 0.65 * g.random(n)) * (1 + 0.25 * np.sin(t * g.uniform(1, 4, n) + g.random(n) * 6))
    for i in range(n):
        cv2.circle(m, (int(x[i] * 16), int(y[i] * 16)), int(r[i] * 16), float(b[i]), -1, cv2.LINE_AA, 4)
    return over(a, np.float32([0.86, 0.92, 1.0]), m * op * np.clip((a[..., 2] - a[..., 0]) * 6 - 1.0, 0, 1))


def snowfall(a, t, near=False, wind=-26.0, seed=6, n=None, op=0.72, fall=62.0):
    """snow in the dark is blue. Small far flakes go behind the character, a few large ones in front of it: all in front, they look like bubbles on its skin"""
    import fx

    size, u, v = ((3.0, 7.5), 1.8, 1.5) if near else ((0.9, 3.4), 1, 1)
    _, A = fx.snow(t, n or (34 if near else 230), wind * u, fall * v, seed=seed + 40 * near, size=size)
    return over(a, np.float32([0.76, 0.85, 1.0]), A, op)
