"""Camera stand: multiplane moves, mist, beams, glow, grade, grain. Float RGB 0..1."""

import functools, math, os, subprocess
import numpy as np, cv2
from numba import njit, prange
from geo import _vn

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.environ.get("STUDIO", f"{HERE}/work"))  # cels, frames, sound: gigabytes, never committed
# the paintings: commit them, they are the one thing that cannot be made again bit for bit
PAINT = os.path.abspath(os.environ.get("PAINT", f"{HERE}/paint"))
W, H, FPS = 1920, 1080, 24  # a film for phones: 1080, 1920. Paintings follow by themselves (briefs.py)


def img(p, size=None):
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(p)
    a = a.astype(np.float32) / 255
    a = a[..., [2, 1, 0, 3]] if a.shape[2] == 4 else a[..., ::-1]
    if size:
        a = cv2.resize(a, size, interpolation=cv2.INTER_CUBIC if size[0] > a.shape[1] else cv2.INTER_AREA).clip(0, 1)
    return np.ascontiguousarray(a)


def across(h, w):
    """how wide a painting of this size is used: the frame, or all of a wide one"""
    return W if w / h < 1.9 else round(H * w / h)


def save(p, a):
    cv2.imwrite(p, (np.clip(a[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8))


NOW, SAID = [], {}  # the cut and the frame in work; what warn() has said


def warn(what, text, size=1.0):
    """a fault that nobody would see before the film is done. Said once, and again when it has doubled; run.py repeats it under its cut"""
    if size >= 2 * SAID.get(what, 0):
        SAID[what] = size
        print(f"! {' '.join(map(str, NOW))} {what}: {text}", flush=True)


def view(a, cx, cy, z, rot=0.0, w=W, h=H, border=cv2.BORDER_REPLICATE):
    """look at layer a: centre (cx, cy) in layer pixels, z = output px per layer px"""
    out = max(w / 2 / z - min(cx, a.shape[1] - cx), h / 2 / z - min(cy, a.shape[0] - cy))
    if out > 2 and border == cv2.BORDER_REPLICATE:
        warn("view", f"({cx:.0f}, {cy:.0f}, {z:.2f}) looks {out:.0f} px past the edge of the painting, it is smeared there. Nearer, or bg(name, wider, H)", out)
    M = cv2.getRotationMatrix2D((float(cx), float(cy)), rot, z)
    M[0, 2] += w / 2 - cx
    M[1, 2] += h / 2 - cy
    f = cv2.INTER_CUBIC if z > 0.8 else cv2.INTER_AREA
    if z < 0.7:  # prefilter for strong reduction
        a = cv2.GaussianBlur(a, (0, 0), 0.5 / z)
    return cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=border)


@njit("void(f4[:,:,:], f4[:,:,:], f4[:,:], f4, f4[:,:,::1])", cache=True, parallel=True, fastmath=True)
def _over(bg, rgb, a, op, out):
    for y in prange(bg.shape[0]):
        for x in range(bg.shape[1]):
            k = a[y, x] * op
            for i in range(3):
                out[y, x, i] = bg[y, x, i] * (1 - k) + rgb[y, x, i] * k


def over(bg, rgb, a, op=1.0):
    """layer rgb, or one colour, with mask a over bg"""
    m = a[..., 0] if np.ndim(a) == 3 and a.shape[2] == 1 else a
    c = np.lib.stride_tricks.as_strided(np.array(rgb, np.float32), (*np.shape(m), 3), (0, 0, 4)) if np.shape(rgb) == (3,) else rgb
    if np.ndim(op) == 0 and np.shape(bg) == np.shape(c) == (*np.shape(m), 3) and all(q.dtype == np.float32 and q.flags.writeable for q in (bg, c, m)):
        out = np.empty(bg.shape, np.float32)
        _over(bg, c, m, op, out)
        return out
    a = m[..., None] * op if np.ndim(m) == 2 else a * op
    return bg * (1 - a) + rgb * a


def shadow(A, y0, lean=0.7, squash=0.12, soft=4.0, xs=None):
    """the shadow a cel throws on painted ground: its own outline laid down flat behind the foot line y0. lean > 0: sun from the left.
    On a slope y0 are heights at xs, and the shadow runs along it. a = a * (1 - .4 * shadow(A, 960)[..., None]), before the cel goes on. Without it everything floats"""
    if xs is not None:  # the slope is levelled column by column, and put back afterwards
        X, Y = np.meshgrid(np.arange(A.shape[1], dtype=np.float32), np.arange(A.shape[0], dtype=np.float32))
        d = np.interp(X[0], xs, y0).astype(np.float32)
        y0 = float(d.mean())
        A = cv2.remap(A, X, Y + d - y0, cv2.INTER_LINEAR)
    M = np.float32([[1, -lean, lean * y0], [0, squash, y0 * (1 - squash)]])
    S = cv2.GaussianBlur(cv2.warpAffine(A, M, A.shape[::-1], flags=cv2.INTER_LINEAR), (0, 0), soft)
    return S if xs is None else cv2.remap(S, X, Y - d + y0, cv2.INTER_LINEAR)


def at_work(what="painter"):
    """is this program at work? Its process number, which it leaves in work/painter.pid, or 0"""
    try:
        n = int(open(f"{R}/{what}.pid").read())
        return n if n != os.getpid() and f"{what}.py".encode() in subprocess.run(["ps", "-o", "args=", "-p", str(n)], capture_output=True).stdout else 0
    except (OSError, ValueError):
        return 0


def patch(*points, soft=1.2):
    """a shape of the painting as a mask: a window, a wall, a roof. Read the points off film.py grid"""
    m = np.zeros((H, W), np.float32)
    cv2.fillPoly(m, [np.int32(np.float32(points) * 16)], 1.0, cv2.LINE_AA, 4)
    return cv2.GaussianBlur(m, (0, 0), soft)


def slant(way, u, soft=0.06, w=W, h=H):
    """a soft edge that has gone the share u of its way over the picture, as a mask, 1 where it has passed: way (1, .4) = to the right and a little down. The sun comes in, a shadow leaves"""
    q = way[0] * np.linspace(0, 1, w, dtype=np.float32)[None] + way[1] * np.linspace(0, 1, h, dtype=np.float32)[:, None]
    q = (q - q.min()) / max(np.ptp(q), 1e-6)
    return sm(-soft, soft, u * (1 + 2 * soft) - soft - q)


def screen(bg, l):
    return 1 - (1 - bg) * (1 - np.clip(l, 0, 1))


def typeface(txt, font=None, size=96):
    """the font for these words. font: a file, or a name out of fc-list : family, also "LXGW WenKai:bold". Chinese without one comes in a brush hand, LXGW WenKai. What the machine lacks is an error, not an empty box"""
    from PIL import ImageFont

    font = font or ("LXGW WenKai" if any("\u2e80" < c < "\uffef" for c in txt) else "serif")
    p, name = font, font.split(":")[0].strip().lower()
    if not os.path.exists(font):  # weight 80 is regular: a bare name may bring the lightest of the family
        q = ["fc-match", "-f", "%{file}|%{family}", font if ":" in font else font + ":weight=80"]
        p, family = subprocess.run(q, capture_output=True, text=True).stdout.split("|")
        if name not in family.lower() and name not in ("serif", "sans", "sans-serif", "monospace"):
            raise ValueError(f"no font {font} here (fc-list : family). For Chinese: apt-get install fonts-lxgw-wenkai")
    F = ImageFont.truetype(p, size)
    none = bytes(F.getmask("\uffff"))
    lack = [c for c in txt if not c.isspace() and bytes(F.getmask(c)) == none]
    if lack:
        raise ValueError(f"{p} has no {''.join(lack)}")
    return F


def title(txt, size=96, font=None, x=0.5, y=0.5, gap=0.06, seed=2, w=W, h=H):
    """lettering as an alpha mask, its edge a little eaten by the paper:  a = over(a, np.float32([.97, .95, .9]), title("The Washing") * ease(..)), in after() of a Scene
    font: see typeface"""
    from PIL import Image, ImageDraw

    F = typeface(txt, font, size * 2)
    n = [F.getlength(c) + gap * size * 2 for c in txt]
    im = Image.new("L", (w * 2, h * 2))
    d = ImageDraw.Draw(im)
    at = w * 2 * x - (sum(n) - gap * size * 2) / 2
    for c, k in zip(txt, n):
        d.text((at, h * 2 * y), c, 255, F, anchor="lm")
        at += k
    a = cv2.resize(np.float32(im) / 255, (w, h), interpolation=cv2.INTER_AREA)
    return sm(0.30, 0.74, cv2.GaussianBlur(a, (0, 0), 0.8) + 0.30 * (_fld(h, w, 7.0, 7.0, 0.0, 0.0, 0.0, 3, seed, 1)[:h, :w] - 0.5)) * 0.97


@functools.lru_cache(8)
def _lines(txt, size, y, font, w, h):
    F = typeface(txt, font, size)
    wide = lambda q: F.getlength(q) * 1.06
    L = []
    for q in txt.split("\n"):
        n = math.ceil(wide(q) / (0.88 * w))  # too long for the picture: so many lines, broken near equal parts, rather behind a comma or a space than inside a word
        while n > 1:
            want = len(q) / n
            i = min(range(1, len(q)), key=lambda i: abs(i - want) - (want / 2 if q[i - 1] in " ,.;:!?，。；：！？、…—" else 0) + (len(q) if q[i - 1].isascii() and q[i - 1].isalnum() and q[i].isascii() and q[i].isalnum() else 0))
            L.append(q[:i].strip())
            q, n = q[i:].strip(), n - 1
        L.append(q)
    m = sum(title(q, size, font, y=y - 1.3 * size / h * (len(L) - 1 - i), w=w, h=h) for i, q in enumerate(L) if q)
    r = max(3, size // 9)
    dark = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)), (0, 0), r / 1.6)
    return m.clip(0, 1), dark.clip(0, 1)


def caption(a, txt, op=1.0, size=None, y=None, col=(1.0, 0.985, 0.94), ink=(0.10, 0.10, 0.15), font=None):
    """a line of a song or of a voice, in after(): legible on snow and at night. op: 0..1 to let it come and go. Too long a line is broken; "\\n" breaks it where you want.
    Upright it stands higher: the apps lay their own words over the lowest fifth"""
    if op <= 0 or not txt:
        return a
    h, w = a.shape[:2]
    m, dark = _lines(txt, int(size or 0.05 * min(h, w)), y or (0.925 if w > h else 0.78), font, w, h)
    return over(over(a, np.float32(ink), dark * 0.72 * op), np.float32(col), m * op)


def sm(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


@njit(cache=True, parallel=True, fastmath=True)
def _fld(h, w, sx, sy, ox, oy, t, octv, seed, st):
    o = np.empty((h // st + 1, w // st + 1), np.float32)
    for j in prange(o.shape[0]):
        for i in range(o.shape[1]):
            x, y = (i * st + ox) / sx, (j * st + oy) / sy
            v, a, f, m = 0.0, 0.5, 1.0, 0.0
            for k in range(octv):
                v += a * _vn(x * f + 3.1 * k, y * f - 1.7 * k, t * (1 + 0.5 * k) + k * 5.0, seed + k)
                m += a
                a *= 0.5
                f *= 2.07
            o[j, i] = v / m
    return o


def field(sx, sy, ox=0, oy=0, t=0.0, octv=4, seed=0, w=W, h=H, st=4):
    """slow smooth noise 0..1 for mist and light, evolves with t"""
    f = _fld(h, w, float(sx), float(sy), float(ox), float(oy), float(t), octv, seed, st)
    return cv2.resize(f, (f.shape[1] * st, f.shape[0] * st), interpolation=cv2.INTER_CUBIC)[:h, :w]


def streaks(ang, v, su, sv, t, thr, gain, seed=0, phase=0.0, D=2320, w=W, h=H):
    """torn cloud rushing past the lens at v px/s along ang (degrees): alpha, and a second mask for its shaded underside"""
    f = field(su, sv, 4000 + phase - v * t, 500, t * 0.25, 5, seed, D, D, 4)
    f = f + 0.10 * (field(su * 0.22, sv * 0.16, 900 + phase - v * t, 70, t * 0.3, 3, seed + 9, D, D, 4) - 0.5)
    g = np.roll(f, -int(sv * 0.16), 0)
    M = cv2.getRotationMatrix2D((D / 2, D / 2), -ang, 1.0)
    M[:, 2] += np.array([w / 2 - D / 2, h / 2 - D / 2])
    q = [cv2.warpAffine(x, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT) for x in (f, g)]
    return np.clip((q[0] - thr) * gain, 0, 1), np.clip((q[1] - thr - 0.035) * gain * 1.4, 0, 1)


def beams(src, ang, spread, t=0.0, seed=1, n=34, reach=2200, w=W, h=H, soft=9):
    """sunbeams from src. ang: main direction in degrees (0 right, 90 down)"""
    st = 2
    Y, X = np.mgrid[0:h:st, 0:w:st].astype(np.float32)
    dx, dy = X - src[0], Y - src[1]
    r = np.hypot(dx, dy) + 1
    a = np.degrees(np.arctan2(dy, dx))
    d = (a - ang + 180) % 360 - 180
    P = np.linspace(-90, 90, 1440)
    q = np.zeros(1440)
    for k, (f, am) in enumerate(((0.16, 0.55), (0.38, 0.30), (0.9, 0.15))):
        q += am * np.array([_vn(p * f + 50 * k, t * (0.5 + 0.3 * k), k * 3.3, seed) for p in P])
    q = sm(0.47, 0.72, q)
    b = np.interp(d, P, q).astype(np.float32) * np.exp(-((d / spread) ** 2)) * np.clip(1 - r / reach, 0, 1) ** 0.8
    b = cv2.GaussianBlur(b, (0, 0), soft / st)
    return cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)


@njit("void(f4[:,:,:], f4, f4[:,:,::1])", cache=True, parallel=True, fastmath=True)
def _bright(a, thr, out):
    for y in prange(a.shape[0]):
        for x in range(a.shape[1]):
            t = min(max((max(a[y, x, 0], a[y, x, 1], a[y, x, 2]) - thr) / (1 - thr + 1e-9), 0.0), 1.0)
            t = t * t * (3 - 2 * t)
            for i in range(3):
                out[y, x, i] = a[y, x, i] * t


@njit("void(f4[:,:,:], f4[:,:,:], f4, f4[:,:,::1])", cache=True, parallel=True, fastmath=True)
def _screen(a, l, k, out):
    for y in prange(a.shape[0]):
        for x in range(a.shape[1]):
            for i in range(3):
                out[y, x, i] = 1 - (1 - a[y, x, i]) * (1 - min(max(l[y, x, i] * k, 0.0), 1.0))


def bloom(a, thr=0.78, amt=0.35, s=(6, 22, 60)):
    """what is brighter than thr spills over"""
    a = np.require(a, np.float32, "W")
    hi, out = np.empty(a.shape, np.float32), np.empty(a.shape, np.float32)
    _bright(a, thr, hi)
    q = cv2.resize(hi, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = sum(cv2.GaussianBlur(q, (0, 0), r / 4) * w for r, w in zip(s, (0.5, 0.3, 0.2)))
    _screen(a, cv2.resize(g, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR), amt, out)
    return out


_G = None


def grain(a, f, amt=0.010):
    """fine film grain, a new pattern on every frame"""
    global _G
    if _G is None:
        r = np.random.default_rng(1)
        g = r.normal(size=(H + 256, W + 256)).astype(np.float32)
        _G = cv2.GaussianBlur(g, (0, 0), 0.75)
        _G /= _G.std()
    r = np.random.default_rng(1000 + f)
    y, x = r.integers(0, 256, 2)
    s = r.choice([-1, 1])
    l = a.mean(-1, keepdims=True)
    return a + (_G[y : y + H, x : x + W, None] * s) * amt * (0.35 + 1.3 * l * (1 - l) * 2)


def grade(a, lift=(0, 0, 0), gain=(1, 1, 1), sat=1.0, con=1.0, piv=0.45):
    a = a * np.float32(gain) + np.float32(lift) * (1 - a)
    if con != 1:
        a = (a - piv) * con + piv
    if sat != 1:
        l = (a @ np.float32([0.3, 0.59, 0.11]))[..., None]
        a = l + (a - l) * sat
    return a


def below(g, xs, ys, margin=24, top=0, end=None):
    """painted ground whose edge runs along xs, ys, with the sky above the edge filled by the ground mirrored upwards. Lay this through grassline() to put
    grass back in front of a foot: blades that take their colour from the painting itself come out sky blue. top, end: only these rows are made"""
    end = g.shape[0] if end is None else end
    X, Y = np.meshgrid(np.arange(g.shape[1], dtype=np.float32), np.arange(top, end, dtype=np.float32))
    e = np.interp(X[0], xs, ys).astype(np.float32) + margin
    m = cv2.remap(g, X + 53, 2 * (e + 16) - Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)  # 53 px aside, or the mirror shows
    return over(np.asarray(g[top:end], np.float32), np.asarray(m, np.float32), sm(-14, 10, e - Y))


def grassline(xs, ys, seed=1, blade=46, dens=1.0, w=W, h=H, lean=0.25, thick=5.0):
    """mask below a ground line whose upper edge is cut into grass blades"""
    s = 2
    m = np.zeros((h * s, w * s), np.uint8)
    rng = np.random.default_rng(seed)
    X = np.arange(0, w)
    Y = np.interp(X, xs, ys)
    cv2.fillPoly(
        m,
        [np.concatenate([np.stack([X, Y + blade * 0.35], 1), [[w, h + 9], [0, h + 9]]]).astype(np.float32).__mul__(s).astype(np.int32)],
        255,
    )
    n = int(w * 0.55 * dens)
    for x in rng.uniform(-10, w + 10, n):
        y = np.interp(x, X, Y) + blade * 0.5
        L = blade * rng.gamma(4, 0.25) * 1.1
        d = rng.normal(0, lean) * L
        c = rng.normal(0, 0.25) * L
        t = thick * rng.uniform(0.5, 1.2)
        u = np.linspace(0, 1, 7)
        px = x + d * u**1.6 + c * u * (1 - u)
        py = y - L * u
        ww = t * (1 - u) ** 0.8
        poly = np.concatenate([np.stack([px - ww, py], 1), np.stack([px + ww, py], 1)[::-1]])
        cv2.fillPoly(m, [(poly * s * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


@functools.lru_cache(24)
def _blades(xs, ys, *a, **k):
    return grassline(np.frombuffer(xs), np.frombuffer(ys), *a, **k)


def bend(m, xs, ys, t, blade=46, to=1, far=0.34):
    """the blades of a grassline(xs, ys, .., blade) bowed by the wind of gusts(), each from its root. Drawn on twos"""
    t, w = math.floor(t * 12 + 1e-6) / 12, m.shape[1]
    a, b = max(int(min(ys) - 4.5 * blade) // 4 * 4, 0), min(int(max(ys) + blade), len(m))
    if b <= a:
        return m
    x = np.arange(w, dtype=np.float32)
    y = np.interp(x, xs, ys).astype(np.float32)
    k = field(460, 90, 9000 * (to > 0) - to * t * 420, a, t * 0.4, 3, 4, w=w, h=b - a)[np.clip(y - a, 0, b - a - 1).astype(int), np.arange(w)]  # one wind for a whole blade
    k = np.clip(k * 1.9 - 0.95, -0.35, 1) + 0.3 + 0.2 * np.sin(x / 83 - to * t * 5.2)
    X, Y = np.meshgrid(x, np.arange(a, b, dtype=np.float32))
    up = cv2.pow(np.clip((y + blade * 0.35 - Y) / blade, 0, 2.2), 1.6)
    m = m.copy()
    m[a:b] = cv2.remap(m[a:b].copy(), X - up * (to * far * blade * k).astype(np.float32), Y - a, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return m


def fall(A, xs, ys, foot, lean=0.6, squash=0.2, cast=1.0):
    """where a cel takes the light from painted ground that ends at xs, ys: its shadow, and the dark round its feet. foot: where it stands, heights at xs. cast: 0 without a sun, then only its feet are dark"""
    h, w = A.shape
    land = _blades(xs.tobytes(), (ys - 4).tobytes(), 5, 20, 0.2, w=w, h=h)
    y = np.flatnonzero(A.max(1) > 0.5)
    r = max(0.16 * (y[-1] - y[0]), 30.0) if len(y) else 30.0  # only round the feet: higher up it would be a grey halo
    near = np.clip(1 - (np.interp(np.arange(w), xs, foot)[None] - np.arange(h)[:, None]) / r, 0, 1).astype(np.float32)
    r = cv2.GaussianBlur(np.roll(A, 10, 0) * land, (0, 0), 7) * near * land
    if cast < 0.5 and len(y):  # without a sun a flat pool lies under them, as wide as their feet stand apart. Or they would hang before the painting
        tall = max(y[-1] - y[0], 60)
        u = (np.arange(h)[:, None] - np.interp(np.arange(w), xs, foot)[None]) / (0.032 * tall)
        r = np.maximum(r, 0.8 * cv2.GaussianBlur(A[max(y[-1] - int(0.13 * tall), 0) : y[-1] + 1].max(0)[None], (0, 0), 0.045 * tall) * np.exp(-u * u).astype(np.float32) * land)
    return np.maximum(r, cast * shadow(A, foot, lean, squash, xs=xs) * land) if cast else r


def shade(g, A, xs, ys, foot, dark=0.42, lean=0.6, squash=0.2, tint=(0, 0, 0)):
    """the painting with that shadow on it. tint: what is left of the colour in the shade, (.6, .7, .92) on snow"""
    return (g * (1 - dark * fall(A, xs, ys, foot, lean, squash)[..., None] * (1 - np.float32(tint)))).astype(np.float32)


def cover(a, g, xs, ys, foot, kind="grass", blade=26, seed=3, t=None, to=1):
    """the painted ground g back over the feet of whoever stands on it in the picture a. kind: grass, blade pixels long; snow, a soft edge; floor, nothing"""
    h, w = g.shape[:2]
    if kind == "snow":
        x = np.arange(w, dtype=np.float32)
        y = np.interp(x, xs, foot) - 7 + 2.2 * np.sin(x / 37 + seed) + 1.6 * np.sin(x / 13 + 2 * seed) + np.sin(x / 5.3)
        return over(a, g, sm(-2.0, 2.0, np.arange(h, dtype=np.float32)[:, None] - y[None]))
    if kind != "grass":
        return a
    turf = g
    if (foot - ys).min() < 3 * blade:  # so near the edge the blades would take their colour from the sky
        p, q = max(int(ys.min() - 3 * blade) - 40, 0), min(int(ys.max()) + 60, h)
        turf = g.copy()
        turf[p:q] = below(g, xs, ys, top=p, end=q)
    m = _blades(xs.tobytes(), foot.tobytes(), seed, blade, 1.2, lean=0.45, thick=blade * 0.12, w=w, h=h)
    return over(a, turf, m if t is None else bend(m, xs, foot, t, blade, to))


def stand(g, C, A, xs, ys, foot=None, blade=26, sink=7, dark=0.42, lean=0.6, squash=0.2, seed=3, t=None, to=1):
    """a character set down in a meadow that is painted: its shadow on the ground and the dark round its feet, the cel, and the painted grass, as dark as
    the shadow made it, back in front of the feet. g: the painting as it is seen, C, A: the cel. xs, ys: where the ground ends, off film.py grid.
    foot: how far below that edge it stands, one height or one for each of xs; left out, it walks on the edge itself, a crest.
    t: the second, and the grass in front of it bends in the wind, to the right (to=1) or the left (-1). Several who stand there: Scene does it, or shade() for all and then over() and cover() for each"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    y = ys + sink if foot is None else np.maximum(np.asarray(foot, float), ys)
    g = shade(g, A, xs, ys, y, dark, lean, squash)
    return cover(over(g, C, A), g, xs, ys, y, "grass", blade, seed, t, to)


def lay(a, C, A, dx=0.0, dy=0.0, op=1.0):
    """a cel on a picture of any width, moved by dx, dy: a character that crosses a painting wider than the frame. Parts of a pixel count, or a slow slide stutters"""
    q = cv2.warpAffine(np.dstack([C * A[..., None], A]), np.float32([[1, 0, dx], [0, 1, dy]]), a.shape[1::-1], flags=cv2.INTER_LINEAR)
    return a * (1 - op * q[..., 3:]) + op * q[..., :3]


def gusts(t, amt=0.15, to=1, w=W, h=H):
    """wind runs over painted grass as light: g * gusts(f / 24), on the ground only. to: 1 to the right, -1 to the left"""
    return 1 + amt * np.clip(field(460, 90, 9000 * (to > 0) - to * t * 420, 0, t * 0.4, 3, 4, w=w, h=h) * 1.9 - 0.95, -0.35, 1)[..., None]


def sway(g, t, mask, amp=7.0, to=1):
    """painted leaves in the wind, instead of a tree that stands like a photograph: gusts pass through the crown and bend it, every tuft shivers a little by itself.
    mask: 1 where the leaves hang free, 0 at the trunk and on what stands firm, with a broad soft edge: patch((x, y), .., soft=50). amp: pixels. Drawn on twos.
    g = sway(bg("maple"), f / 24, crown), before anything is laid on it"""
    t, (h, w) = math.floor(t * 12 + 1e-6) / 12, g.shape[:2]
    gust = field(520, 380, 9000 * (to > 0) - to * t * 330, 0, t * 0.4, 2, 7, w=w, h=h) * 2.6 - 0.8
    a, b = (field(64, 52, o, 0, t * 1.5, 2, 9, w=w, h=h) - 0.5 for o in (0, 700))
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    k = amp * mask
    dx, dy = k * (to * gust + 1.5 * a * (0.5 + np.abs(gust))), k * (1.3 * b * (0.5 + np.abs(gust)) - 0.35 * gust)
    return cv2.remap(np.asarray(g, np.float32), X - dx.astype(np.float32), Y - dy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).clip(0, 1)


def waft(g, t, mask, amp=24.0):
    """painted cloth that hangs, a curtain, a banner, washing, breathes: slow swells run down it, it holds on at its top and swings at its hem. mask: patch(..) round it, soft=20.
    amp: pixels. sway() is for leaves, it makes cloth shiver. Drawn on twos"""
    t, (h, w) = math.floor(t * 12 + 1e-6) / 12, g.shape[:2]
    y = np.flatnonzero(mask.max(1) > 0.5)
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    u = np.clip((Y - y[0]) / max(y[-1] - y[0], 1), 0, 1)
    dx = amp * mask * sm(0, 1, u) ** 0.8 * (0.55 * np.sin(1.5 * t - 3.0 * u) + 0.45 * np.sin(2.3 * t - 1.8 * u + X / (0.18 * H)))
    return cv2.remap(np.asarray(g, np.float32), X - dx.astype(np.float32), Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)


class Track:
    """the painting's own ground as a strip without end, for a camera that runs beside an animal: laid flat along its edge xs, ys, mirrored so that it closes,
    smeared by its speed. track = Track(g, xs, ys); a = track(a, gone, y0): gone pixels have passed, the edge is at height y0 and falls by slope, z times enlarged"""

    def __init__(s, g, xs, ys, blur=61, blade=34, thick=5.0, seed=5):
        w = g.shape[1]
        X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(760, dtype=np.float32))
        t = cv2.remap(below(g, xs, ys), X, Y + np.interp(X[0], xs, ys).astype(np.float32) - 300, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        t = np.dstack([t, grassline([0, w], [300, 300], seed, blade, 1.2, w=w, h=760, lean=0.5, thick=thick)])
        t = np.concatenate([t, t[:, ::-1]], 1)
        s.t = cv2.blur(np.concatenate([t[:, -blur:], t, t[:, :blur]], 1), (blur, 1))[:, blur:-blur] if blur > 1 else t

    def __call__(s, a, gone, y0, z=1.5, slope=0.0):
        X, Y = np.meshgrid(np.arange(a.shape[1], dtype=np.float32), np.arange(a.shape[0], dtype=np.float32))
        q = cv2.remap(s.t, ((X + gone) / z) % (s.t.shape[1] - 1), 300 + (Y - y0 - slope * X) / z, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return over(a, q[..., :3], q[..., 3])
