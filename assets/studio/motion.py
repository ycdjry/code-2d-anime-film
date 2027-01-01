"""Timing. Times are seconds, frames run at 24 a second. People and animals are drawn on twos (a new drawing every second frame),
slow or far things on threes, fast flight on ones. Between two poses nothing moves evenly: pick an ease, hold the poses."""

import numpy as np, math


def sm(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def ease(u, k="io"):
    """io in and out, io5 the same with more weight, in / out one-sided, over goes past the pose and settles, heave stuck then loose, slip old joints that catch, hold"""
    u = min(max(u, 0.0), 1.0)
    if k == "io":
        return u * u * (3 - 2 * u)
    if k == "io5":
        return u**3 * (u * (u * 6 - 15) + 10)
    if k == "in":
        return u**2.4
    if k == "out":
        return 1 - (1 - u) ** 2.4
    if k == "over":
        return 1 - math.cos(u * math.pi * 1.5) * (1 - u) ** 1.6
    if k == "heave":
        return 0.06 * u / 0.3 if u < 0.3 else 0.06 + 0.94 * (1 - (1 - (u - 0.3) / 0.7) ** 2.2)
    if k == "slip":
        v = u * u * (3 - 2 * u)
        return 0.55 * v + 0.45 * (math.floor(v * 3) + ease(v * 3 - math.floor(v * 3), "io5")) / 3
    if k == "hold":
        return 0.0 if u < 1 else 1.0
    return u


def lerp(a, b, u):
    if isinstance(a, (tuple, list, np.ndarray)):
        return tuple(lerp(x, y, u) for x, y in zip(a, b))
    return a + (b - a) * u


def spec(base, **k):
    return {**base, **k}


def at(keys, t, lag=None):
    """the pose at time t. keys: [(time, pose, ease into it)], poses are dicts and may leave channels out.
    lag: {"hand_R": .06} lets a channel arrive later; head, hands, hair and cloth that trail the body are half of what looks alive"""
    lag = lag or {}
    out = {}
    for c in {c: 0 for _, s, _ in keys for c in s}:
        q = t - lag.get(c, 0)
        ks = [(k, s[c], e) for k, s, e in keys if c in s]
        if q <= ks[0][0]:
            out[c] = ks[0][1]
            continue
        for (t0, a, _), (t1, b, e) in zip(ks[:-1], ks[1:]):
            if q <= t1:
                out[c] = b if isinstance(b, str) else lerp(a, b, ease((q - t0) / max(t1 - t0, 1e-6), e))
                break
        else:
            out[c] = ks[-1][1]
    return out


def snap(keys, f, n=1):
    """held values, [(frame, value), ..]: birds, blinks and glances jump from one to the next. n: it takes that many frames to get there, 5 for the head of something small, 10 for a large one"""
    v = keys[0][1]
    for k, x in keys[1:]:
        v = x if f >= k + n - 1 else lerp(v, x, ease((f - k + 1) / n)) if f >= k else v
    return v


def path(keys, f):
    """smooth way through [(frame, point or number), ..], never past its keys: what goes from 1 to 1 stays 1"""
    t = np.array([k[0] for k in keys], float)
    P = np.array([k[1] for k in keys], float)
    if len(t) == 1:
        return P[0]
    f = min(max(f, t[0]), t[-1])
    i = min(max(np.searchsorted(t, f) - 1, 0), len(t) - 2)
    d = np.diff(P, axis=0) / np.diff(t).reshape(-1, *[1] * (P.ndim - 1))
    a, b = np.concatenate([d[:1], d]), np.concatenate([d, d[-1:]])  # how steep before and after each key
    m = np.where(a * b > 0, np.sign(b) * np.minimum(np.abs(np.gradient(P, t, axis=0)), 3 * np.minimum(np.abs(a), np.abs(b))), 0)
    h = t[i + 1] - t[i]
    u = (f - t[i]) / h
    return (
        (2 * u**3 - 3 * u**2 + 1) * P[i]
        + (u**3 - 2 * u**2 + u) * h * m[i]
        + (-2 * u**3 + 3 * u**2) * P[i + 1]
        + (u**3 - u**2) * h * m[i + 1]
    )


def blink(f, *starts):
    """eyelids 1 open .. 0 shut for blinks starting at these frames: shut in two frames, open again in four"""
    for a in starts:
        if a <= f < a + 6:
            return (0.35, 0.35, 0, 0, 0.55, 0.55)[int(f - a)]
    return 1.0


def shake(p, t, amp, seed=0, turn=("pel_r", "torso", "head"), shift=("pel",), unit=1.0):
    """a tremor on the drawings themselves. Angles shake in degrees, places in units: never mix them, an arm on two bones turns a shift of 2 cm into a swing of 20 degrees"""
    r = np.random.default_rng(int(round(t * 24)) * 7 + seed)
    q = dict(p)
    for k in turn + shift:
        if k in q:
            q[k] = tuple(np.array(q[k], float) + r.normal(size=3) * amp * (0.5 if k in turn else 0.006 * unit))
    return q


def wind(t, T=3.0, a=(1.3, 0.5, 0)):
    """force that swells and falls and is back where it began after T seconds: a loop of T * 12 drawings then lasts for any length of shot"""
    w = 2 * math.pi / T
    return np.array(a, float) * (math.sin(w * t) + 0.5 * math.sin(2 * w * t + 1))


def breath(t, T=2.6):
    """asleep, 0..1: in, out, a rest. z of the body + .012 * breath(t), and the head a degree with it"""
    return math.sin(math.pi * min(t / T % 1 / 0.8, 1)) ** 2


def stream(mouth, f, since=0, v=1.5, g=9.8, floor=0.0, n=80, longest=0.8):
    """the points in the world of a thin stream out of a spout that moves, newest first: every bit of it flies on from where the spout was when it left, so the stream bends by itself.
    mouth(f) -> (place, direction). floor: how high it is where it goes in. v, g in units of the set: where 1 is 10 cm, 98 would be true, 35 to 70 reads better.
    -> points, has it arrived? For recipes.pour(a, f, [s.px(*p) for p in P], into=arrived). To hit a cup move the kettle sideways by what is missing at the last point,
    and aim at the far half of the surface, which is seen over the rim: the stream is drawn in front of the cup"""
    P, there = [], False
    for s in np.linspace(0, longest, n):
        if f - 24 * s < since:
            break
        p, d = (np.asarray(q, float) for q in mouth(f - 24 * s))
        P.append(p + d / np.linalg.norm(d) * v * s + [0, 0, -g * s * s / 2])
        if P[-1][2] < floor:  # it ends on the surface, not a step below it
            there = True
            if len(P) > 1 and P[-2][2] > floor:
                P[-1] = lerp(P[-2], P[-1], (P[-2][2] - floor) / (P[-2][2] - P[-1][2]))
            break
    return P, there


def flutter(t, a, b, T, swings=None, wide=0.35, face=40, tilt=46, spin=70, rest=(4, 0, 0), curl=0.3):
    """a leaf, a petal, a feather coming down from a to b in T seconds: it swings from side to side like a cradle, hangs at the end of every swing and
    dives in between; from T on it lies at b, turned as rest says. b may move meanwhile: st.at(*deer.crown, deer). swings: how many, wide: how far,
    face: how much its upper side leans to the camera, spin: degrees a second about its own middle. A pose for plants.leaf: at, turn, curl"""
    from rig import rot
    from scipy.spatial.transform import Rotation as R

    a, b = np.asarray(a, float), np.asarray(b, float)
    u = min(max(t / T, 0.0), 1.0)
    n = swings or max(1, round(abs(a[2] - b[2]) / (1.7 * wide)))
    f, w = 2 * math.pi * n * u, sm(0, 0.12, u) * (1 - sm(0.74, 1.0, u))
    p = a + (b - a) * np.array([ease(u), ease(u), u + 0.92 * w * math.sin(2 * f) / (4 * math.pi * n)])
    p[0] += wide * w * math.sin(f)
    p[1] += 0.4 * wide * w * math.sin(0.5 * f + 0.8)
    M = rot(face + 12 * math.sin(f + 1.1)) @ rot(0, -tilt * math.sin(f)) @ rot(0, 0, spin * (u - 0.5) * T + 14 * math.sin(f - 0.6))
    q = R.from_matrix(M[:3, :3].T @ rot(*rest)[:3, :3]).as_rotvec() * sm(0.80, 1.0, u)
    M = R.from_matrix(M[:3, :3]) * R.from_rotvec(q)
    return dict(at=tuple(p), turn=tuple(M.as_euler("xyz", degrees=True)), curl=curl * (0.7 + 0.8 * abs(math.cos(f)) * w))


def walk(t, speed=1.0, stride=0.62, width=0.09, lift=0.10, at=(0, 0, 0), toe=0.0, bob=0.022):
    """a walk along -Y whose feet stay where they land. Returns pel height and offset, feet and turns, to be merged into a pose.
    t: seconds, speed: units a second, stride: units per step, width: half the gap between the feet"""
    d = speed * t
    n = d / stride
    o = {}
    y0 = at[1] - d
    for s, x, ph in (("L", 1, 0.0), ("R", -1, 1.0)):
        q = (n + ph) / 2
        k = math.floor(q)
        u = q - k  # one foot's cycle: down for 60 %, in the air for 40 %
        a = at[1] - (2 * k - ph) * stride - stride * 0.5
        b = a - 2 * stride
        if u < 0.6:
            y, z, r = a, 0.0, -38 * max(0.0, (u - 0.42) / 0.18) ** 1.6 + 14 * max(0.0, 1 - u / 0.08)
        else:
            v = (u - 0.6) / 0.4
            e = v * v * (3 - 2 * v)
            y = a + (b - a) * e
            z = lift * math.sin(math.pi * v) ** 0.8 * (1.15 - 0.4 * v)
            r = -38 * (1 - v) ** 1.5 + 18 * max(0.0, v - 0.55) / 0.45
        o[f"foot_{s}"] = (at[0] + x * width, y, at[2] + z + toe * max(0.0, -r) / 38)
        o[f"foot_{s}r"] = (-r, 0, 0)
    c = math.cos(2 * math.pi * n)
    o["pel"] = (at[0] + 0.018 * math.cos(math.pi * (n + 0.1)), y0, at[2] - bob * c)
    o["pel_r"] = (3, 0, 7 * math.sin(math.pi * (n + 0.5)))
    o["torso"] = (2, 0, -11 * math.sin(math.pi * (n + 0.5)))
    o["phase"] = n
    return o
