"""Words and pictures on the skin of things: a sign, a book cover, the name on a tin, the print on a shirt, a phone that shows something. At the end, dye() and wet(): patterns on clothes and coats, and what rain does to them.
They take the light of what they are on, and may be seen from as near as you like. Call it after the last join().

  label(board, "小卖部", at=(0, -.03, 0), wide=.8, col=(70, 48, 44))       words on a flat board that faces -Y. at: the middle, on its surface
  label(tin, "logo.png", at=(0, -.05, .06), wide=.07, roll=.05)            a picture beside this file, rolled round an upright tin of radius .05
  label(m, "7", at=(0, -.12, .05), wide=.1, on=W["chest"], deep=.05)       on a live part, whose points are in the world: on this joint, wherever it goes"""

import functools, os
import numpy as np, cv2
from geo import KIND, NAMES, NORIM, RGB, SHADE, SMOOTH, fbm, mat
from rig import rot

HERE = os.path.dirname(os.path.abspath(__file__))


def words(txt, col=(60, 44, 44), font=None, size=220):
    """lettering as a picture with alpha, cut close. Lines are parted by \\n"""
    from PIL import Image, ImageDraw
    from comp import typeface

    F = typeface(txt.replace("\n", ""), font, size)
    d = ImageDraw.Draw(Image.new("L", (8, 8)))
    a, b, c, e = d.multiline_textbbox((0, 0), txt, F, spacing=size * 0.25, align="center")
    im = Image.new("L", (int(c - a) + 8, int(e - b) + 8))
    ImageDraw.Draw(im).multiline_text((4 - a, 4 - b), txt, 255, F, spacing=size * 0.25, align="center")
    im = np.asarray(im)
    return np.dstack([np.full_like(im, v) for v in col] + [im])


@functools.lru_cache(64)
def _steps(pic, col, font):
    """the picture and its halves, colours multiplied by alpha"""
    if isinstance(pic, str):
        p = next((p for p in (pic, os.path.join(HERE, pic)) if os.path.isfile(p)), None)
        if p is None and os.path.splitext(pic)[1].lower() in (".png", ".jpg", ".jpeg", ".webp"):
            raise FileNotFoundError(f"label: no picture {pic} in {HERE}")
        a = words(pic, col, font) if p is None else cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if a is None:
            raise ValueError(f"label: {p} is no picture OpenCV can read")
        if p is not None:
            a = cv2.cvtColor(a, cv2.COLOR_GRAY2BGR) if a.ndim == 2 else a
            a = np.dstack([a[..., 2::-1], a[..., 3:]])
    else:
        a = np.frombuffer(pic[0], np.uint8).reshape(pic[1])
    a = np.dstack([a[..., :3], a[..., 3] if a.shape[2] > 3 else np.full(a.shape[:2], 255, np.uint8)])
    a = np.float32(a)
    a[..., :3] *= a[..., 3:] / 255
    L = [a]
    while min(L[-1].shape[:2]) > 8:
        L.append(cv2.resize(L[-1], (L[-1].shape[1] // 2, L[-1].shape[0] // 2), interpolation=cv2.INTER_AREA))
    return [np.uint8(np.round(x)) for x in L]


def label(m, pic, at=(0, 0, 0), turn=(0, 0, 0), wide=1.0, roll=None, deep=None, on=None, col=(60, 44, 44), font=None, glow=0.0):
    """pic: a file, an array (RGB or RGBA, 0..255), or words. turn: from facing -Y. wide: its width, the height follows. roll: the radius of an upright round thing it bends round.
    deep: how far the skin may lie before or behind it and still take it (default wide / 50, more on a belly). glow: 1 shines by itself, a screen, a neon sign. Returns m"""
    if not isinstance(pic, str):
        pic = np.ascontiguousarray(pic, np.uint8)
        pic = (pic.tobytes(), pic.shape)
    L, old, c = _steps(pic, tuple(col), font), m.brush, np.asarray(at, float)
    R = rot(*turn)[:3, :3]
    U, N, V = R[:, 0].copy(), -R[:, 1], R[:, 2].copy()
    h, w = L[0].shape[:2]
    high, deep = wide * h / w, wide / 50 if deep is None else deep
    I = None if on is None else np.linalg.inv(np.asarray(on, float))

    def brush(P, C, lum, px, scene):
        C = C if old is None else old(P, C, lum, px, scene)
        d = (P if I is None else P @ I[:3, :3].T + I[:3, 3]) - c
        u, v, n = d @ U, d @ V, d @ N
        if roll:
            u, n = np.arctan2(u, n + roll) * roll, np.where(n > -roll, np.hypot(u, n + roll) - roll, 9e9)
        x, y = u / wide + 0.5, 0.5 - v / high
        i = np.flatnonzero((np.abs(n) < (0.35 * roll if roll else deep)) & (x > 0) & (x < 1) & (y > 0) & (y < 1))
        if not len(i):
            return C
        fine = float(np.median(px[i])) * (1 if I is None else np.linalg.norm(I[:3, 0])) * w / wide  # pixels of the picture under one of the drawing
        a = L[int(np.clip(round(np.log2(max(fine, 1e-9))), 0, len(L) - 1))]
        k = -(-len(i) // 1024) * 1024
        X, Y = (np.resize(np.float32(q[i] * s - 0.5), k).reshape(-1, 1024) for q, s in ((x, a.shape[1]), (y, a.shape[0])))
        q = np.float32(cv2.remap(a, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)).reshape(-1, 4)[: len(i)]
        C = np.array(C)
        C[i] = C[i] * (1 - q[:, 3:] / 255) + q[:, :3] * (np.asarray(lum)[i] * (1 - glow) + glow)
        return C

    m.brush = brush
    return m


def _round(q, c, r, lies=False):
    """a fourth column: how far round c a point lies, from the middle of the front to its left; of a body that lies along the ground, from the middle of its back. The seam is opposite"""
    d = q - c
    return np.column_stack([q, np.arctan2(d[:, 0], np.where(lies, d[:, 2], -d[:, 1])) * r])


def _to_rest(pup):
    """(points in the world, joints, pose) -> where these points lie when nothing is moved, in heights: on the bone that is nearest"""
    rest, more, fat = dict(getattr(pup, "rest", None) or {}, at=(0, 0, 0), turn=(0, 0, 0)), getattr(pup, "bones", lambda W, pose: {}), dict(dict.fromkeys(("pelvis", "waist", "chest"), 0.05), **getattr(pup, "thick", {}))
    still = pup.world(rest)
    root = next(iter(still))
    up, legs, inner = np.linalg.inv(still[root]), more(still, rest), {p for p, _ in pup.J.values()}
    J = [(p, np.array(o, float), up @ still[p]) for j, (p, o) in pup.J.items() if p is not None and (p != root or j not in inner)]  # from a joint to the next one: that from the ground to the body is none
    J += [(j, np.zeros(3), up @ still[j]) for j in pup.J if j not in inner] + [(j, np.array(o, float), up @ m) for j, (m, o) in legs.items()]
    thick = np.array([fat.get(j.split()[0], 0.022) for j, *_ in J])
    K, trunk = np.stack([k for *_, k in J]), thick >= 0.05
    lies = trunk & (np.ptp(K[trunk, 1, 3]) > np.ptp(K[trunk, 2, 3])) if trunk.any() else trunk
    along = np.stack([k[:3, :3] @ o for _, o, k in J]) * ~trunk[:, None]

    def back(P, W, pose):
        size, near, who = np.linalg.norm(W[root][:3, 0]), np.full(len(P), 1e9), np.zeros(len(P), int)
        W = {**W, **{j: m for j, (m, _) in more(W, pose).items()}}
        for i, (j, o, _) in enumerate(J):
            if j in W:
                a, d = W[j][:3, 3], W[j][:3, :3] @ o
                d = np.linalg.norm(P - a - np.clip((P - a) @ d / max(d @ d, 1e-12), 0, 1)[:, None] * d, axis=1) / size - thick[i]
                who, near = np.where(d < near, i, who), np.minimum(d, near)
        B = np.stack([k @ np.linalg.inv(W.get(j, k)) for j, _, k in J])[who]
        q = np.einsum("nij,nj->ni", B[:, :3, :3], P) + B[:, :3, 3]
        a, d = K[who, :3, 3], along[who]  # round the middle of the limb at this height, round the spine
        u = np.clip(((q - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
        return _round(q, a + d * u[:, None], thick[who] + 0.012, lies[who])

    return back, {j: up @ m for j, m in still.items()}


def _fine(Q, wrap, k=6):
    """more points on a cloth or a string, straight between those it has"""
    Q = np.asarray(Q, float)
    Q = Q[:, None] if Q.ndim == 2 else np.concatenate([Q, Q[:, :1]], 1) if wrap else Q
    for ax in (0, 1):
        n = Q.shape[ax]
        x = np.linspace(0, n - 1, (n - 1) * k + 1)
        i = np.minimum(x.astype(int), max(n - 2, 0))
        u = (x - i).reshape((-1, 1, 1) if ax == 0 else (1, -1, 1))
        Q = np.take(Q, i, ax) * (1 - u) + np.take(Q, np.minimum(i + 1, n - 1), ax) * u
    return Q.reshape(-1, 3)


def dye(pup, what, where, *colours):
    """Other colours on somebody's clothes, coat or paint: stripes, dots, a patch, mud, a shoulder soaked by the rain. what: "top" "legs" "skin" "hair" "shoes", an animal's "coat", a bird's "back" "belly" "flank",
    or any material a thing is made of. where(q, pose): for every point 0, it stays as it is, 1, the first of the colours, 2, the second. q: where the point lies when he stands still, arms down, in heights
    (an animal's in its size): 0 to his left, 1 to his back, 2 up from the ground, 3 round the body or the limb. So the pattern stays on the cloth, however it moves. Returns the puppet.
    Call it on a finished one, several times if you like

      dye(girl, "top", lambda q, pose: q[:, 2] * 34 % 1 < .4, (250, 246, 236))                                       stripes, and with q[:, 3] upright ones
      dye(girl, "top", lambda q, pose: np.hypot(q[:, 3] * 22 % 1 - .5, q[:, 2] * 22 % 1 - .5) < .26, (250, 246, 236))   dots
      dye(cat, "coat", lambda q, pose: (fbm(q[:, :3], 4.5, 2, 5) > .55) * 1 + (fbm(q[:, :3], 4.5, 2, 9) > .58) * 2, (236, 150, 74), (70, 58, 62), (70, 58, 62))   patches in two colours
      dye(cat, "coat", lambda q, pose: np.sin(np.where(q[:, 2] > .46, q[:, 1], q[:, 2] * 1.15) * 52 + 1.2 * np.sin(q[:, 3] * 14)) > .55, (112, 74, 52))   tabby: round the body, lower down round the legs
      dye(boy, "legs", lambda q, pose: q[:, 2] < .09 * pose.get("mud", 0) + .016 * np.sin(q[:, 3] * 70), (134, 112, 86))   mud, and mud=0..1 in his pose. For water there is wet()"""
    from scipy.spatial import cKDTree

    own = f"{pup.name} {what}" if f"{pup.name} {what}" in NAMES else what
    if own not in NAMES:
        raise KeyError(f"dye: {pup.name} has no {what!r}, only {', '.join(n[len(pup.name) + 1 :] for n in NAMES if n.startswith(pup.name + ' '))}")
    mine = pup.__dict__.setdefault("dyed", {}).setdefault(what, [int(mat(own))])
    new = [0]
    for rgb in colours:
        k = mat(f"{pup.name} {what} {len(mine)}", rgb, ink=tuple(0.42 * v for v in rgb))
        for a in (KIND, NORIM, SHADE, SMOOTH):
            a[k] = a[mine[0]]
        mine.append(int(k)), new.append(int(k))
    new, (back, still) = np.array(new), _to_rest(pup)
    old = np.array(mine)  # what was dyed before may be dyed again

    def over(m, rest, pose):
        near = m.skin or (lambda P, cls, pid: (cls, pid))

        def skin(P, cls, pid):
            cls, pid = near(P, cls, pid)
            i = np.flatnonzero(np.isin(cls, old))
            if len(i):
                n = np.asarray(where(rest(P[i]), pose())).astype(int)
                cls = np.array(np.broadcast_to(cls, len(P)))
                cls[i] = np.where(n > 0, new[np.clip(n, 0, len(new) - 1)], cls[i])
            return cls, pid

        m.skin = skin
        return m

    for name, j, m in pup.parts:
        k = still[j]
        r = float(np.median(np.linalg.norm((np.concatenate(m.V) @ k[:3, :3].T)[:, :2], axis=1))) if len(m.V) else 0.0
        over(m, lambda P, k=k, r=r: _round(P @ k[:3, :3].T + k[:3, 3], k[:3, 3], r), lambda: getattr(pup, "now", None) or {})
    for name, f in pup.live.items():
        pup.live[name] = lambda W, pose, f=f: over(f(W, pose), lambda P: back(P, W, pose), lambda: pose)
    for h in getattr(pup, "hangs", ()):
        X = h["P"]({}) if callable(h["P"]) else h["P"]
        X = _fine(X[0] if isinstance(X, tuple) else X, h.get("wrap")) @ still[h["joint"]][:3, :3].T + still[h["joint"]][:3, 3]
        X = _round(X, c := X.mean(0), float(np.linalg.norm((X - c)[:, :2], axis=1).mean()))

        def cloth(Q, f=h["skin"], X=X, wrap=h.get("wrap")):
            tree = cKDTree(_fine(Q, wrap))

            def rest(P):
                d, i = tree.query(P, 3)
                w = 1 / np.maximum(d, 1e-9)
                return (X[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1)

            return over(f(Q), rest, lambda: pup.now or {})

        h["skin"] = cloth
    return pup


def wet(pup, what, dist, far=0.2, key="wet", drop=0.006, seed=0):
    """Cloth, hair or fur that gets wet while we watch: darker and deeper in its own colour, and round it single drops, the nearer the more of them. Without these one takes it for a shadow or for another
    cloth. dist(q): how far a point, as in dye(), lies from where the water comes from, in heights. far: how far it has come when the pose says wet=1. key: that word, for a second place. drop: the size of the drops, on a cat .014. Returns the puppet

      wet(nana, "top", lambda q: np.linalg.norm((q[:, :3] - (-.11, 0, .77)) * (1, .7, .6), axis=1))     rain on her right shoulder; it runs down more than aside
      wet(boy, "legs", lambda q: q[:, 2], far=.3)                                                       he stands in a brook"""

    own = f"{pup.name} {what}" if f"{pup.name} {what}" in NAMES else what
    c = np.asarray(RGB[mat(own)], float) / 255

    def where(q, pose):
        w = min(max(float(pose.get(key, 0)), 0), 1)
        if w == 0:
            return np.zeros(len(q), int)
        ragged = 0.42 * (fbm(q[:, :3], 2.2 / far, 2, 5 + seed) - 0.5) + 0.16 * (fbm(q[:, :3], 7 / far, 2, 8 + seed) - 0.5)
        e, edge = far * (w**0.7 - 0.05 + ragged) - dist(q), 0.5 * far * min(1, 3 * w)
        out = (e > 0) * 1 + (e > 0.008) * 1
        i = np.flatnonzero((e <= 0) & (e > -edge))
        near = 1 + e[i] / edge
        for a in range(4) if len(i) else ():  # balls in four turned grids, one to a cube and never beyond it: the skin cuts them, so the drops are round on a flank and on a sleeve
            t = q[i, :3] @ rot(31 * a, 47 * a, 13 * a)[:3, :3] / (3.2 * drop)
            n = np.floor(t)
            luck = lambda k: np.sin(n @ (127.1, 311.7, 74.7) + 53.1 * k + 19.3 * a + seed) * 43758.5453 % 1
            r = (0.16 + 0.26 * luck(3)) * np.sqrt(np.clip(4 * (0.9 * near**1.6 - luck(4)), 0, 1))
            mid = r + (1 - 2 * r) * np.stack([luck(0), luck(1), luck(2)])
            out[i] = np.maximum(out[i], 2 * (np.linalg.norm(t - n - mid.T, axis=1) < r))
        return out

    return dye(pup, what, where, tuple(255 * 0.93 * c**1.25), tuple(255 * 0.85 * c**1.6))
