"""Repairs to a painting, spot by spot, instead of throwing it away. Spots are x,y,r as film.py grid shows them.

  python retouch.py cover valley 1580,112,24 1536,182,20     small stray dabs are closed from their edges, at once
  python retouch.py clone valley 997,505,60 700,505        the stamp: a round piece copied from 700,505, its tone fitted. Water, sky, walls, leaves. Then the next pair
  python retouch.py redo valley 640,300,160                  larger mistakes: the painter fills only these spots, to fit what is around them ..
  python retouch.py paste valley                             .. and, when valley_redo.png is there, only the spots are pasted back
The first version stays in paint/raw/."""

import json, os, shutil, sys
import cv2, numpy as np
from comp import R, PAINT, W, H, across


def load(n):
    os.makedirs(f"{PAINT}/raw", exist_ok=True)
    p, j = f"{PAINT}/{n}.png", f"{PAINT}/{n}.jpg"
    if not os.path.exists(p):
        cv2.imwrite(p, cv2.imread(j))  # a png goes before a jpg from here on
    if not os.path.exists(f"{PAINT}/raw/{n}.png"):
        shutil.copy(p, f"{PAINT}/raw/{n}.png")
    a = cv2.imread(p).astype(np.float32)
    h, w = a.shape[:2]
    s = max(W / w, H / h)
    return a, lambda q: ((q[0] + (w * s - across(h, w)) / 2) / s, (q[1] + (h * s - H) / 2) / s, q[2] / s)


def mask(a, S):
    m = np.zeros(a.shape[:2], np.uint8)
    for x, y, r in S:
        cv2.circle(m, (round(x), round(y)), max(2, round(r)), 255, -1, cv2.LINE_AA)
    return m


def cover(n, *spots):
    a, to = load(n)
    m = mask(a, [to([float(v) for v in q.split(",")]) for q in spots])
    b = cv2.inpaint(a.astype(np.uint8), (m > 0).astype(np.uint8), 7, cv2.INPAINT_TELEA).astype(np.float32)
    g = np.random.default_rng(3).normal(size=m.shape).astype(np.float32)
    b += (cv2.GaussianBlur(g, (0, 0), 1.2, sigmaY=3) * 12)[..., None]
    q = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
    cv2.imwrite(f"{PAINT}/{n}.png", (a * (1 - q) + b * q).clip(0, 255).astype(np.uint8))
    print("covered", len(spots), "spots on", n)


def clone(n, spot, source, *more):
    """the stamp: a round piece from elsewhere in the picture, its tone fitted to the new place"""
    a, to = load(n)
    (x, y, r), (u, v, _) = to([float(q) for q in spot.split(",")]), to([float(q) for q in (source + ",0").split(",")[:3]])
    h, w = a.shape[:2]
    M = np.float32([[1, 0, x - u], [0, 1, y - v]])
    b = cv2.warpAffine(a, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    m = mask(a, [(x, y, r)])
    m[:2] = m[-2:] = m[:, :2] = m[:, -2:] = 0
    X, Y, bw, bh = cv2.boundingRect(m)
    out = cv2.seamlessClone(b.astype(np.uint8), a.astype(np.uint8), m, (X + bw // 2, Y + bh // 2), cv2.NORMAL_CLONE)
    cv2.imwrite(f"{PAINT}/{n}.png", out)
    print("stamped", spot, "with", source, "on", n)
    if more:
        clone(n, *more)


def redo(n, *spots):
    from briefs import BRIEFS
    from run import paint

    a, to = load(n)
    S = [to([float(v) for v in q.split(",")]) for q in spots]
    m = mask(a, S)
    s = max(r for *_, r in S) * 0.6
    o = 1 - cv2.dilate(m, np.ones((9, 9), np.uint8)).astype(np.float32) / 255
    b = cv2.GaussianBlur(a * o[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(o, (0, 0), s), 1e-3)[..., None]
    f = f"{R}/cache/{n}"
    os.makedirs(f"{R}/cache", exist_ok=True)
    cv2.imwrite(f + "_fill.png", (a * o[..., None] + b * (1 - o[..., None])).clip(0, 255).astype(np.uint8))
    cv2.imwrite(f + "_mask.png", cv2.dilate(m, np.ones((33, 33), np.uint8)))  # wider than what was wiped, or its soft colour stays as a ring
    json.dump(S, open(f + "_spots.json", "w"))
    j = dict(BRIEFS[n], init=f + "_fill.png", spots=f + "_mask.png", h=a.shape[0], w=a.shape[1], seed=BRIEFS[n]["seed"] + 1)
    paint({f"{n}_redo": j})
    print("when it is painted: python retouch.py paste", n)


def paste(n):
    a, _ = load(n)
    b = cv2.imread(f"{PAINT}/{n}_redo.png").astype(np.float32)
    q = cv2.GaussianBlur(
        cv2.dilate(mask(a, json.load(open(f"{R}/cache/{n}_spots.json"))), np.ones((9, 9), np.uint8)).astype(np.float32) / 255, (0, 0), 5
    )
    # the painter's drift in tone taken back
    d = cv2.GaussianBlur((a - b) * (1 - q)[..., None], (0, 0), 18) / np.maximum(cv2.GaussianBlur(1 - q, (0, 0), 18), 0.05)[..., None]
    cv2.imwrite(f"{PAINT}/{n}.png", (a * (1 - q[..., None]) + (b + d) * q[..., None]).clip(0, 255).astype(np.uint8))
    os.replace(f"{PAINT}/{n}_redo.png", f"{R}/cache/{n}_redo.png")
    print("pasted", n)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:]) if sys.argv[1:] else print(__doc__)
