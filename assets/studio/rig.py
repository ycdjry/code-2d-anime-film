"""Joints. A Puppet is a tree of joints, stiff parts hung on them, soft parts made anew for every pose, and a way from a short pose
description (positions of pelvis, hands and feet, a few angles) to all the joints."""

import numpy as np, math, cv2
from geo import T, unit


def rot(rx=0, ry=0, rz=0):
    return T(rx=rx, ry=ry, rz=rz)


def turn(m):
    r = np.eye(4)
    r[:3, :3] = m[:3, :3]
    return r


def between(A, B, u, high=0.0, spin=(0, 0, 0)):
    """on the way from the matrix A to B: a lamp from one hand to another in five frames, a ball that is thrown, a hat in the wind. high: how far above the straight line it goes in the middle.
    spin: degrees about its own axes until it arrives, whole turns, (360, 0, 0), or it lands crooked. Ease u yourself: evenly for what flies"""
    u = min(max(u, 0.0), 1.0)
    (qa, sa), (qb, sb) = ((m[:3, :3] / (k := np.cbrt(abs(np.linalg.det(m[:3, :3])))), k) for m in (A, B))
    m = np.eye(4)
    m[:3, :3] = qa @ cv2.Rodrigues(cv2.Rodrigues(qa.T @ qb)[0] * u)[0] @ rot(*(q * u for q in spin))[:3, :3] * (sa + (sb - sa) * u)
    m[:3, 3] = A[:3, 3] + (B[:3, 3] - A[:3, 3]) * u + [0, 0, 4 * high * u * (1 - u)]
    return m


def aim(d, hinge):
    """rotation whose -Z runs along d and whose X stays near the hinge"""
    z = -unit(np.asarray(d, float))
    x = np.asarray(hinge, float)
    x = unit(x - z * np.dot(x, z))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = x, np.cross(z, x), z
    return m


def ik2(o, t, l1, l2, pole):
    """two bones from o to t, bending toward pole: directions of both bones and the hinge"""
    o, t, pole = (np.asarray(v, float) for v in (o, t, pole))
    d = t - o
    L = np.linalg.norm(d)
    L2 = np.clip(L, abs(l1 - l2) + 0.01 * l1, (l1 + l2) * 0.9985)
    u = d / max(L, 1e-6)
    p = unit(pole - u * np.dot(pole, u))
    a = math.acos(np.clip((l1 * l1 + L2 * L2 - l2 * l2) / (2 * l1 * L2), -1, 1))
    k = o + l1 * (u * math.cos(a) + p * math.sin(a))
    return unit(k - o), unit(o + u * L2 - k), unit(np.cross(p, u))


class Puppet:
    """joints: {name: (parent or None, offset)}, parents first; every limb hangs along -Z at rest.
    parts: [(name, joint, M)] stiff. live: {name: f(W, pose) -> M} soft, in world space. solve(pose, puppet) -> {joint: 4x4 turn}"""

    rest = dict(at=(0, 0, 0), turn=(0, 0, 0))  # how it stands on its sheet, until you say otherwise

    def __init__(s, name, joints, parts=(), live=None, solve=None):
        s.name, s.J, s.parts, s.live, s.solve = name, joints, list(parts), live or {}, solve or (lambda p, q: p)

    def fk(s, local):
        W = {}
        for j, (p, o) in s.J.items():
            L = np.eye(4)
            L[:3, 3] = o
            L = L @ local.get(j, np.eye(4))
            W[j] = L if p is None else W[p] @ L
        return W

    def world(s, pose):
        return s.fk(s.solve(pose, s))


def prop(name, *parts, live=None):
    """a thing that does not act: prop("cup", mesh); in parts prop("jug", ("glass", a), ("lid", b)). live: {name: f(W, pose) -> M}, made anew for every pose.
    Its pose: at, turn, size, or M, a whole matrix: that of a joint, rig.between, people.on. p.noshade = ("stick",): parts that throw no shadow, a thin one's on somebody's clothes looks like a print"""
    place = lambda q, pup: {"root": q["M"] if "M" in q else T(*q.get("at", (0, 0, 0)), *q.get("turn", (0, 0, 0)), s=q.get("size", 1.0))}
    parts = [q if isinstance(q, tuple) else (f"part{i}", q) for i, q in enumerate(parts)]
    return Puppet(name, {"root": (None, (0, 0, 0))}, [(n, "root", m) for n, m in parts], live, place)


def limbs(P, W, pose, base, joints, l1, l2, target, turned, pole, x=1):
    """write one arm or leg into the pose: base joint, (upper, lower, end) joint names, bone lengths, where the end shall be and how it is turned (world)"""
    a, b, c = joints
    o = W[base] @ np.append(P["_off"][a], 1)
    u, v, h = ik2(o[:3], target, l1, l2, pole)
    A, B = aim(u, h), aim(v, h)
    if A[0, 0] < 0:
        A, B = aim(u, -h), aim(v, -h)
    inv = np.linalg.inv
    P[a] = turn(inv(turn(W[base])) @ A)
    P[b] = turn(inv(A) @ B)
    P[c] = turn(inv(B) @ (turned if isinstance(turned, np.ndarray) else rot(*turned)))


def biped(pose, pup):
    """solver for anything with two arms and two legs. joints wanted: root pelvis torso neck head, ua fa ha + L/R (arm), th sn ft + L/R (leg).
    pose: pel place, pel_r torso neck head turns in degrees; foot_L/R ankle place + foot_Lr turn + knee_L pole, or leg_L three turns;
    hand_L/R wrist place + hand_Lr turn + elbow_L pole, or arm_L three turns. Places are world units; hands with rel=True hang on the torso"""
    s, J = pose, pup.J
    P = {"_off": {k: v[1] for k, v in J.items()}, "root": T(*s.get("pel", (0, 0, 1))) if len(s.get("pel", (0, 0, 0))) == 3 else s["pel"]}
    for k, q in (("pelvis", "pel_r"), ("torso", "torso"), ("neck", "neck"), ("head", "head")):
        P[k] = rot(*s.get(q, (0, 0, 0)))
    W = pup.fk(P)
    ln = lambda j: float(np.linalg.norm(J[j][1]))
    for q, x in (("L", 1), ("R", -1)):
        for side, up, a, b, c, base, pole in (
            ("foot", "leg", "th", "sn", "ft", "pelvis", (x * 0.12, -1, 0.1)),
            ("hand", "arm", "ua", "fa", "ha", "torso", (x * 0.6, 1, -0.5)),
        ):
            jt = (a + q, b + q, c + q)
            if jt[0] not in J:
                continue
            if f"{side}_{q}" in s and f"{up}_{q}" not in s:
                t = np.asarray(s[f"{side}_{q}"], float)
                r = rot(*s.get(f"{side}_{q}r", (0, 0, 0)))
                if side == "hand" and s.get("rel"):
                    t = (W["torso"] @ np.append(t, 1))[:3]
                    r = turn(W["torso"]) @ r
                k = np.asarray(s.get(("knee_" if side == "foot" else "elbow_") + q, pole), float)
                k = turn(W[J[jt[0]][0]])[:3, :3] @ k if s.get("rel") or side == "foot" else k
                limbs(P, W, s, J[jt[0]][0], jt, ln(jt[1]), ln(jt[2]), t, r, k, x)
            else:
                for n, v in zip(jt, s.get(f"{up}_{q}", ((0, 0, 0),) * 3)):
                    P[n] = rot(*v)
    P.pop("_off")
    return P
