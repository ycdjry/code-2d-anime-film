"""Granny, her grandson, the umbrella, the country bus and the stop. People come out of the kit; the rest is built here."""

from geo import *
from label import label, wet
from people import *
from rig import Puppet, prop

c = lambda n, rgb, **k: mat(n, rgb, ink=tuple(0.42 * v for v in rgb), smooth=True, **k)


LILAC = (198, 174, 204)


def granny():
    p = person("granny", **dict(GRANNY, size=1.50, top=("sweater", LILAC), legs=("trousers", (78, 84, 108)), shoes=(70, 62, 66), hair=("bun", (206, 206, 212))))
    return wet(p, "top", lambda q: np.linalg.norm((q[:, :3] - (-0.110, 0, 0.785)) * (1, 0.6, 0.55), axis=1), far=0.15)  # the rain finds her right shoulder and runs down the arm


def boy():
    p = person("boy", **dict(BOY, size=1.14, heads=4.7, top=("shirt", (250, 246, 234)), legs=("shorts", (66, 96, 146)), shoes=(112, 128, 150)))
    BAG, FLAP, STRAP = c("bag", (244, 190, 72)), c("bag flap", (222, 156, 54)), c("bag strap", (206, 138, 48))
    b = M().join(rbox(0.205, 0.100, 0.265, 0.040, BAG, 0), T(0, 0.118, 0.008)).join(rbox(0.155, 0.040, 0.095, 0.018, BAG, 2), T(0, 0.172, -0.055))
    b.join(rbox(0.212, 0.108, 0.085, 0.034, FLAP, 3), T(0, 0.120, 0.106))  # higher than his shoulders: from the front too one sees that he has it
    for x in (1, -1):
        way = spline([(0.058, 0.085, 0.090), (0.064, 0.040, 0.118), (0.066, -0.020, 0.108), (0.066, -0.066, 0.050), (0.070, -0.070, -0.010), (0.088, -0.030, -0.070), (0.084, 0.070, -0.098)], 6)
        b.join(tube(way * [x, 1, 1], 0.011, STRAP, 5, 8))
    p.live["bag"] = lambda W, pose: M().join(b, W["chest"])
    return p


SPAN, SHAFT = 0.62, 0.84  # of the umbrella: half its width, and from the hand to the crown


def umbrella():
    """its origin is the place where it is held, its shaft is +Z"""
    RED, DEEP, IN, STEEL, WOOD = c("canopy", (222, 86, 62)), c("canopy b", (206, 70, 52)), c("canopy inside", (164, 64, 58), kind="inside"), c("steel", (122, 122, 130)), c("handle", (132, 86, 58))
    n, k = 8, 9
    a = -np.linspace(0, 2 * np.pi, n * k, endpoint=False)
    u = np.linspace(0.02, 1, 12)[:, None]
    s = np.sin(a * n / 2) ** 2  # 0 on a rib, 1 between two
    rad = SPAN * u * (1 - 0.085 * u**3 * s)
    G = np.stack([rad * np.cos(a), rad * np.sin(a), SHAFT - 0.27 * u**2.1 + 0.030 * u**3 * s], -1)
    top = sheet(G, RED, 0, IN, True, th=0.012, per=1)

    def gores(P, cls, pid):
        g = np.floor((np.arctan2(P[:, 1], P[:, 0]) / (2 * np.pi) * n) % n)
        return np.where((cls == RED) & (g % 2 == 1), DEEP, cls), pid + g * (cls != IN)

    top.skin = gores
    m = M().join(tube([(0, 0, -0.10), (0, 0, SHAFT + 0.005)], 0.0085, STEEL, 20, 8)).join(tube([(0, 0, SHAFT - 0.01), (0, 0, SHAFT + 0.075)], [0.016, 0.006], STEEL, 21, 8))
    m.join(tube([(0, 0, 0.06), (0, 0, -0.10)] + [(0.044 - 0.044 * math.cos(q), 0, -0.166 - 0.046 * math.sin(q)) for q in np.linspace(0, np.pi, 13)] + [(0.088, 0, -0.15)], 0.0145, WOOD, 22, 10))
    for i in range(n):
        t = 2 * np.pi * i / n
        rib = [(SPAN * v * math.cos(t) * 0.995, SPAN * v * math.sin(t) * 0.995, SHAFT - 0.27 * v**2.1 - 0.012) for v in np.linspace(0.05, 1, 7)]
        m.join(tube(rib, 0.0035, STEEL, 23, 5)).join(tube([(0, 0, SHAFT - 0.30), rib[3]], 0.003, STEEL, 24, 5))
        m.join(sphere(0.009, STEEL, 25, 6, 8), T(SPAN * math.cos(t), SPAN * math.sin(t), SHAFT - 0.275))
    p = prop("umbrella", ("canopy", top), ("shaft", m))
    p.noshade = ("shaft",)
    p.tips = [np.array([SPAN * math.cos(t), SPAN * math.sin(t), SHAFT - 0.285]) for t in 2 * np.pi * np.arange(n) / n]  # where the rain runs off
    p.poses = [dict(turn=(0, 24, 0)), dict(turn=(-30, 0, 0)), dict(turn=(50, 0, 0))]
    return p


def post():
    """the stop: a pole, a board with the name of the place, a stone foot"""
    IRON_, WHITE, BLUE, STONE = c("post", (106, 116, 124)), c("board", (240, 238, 226)), c("board blue", (58, 104, 148)), c("stone", (150, 150, 144))
    m = M().join(rbox(0.34, 0.30, 0.13, 0.04, STONE, 0), T(0, 0, 0.055)).join(tube([(0, 0, 0.1), (0, 0, 2.28)], 0.028, IRON_, 1, 12))
    b = M().join(plate([(-0.46, -0.20), (0.46, -0.20), (0.46, 0.20), (-0.46, 0.20)], 0.035, WHITE, 2), T(0, -0.045, 1.98))
    b.skin = lambda P, cls, pid: (np.where((abs(P[:, 2] - 1.98) > 0.165) | (abs(P[:, 0]) > 0.43), BLUE, cls), pid)
    label(b, "青石桥", at=(0, -0.0625, 1.98), wide=0.74, col=(36, 50, 74), font="LXGW WenKai:bold", deep=0.03)
    return prop("post", ("pole", m), ("board", b))


DOOR = (-2.38, -1.56)  # of the bus, from its middle, front edge and back edge
SILL = 0.40  # how high its floor is at the door
RAIL_ = (-0.69, DOOR[1] - 0.24)  # where its rail stands, out of the way of the leaves


def bus():
    """an old country minibus, its nose towards -Y. Its door, on its right, folds inwards in two leaves: pose["door"] 0..1. pose["roll"]: how far the wheels have gone, pose["nod"]: degrees"""
    CREAM, TEAL, BAND, GLASS, SHINE, DIM, RUB, TYRE, HUB, LAMP, TAIL = (
        c("bus cream", (238, 228, 202)), c("bus teal", (82, 134, 128)), c("bus band", (212, 110, 74)), c("bus glass", (120, 146, 160)), c("bus shine", (176, 198, 204)), c("bus dim", (84, 80, 88), kind="inside"),
        c("bus rubber", (70, 72, 80)), c("bus tyre", (62, 62, 70)), c("bus hub", (176, 178, 180)), c("bus lamp", (255, 236, 180), kind="glow"), c("bus tail", (206, 70, 56)))  # fmt: skip
    WALL, FAR, SEAT, RAIL, SOMEBODY = c("bus wall", (150, 142, 140), kind="inside"), c("bus far pane", (212, 228, 230), kind="inside"), c("bus seat", (104, 124, 132), kind="inside"), c("bus rail", (232, 178, 66)), c("bus people", (96, 116, 130))
    L, B = 2.8, 1.05
    prism = lambda P, z0, z1, pid: M().join(plate(P, z1 - z0, CREAM, pid, bev=0.02), T(0, 0, (z0 + z1) / 2, rx=-90))
    arc = lambda cx, cy, r, a0, a1: [(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.radians(np.linspace(a0, a1, 7))]
    far = arc(B - 0.3, L - 0.3, 0.3, 0, 90)
    low = arc(B - 0.3, -L + 0.3, 0.3, -90, 0) + far + arc(-B + 0.25, L - 0.25, 0.25, 90, 180) + [(-B, DOOR[1]), (-B + 0.75, DOOR[1]), (-B + 0.75, DOOR[0]), (-B, DOOR[0])] + arc(-B + 0.3, -L + 0.3, 0.3, 180, 270)
    full = arc(B - 0.3, -L + 0.3, 0.3, -90, 0) + far + arc(-B + 0.25, L - 0.25, 0.25, 90, 180) + arc(-B + 0.3, -L + 0.3, 0.3, 180, 270)
    WHEELS = (-1.02, 1.75)
    m = M().join(prism(low, SILL - 0.08, 2.16, 0)).join(prism(full, 2.16, 2.50, 0)).join(rbox(2 * B - 0.06, 2 * L - 0.10, 0.26, 0.12, CREAM, 1, wob=0), T(0, 0, 2.52))
    m.join(rbox(0.76, DOOR[1] - DOOR[0], 0.05, 0.01, RUB, 9, wob=0), T(-B + 0.39, sum(DOOR) / 2, SILL - 0.03)).join(rbox(0.26, 0.70, 0.05, 0.02, RUB, 8, wob=0), T(-B - 0.05, sum(DOOR) / 2, 0.22))  # the floor, and a step that hangs under it
    [m.join(rbox(0.10, 0.05, 0.16, 0.01, RUB, 8, wob=0), T(-B + 0.02, sum(DOOR) / 2 + y, 0.29)) for y in (-0.26, 0.26)]
    m.join(tube([(RAIL_[0], RAIL_[1], SILL), (RAIL_[0], RAIL_[1], 2.14)], 0.018, RAIL, 7, 10))
    wins = [(-1.42, -0.46), (-0.34, 0.62), (0.74, 1.66), (1.78, 2.56)]

    def paint(P, cls, pid):
        x, y, z = P.T
        side, front = x < -B + 0.02, (y < -L + 0.16) & (abs(x) < B - 0.05)
        hole = (x > -B + 0.03) & (x < -B + 0.77) & (y > DOOR[0] - 0.02) & (y < DOOR[1] + 0.02) & (z < 2.17) & (z > 0.3) & (abs(y) < L - 0.3)
        col, q = np.select([z < SILL + 0.02, z < 0.98, z < 1.06], [RUB, TEAL, BAND], CREAM), pid * 1.0
        for i, (a, b) in enumerate(wins):
            slant = (y * 0.8 + z + 0.3 * i) % 0.9  # two bright stripes across every pane
            f = side & (y > a) & (y < b) & (z > 1.24) & (z < 2.0)
            e, tall = y - (a + b) / 2 - 0.12 * (-1) ** i, 1.56 + 0.05 * (i % 2)  # somebody sits at every window
            who = (np.hypot(e, (z - tall) * 0.85) < 0.105) | (np.hypot(e / 0.23, (z - 1.26) / 0.24) < 1)
            col, q = np.where(f, np.where((slant < 0.16) | (slant > 0.80), SHINE, np.where(who & (i != 2), SOMEBODY, GLASS)), col), np.where(f, 30 + i, q)
        driver = (np.hypot(x - 0.30, (z - 1.62) * 0.85) < 0.12) | (np.hypot((x - 0.30) / 0.26, (z - 1.16) / 0.32) < 1)
        for f, k, i in ((front & (z > 1.16) & (z < 2.10), np.where(driver, SOMEBODY, GLASS), 40), *((side & (np.hypot(y - w, z - 0.42) < 0.54), DIM, 41) for w in WHEELS), (hole, DIM, 42)):
            col, q = np.where(f, k, col), np.where(f, i, q)
        back = hole & (x > -B + 0.70)  # through the open door: the wall on the other side, its window, a seat
        pane, seat = (z > 1.22) & (z < 1.98) & (abs(y - sum(DOOR) / 2) < 0.34), (z < 1.10) & (y > sum(DOOR) / 2 - 0.02) & (y < DOOR[1] - 0.06)
        col, q = np.where(back, np.select([pane, seat], [FAR, SEAT], WALL), col), np.where(back, np.select([pane, seat], [43, 44], 45), q)
        return np.where(cls == CREAM, col, cls), np.where(cls == CREAM, q, pid)

    m.skin = paint
    m.join(rbox(0.30, 0.16, 0.20, 0.06, LAMP, 11, wob=0), T(-B + 0.30, -L + 0.03, 0.74)).join(rbox(0.30, 0.16, 0.20, 0.06, LAMP, 12, wob=0), T(B - 0.30, -L + 0.03, 0.74))
    m.join(rbox(0.07, 0.16, 0.22, 0.03, TAIL, 13, wob=0), T(-B + 0.07, L - 0.12, 0.80))
    m.join(rbox(2 * B + 0.04, 0.16, 0.20, 0.05, RUB, 14, wob=0), T(0, -L, 0.45))
    m.join(tube([(-B + 0.1, -L + 0.12, 2.16), (-B - 0.16, -L - 0.14, 2.10), (-B - 0.18, -L - 0.16, 1.92)], 0.014, RUB, 15, 8)).join(rbox(0.06, 0.13, 0.30, 0.03, RUB, 16, wob=0), T(-B - 0.18, -L - 0.16, 1.80))
    half = (DOOR[1] - DOOR[0]) / 2

    def leaf(x):
        """half of the door, from its hinge along x"""
        d, lo, hi = M(), 1.14, 2.04
        part = lambda a, b, z0, z1, col, pid, th=0.04, lean=0.0: d.join(plate([(x * y + lean * (z > z0), z) for y, z in ((a, z0), (b, z0), (b, z1), (a, z1))][::x], th, col, pid, bev=0.0), T(rz=90))
        [part(*q, CREAM, 50) for q in ((0, half, SILL - 0.06, lo), (0, half, hi, 2.18), (0, 0.06, lo, hi), (half - 0.03, half, lo, hi))]
        part(0.11, 0.16, 1.66, hi - 0.04, SHINE, 51, 0.006, 0.05)  # no glass, only the light on it: one sees who stands behind

        def skin(P, cls, pid):
            z = P[:, 2]
            return np.where(cls == SHINE, cls, np.where(z < 0.98, TEAL, np.where(z < 1.06, BAND, CREAM))), pid

        d.skin = skin
        return d

    wheel = M().join(lathe([(0.001, -0.10), (0.20, -0.10), (0.25, -0.115), (0.40, -0.11), (0.42, -0.07), (0.42, 0.10), (0.001, 0.10)], 40, TYRE, smooth=False))

    def hub(P, cls, pid):
        r, a = np.hypot(P[:, 0], P[:, 1]), np.arctan2(P[:, 1], P[:, 0])
        return np.where((r < 0.24) & ~((abs(r - 0.15) < 0.03) & (np.cos(a * 6) > 0.5)), HUB, TYRE), np.where(r < 0.24, 3, pid)

    wheel.skin = hub
    J = {"root": (None, (0, 0, 0)), "body": ("root", (0, 0, 0)), **{f"d{i}": ("body", (-B - 0.02, y, 0)) for i, y in enumerate(DOOR)}, **{f"w{i}": ("root", (-B + 0.06, w, 0.42)) for i, w in enumerate(WHEELS)}}

    def solve(q, pup):
        u = float(q.get("door", 0.0))
        r = math.degrees(q.get("roll", 0.0) / 0.42)
        return {
            "root": T(*q.get("at", (0, 0, 0)), *q.get("turn", (0, 0, 0))),
            "body": T(0, 0, q.get("sink", 0.0), rx=q.get("nod", 0.0)),
            "d0": T(rz=-84 * u),
            "d1": T(rz=84 * u),
            **{f"w{i}": T(rx=r) @ T(ry=90) for i in (0, 1)},
        }

    p = Puppet("bus", J, [("body", "body", m), ("d0", "d0", leaf(1)), ("d1", "d1", leaf(-1)), ("w0", "w0", wheel), ("w1", "w1", wheel)], {}, solve)
    p.rest = dict(at=(0, 0, 0), turn=(0, 0, 0))
    p.poses = [dict(door=1.0), dict(door=0.5)]
    return p
