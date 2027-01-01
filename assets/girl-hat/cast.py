"""Two people who are not alike: a girl out of the kit, and a scarecrow built by hand. Its head takes the same hat, its sleeves hang in the wind."""

from geo import *
from people import *
from rig import Puppet, rot


def girl():
    return person("girl", **dict(GIRL, top=("dress", (226, 92, 78))))


def straw():
    return hat("straw", r=girl())


def crow():
    c = lambda n, rgb: mat("crow " + n, rgb, ink=tuple(0.42 * v for v in rgb), smooth=True)
    WOOD, SACK, SHIRT, LINING, INK = c("wood", (150, 112, 78)), c("sack", (226, 200, 150)), c("shirt", (92, 124, 158)), c("lining", (64, 86, 116)), mat("crow ink", (74, 50, 44), rim=False)
    r = 0.118  # of its head
    wood = M().join(tube([(0, 0, -0.1), (0.005, 0, 1.3)], 0.022, WOOD)).join(tube([(-0.56, 0, 1.12), (0, 0, 1.14), (0.56, 0, 1.12)], 0.018, WOOD, 1))
    face = M().join(sphere(r, SACK, 2, scale=(1, 0.96, 1.08)), T(0, 0, 0.52 * r)).join(torus(0.45 * r, 0.16 * r, WOOD, 3), T(0, 0, -0.46 * r))

    def draw(P, cls, pid):  # eyes and a stitched smile, by the place on the sack
        x, z = P[:, 0] / r, P[:, 2] / r - 0.52
        smile = (abs(z + 0.36 + 0.10 * np.cos(x * 3)) < 0.030) & (abs(x) < 0.5)
        stitch = (abs((x * 7 + 0.5) % 1 - 0.5) < 0.10) & (abs(z + 0.36 + 0.10 * np.cos(x * 3)) < 0.10) & (abs(x) < 0.5)
        return np.where((P[:, 1] < 0) & (smile | stitch | (np.hypot(abs(x) - 0.36, z - 0.08) < 0.11)), INK, cls), pid

    face.skin = draw
    p = Puppet("crow", {"root": (None, (0, 0, 0)), "head": ("root", (0, 0, 1.30))}, [("wood", "root", wood), ("face", "head", face)], {},
               lambda q, pup: {"root": T(*q["at"], *q.get("turn", (0, 0, 0))), "head": rot(*q.get("head", (0, 0, 0)))})  # fmt: skip
    u, a = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 2 * np.pi, 16, endpoint=False), indexing="ij")
    cloth = lambda Q: sheet(Q, SHIRT, 4, LINING, wrap=True, th=0.006)
    p.hangs = [dict(name="shirt", joint="root", P=np.stack([(0.13 + 0.10 * u) * np.cos(a), -(0.06 + 0.10 * u) * np.sin(a), 1.17 - 0.62 * u], -1), pin=1, wrap=True, stiff=0.10, air=2.2, skin=cloth, hits=[("root", (0, 0, 0.2), (0, 0, 1.2), 0.045)])]  # it does not blow through the pole
    for s, x in (("L", 1), ("R", -1)):  # a sleeve: sewn on at the shoulder, the bar sticks in it, its end flaps
        v, b = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 2 * np.pi, 9, endpoint=False)[:: x], indexing="ij")
        q = np.stack([x * (0.10 + 0.50 * v), (0.055 + 0.02 * v) * np.cos(b), 1.13 + (0.055 + 0.02 * v) * np.sin(b) - 0.05 * v], -1)
        p.hangs.append(dict(name="sleeve" + s, joint="root", P=q, pin=2, wrap=True, stiff=0.06, air=3.4, skin=cloth))
    p.rest = dict(at=(0, 0, 0), turn=(0, 0, 0))
    p.K = dict(r=r, size=1.0)  # what on() and hat() ask for
    return p
