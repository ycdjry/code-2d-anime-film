"""Quiet sounds under somebody's own song, each on its drawing: rain, the bus, steps in puddles, drops on the umbrella and on a shoulder.
  python record.py song.mp3 2.5     first: the song, one bar before its first loud phrase, in place of score.py: that phrase begins as the bus comes in, and the last chord as they are both dry again. Then  python sound.py each"""

import numpy as np
from foley import Bus, SR, T_, at, boom, clank, cloth, drip, grains, lp, mix, noise, plop, pop, rainfall, shape, slide, whoosh

near, road = Bus(), Bus("valley", 0.22)
END = at("c06", 150)


def rain():
    near.bed(0, END, lambda s: rainfall(END, s), -30, 0.5)
    for c, a, b, level in (("c01", 0, 60, -31), ("c03", 0, 90, -24), ("c04", 0, 60, -23), ("c05", 0, 90, -22), ("c06", 0, 150, -32)):  # the nearer the umbrella, the louder it drums
        d = (b - a) / 24
        near.bed(at(c, a), at(c, b), lambda s, d=d: grains(d, 46, 500, 2600, (0.003, 0.014), None, s), level, 0.15)


def engine(d, f0=46, f1=30):
    t = T_(d)
    f = f0 + (f1 - f0) * np.minimum(1, t / 1.3)
    p = 2 * np.pi * np.cumsum(f) / SR
    return np.tanh(np.sin(p) + 0.6 * np.sin(2.02 * p) + 0.35 * np.sin(3.1 * p)) + 0.25 * lp(noise(d, 60, 900), 500)


def bus():
    road.add(at("c01", 36), shape(engine(7.0), (0, 0), (1.0, 0.8), (1.8, 1), (2.8, 0.45), (5.5, 0.35), (7, 0)), -23, -0.9, -0.35)
    near.add(at("c02", 2), whoosh(1.5, 300, 2600, 500, 0.3, 0.8, 3), -25, -0.8, -0.3)  # tyres in the wet
    near.add(at("c02", 23), shape(noise(0.5, 1800, 9000), (0, 0), (0.03, 1), (0.5, 0)), -26, -0.3)  # the brakes let go of their air
    near.add(at("c02", 25), slide(0.5, 2), -23, -0.3)  # the door
    near.add(at("c02", 36), clank(1.6, 0.4, 3), -25, -0.35)


def steps():
    near.add(at("c02", 60), plop(420, 3), -19, -0.15)  # both feet in a puddle, on the beat
    near.add(at("c02", 60), boom(0.25, 130, 70, 0.4), -23, -0.15)
    near.add(at("c03", 30), plop(380, 5), -18, -0.25)  # and once more, for fun
    near.add(at("c03", 30), boom(0.25, 130, 70, 0.4), -22, -0.25)
    near.add(at("c03", 30), shape(noise(0.45, 900, 7000), (0, 0), (0.02, 1), (0.12, 0.5), (0.45, 0)), -25, -0.25)  # the water flies up
    near.add(at("c03", 40), shape(grains(0.6, 90, 900, 4200, (0.002, 0.010), None, 9), (0, 1), (0.6, 0)), -25, -0.25)  # and comes down
    for c, last, first, level, far in (("c03", 90, 0, -24, near), ("c04", 60, 0, -26, near), ("c05", 90, 0, -25, near), ("c06", 150, 0, -26, road)):
        for k, f in enumerate(range(first, last, 15)):
            fade = -0.8 * k if c == "c06" else 0
            far.add(at(c, f), plop(300 + 40 * (k % 2), 10 + k), level + fade, -0.15 + 0.3 * (k % 2))


def shoulder():
    for c, k, level in (("c03", 45, -32), ("c03", 60, -31), ("c03", 75, -30), *(("c04", k, -27) for k in range(0, 60, 15)), ("c05", 0, -29), ("c05", 15, -29)):
        near.add(at(c, k), pop(300, 130, 0.07), level, 0.35)  # a heavy drop on wool on every beat
    near.add(at("c05", 17), cloth(0.5, 9, 4, 0.6), -24, 0.0)  # he pushes, and the water runs off the other side
    near.add(at("c05", 32), shape(grains(0.5, 130, 900, 4200, (0.002, 0.010), None, 5), (0, 1), (0.5, 0)), -24, -0.4)
    near.add(at("c06", 24), cloth(0.6, 7, 3, 0.5), -28, -0.1)  # his arm on the wool
    near.add(at("c06", 76), cloth(0.6, 5, 2, 0.5), -31, 0.0)  # it leans over to him again
    near.add(at("c06", 103), cloth(0.5, 9, 4, 0.6), -26, 0.0)  # and is pushed back: the same two sounds as before
    near.add(at("c06", 113), shape(grains(0.5, 130, 900, 4200, (0.002, 0.010), None, 5), (0, 1), (0.5, 0)), -26, -0.3)
    for c, f in (("c03", 67), ("c03", 82), ("c05", 62), ("c05", 77)):
        near.add(at(c, f), drip(1300 + 9 * f), -27, -0.3)


rain()
bus()
steps()
shoulder()
if __name__ == "__main__":
    mix([near, road])
