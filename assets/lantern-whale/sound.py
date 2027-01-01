"""The sounds, placed to the picture, and the mix.  python score.py && python sound.py

The whale is paper, bamboo and one flame: it rustles, creaks and flutters where another whale would splash. Only its voice is a whale's, tuned to the key of the music (D)."""

import math
from foley import (
    voice,
    paper,
    Bus,
    at,
    bell,
    clank,
    crackle,
    creak,
    grains,
    mix,
    shape,
    whoosh,
    wind,
)

near, room, far = Bus(), Bus("wood", 0.30), Bus("valley", 0.55)
BEAT = 2.0  # seconds a tail beat takes; its stroke down is loudest when sin(phase - 2.3) falls through zero
down = lambda ph0, a, b: [t for t in (((2.3 + math.pi - ph0) / (2 * math.pi) + k) * BEAT for k in range(-1, 6)) if a <= t <= b]


def stroke(bus, t, level, pan=0.0, size=1.0, seed=0):
    """one beat of the tail"""
    bus.add(t - 0.75, whoosh(1.7, 70, 420 / size, 70, 0.45, 0.8, seed), level, pan)
    near.add(t - 0.35, paper(0.9, seed), level - 9, pan)


def over_the_town():
    near.bed(0, 4.8, lambda s: wind(4.8, 230, s), -29, 1.0)
    far.add(0.30, bell(293.7, 5.0), -25, 0.5)  # somewhere down there a bell
    far.add(0.85, voice(3.4, ((0, 110), (0.7, 146.8), (1.7, 220), (2.4, 220), (3.4, 185)), 1), -22, -0.6, 0.0)
    for i, q in enumerate(down(0.0, 0.8, 4.4)):
        stroke(far, q, -27, -0.5 + 0.3 * i, 1.2, i)
        room.add(q + 0.25, creak(0.5, 6, 15, 2.6, i + 3, 0.035), -32, -0.3 + 0.3 * i)
    for k, q in enumerate((2.1, 3.2, 4.0)):
        room.add(q, bell(2349, 1.4), -33, -0.2 + 0.2 * k)


def beside_us():
    t = at("c02")
    near.bed(t - 0.1, t + 3.1, lambda s: wind(3.3, 420, s), -24, 0.35)
    near.bed(t, t + 3.0, lambda s: crackle(3.0, 10, s), -32, 0.3)
    for i, q in enumerate(down(2.4, 0.0, 3.0)):
        stroke(room, t + q, -19, -0.35, 0.8, 20 + i)
    near.add(t + 0.15, paper(1.1, 31, 120), -29, -0.1)
    near.add(t + 1.35, paper(1.0, 32, 120), -28, 0.1)
    for f, p in ((10, 2.3), (34, 2.5), (57, 2.2)):
        room.add(at("c02", f), creak(0.55, 7, 20, p, f, 0.035), -26, 0.35)
    for k, f in enumerate((14, 38, 62)):
        room.add(at("c02", f), bell(2349, 1.4), -28, 0.6)
    room.add(at("c02", 31), voice(1.0, ((0, 185), (0.45, 293.7), (1.0, 277.2)), 5, 0.8), -21, 0.15)  # oh? down there


def at_the_window():
    t, hang = at("c03"), at("c03", 72)
    near.bed(t - 0.1, at("c04", 6), lambda s: wind(6.4, 170, s), -28, 0.6)
    near.bed(t + 0.3, t + 6.0, lambda s: crackle(5.8, 7, s), -33, 0.8)
    near.add(t + 0.0, whoosh(2.4, 60, 300, 50, 0.35, 0.8, 41), -20, -0.8, -0.3)  # so large a thing comes to rest beside us
    near.add(t + 0.3, paper(1.5, 42, 90), -30, -0.5)
    for f, p, level in ((30, 2.0, -32), (50, 2.2, -31), (62, 2.5, -30)):
        room.add(at("c03", f), creak(0.7, 5, 14, p, f, 0.04), level, 0.0)  # the pole reaches out
    near.add(hang, clank(4.6, 0.30, 3), -17, 0.12)
    room.add(hang + 0.01, bell(1174.7, 2.6), -23, 0.12)
    room.add(hang + 0.02, bell(2349.3, 2.4), -27, 0.15)
    room.add(at("c03", 80), creak(0.5, 10, 22, 2.7, 80, 0.03), -29, -0.05)  # it lets go
    for f, level in ((92, -30), (104, -32), (116, -34), (129, -36)):  # the lamp swings on its hook
        room.add(at("c03", f), creak(0.22, 12, 20, 4.0, f, 0.03), level, 0.14)
        room.add(at("c03", f + 4), bell(2349.3, 1.4), level + 1, 0.16)
    room.add(at("c03", 104), voice(1.9, ((0, 123.5), (0.6, 146.8), (1.2, 146.8), (1.9, 110)), 6, 0.55), -20, -0.45)  # content


def away():
    t = at("c04")
    near.bed(t - 0.3, t + 4.5, lambda s: wind(4.9, 210, s), -26, 0.7)
    near.add(t - 0.25, whoosh(2.1, 60, 340, 70, 0.55, 0.8, 71), -21, 0.5, -0.2)  # close by the lamp it turns
    for i, q in enumerate(down(2.7, 0.0, 4.2)):
        stroke(room if i == 0 else far, t + q, -21 - 4 * i, 0.05 - 0.3 * i, 1.0 + 0.3 * i, 50 + i)
    for f, level in ((23, -26), (35, -28), (47, -30), (59, -32), (71, -34), (84, -36)):  # its draught makes the lamp swing
        room.add(at("c04", f), creak(0.20, 12, 20, 4.0, f, 0.03), level, 0.45)
        room.add(at("c04", f + 4), bell(2349.3, 1.4), level + 1, 0.5)
    far.add(at("c04", SPOUT), whoosh(1.0, 260, 1700, 220, 0.22, 0.8, 61), -21, -0.2)  # it blows, and sparks come instead of water
    far.add(at("c04", SPOUT), grains(1.2, 80, 2200, 8000, (0.001, 0.005), ((0, 1), (1.2, 0)), 62), -24, -0.2)
    room.add(at("c04", LIT) - 0.02, whoosh(0.34, 160, 900, 240, 0.18, 0.8, 81), -22, 0.55)  # behind the glass a wick catches
    room.add(at("c04", LIT) + 0.05, shape(crackle(0.7, 26, 82), (0, 0), (0.06, 1), (0.7, 0)), -25, 0.55)
    far.add(at("c04", SPOUT + 14), voice(2.3, ((0, 146.8), (0.8, 220), (1.3, 293.7), (2.3, 220)), 7, 0.8), -16, -0.25, -0.35)


SPOUT = 40  # the frame of c04 in which the sparks go up
LIT = 72  # and the one in which the window lights up
over_the_town()
beside_us()
at_the_window()
away()
if __name__ == "__main__":
    mix(
        [near, room, far],
        music=dict(box=1.30, pluck=1.05, strings=1.10, wind=0.95),
        duck=((0, 1), (15.6, 1), (15.9, 0.8), (17.6, 0.8), (18, 1)),
    )
