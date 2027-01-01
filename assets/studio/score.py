"""The music of the sample: a small waltz for a snail, 10.5 s.  python score.py, then python sound.py

The beat is chosen so that three bars fill the first cut exactly; the gust stops the waltz, the flying sheet gives it back to the strings."""

from midi import Part, play
from foley import at

B = 4 / 9  # one beat: c01 lasts 4 s = 9 beats
piz = Part("pluck", "pizzicato", -0.1, 104)
bas = Part("pluck", "bass", 0.1, 92)
hrp = Part("pluck", "harp", -0.4, 100)
glk = Part("pluck", "glockenspiel", 0.4, 60)
cla = Part("wind", "clarinet", 0.15, 104)
flu = Part("wind", "flute", -0.2, 92)
acc = Part("wind", "accordion", 0.35, 62)
v1 = Part("strings", "slowstrings", -0.4, 100, bank=20)
va = Part("strings", "slowstrings", 0.2, 92, bank=30)
vc = Part("strings", "slowstrings", 0.4, 96, bank=40)
trm = Part("strings", "tremolo", -0.2, 96, bank=25)


def oom(t, root, chord, v=66):
    bas.n(t, 0.30, root, v + 6)
    piz.n(t, 0.3, root.replace("1", "2"), v)
    [piz.n(t + k * B, 0.22, chord, v - 12) for k in (1, 2)]


def climb():
    t = at("c01", 0)
    for k, (r, c) in enumerate((("G1", "B3 D4"), ("E1", "G3 B3"), ("A1", "C4 E4"))):
        oom(t + 3 * k * B, r, c)
    cla.line(t, B, "D5:1.5 E5:.5 D5:1 B4:1 G4:1 B4:1 C5:1 E5:.5 D5:.5 A4:.8", 78, 0.92)
    cla.ex((t, 0.62), (t + 2.6, 0.86), (t + 4, 0.70))
    acc.n(t, 3 * B, "G3 D4", 40).n(t + 3 * B, 3 * B, "G3 E4", 40).n(t + 6 * B, 3 * B, "A3 E4", 42)
    glk.n(t + 5 * B, 1, "D6", 44).n(t + 8 * B, 1, "E6", 46)


def gust():
    t = at("c02", 0)
    hit = at("c02", 24)  # the eyes go in
    trm.n(t, 2.45, "D4 A4 C5", 74)
    trm.ex((t, 0.15), (hit - 0.05, 0.85), (hit + 0.12, 0.34), (at("c03", 0) - 0.05, 0.95))
    vc.n(t + 0.1, 2.35, "D2 A2", 66)
    vc.ex((t, 0.1), (hit, 0.7), (hit + 0.3, 0.4), (at("c03", 0), 0.9))
    piz.n(hit, 0.2, "D4 C5 F#5", 92, 0.002)
    glk.n(hit + 0.02, 0.8, "A5", 60, 0.002)
    for i, q in enumerate("D4 E4 F#4 A4 B4 C5 D5 E5 F#5 A5 B5 C6 D6 E6 F#6".split()):
        hrp.n(at("c03", 0) - 0.70 + i * 0.047, 1.4, q, 52 + i * 3, 0.003)


def sky():
    t = at("c03", 0)
    v1.line(t, B, "G5:2 F#5:1 E5:1 D5:2 B4:3.6", 92)
    flu.line(t, B, "G6:2 F#6:1 E6:1 D6:2 -:1 B5:.5 D6:.5 G6:1.8", 72)
    va.n(t, 3 * B, "B3 E4", 78).n(t + 3 * B, 3 * B, "A3 C4", 74).n(t + 6 * B, 3.2 * B, "B3 D4", 66)
    vc.n(t, 3 * B, "E2 B2", 82).n(t + 3 * B, 3 * B, "D2 A2", 78).n(t + 6 * B, 3.2 * B, "G2 D3", 70)
    for p in (v1, va, vc, flu):
        p.ex((t, 0.95), (t + 5 * B, 0.80), (t + 7 * B, 0.62), (t + 9 * B, 0.05))
    for k, c in enumerate(("E2 B2 E3 G3 B3 E4", "D2 A2 C3 F#3 A3 D4", "G2 D3 G3 B3 D4 G4")):
        [hrp.n(t + (3 * k + i / 2) * B, 1.2, q, 62 - k * 6, 0.004) for i, q in enumerate(c.split())]
    glk.n(t + 7.5 * B, 1.4, "D7", 36)
    piz.n(t + 8.0 * B, 0.3, "G2 D4 B4", 58)


climb()
gust()
sky()
if __name__ == "__main__":
    play()
