"""The music: a lullaby in D, twelve bars of three beats, 18 seconds.  python score.py, then python sound.py

A beat is half a second, so every cut begins on a bar. A music box carries the tune alone; the strings only come in when the whale is beside us (c02),
hold their breath while the lamp hangs in the air, and open on the bar where the cord touches the hook (c03, frame 72). They take the tune over when it leaves."""

from midi import Part, play
from foley import at

B = 0.5
box = Part("box", "musicbox", 0.12, 104)
cel = Part("box", "celesta", -0.15, 84)
hrp = Part("pluck", "harp", -0.35, 96)
glk = Part("pluck", "glockenspiel", 0.4, 54)
v1 = Part("strings", "slowstrings", -0.4, 96, bank=20)
v2 = Part("strings", "slowstrings", -0.15, 84, bank=25)
va = Part("strings", "slowstrings", 0.2, 88, bank=30)
vc = Part("strings", "slowstrings", 0.4, 96, bank=40)
cb = Part("strings", "slowstrings", 0.1, 84, bank=50)
flu = Part("wind", "flute", -0.1, 84)
aah = Part("wind", "choir", 0.0, 58)


def arp(t, notes, v=50, step=0.5):
    """harp in quavers, the first note a little stronger"""
    for i, q in enumerate(notes.split()):
        hrp.n(t + i * step * B, 1.6, q, v + (8 if i == 0 else 0), 0.006)


def night():  # c01: 3 bars. D, B minor, G
    t = at("c01", 0)
    vc.n(t + 0.1, 9 * B, "D2 A2", 46)
    vc.ex((t, 0.0), (t + 1.2, 0.42), (t + 3.4, 0.55), (t + 4.5, 0.50))
    box.line(t, B, "-:1 F#5:.5 A5:1.5 B5:1.5 A5:.5 F#5:1 D5:1 E5:1 F#5:1", 60)
    arp(t + 3 * B, "B2 F#3 B3 D4 F#4 D4", 44)
    arp(t + 6 * B, "G2 D3 G3 B3 D4 B3", 48)
    cel.n(t + 2 * B, 1.4, "D6", 34).n(t + 5 * B, 1.4, "F#6", 34)
    aah.n(t + 3 * B, 6 * B, "D4 F#4", 44)
    aah.ex((t + 1.5, 0.0), (t + 3.2, 0.55), (t + 4.5, 0.45))


def beside():  # c02: 2 bars. E minor 7, A
    t = at("c02", 0)
    box.line(t, B, "G5:1.5 F#5:.5 E5:1 A5:2", 66)
    cel.line(t, B, "B5:1.5 A5:.5 G5:1 C#6:2", 40)
    arp(t, "E2 B2 E3 G3 B3 D4", 58)
    arp(t + 3 * B, "A2 E3 A3 D4 E4 C#4", 58)
    v1.n(t, 3 * B, "B4", 74).n(t + 3 * B, 3 * B, "E5", 78)
    v2.n(t, 3 * B, "G4", 68).n(t + 3 * B, 1.5 * B, "D4", 68).n(t + 4.5 * B, 1.5 * B, "C#4", 66)
    va.n(t, 3 * B, "D4", 68).n(t + 3 * B, 3 * B, "A3", 68)
    vc.n(t, 3 * B, "E2 B2", 72).n(t + 3 * B, 3 * B, "A2 E3", 72)
    cb.n(t, 3 * B, "E2", 60).n(t + 3 * B, 3 * B, "A1", 60)
    for p in (v1, v2, va, cb):
        p.ex((t, 0.28), (t + 1.3, 0.80), (t + 2.2, 0.82), (t + 3.0, 0.34))
    vc.ex((t, 0.50), (t + 1.3, 0.82), (t + 2.2, 0.80), (t + 3.0, 0.34))


def window():  # c03: 4 bars. B minor 9 held thin, E minor to A, then D opens, G
    t, hang = at("c03", 0), at("c03", 72)
    box.line(t, B, "F#5:2 -:.5 E5:.5 D5:1 C#5:1.2", 50)
    v1.n(t, 3 * B, "F#5", 40).n(t + 3 * B, 3 * B, "E5", 40)
    va.n(t, 3 * B, "B3 D4", 40).n(t + 3 * B, 3 * B, "G3 B3", 40)
    for p in (v1, va):
        p.ex(
            (t, 0.30),
            (t + 0.8, 0.26),
            (t + 2.2, 0.30),
            (hang - 0.45, 0.10),
            (hang - 0.05, 0.10),
            (hang + 0.9, 0.80),
            (hang + 2.2, 0.72),
            (at("c04", 0), 0.62),
        )
    glk.n(hang, 2.4, "A6 D7", 58, 0.002)
    box.n(hang, 1.8, "D5 A5 D6", 70, 0.002)
    cel.n(hang + 0.03, 1.8, "F#6", 54, 0.002)
    hrp.roll(hang, 2.4, "D2 A2 D3 F#3 A3 D4 F#4 A4", 60, 0.045)
    v1.n(hang, 3 * B, "A4", 66).n(hang + 3 * B, 3 * B, "B4", 68)
    va.n(hang, 3 * B, "F#3 D4", 62).n(hang + 3 * B, 3 * B, "G3 D4", 62)
    vc.n(hang, 3 * B, "D2 A2", 70).n(hang + 3 * B, 3 * B, "G2 D3", 70)
    vc.ex((t, 0.34), (hang - 0.4, 0.05), (hang, 0.20), (hang + 0.9, 0.78), (at("c04", 0), 0.72))
    box.line(hang + 3 * B, B, "B5:1 A5:.5 G5:.5 F#5:1", 58)
    arp(hang + 3 * B, "G2 D3 G3 B3 D4 G4", 50)


def home():  # c04: 3 bars. D over F sharp, G to A, D
    t = at("c04", 0)
    v1.line(t, B, "A5:1.5 B5:.5 A5:1 G5:1 F#5:.5 E5:1.5 D5:3", 84)
    flu.line(t, B, "D6:1.5 D6:.5 D6:1 B5:1 A5:.5 G5:1.5 F#5:3", 58)
    v2.n(t, 3 * B, "D5 F#4", 72).n(t + 3 * B, 1.5 * B, "D5 B4", 72).n(t + 4.5 * B, 1.5 * B, "C#5 G4", 70).n(t + 6 * B, 3 * B, "A4 F#4", 66)
    va.n(t, 3 * B, "A3 D4", 72).n(t + 3 * B, 1.5 * B, "G3 D4", 72).n(t + 4.5 * B, 1.5 * B, "E3 C#4", 70).n(t + 6 * B, 3 * B, "D3 A3", 66)
    vc.n(t, 3 * B, "F#2 D3", 80).n(t + 3 * B, 1.5 * B, "G2 D3", 80).n(t + 4.5 * B, 1.5 * B, "A2 E3", 78).n(t + 6 * B, 3 * B, "D2 A2", 74)
    cb.n(t, 3 * B, "F#1", 66).n(t + 3 * B, 1.5 * B, "G1", 66).n(t + 4.5 * B, 1.5 * B, "A1", 66).n(t + 6 * B, 3 * B, "D2", 60)
    for p in (v1, v2, va, vc, cb, flu):
        p.ex((t, 0.62), (t + 0.8, 0.92), (t + 2.2, 0.90), (t + 3.1, 0.66), (t + 3.9, 0.40), (t + 4.45, 0.02))
    arp(t, "F#2 D3 A3 D4 F#4 A4", 64)
    arp(t + 3 * B, "G2 D3 B3 A2 E3 C#4", 62)
    hrp.roll(t + 6 * B, 1.5, "D2 A2 D3 F#3 A3 D4 F#4 A4 D5", 66, 0.05)
    box.line(t + 6 * B, B, "D5:.5 F#5:.5 A5:1 D6:1", 64)
    cel.n(t + 6 * B, 1.5, "F#5 A5 D6", 62, 0.002).n(t + 6 * B, 1.5, "F#6", 50)  # frame 72: the window lights up
    glk.n(t + 6 * B, 1.5, "A6", 46, 0.002).n(t + 8 * B, 1.0, "D7", 34)
    aah.n(t, 6 * B, "A4 D5", 40).n(t + 6 * B, 3 * B, "F#4 A4", 36)
    aah.ex((t, 0.1), (t + 1.2, 0.60), (t + 3.2, 0.42), (t + 4.45, 0.0))


night()
beside()
window()
home()
if __name__ == "__main__":
    play()
