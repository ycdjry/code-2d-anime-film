"""Notes -> MIDI -> FluidSynth -> one wav per stem. The tools are here, the piece is in score.py, the mix in sound.py.

  p = Part("wind", "clarinet", pan=-.2, vol=90)       stem, instrument (a name from GM or its number), place, volume
  p.n(2.0, 1.5, "D4 F#4 A4", 60)                      one note or a chord: start and length in seconds, velocity
  p.line(2.0, .5, "B4:1 D5:1.5 -:.5 F#5:2", 70)       a melody in beats of .5 s, "-" rests, "+" joins a chord
  p.roll(2.0, 3, "D2 A2 F#3", 50)                     a broken chord;  p.ex((0, .2), (3, .8)) swells;  p.ped((0, 3.9)) pedal
Everything is in film seconds: take them from foley.at(cut, frame), then the music hits the picture."""

import glob, os, struct, subprocess
import numpy as np
from comp import R

OUT = f"{R}/snd"
rng = np.random.default_rng(4)
GM = dict(
    piano=0,
    celesta=8,
    glockenspiel=9,
    musicbox=10,
    vibraphone=11,
    marimba=12,
    xylophone=13,
    bells=14,
    accordion=21,
    harmonica=22,
    guitar=24,
    bass=32,
    violin=40,
    viola=41,
    cello=42,
    tremolo=44,
    pizzicato=45,
    harp=46,
    timpani=47,
    strings=48,
    slowstrings=49,
    choir=52,
    trumpet=56,
    trombone=57,
    tuba=58,
    horn=60,
    brass=61,
    sax=65,
    oboe=68,
    coranglais=69,
    bassoon=70,
    clarinet=71,
    piccolo=72,
    flute=73,
    recorder=74,
    whistle=78,
    ocarina=79,
    kalimba=108,
    taiko=116,
)
FONTS = [
    "/usr/share/sounds/sf3/MuseScore_General.sf3",
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    *glob.glob("/usr/share/sound*/**/*.sf[23]", recursive=True),
    *glob.glob(os.path.expanduser("~/.cache/anime-painter/*.sf[23]")),
]


def P(s):
    """'F#4' -> midi number"""
    k = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[s[0]]
    r = s[1:]
    if r[0] == "#":
        k += 1
        r = r[1:]
    elif r[0] == "b":
        k -= 1
        r = r[1:]
    return k + 12 * (int(r) + 1)


class Part:
    """bank: MuseScore General keeps the string sections apart: 20 first violins, 25 second, 30 violas, 40 cellos, 50 basses. drum: notes are numbers, "49" crash, "57" softer crash"""

    all = []

    def __init__(s, stem, prog, pan=0.0, vol=100, bank=0, drum=False):
        s.stem, s.prog, s.pan, s.vol, s.bank, s.drum, s.ev, s.cc = stem, GM.get(prog, prog), pan, vol, bank, drum, [], []
        Part.all.append(s)

    def n(s, t, d, p, v=70, loose=0.012):
        for q in p.split():
            s.ev.append((max(0, t + rng.normal() * loose), d, P(q) if not s.drum else int(q), int(np.clip(v + rng.normal() * 3, 8, 125))))
        return s

    def roll(s, t, d, p, v=60, gap=0.05):
        for i, q in enumerate(p.split()):
            s.n(t + i * gap, d - i * gap, q, v + i, 0.005)
        return s

    def line(s, t, beat, txt, v=70, leg=1.02, tr=0):
        """leg < 1 shortens the notes, tr shifts by semitones"""
        for w in txt.split():
            q, b = w.split(":")
            b = float(b)
            if q != "-":
                for x in q.split("+"):
                    s.ev.append((max(0, t + rng.normal() * 0.008), b * beat * leg, P(x) + tr, int(np.clip(v + rng.normal() * 4, 8, 125))))
            t += b * beat
        return s

    def ex(s, *pts):
        """loudness along the phrase: (time, 0..1) points, joined smoothly. Held notes without it sound like an organ"""
        for (a, x), (b, y) in zip(pts[:-1], pts[1:]):
            n = max(2, int((b - a) * 16))
            for i in range(n):
                u = i / n
                u = u * u * (3 - 2 * u)
                s.cc.append((a + (b - a) * i / n, 11, int(127 * (x + (y - x) * u))))
        s.cc.append((pts[-1][0], 11, int(127 * pts[-1][1])))
        return s

    def ped(s, *spans):
        for a, b in spans:
            s.cc += [(a, 64, 127), (b, 64, 0)]
        return s


def vlq(n):
    b = [n & 127]
    n >>= 7
    while n:
        b.append((n & 127) | 128)
        n >>= 7
    return bytes(b[::-1])


def smf(parts, path):
    """a MIDI file, 1 tick = 1 ms, at most 15 pitched parts"""
    trk = [b"\x00\xff\x51\x03" + struct.pack(">I", 1000000)[1:] + b"\x00\xff\x2f\x00"]
    ch = 0
    for p in parts:
        c = 9 if p.drum else ch
        if not p.drum:
            ch += 1
            ch += ch == 9
        e = [
            (0, 0, bytes([0xB0 | c, 0, p.bank])),
            (0, 0, bytes([0xB0 | c, 32, 0])),
            (0, 1, bytes([0xC0 | c, p.prog])),
            (0, 2, bytes([0xB0 | c, 7, p.vol])),
            (0, 2, bytes([0xB0 | c, 10, int(64 + 63 * p.pan)])),
            (0, 2, bytes([0xB0 | c, 11, 127 if not p.cc else p.cc[0][2]])),
        ]
        for t, d, k, v in p.ev:
            e += [(int(t * 1000), 5, bytes([0x90 | c, k, v])), (int((t + d) * 1000), 4, bytes([0x80 | c, k, 0]))]
        for t, n, v in p.cc:
            e.append((int(t * 1000), 3, bytes([0xB0 | c, n, max(0, min(127, v))])))
        e.sort(key=lambda x: (x[0], x[1]))
        b = b""
        t0 = 0
        for t, _, m in e:
            b += vlq(t - t0) + m
            t0 = t
        trk.append(b + vlq(3000) + b"\xff\x2f\x00")
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(trk), 1000))
        for b in trk:
            f.write(b"MTrk" + struct.pack(">I", len(b)) + b)


def play():
    """every part so far -> work/snd/<stem>.wav"""
    font = os.environ.get("SOUNDFONT") or next((f for f in FONTS if os.path.exists(f)), None)
    if not font:
        raise SystemExit("no soundfont: apt install musescore-general-soundfont, or set SOUNDFONT")
    os.makedirs(OUT, exist_ok=True)
    stems, J = {}, []
    for f in glob.glob(f"{OUT}/*.wav"):
        os.remove(f)
    for p in Part.all:
        stems.setdefault(p.stem, []).append(p)
    for k, ps in stems.items():
        smf(ps, f"{OUT}/{k}.mid")
        J.append(
            subprocess.Popen(
                [
                    "fluidsynth",
                    "-ni",
                    "-q",
                    "-g",
                    "0.5",
                    "-r",
                    "48000",
                    "-o",
                    "synth.reverb.active=0",
                    "-o",
                    "synth.chorus.active=0",
                    "-o",
                    "synth.dynamic-sample-loading=1",
                    "-o",
                    "synth.polyphony=512",
                    "-O",
                    "float",
                    "-T",
                    "wav",
                    "-F",
                    f"{OUT}/{k}.wav",
                    font,
                    f"{OUT}/{k}.mid",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        )
        if len(J) % 2 == 0:
            [j.wait() for j in J]
    for j in J:
        e = j.communicate()[1].decode()
        if j.returncode or "error" in e.lower():
            print(e[:300])
    print("stems:", ", ".join(stems), " notes:", sum(len(p.ev) for p in Part.all))
