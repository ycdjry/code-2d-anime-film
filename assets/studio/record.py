"""Recordings the user brings: a song, a voice, real sounds. Keep the files beside this one, they belong to the film.

  python record.py song.mp3 [from second]     lays the song under the film in place of score.py, prints its beats as frames and how loud it is where. Run it again, without a name, when the film's length changed
  B = beats()                                 in cuts.py: the frames its beats fall on.  @cut("a1", B[8])  @cut("a2", B[16] - B[8])  and every cut sits on the music
  near.add(at("a1", 6), load("voice.m4a", 3.2, 2.5), -17)       in sound.py: 2.5 s of a recording, from its second 3.2
  mouth=lips("voice.m4a", t - .25)            in play(): how far the mouth is open if the voice begins at second .25 of this cut. jaw= for an animal"""

import functools, glob, json, os, subprocess, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path, start=0.0, d=None, sr=48000, channels=1):
    """a recording of any kind as numbers, mono unless told otherwise"""
    p = path if os.path.isfile(path) else os.path.join(HERE, path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"no recording {path} in {HERE}")
    q = ["ffmpeg", "-v", "error", "-ss", str(start), *(["-t", str(d)] if d else []), "-i", p, "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    a = np.frombuffer(subprocess.run(q, capture_output=True, check=True).stdout, np.float32)
    return a.astype(float) if channels == 1 else a.reshape(-1, channels).astype(float)


def _hits(y, sr=24000, hop=240):
    """100 times a second: how much begins, all over and in the bass"""
    w = np.hanning(1024)
    y = np.pad(y, (512, 1024))
    S = np.abs(np.fft.rfft(np.stack([y[i : i + 1024] * w for i in range(0, len(y) - 1024, hop)]), axis=1)) ** 2
    e = np.unique(np.round(np.geomspace(2, 430, 40)).astype(int))
    L = np.log1p(200 * np.add.reduceat(S, e, axis=1)[:, :-1] / max(S.sum(1).max(), 1e-12) * len(e))
    rise = np.maximum(np.diff(L, axis=0, prepend=L[:1]), 0)

    def even(v):
        v = np.convolve(v, np.hanning(7) / np.hanning(7).sum(), "same")
        v = np.maximum(v - np.convolve(v, np.ones(101) / 101, "same"), 0)
        return v / max(v.std(), 1e-9)

    return even(rise.sum(1)), even(rise[:, : int(np.searchsorted(e, 8))].sum(1))


def find_beats(y):
    """seconds of the beats, beats in a bar, and which beat the first bar begins on (a guess). y: mono at 24000"""
    o, low = _hits(y)
    n = len(o)
    if n < 300 or not o.any():
        return np.zeros(0), 4, 0
    k = np.arange(25, 151)
    c = np.array([(o[i:] * o[:-i]).sum() / (n - i) + 0.5 * (o[2 * i :] * o[: -2 * i]).sum() / max(n - 2 * i, 1) for i in k]) * np.exp(-0.5 * (np.log2(k / 50) / 0.8) ** 2)
    i = int(np.argmax(c))
    P = k[i] + (0.5 * (c[i - 1] - c[i + 1]) / (c[i - 1] - 2 * c[i] + c[i + 1]) if 0 < i < len(k) - 1 else 0)
    lag = np.arange(int(P / 2), int(P * 2) + 1)  # the best chain of beats that keeps close to this step
    cost, D, back = 100 * np.log(lag / P) ** 2, o.copy(), np.full(n, -1)
    for t in range(lag[0], n):
        j = t - lag[lag <= t]
        q = D[j] - cost[: len(j)]
        b = int(np.argmax(q))
        if q[b] > 0:
            D[t], back[t] = o[t] + q[b], j[b]
    t = n - int(P) + int(np.argmax(D[-int(P) :]))
    B = []
    while t >= 0:
        B.append(t)
        t = back[t]
    B = np.array(B[::-1])
    s = (o + low)[np.minimum(B, n - 1)]
    bar, first = max(((m, i) for m in (4, 3) for i in range(m)), key=lambda q: s[q[1] :: q[0]].mean() / max(s.mean(), 1e-9) - (0.15 if q[0] == 3 else 0))
    return B / 100, bar, first


def _song():
    p = f"{HERE}/song.json"
    return json.load(open(p)) if os.path.exists(p) else None


def beats():
    """film frames of the beats, always even ones: characters are drawn on twos"""
    q = _song()
    if q is None:
        raise SystemExit("no song yet: python record.py song.mp3")
    return q["beats"]


@functools.lru_cache(16)
def _loud(path):
    y = load(path, sr=2400)
    e = np.sqrt(np.array([(y[max(0, i - 100) : i + 100] ** 2).mean() for i in range(0, max(len(y), 1), 100)]))  # 24 times a second
    return np.clip((e / max(np.percentile(e, 95), 1e-6) - 0.12) / 0.88, 0, 1) ** 0.8


def lips(path, t, most=0.75):
    """how far the mouth is open at second t of the recording: 0 before and after it, and in the pauses"""
    e = _loud(path)
    return float(most * np.interp(t * 24, np.arange(len(e)), e, 0, 0))


def main(path=None, start=None):
    old = _song() or {}
    path, start = path or old.get("file"), float(start if start is not None else old.get("from", 0) if path in (None, old.get("file")) else 0)
    if not path:
        return print(__doc__)
    B, bar, first = find_beats(load(path, start, sr=24000))
    F = [int(round(b * 12)) * 2 for b in B]
    name = os.path.relpath(path if os.path.isfile(path) else os.path.join(HERE, path), HERE)
    json.dump({"file": name, "from": start, "beats": F}, open(f"{HERE}/song.json", "w"))
    if len(B) > 2:
        beat = float(np.polyfit(np.arange(len(B)), B, 1)[0])
        print(f"{name}: {len(load(path, start, sr=2400)) / 2400:.1f} s from second {start:g}, about {60 / beat:.1f} beats a minute, a beat is {24 * beat:.1f} frames long: gait(.., beat={beat:.3f}) steps on it")
    else:
        print(f"{name}: no beat found, cut by ear of the loudness below")
    print("beats fall on the frames", *F)
    print(f"bars of {bar}, probably, begin on", *F[first::bar])
    import soundfile as sf

    try:
        import foley as Y
    except (Exception, SystemExit) as e:  # the song comes first, the cuts are made for it
        return print(f"the film cannot be read yet ({type(e).__name__}: {e}). Cut it to these frames, then run this again and the song lies under it")

    y = load(path, start, Y.DUR + 1, Y.SR, 2)
    n = int(Y.DUR * Y.SR)
    if len(y) > n:  # the film ends first
        k = min(int(2.5 * Y.SR), n)
        y = y[:n]
        y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k))[:, None]
    os.makedirs(f"{Y.R}/snd", exist_ok=True)
    for p in glob.glob(f"{Y.R}/snd/*.wav"):
        if os.path.basename(p)[:-4] not in ("film", "fx", "music", "song"):
            os.remove(p)  # an instrument of score.py: it would play on under the song. score.py writes it again
    sf.write(f"{Y.R}/snd/song.wav", y, Y.SR, subtype="FLOAT")
    print(f"the film is {Y.DUR:.1f} s" + (", longer than the song: silence follows" if len(y) < n - Y.SR // 4 else ""))
    s = y.mean(1)
    print("loudness every 2 s:", *(f"{i * 2}s {Y.loud(s[i * 2 * Y.SR : (i * 2 + 2) * Y.SR]):.0f}" for i in range(int(len(s) / Y.SR / 2))))
    off = [c for c, f in Y.S0.items() if f and min((abs(f - b) for b in F), default=0) > 2]
    print("cuts that miss the beat:", *off or ["none"])


if __name__ == "__main__":
    main(*sys.argv[1:])
