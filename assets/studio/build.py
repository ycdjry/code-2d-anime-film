"""Frames and sound -> work/film.mp4 -> one html file that plays anywhere, offline too.

  python build.py film [crf] [preset]     for release: crf 21 under a minute, 23.5 above (about 4 Mbit/s), veryslow. For a quick look: 20 veryfast
  python build.py html [out.html]         default: ../index.html. Title, description, language and poster frame come from TITLE, ALT, LANG, POSTER in cuts*.py
GitHub takes no file over 100 MB: a film of more than about two minutes is laid beside its page, in index.1.js, index.2.js ... Keep them together."""

import base64, glob, html as H_, os, subprocess, sys
import cv2
import film as F
from comp import R, HERE, W, H, FPS

M = F.modules("cuts")
info = lambda k, d: next((getattr(m, k) for m in M if hasattr(m, k)), d)


def film(crf=None, preset="veryslow", out=f"{R}/film.mp4"):
    crf = crf or ("21" if sum(c.n for c in F.CUTS.values()) < 60 * FPS else "23.5")
    snd = f"{R}/snd/film.wav"
    i, n = [], len(F.CUTS)
    for c in F.CUTS:
        i += ["-framerate", str(FPS), "-i", f"{R}/frames/{c}/%04d.jpg"]
    # the frames are full range bt601 jpg; without this line reds and greens shift
    f = (
        "".join(f"[{k}:v]" for k in range(n))
        + f"concat=n={n}:v=1:a=0,scale=in_color_matrix=bt601:in_range=pc:out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_inp,format=yuv420p[v]"
    )
    a = ["-i", snd, "-map", "[v]", "-map", f"{n}:a", "-c:a", "aac", "-b:a", "224k", "-shortest"] if os.path.exists(snd) else ["-map", "[v]"]
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *i,
            *a[: 2 * (len(a) > 2)],
            "-filter_complex",
            f,
            *a[2 * (len(a) > 2) :],
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            crf,
            "-profile:v",
            "high",
            "-level",
            "4.2",
            "-tune",
            "animation",
            "-x264-params",
            "aq-mode=3:aq-strength=0.9:keyint=120:deblock=0,0:psy-rd=0.6,0.0:colorprim=bt709:transfer=bt709:colormatrix=bt709:range=tv",
            "-movflags",
            "+faststart",
            out,
        ]
    )
    print(f"\n{out}  {os.path.getsize(out) / 1e6:.1f} MB")


def html(out=os.path.join(HERE, "..", "index.html"), src=f"{R}/film.mp4", room=95):
    """room: MB that one file may have"""
    b = base64.b64encode(open(src, "rb").read()).decode()
    n = 4 << 20
    b = [b[k : k + n] for k in range(0, len(b), n)]
    stem, beside = os.path.splitext(os.path.abspath(out))[0], []
    for p in glob.glob(f"{glob.escape(stem)}.[0-9]*.js"):  # of an earlier, longer version
        if open(p).read(6) == 'reel("':
            os.remove(p)
    if len(b) * n < float(room) * 1e6:
        r = "\n".join(f'<script type="text/reel">{x}</script>' for x in b)
    else:
        q = max(int(min(float(room), 45) * 1e6 // n), 1)
        for i in range(0, len(b), q):
            beside.append(f"{stem}.{i // q + 1}.js")
            open(beside[-1], "w").write("\n".join(f'reel("{x}")' for x in b[i : i + q]))
        r = "<script>window.REEL = []; const reel = s => REEL.push(s)</script>\n" + "\n".join(f'<script src="{os.path.basename(p)}"></script>' for p in beside)
    c, f = info("POSTER", (next(iter(F.CUTS)), 24))
    p = cv2.resize(cv2.imread(f"{R}/frames/{c}/{f:04d}.jpg"), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    p = base64.b64encode(cv2.imencode(".jpg", p, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()).decode()
    t = open(f"{HERE}/player.html", encoding="utf-8").read()
    for k, v in (
        ("W", str(W)),
        ("H", str(H)),
        ("LANG", info("LANG", "en")),
        ("TITLE", info("TITLE", "Untitled")),
        ("ALT", info("ALT", "")),
    ):
        t = t.replace("{{%s}}" % k, H_.escape(v))
    t = t.replace("{{POSTER}}", p).replace("{{FILM}}", r)
    open(out, "w", encoding="utf-8").write(t)
    print(f"{os.path.abspath(out)}  {len(t) / 1e6:.1f} MB" + (f", and beside it, to be kept with it: {', '.join(map(os.path.basename, beside))}" if beside else ""))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:]) if sys.argv[1:] else print(__doc__)
