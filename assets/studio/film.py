"""Runner: draws cels and shoots frames, cut by cut. The cuts live in cuts*.py, in the order they are written there.

python film.py list                        the cuts and how far they are
python film.py cel c03 [worker workers]    goes through cels() of a cut and makes the drawings that are missing or not as they were: a change costs only what it changes (FORCE=1 draws all again; ONLY=snail:4,snail:20 just these)
python film.py still c03 40 80             frames of a cut with only the few drawings they need -> work/look/, several also on one page: the quick way to see an idea
python film.py still c03                   nine frames from its first to its last: who leaves the picture, who is hidden, is the pose clear? Before run.py draws it all
python film.py still                       the middle of every cut, all on one page -> work/look/board.png
python film.py look c03 40 80              the same without drawing, with the nearest cel where one is missing: after a change to shoot()
python film.py shoot c03 [from to step]    composite frames (skips those that are newer than their drawings, their paintings and all that shoot() uses; FORCE=1 shoots all again)
python film.py sheet snail [gold [-60]]    a turnaround of a character in cast*.py, or of an animal, a bird, a person of the kit, and its poses seen from that angle, in the light
                                           of the film (cel.LIGHT): judge the design before animating it
python film.py grid hill 0,960 400,890     a painting under a pixel grid with these points joined: measure ground lines here, the eye is 20 px off
"""

import sys, os

if __name__ == "__main__":
    for k in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "THREADS"):
        os.environ.setdefault(k, "2" if len(sys.argv) > 4 else str(os.cpu_count() or 4))
import functools, glob, importlib, json, shutil, time
import cv2, numpy as np
from comp import R, PAINT, HERE, W, H, FPS, NOW, across, warn
from fingerprint import engine, fingerprint, read

CUTS = {}  # name -> class with n (frames), cels(hand), shoot(f)
FORCE, LOOK, WANT = bool(os.environ.get("FORCE")), False, None  # WANT: a set while still() finds out what a frame asks for


def cut(name, n):
    """@cut("c01", 96) in front of a class: a cut of 96 frames"""

    def deco(c):
        c.name, c.n = name, n
        CUTS[name] = c
        return c

    return deco


def cpath(c, layer, i):
    return f"{R}/cels/{c}/{layer}_{i:04d}"


def write(p, new, k=0):
    """text into a file, which stays untouched if it says so already. -> what it said before"""
    old = open(p).read() if os.path.exists(p) else ""
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if old != new:
        open(f"{p}.{k}", "w").write(new)
        os.replace(f"{p}.{k}", p)
    return old


def stale(c):
    """frames of a cut that are missing, or older than its drawings, its paintings or anything that shoot() uses"""
    p, n, d = f"{R}/frames/{c}/recipe", range(CUTS[c].n), f"{R}/cels/{c}"
    if FORCE or not os.path.exists(p) or open(p).read() != fingerprint(CUTS[c], "shoot"):
        return set(n)
    age = lambda q: os.path.getmtime(q) if os.path.exists(q) else 0
    born = max(map(age, [p, f"{d}/new", *glob.glob(f"{d}/*.png"), *glob.glob(f"{d}/*.json")]))
    return {f for f in n if age(f"{R}/frames/{c}/{f:04d}.jpg") <= born}


def drawn(c):
    """is there nothing left to draw in this cut? run.py and cel seal it when they are through, and the seal breaks with cels() or anything it uses"""
    p = f"{R}/cels/{c}/recipe"
    return not FORCE and os.path.exists(p) and open(p).read() == seal(c, recipe(c))


def recipe(c):
    """what the drawings of a cut are made from, as the files are now. Ask before drawing: what is saved while they are drawn must break the seal"""
    return f"{fingerprint(CUTS[c], 'cels')} {engine()}"


def seal(c, made, set_=False):
    t = f"{made} {len(glob.glob(f'{R}/cels/{c}/*.png'))}"
    set_ and write(f"{R}/cels/{c}/recipe", t)
    return t


class Hand:
    """which drawings this worker makes: the k-th of n. want: only these, (layer, number)"""

    def __init__(s, c, k=0, n=1, want=None):
        if want is None and os.environ.get("ONLY"):
            want = {(l, int(i)) for l, i in (q.split(":") for q in os.environ["ONLY"].split(","))}
        s.c, s.k, s.n, s.t, s.want, s.last, s.did = c, k, n, time.time(), want, {}, dict.fromkeys(("drawn", "held", "as they were"), 0)

    def draw(s, st, layer, i, scene, boil=0, still=1.5, **k):
        """drawing i of a layer: what is on the stage now, in this light. It is made only if something in it is not as it was the last time. While nothing in it moves by more than
        `still` pixels the drawing is held, as on paper, and its lines do not tremble. boil: another number gives another hand's lines"""
        if s.want is not None and (layer, i) not in s.want:
            return
        me, word, X = st.state(scene, boil, **k)
        p, q = cpath(s.c, layer, i), s.last.get(layer)
        if s.want is not None or q is None or word != q["word"] or X.shape != q["X"].shape or np.abs(X - q["X"]).max() > still:
            q = s.last[layer] = dict(word=word, X=X, me=me, p=p, turn=q["turn"] + 1 if q else len(s.last))
        if s.want is None and q["turn"] % s.n != s.k:
            return
        ends = ".png", ".crop", "_g.png"
        old = open(p + ".id").read().split() if os.path.exists(p + ".id") and os.path.exists(p + ".png") else ("", "")  # what it is of, and what it shows: the same, or the drawing held here
        if not FORCE and (old[0] == me if s.want is not None else old[1] == q["me"]):
            what = "as they were"
        else:
            what = "drawn" if q["p"] == p else "held"
            for e in (".id", *ends):  # first away with it: it may be a second name of another drawing
                os.path.exists(p + e) and os.remove(p + e)
            if what == "drawn":
                st.draw(p, scene, boil, **k)
                print(f"{s.c} {layer} {i} {time.time() - s.t:.0f}s", flush=True)
            for e in ends if what == "held" else ():
                os.path.exists(q["p"] + e) and same(q["p"] + e, p + e)
            open(f"{R}/cels/{s.c}/new", "w").close()  # a second name is as old as the first: this tells stale() of it
        s.did[what] += 1
        if s.want is None or what == "drawn":
            write(p + ".id", f"{me} {q['me']}", s.k)

    def keep(s, name, value):
        """notes from the set that shoot() needs: where a hand, a foot or a mouth is in the picture. kept(cut, name) reads them"""
        write(f"{R}/cels/{s.c}/{name}.json", json.dumps(value, default=lambda v: v.tolist()), s.k)

    def done(s):
        print(s.c, "cels done:", ", ".join(f"{v} {k}" for k, v in s.did.items()), flush=True)


def same(a, b):
    """one file under two names"""
    try:
        os.link(a, b)
    except OSError:
        shutil.copy2(a, b)


def empty(c):
    """layers of a cut with nothing to be seen in any of their drawings: hidden, or outside the picture"""
    L = {}
    for p in glob.glob(f"{R}/cels/{c}/*_[0-9][0-9][0-9][0-9].png"):
        q = p[:-4] + ".crop"
        L.setdefault(os.path.basename(p)[:-9], set()).add(open(q).read().strip() if os.path.exists(q) else "")
    return sorted(l for l, q in L.items() if q == {"0 0 8 8"} and not l.endswith(".then"))


def kept(c, name):
    v = json.load(open(f"{R}/cels/{c}/{name}.json"))
    return np.asarray(v) if isinstance(v, list) else v


def near(c, layer, i):
    if not LOOK or os.path.exists(cpath(c, layer, i) + ".png"):
        return i
    h = [int(p[-8:-4]) for p in glob.glob(f"{R}/cels/{c}/{layer}_[0-9][0-9][0-9][0-9].png")]
    j = min(h, key=lambda q: abs(q - i)) if h else i
    j == i or warn(f"{layer} {i}", f"not drawn yet, number {j} stands in for it")
    return j


@functools.lru_cache(24)
def _read(p):
    a = cv2.imread(p + ".png", cv2.IMREAD_UNCHANGED) if os.path.exists(p + ".png") else None
    q = p[:-2] if p.endswith("_g") else p
    return a, (tuple(map(int, open(q + ".crop").read().split())) if os.path.exists(q + ".crop") else None)


def _lay(a, crop, w, h):
    a = a.astype(np.float32) / 255
    if crop is None or (crop[0] == crop[1] == 0 and (crop[2], crop[3]) == (w, h)):
        return a
    x, y, cw, ch = crop
    o = np.zeros((h, w) + a.shape[2:], np.float32)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + cw, w), min(y + ch, h)
    if y1 > y0 and x1 > x0:
        o[y0:y1, x0:x1] = a[y0 - y : y1 - y, x0 - x : x1 - x]
    return o


def cel(c, layer, i, w=W, h=H):
    """a drawing back at its place in the picture: colour (not multiplied) and alpha, floats"""
    if WANT is not None:
        WANT.add((layer, i))
    a, crop = _read(cpath(c, layer, near(c, layer, i)))
    if a is None and WANT is not None:
        return np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    if a is None:
        raise FileNotFoundError(cpath(c, layer, i))
    a = _lay(a, crop, w, h)
    return np.ascontiguousarray(a[..., 2::-1]), a[..., 3]


def glow(c, layer, i, w=W, h=H):
    """what glows on that drawing, 0..1: blur it and add it for the halo"""
    a, crop = _read(cpath(c, layer, near(c, layer, i)) + "_g")
    return np.zeros((h, w), np.float32) if a is None else _lay(a, crop, w, h)


def crisp(a, s):
    """an enlarged painting gets the edges of its brush marks back, never past their neighbours, so there are no halos"""
    k = np.ones((3, 3), np.uint8)
    return (
        a
        if s <= 1.15
        else np.clip(a + 1.3 * (a - cv2.GaussianBlur(a, (0, 0), 1.7)), cv2.erode(a, k) - 0.01, cv2.dilate(a, k) + 0.01).clip(0, 1)
    )


@functools.lru_cache(12)
def bg(name, w=W, h=H):
    """a painting, filled to w x h, floats. "-road": the same turned left to right"""
    if name[:1] == "-":
        return np.ascontiguousarray(bg(name[1:], w, h)[:, ::-1])
    p = next((p for e in ("png", "jpg") if os.path.exists(p := f"{PAINT}/{name}.{e}")), None)
    if not p:
        if not LOOK and WANT is None:
            raise FileNotFoundError(f"{PAINT}/{name}.png is not painted yet")
        print(f"{name} is not painted yet, a plain ground stands in for it")
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        a = (1 - y) * np.float32([0.42, 0.50, 0.62]) + y * np.float32([0.62, 0.66, 0.68])
        return np.ascontiguousarray(np.broadcast_to(np.where(y > 0.72, a * [0.72, 0.76, 0.70], a), (h, w, 3))).astype(np.float32)
    a = cv2.imread(p)
    s = max(w / a.shape[1], h / a.shape[0])
    a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA)
    y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2
    return crisp(np.ascontiguousarray(a[y : y + h, x : x + w, ::-1]).astype(np.float32) / 255, s)


def page(P, w, cols, out, crop=None):
    """pictures on one page, each with its name. crop: only this part of them, x, y, width, height"""
    q = []
    x, y, cw, ch = crop or (0, 0, W, H)
    if ch > cw:  # a film for phones
        w, cols = w // 2, cols * 2
    cols = min(cols, len(P))
    for p in P:
        h, name = w * ch // cw, os.path.basename(p)[:-4] if "/look/" in p else p.split("frames/")[1][:-4]
        a = cv2.resize(cv2.imread(p)[max(y, 0) : y + ch, max(x, 0) : x + cw], (w, h), interpolation=cv2.INTER_AREA if w < cw else cv2.INTER_CUBIC)
        for c, k in ((0, 4), (255, 2)):
            cv2.putText(a, name, (14, h - 16), 0, 0.7, (c, c, c), k, cv2.LINE_AA)
        q.append(a)
    q += [np.zeros_like(q[0])] * (-len(q) % cols)
    os.makedirs(f"{R}/look", exist_ok=True)
    cv2.imwrite(out, np.vstack([np.hstack(q[i : i + cols]) for i in range(0, len(q), cols)]))
    print(out)


def modules(kind):
    """cuts.py or cuts_a.py, cuts_b.py ..: the film runs in the order of these names, even if one of them takes something from a later one"""
    [read(os.path.basename(p)[:-3]) for p in glob.glob(f"{HERE}/*.py")]  # before they run: saved in between, a file counts as changed, and not as drawn
    L = [importlib.import_module(os.path.basename(p)[:-3]) for p in sorted(glob.glob(f"{HERE}/{kind}*.py"))]
    o = [m.__name__ for m in L]
    for c, k in sorted(CUTS.items(), key=lambda q: o.index(q[1].__module__) if q[1].__module__ in o else len(o)) if kind == "cuts" else ():
        CUTS[c] = CUTS.pop(c)
    return L


def sheet(name="", light="noon", side=-60):
    """a turnaround: front, one side, back, the other side; close-ups of what the character calls close = (joint, point, width); and up to eight of its poses = [{..}, ..],
    turned by side degrees: a tail that is fine at rest can look like a fish's in motion. Judge the design here, where it costs nothing"""
    import passes, stage
    from cel import LIGHT

    f = next((getattr(m, name) for m in modules("cast") if name and hasattr(m, name)), None)
    if not f:  # an animal straight out of the kit
        import animals, birds, people

        kit = ((animals, animals.beast), (birds, birds.bird), (people, people.person))
        kit = {k.lower(): (make, v) for m, make in kit for k, v in vars(m).items() if k.isupper() and isinstance(v, dict) and {"coat", "back", "heads"} & set(v)}
        if name not in kit:
            sys.exit(f"sheet of whom? There is no {name or 'name'} in cast*.py; out of the kit there are {', '.join(kit)}")
        f = lambda: kit[name][0](name, **kit[name][1])
    if light not in LIGHT:
        sys.exit(f"sheet {name}: there is no light {light!r}, only {', '.join(LIGHT)}")
    out = []
    dark = light in ("night", "dusk", "dawn")
    g = np.float32([0.12, 0.18, 0.34] if dark else [0.80, 0.78, 0.70])
    box, me = None, f()
    views = [(a, 0, me.rest) for a in (0, -90, 180, 90)] + [(a, 1, me.rest) for a in (0, -40, -90, 40)] * bool(getattr(me, "close", None))
    for ang, close, pose in views + [(float(side), 0, dict(me.rest, **q)) for q in getattr(me, "poses", [])[:8]]:
        w, h = (480, 480)
        pup = f()
        st = stage.Stage(pup, res=(w, h), pct=200)
        a = np.radians(ang)
        d = np.array([np.sin(a), -np.cos(a), 0])
        st.pose(pose)
        st.settle(30)
        for q in st.hangs:
            passes.swap(q.o, q.mesh())
        for o, p, k in st.live:
            passes.swap(o, k(p.W, p.now))
        if box is None:
            P = np.concatenate([o.V @ o.W[:3, :3].T + o.W[:3, 3] for o in passes.objects()])
            lo, hi = P.min(0), P.max(0)
            box = (lo + hi) / 2, max(np.hypot(*(hi - lo)[:2]), hi[2] - lo[2]) * 1.06
        c, wide = box if not close else (st.at(*pup.close[:2]), pup.close[2])
        D = 5 * box[1]
        st.camera(c + d * D + [0, 0, D * 0.06], c, 36 * D / wide)
        st.draw(
            f"{R}/look/_{name}",
            dict(LIGHT[light], **getattr(pup, "scene", {}), sun=(d[1] * -0.52 - d[0] * 0.48, d[0] * 0.52 - d[1] * 0.48, -0.70)),
        )
        a, q = (_read.__wrapped__(f"{R}/look/_{name}{k}") for k in ("", "_g"))
        a = _lay(*a, w, h)[..., [2, 1, 0, 3]]
        b = g if q[0] is None else g + cv2.GaussianBlur(_lay(*q, w, h), (0, 0), 22)[..., None] * np.float32([0.7, 0.4, 0.16]) * dark
        out.append(a[..., :3] * a[..., 3:] + b * (1 - a[..., 3:]))
    out += [0 * out[0] + g] * (-len(out) % 4)
    s = np.vstack([np.hstack(out[i : i + 4]) for i in range(0, len(out), 4)])
    p = f"{R}/look/sheet_{name}.png"
    cv2.imwrite(p, (s[..., ::-1] * 255).clip(0, 255).astype(np.uint8))
    print(p)


def still(c, *frames):
    """goes through cels() once without drawing, lets shoot() ask for its drawings, makes those, and shoots again"""
    global WANT
    WANT = set()
    CUTS[c]().cels(Hand(c, want=()))
    for f in frames:
        try:
            CUTS[c]().shoot(int(f))
        except Exception as e:  # a picture without its character can upset shoot(): the drawings it had asked for by then will do
            print("trial:", type(e).__name__, e)
    want, WANT = WANT, None
    CUTS[c]().cels(Hand(c, want=want))
    _read.cache_clear()


def grid(name, *pts):
    """a painting (or work/frames/.. without its ending) as shoot() sees it, as large as the picture, a wide one as bg(name, 2592, H) does, with a line every 100 px"""
    if name.startswith(("/", "work")):
        a = cv2.imread(name)
    else:
        p = [p for e in ("png", "jpg") if os.path.exists(p := f"{PAINT}/{name.lstrip('-')}.{e}")]
        a = (bg(name, across(*cv2.imread(p[0]).shape[:2]) if p else W, H)[..., ::-1] * 255).astype(np.uint8).copy()
    q, w = a.copy(), a.shape[1]
    for x in range(0, w, 100):
        cv2.line(q, (x, 0), (x, H), (255, 255, 255), 2 if x % 500 == 0 else 1)
        cv2.putText(q, str(x), (x + 3, 16), 0, 0.5, (0, 0, 0), 3)
        cv2.putText(q, str(x), (x + 3, 16), 0, 0.5, (255, 255, 255), 1)
    for y in range(0, H, 100):
        cv2.line(q, (0, y), (w, y), (255, 255, 255), 2 if y % 500 == 0 else 1)
        cv2.putText(q, str(y), (3, y - 4), 0, 0.5, (0, 0, 0), 3)
        cv2.putText(q, str(y), (3, y - 4), 0, 0.5, (255, 255, 255), 1)
    a = cv2.addWeighted(a, 0.55, q, 0.45, 0)
    P = np.array([[float(v) for v in p.split(",")] for p in pts], np.int32)
    if len(P):
        cv2.polylines(a, [P], False, (40, 40, 255), 2, cv2.LINE_AA)
        [cv2.circle(a, tuple(map(int, p)), 5, (40, 40, 255), -1, cv2.LINE_AA) for p in P]
    os.makedirs(f"{R}/look", exist_ok=True)
    p = f"{R}/look/grid_{os.path.basename(name)}.png"
    cv2.imwrite(p, a)
    print(p, "" if w == W else f"wide: these are the coordinates of bg({name!r}, {w}, H)")


def main(cmd, *a):
    global LOOK
    if cmd == "help":
        return print(__doc__)
    if cmd in ("sheet", "grid"):
        return dict(sheet=sheet, grid=grid)[cmd](*a)
    modules("cuts")
    if cmd == "list":
        for c, k in CUTS.items():
            print(
                f"{c:6s} {k.n:5d} frames {k.n / FPS:6.2f} s   cels {len(glob.glob(f'{R}/cels/{c}/*_[0-9][0-9][0-9][0-9].png')):4d}   shot {len(glob.glob(f'{R}/frames/{c}/*.jpg')):5d}   {(k.__doc__ or '').strip().splitlines()[0] if k.__doc__ else ''}"
            )
        n = sum(k.n for k in CUTS.values())
        print(f"{'':6s} {n:5d} frames {n / FPS:6.2f} s")
        return
    if cmd == "still" and not a:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor

        half = max(1, (os.cpu_count() or 4) // 2)
        go = lambda c: subprocess.run([sys.executable, f"{HERE}/film.py", "still", c, str(CUTS[c].n // 4 * 2)], env=dict(os.environ, THREADS="2", NUMBA_NUM_THREADS="2", OMP_NUM_THREADS="2"), capture_output=True, text=True)
        with ThreadPoolExecutor(half) as e:
            for c, r in zip(CUTS, e.map(go, CUTS)):
                print(c, "FAILED\n" + (r.stdout + r.stderr)[-1200:] if r.returncode else "done", *[l for l in r.stdout.splitlines() if l.startswith("! ")], flush=True)
        q = [p for c in CUTS if os.path.exists(p := f"{R}/look/{c}_{CUTS[c].n // 4 * 2:04d}.png")]
        return page(q, 960 if len(q) < 9 else 480, 2 if len(q) < 9 else 4, f"{R}/look/board.png")
    c, *a = a
    o = CUTS[c]()
    if cmd == "cel":
        h, made = Hand(c, *map(int, a[:2])), recipe(c)
        o.cels(h)
        h.done()
        h.n == 1 and h.want is None and seal(c, made, True)
    elif cmd == "shoot":
        f0, f1, st = int(a[0]) if a else 0, int(a[1]) if len(a) > 1 else o.n, int(a[2]) if len(a) > 2 else 1
        t, F, todo = time.time(), range(f0, min(f1, o.n), st), stale(c)
        write(f"{R}/frames/{c}/recipe", fingerprint(CUTS[c], "shoot"), f0)
        q = [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
        for f in filter(todo.__contains__, F):
            p, NOW[:] = f"{R}/frames/{c}/{f:04d}.jpg", (c, f)
            ok, b = cv2.imencode(".jpg", (np.clip(o.shoot(f), 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8), q)
            open(p + ".tmp", "wb").write(b.tobytes())
            os.replace(p + ".tmp", p)
        print(f"{c} {len(todo & set(F))} of {len(F)} frames shot in {time.time() - t:.0f} s, the others are up to date", flush=True)
    elif cmd in ("look", "still"):
        whole = not a
        a = [int(f) // 2 * 2 for f in np.linspace(0, o.n - 1, 9)] if whole else [str(min(int(f), o.n - 1)) for f in a if int(f) < o.n or print(f"{c} has frames 0 to {o.n - 1} only: the last one instead of {f}") is None]
        if cmd == "still":
            still(c, *a)
        LOOK = True
        os.makedirs(f"{R}/look", exist_ok=True)
        if cmd == "look" and not drawn(c):
            print(f"{c}: not all drawings are made, or cels() or its cast has changed since. For new ones: film.py cel {c}")
        for f in sorted(a, key=lambda f: -abs(f - o.n / 2)) if whole else a:  # its middle last: that one goes on check.py's board
            p, NOW[:] = f"{R}/look/{c}_{int(f):04d}.png", (c, int(f))
            cv2.imwrite(p, (np.clip(o.shoot(int(f)), 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8))
            print(p, flush=True)
        if len(a) > 1:
            page([f"{R}/look/{c}_{int(f):04d}.png" for f in a], *((640, 3) if len(a) > 4 else (960, 2)), f"{R}/look/{c}.png")


if __name__ == "__main__":
    import film

    film.main(*(sys.argv[1:] or ["help"]))  # the module, not __main__: cuts register themselves there
