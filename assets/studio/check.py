"""Eyes. Pages of small pictures hide half the faults, so open single frames as well.

before anything is drawn, as soon as the cuts are written:
python check.py flow [cuts]        goes through cels() without drawing: joints that jump, feet that slide, animals and people that stand dead still or leave the picture, how much there is to draw;
                                   who is there at both ends of every cut, where, facing which way, and what of that changes over the cut to the next
with stills (film.py still c03, without frame numbers):
python check.py board              one still of every cut on one page, the newest of film.py still or look -> work/look/board.png: does the story read, is the light one light?
python check.py seams [cuts]       the last picture of every cut beside the first of the next -> work/look/seams.png: who or what vanishes, changes sides, or does the same thing twice?
python check.py pages [step]       the whole film in order on a few numbered pages, work/look/page_*.png: for somebody who has never seen it
with finished frames:
python check.py pops [cuts]        drawings that jump out of the flow, and frozen stretches
python check.py swing [cuts]       parts that swing back and forth between drawings: a trembling joint, a flickering shade, two versions of one cel -> work/look/swing_c04.png, where it is, in red:
                                   a body that bobs as it walks is right, anything else is not
python check.py sweep c03 [6]      a whole cut on one page, every 6th frame -> work/look/sweep.png: after any change to a character look at every cut like this, not only at the place you changed
python check.py stills 7 6         names six frames of the film by chance (seed, how many): open them one by one, full size
python check.py strip c02 20 6 [2 [x,y,w,h]]   six drawings in a row from frame 20, every 2nd frame -> work/look/strip.png: judge motion here; with a box, only that part
                                   of the picture, large: feet, a hand over, a face
python check.py count              frames on disk against the length of every cut, and the cuts that are out of date"""

import glob, math, multiprocessing, os, random, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import cv2, numpy as np
import film
from comp import H, R, W

cv2.setNumThreads(1)
film.modules("cuts")
grey = lambda p: cv2.cvtColor(cv2.imread(p, cv2.IMREAD_REDUCED_COLOR_4), cv2.COLOR_BGR2GRAY)
files = lambda c: sorted(glob.glob(f"{R}/frames/{c}/*.jpg"))


def pops(*cuts):
    for c in cuts or film.CUTS:
        with ThreadPoolExecutor(3) as e:
            I = list(e.map(lambda p: grey(p).astype(np.float32), files(c)))
        d = np.array([0] + [np.abs(a - b).mean() for a, b in zip(I, I[1:])])
        out = []
        for i in range(2, len(d)):
            w = np.concatenate([d[max(1, i - 10) : max(1, i - 1)], d[i + 2 : i + 11]])
            m = np.percentile(w, 80) if len(w) else 0
            if d[i] > 2.6 * m + 0.35:
                out.append((i, round(float(d[i]), 1), round(float(m), 1)))
        print(c, len(d), "frames, still", int((d[1:] < 0.02).sum()), "  jumps (frame, change, usual):", out or "none", flush=True)


def swing(*cuts):
    """optical flow between drawings on twos: the share of the picture that turns round by more than 6 px and comes back. Where it is much, a page shows the drawing between its neighbours, that share in red"""
    for c in cuts or film.CUTS:
        F = files(c)[::2]
        p = grey(F[0])
        V = []
        for f in F[1:]:
            q = grey(f)
            V.append(cv2.resize(cv2.calcOpticalFlowFarneback(p, q, None, 0.5, 3, 21, 2, 7, 1.5, 0), (48, 27), interpolation=cv2.INTER_AREA))
            p = q
        a, b = np.array(V[:-1]), np.array(V[1:])
        na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        m = ((a * b).sum(-1) < -0.35 * na * nb - 1e-6) & (np.minimum(na, nb) > 1.6)
        s = m.mean((1, 2)) * 100
        top = [int(i) for i in np.argsort(-s)[:6] if s[i] > 1]
        rows, page = [], f"{R}/look/swing_{c}.png"
        for i in [i for i in top if s[i] > 3][:4]:
            L = [cv2.resize(cv2.imread(f), (W // 3, H // 3), interpolation=cv2.INTER_AREA) for f in F[i : i + 3]]
            red = cv2.resize(m[i].astype(np.uint8), (W // 3, H // 3), interpolation=cv2.INTER_NEAREST) > 0
            L[1][red] = L[1][red] * 0.5 + np.array([0, 0, 127.0])
            [cv2.putText(q, f"{c} {2 * (i + k)}", (8, 26), 0, 0.8, (255, 255, 255), 2, cv2.LINE_AA) for k, q in enumerate(L)]
            rows.append(np.hstack(L))
        os.path.exists(page) and os.remove(page)
        rows and cv2.imwrite(page, np.vstack(rows))
        print(c, "mean %.1f %%  worst (frame, share):" % s.mean(), [(2 * i + 2, round(float(s[i]), 1)) for i in top] or "none", f"-> {page}" if rows else "", flush=True)


def stills(seed="1", n="6"):
    print(*sorted(random.Random(int(seed)).sample(sorted(glob.glob(f"{R}/frames/*/*.jpg")), int(n))), sep="\n")


def sweep(c, step="6"):
    P = files(c)
    film.page(P[:: int(step)] + P[-1:] * ((len(P) - 1) % int(step) > 0), 480, 4, f"{R}/look/sweep.png")


def strip(c, f="0", n="6", step="2", box=None):
    P = [f"{R}/frames/{c}/{i:04d}.jpg" for i in range(int(f), int(f) + int(n) * int(step), int(step)) if i < film.CUTS[c].n]
    box = box and [int(v) for v in box.split(",")]
    k = 2 if not box else 3 if box[2] > 1.2 * box[3] else 4
    film.page(P, 1920 // k, k, f"{R}/look/strip.png", box)


def board():
    P = []
    for c, k in film.CUTS.items():
        q = sorted(glob.glob(f"{R}/look/{c}_[0-9][0-9][0-9][0-9].png"), key=os.path.getmtime) or files(c)[k.n // 2 :][:1]
        P += q[-1:]
        q or print(c, "has no still yet: film.py still", c, k.n // 2)
    P and film.page(P, 960, 2, f"{R}/look/board.png")


def pictures(c):
    """of a cut, in order: its frames if all are shot, else its stills"""
    return files(c) if len(files(c)) == film.CUTS[c].n else sorted(glob.glob(f"{R}/look/{c}_[0-9][0-9][0-9][0-9].png"))


def seams(*cuts):
    L, P = list(cuts or film.CUTS), []
    for a, b in zip(L, L[1:]):
        p, q = pictures(a), pictures(b)
        for c, x in ((a, p), (b, q)):
            len(x) > 1 or print(c, "has no stills from its first to its last frame: film.py still", c)
        P += [p[-1], q[0]] if p and q else []
    P and film.page(P, 720, 2, f"{R}/look/seams.png")


def pages(step=None):
    P, n = [], sum(c.n for c in film.CUTS.values())
    step = int(step or max(12, math.ceil(n / 240)))
    for c, k in film.CUTS.items():
        q = pictures(c)
        q or print(c, "has neither frames nor stills")
        P += q[:: step if len(q) == k.n else max(1, round(step * len(q) / k.n))]
    [os.remove(p) for p in glob.glob(f"{R}/look/page_*.png")]
    for i in range(0, len(P), 24):
        film.page(P[i : i + 24], 480, 4, f"{R}/look/page_{i // 24 + 1:02d}.png")
    print(f"one picture every {step / 24:.1f} s: tell whoever looks at them, what happens in between is not there")


class Watch(film.Hand):
    """stands where the hand that draws would be, and only looks"""

    def __init__(s, c):
        super().__init__(c, want=())
        s.L, s.X, s.held, s.lens = {}, {}, 0, getattr(film.CUTS[c], "MOVE", ())

    def keep(s, name, value):
        pass

    def draw(s, st, layer, i, scene, boil=0, still=1.5, **k):
        import passes
        from motion import path

        if layer.endswith(".then"):  # the same people in another light
            return
        f = sys._getframe(1).f_locals.get("f", 2 * i)
        me, word, X = st.state(scene, boil, **k)
        q = s.X.get(layer)
        held = q is not None and q[0] == word and q[1].shape == X.shape and np.abs(X - q[1]).max() <= still
        s.held += held
        s.X[layer] = s.X[layer] if held else (word, X, f)
        s.L.setdefault(layer, []).append((f, s.X[layer][2]))
        cx, cy, z = path(s.lens, f) if len(s.lens) else (st.res[0] / 2, H / 2, 1.0)
        eye = lambda P: (st.px(P)[:, :2] - [cx, cy]) * z + [W / 2, H / 2]
        loc, look = (np.array(v, float) for v in st.cam[:2])
        ahead = (look - loc) / np.linalg.norm(look - loc)
        right = np.cross(ahead, [0, 0, 1.0])
        there = {}
        for o, p, *how in st.rigid + st.live:
            if not o.hidden:
                V = o.V if (o, p) in [q[:2] for q in st.rigid] else how[0](p.W, p.now).arr()[0] if len(p.W) == 1 else ()  # a ribbon, a letter that folds: made anew for every drawing, no joint says where it is
                a, b = (V.min(0), V.max(0)) if len(V) else (None, None)
                there.setdefault(p.name, []).extend([] if a is None else [[x, y, z] @ o.W[:3, :3].T + o.W[:3, 3] for x in (a[0], b[0]) for y in (a[1], b[1]) for z in (a[2], b[2])])
        me = sys._getframe(1).f_locals.get("s")
        s.gap = getattr(s, "gap", {})
        for i, who in enumerate(layer.split("+")) if hasattr(me, "floor") and layer not in me.FLY else ():  # the shadow and the grass before the feet lie where floor() says
            p = st.cast.get(who)
            if who not in there or who in me.FLY or (i and not hasattr(p, "feet")):  # a hat, a lamp: whoever carries it stands
                continue
            for q in [q for q, d in p.feet(p.W, p.now) if d] if hasattr(p, "feet") else [next(iter(p.W.values()))[:3, 3]]:
                (x0, y0), (_, y1) = st.px(np.array([q, [q[0], q[1], me.floor(q[0], q[1])]]))[:, :2]
                if not (-20 < x0 < W + 20 and y0 < H + 20):
                    continue
                s.gap.setdefault(who, {})[f] = max(float(y1 - y0), s.gap.get(who, {}).get(f, -9e9), key=abs) if f in s.gap.get(who, {}) else float(y1 - y0)
        s.alive = getattr(s, "alive", set()) | ({layer} if any(hasattr(st.cast[n], "crown") or hasattr(st.cast[n], "feet") for n in there) else set())
        for n, box in there.items():
            p = st.cast[n]
            J = np.array([T_[:3, 3] for T_ in p.W.values()] if len(p.W) > 1 or not (p.live and box) else [np.mean(box, 0)])
            front = p.W[getattr(p, "front", next(iter(p.W)))][:3, :3] @ [0, -1, 0]
            front = front / (np.linalg.norm(front) + 1e-9)
            feet = p.feet(p.W, p.now) if hasattr(p, "feet") else []
            s.seen = getattr(s, "seen", {})
            s.seen.setdefault(n, {})[f] = (eye(J), float(front @ right), float(front @ ahead), st.px(np.array([q for q, _ in feet]))[:, :2] if feet else None, [d for _, d in feet], eye(np.array([*J, *box])))


def watch(c):
    """one cut -> lines to print, and who is there at its two ends"""
    h, n = Watch(c), film.CUTS[c].n
    film.CUTS[c]().cels(h)
    seen, out, ends, way = getattr(h, "seen", {}), [], ({}, {}), ([], [])
    shown = lambda p: -20 < p[0] < W + 20 and -20 < p[1] < H + 20  # what feet do below the edge of a close-up is nobody's business
    for who, q in seen.items():
        F = sorted(q)
        off = lambda f: (q[f][5].max(0) < 0).any() or (q[f][5].min(0) > [W, H]).any()
        D = [(a, b, np.linalg.norm(q[b][0] - q[a][0], axis=1).max()) for a, b in zip(F, F[1:]) if b - a <= 8]
        for j, (a, b, d) in enumerate(D):
            near = max([x for *_, x in D[max(0, j - 3) : j] + D[j + 1 : j + 4]], default=0)
            if d > 1.9 * near + 0.024 * max(W, H) and not (off(a) and off(b)):
                out.append(f"{who} is there all at once on frame {b}" if off(a) else f"{who} is gone all at once after frame {a}" if off(b) else f"{who} jumps {d:.0f} px from frame {a} to {b}, around it {near:.0f}")
        slip = [(a, b, max([np.linalg.norm(y - x) for x, y, u, v in zip(q[a][3], q[b][3], q[a][4], q[b][4]) if u and v and shown(y)], default=0)) for a, b, _ in D if q[a][3] is not None and q[b][3] is not None and len(q[a][3]) == len(q[b][3])]
        slip = [t for t in slip if t[2] > 5 and not getattr(film.CUTS[c], "TRACK", ())]
        len(slip) > 2 and out.append(f"{who}: a foot on the ground slides up to {max(t[2] for t in slip):.0f} px a drawing, frames {slip[0][0]} to {slip[-1][1]} (right only if the ground runs along)")
        out_of = [f for f in F if off(f)]
        there = [f for f in F if f not in out_of]
        away = [f for f in out_of if there and there[0] < f < there[-1]]
        if not there:
            out.append(f"{who} is never in the picture")
        elif away:
            out.append(f"{who} is out of the picture from frame {away[0]} to {away[-1]}, and comes back")
        there and there[0] > F[0] and way[0].append(f"{who} on frame {there[0]}")
        there and there[-1] < F[-1] and way[1].append(f"{who} after frame {there[-1]}")
        for e, f, ok in ((0, F[0], F[0] < 8), (1, F[-1], F[-1] >= n - 8)):
            x, r, a = q[f][0][:, 0].mean() / W, q[f][1], q[f][2]
            x, r = (1 - x, -r) if getattr(film.CUTS[c], "FLIP", False) else (x, r)
            if ok and f not in out_of:
                ends[e][who] = ("left" if x < 0.38 else "right" if x > 0.62 else "middle") + (" looking " + ("right" if r > 0.45 else "left" if r < -0.45 else "away" if a > 0 else "at us"))
    for who, q in getattr(h, "gap", {}).items():
        far = {f: d for f, d in q.items() if abs(d) > 0.016 * H}
        if len(far) > 2:
            d = max(far.values(), key=abs)
            out.append(f"{who} is up to {abs(d):.0f} px {'over' if d > 0 else 'under'} the ground, frames {min(far)} to {max(far)}: its shadow lies elsewhere (SLOPE, floor(). Right only if it sits on something, or jumps)")
    still = []
    for layer, q in h.L.items():
        start = sorted({a for _, a in q})
        len(start) == 1 and still.append(layer.replace("+", " "))
        for a in start if layer in getattr(h, "alive", ()) else ():
            last = max(f for f, b in q if b == a)
            len(q) > 3 and last - a >= 36 and out.append(f"{layer} does not move at all from frame {a} to {last}")
    m = sum(map(len, h.L.values()))
    say = lambda e: ", ".join(f"{w} {t}" for w, t in e.items()) or "nobody"
    return f"{c}  {n} frames, {m} drawings, {h.held} of them held: about {max(1, round((m - h.held) * 0.8 / 60))} min\n     begins: {say(ends[0])}\n     ends:   {say(ends[1])}" + "".join(f"\n     {w} {', '.join(v)}" for w, v in zip(("comes in:", "goes out:"), way) if v) + (f"\n     never moves: {', '.join(still)}" if still else "") + "".join(f"\n   ! {t}" for t in out), ends


def flow(*cuts):
    L = list(cuts or film.CUTS)
    with ProcessPoolExecutor(min(len(L), max(1, (os.cpu_count() or 4) // 2)), multiprocessing.get_context("spawn")) as e:
        was = None
        for c, (text, (a, b)) in zip(L, e.map(watch, L)):
            if was:
                new = [f"{w} {'comes' if w in a else 'is gone'}" if (w in a) != (w in was[1]) else f"{w}: {was[1][w]} -> {a[w]}" for w in dict.fromkeys([*was[1], *a]) if was[1].get(w) != a.get(w)]
                print(f"  {was[0]} | {c}   " + ("; ".join(new) or "all as they were"))
            print(text, flush=True)
            was = c, b


def count():
    bad = [
        (c, len(files(c)), k.n)
        for c, k in film.CUTS.items()
        if [os.path.basename(f) for f in files(c)] != [f"{i:04d}.jpg" for i in range(k.n)]
    ]
    print("frames", sum(len(files(c)) for c in film.CUTS), "of", sum(k.n for k in film.CUTS.values()), "  wrong:", bad or "none")
    for c in film.CUTS:
        if not film.drawn(c) or film.stale(c):
            print(f"{c} is out of date: run.py {c}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:]) if sys.argv[1:] else print(__doc__)
