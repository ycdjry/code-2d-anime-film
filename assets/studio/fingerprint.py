"""What is a cut made from, and what is in a drawing? Fingerprints of both, so that a run makes again only what has changed.
fingerprint() follows names from a method of the cut through the files of the studio, as text: comments, docstrings and line breaks do not count. It says whether a cut must be
gone through at all. inside() takes apart what a drawing is made from, as it is in memory: Stage.state() asks it whether this one drawing is still the same."""

import ast, functools, glob, hashlib, os
import numpy as np
from comp import HERE, PAINT

DRAWS = "geo", "passes", "cel", "stage"  # the programs every drawing goes through


def made(n):
    """names that a statement makes or changes: NAME = .., NAME[..] = .., NAME.update(..)"""
    out, inner = set(), {id(w) for t in ast.walk(n) for g in getattr(t, "generators", ()) for w in ast.walk(g.target)}
    for t in ast.walk(n):
        t = t.value.func if isinstance(t, ast.Expr) and isinstance(t.value, ast.Call) else t if isinstance(getattr(t, "ctx", None), ast.Store) else None
        while isinstance(t, (ast.Subscript, ast.Attribute)):
            t = t.value
        if isinstance(t, ast.Name) and id(t) not in inner:
            out.add(t.id)
    return out


@functools.lru_cache(None)
def read(m):
    """a file of the studio: its top names -> the statements that make them, its imports, the files it takes everything from"""
    p = f"{HERE}/{m}.py"
    if not os.path.exists(p):
        return None
    tree, D, I, S = ast.parse(open(p, encoding="utf-8").read()), {}, {}, []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and len(n.body) > 1 and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            n.body.pop(0)
    for n in tree.body:
        if isinstance(n, ast.ImportFrom):
            for q in n.names:
                S.append(n.module) if q.name == "*" else I.update({q.asname or q.name: (n.module, q.name)})
        elif isinstance(n, ast.Import):
            I.update({q.asname or q.name: (q.name, None) for q in n.names})
        else:
            for q in [n.name] if hasattr(n, "name") else sorted(made(n)):
                D.setdefault(q, []).append(n)
    return D, I, S


@functools.lru_cache(None)
def find(m, name, deep=0):
    """where a name used in file m is made: (file, name); (file, None) for a file itself"""
    f = read(m)
    if not f or deep > 9:
        return None
    if name in f[0]:
        return m, name
    if name in f[1]:
        q, n = f[1][name]
        return find(q, n, deep + 1) if n else read(q) and (q, None)
    return next((r for q in f[2] if (r := find(q, name, deep + 1))), None)


@functools.lru_cache(None)
def members(m, k):
    """what a class has, with what it inherits: name -> (file, statement). Empty for anything else"""
    q = {}
    for n in read(m)[0][k]:
        if isinstance(n, ast.ClassDef):
            for b in reversed(n.bases):
                r = isinstance(b, ast.Name) and find(m, b.id)
                r and r[1] and q.update(members(*r))
            own = {v: (m, t) for t in n.body for v in ([t.name] if hasattr(t, "name") else sorted(made(t)))}
            q.update({"super." + v: [*q.get("super." + v, ()), q[v]] for v in own if v in q})  # what it overrides, for super().cels(h)
            q.update(own)
    return q


@functools.lru_cache(None)
def fingerprint(cut, part):
    """the text of one method of a cut, cels or shoot, and of everything it leads to. For shoot also the paintings it names"""
    seen, out, words = set(), [str(cut.n)], set()

    def walk(m, node, has):
        if id(node) in seen:
            return
        seen.add(id(node))
        out.append(ast.dump(node))
        done = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Attribute):
                if n.attr in has:  # s.leaf
                    walk(*has[n.attr], has)
                if isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "super":
                    [walk(*x, has) for x in has.get("super." + n.attr, ())]
                r = isinstance(n.value, ast.Name) and find(m, n.value.id)
                if r and r[1] is None:  # fx.water
                    done.add(id(n.value))
                    go(r[0], n.attr, has)
                elif r and n.attr in (q := members(*r)):  # C01.CREST
                    done.add(id(n.value))
                    walk(*q[n.attr], q)
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                words.add(n.value.lstrip("-"))
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and id(n) not in done:
                go(m, n.id, has)

    def go(m, name, has):
        r = find(m, name)
        for n in read(r[0])[0][r[1]] if r and r[1] else ():
            walk(r[0], n, members(*r) or has)

    m, k = cut.__module__, cut.__name__
    if k in read(m)[0]:
        has = members(m, k)
        part in has and walk(*has[part], has)
        for q, n in (v for w, v in has.items() if w[:6] != "super.") if part == "shoot" else ():
            isinstance(n, ast.FunctionDef) or walk(q, n, has)
    else:  # made in a loop or a function: then everything counts
        out += [open(p, encoding="utf-8").read() for p in sorted(glob.glob(f"{HERE}/*.py"))]
    for p in sorted(glob.glob(f"{PAINT}/*.*")) if part == "shoot" else ():
        n = os.path.splitext(os.path.basename(p))[0]
        if k not in read(m)[0] or any(w == n or (len(w) > 2 and w in n) for w in words):
            out.append(n + hashlib.sha1(open(p, "rb").read()).hexdigest())
    return hashlib.sha1("\n".join(out).encode()).hexdigest()


def saved(was={}):
    """has a file of the studio or a painting been saved since this was asked the last time?"""
    now = {p: os.path.getmtime(p) for p in glob.glob(f"{HERE}/*.py") + glob.glob(f"{PAINT}/*.*") if os.path.exists(p)}
    new = bool(was) and now != was
    was.clear(), was.update(now)
    return new


@functools.lru_cache(None)
def engine():
    """of the programs that draw: with one of them changed every drawing is out of date. A new light in cel.LIGHT is no such change"""
    return hashlib.sha1("".join(ast.dump(n) for m in DRAWS for q, L in read(m)[0].items() if q != "LIGHT" for n in L).encode()).hexdigest()


def _own(m):
    """a file of the film, or a kit: what it does counts. Of the engine, and of all other programs, only the name does"""
    return m == "__main__" or (m not in DRAWS and os.path.exists(f"{HERE}/{m}.py"))


def inside(v, word, num, paint=int, seen=None):
    """takes v apart. word: what is the same or not, num: all its numbers. A function is its program and everything it holds or uses.
    paint(i): a whole number that may be a material -> what that looks like"""
    seen = set() if seen is None else seen
    go = lambda x: inside(x, word, num, paint, seen)
    if v is None or isinstance(v, (bool, str, bytes)):
        word.append(v)
    elif isinstance(v, (int, np.integer)):
        word.append(paint(v))
    elif isinstance(v, (float, np.floating)):
        num.append(np.array([v], float))
    elif isinstance(v, np.ndarray):
        word.append(v.shape)
        if v.dtype.kind == "f":
            num.append(v.ravel().astype(float))
        elif v.dtype.kind in "iub":
            word.append(hashlib.sha1(np.ascontiguousarray(v).tobytes()).hexdigest() if v.size > 64 else [paint(i) for i in v.ravel().tolist()])
    elif isinstance(v, (set, frozenset)):
        word.append(sorted(map(repr, v)))
    elif id(v) in seen:
        pass
    elif isinstance(v, (dict, list, tuple)):
        seen.add(id(v))
        word.append(len(v))
        for k, x in sorted(v.items(), key=lambda q: str(q[0])) if isinstance(v, dict) else enumerate(v):
            isinstance(v, dict) and word.append(str(k))
            go(x)
    else:
        seen.add(id(v))
        f = getattr(v, "__func__", getattr(v, "py_func", v))
        word.append(getattr(f, "__qualname__", type(f).__qualname__))
        if hasattr(v, "__self__") and _own(type(v.__self__).__module__):
            go(vars(v.__self__))
        if hasattr(f, "func") and hasattr(f, "keywords"):  # partial
            go([f.func, f.args, f.keywords])
        elif hasattr(f, "__code__") and _own(f.__module__):
            names = []
            word.append(_code(f.__code__, names))
            go([f.__defaults__, f.__kwdefaults__])
            for c in f.__closure__ or ():
                try:
                    go(c.cell_contents)
                except ValueError:  # not filled yet
                    pass
            [go(f.__globals__[n]) for n in sorted(set(names)) if n in f.__globals__]
        elif not hasattr(f, "__code__") and not isinstance(f, type) and _own(type(f).__module__) and hasattr(f, "__dict__"):
            go(vars(f))


def _code(c, names):
    """a program without the lines it stands on"""
    names += c.co_names
    return [c.co_code, c.co_names, [_code(k, names) if hasattr(k, "co_code") else sorted(map(repr, k)) if isinstance(k, frozenset) else repr(k) for k in c.co_consts]]
