"""Insert control-flow hooks into C++ source so the tracer also records branches, loop iterations,
function calls (with their scalar arguments) and return values.

Only insertions are made and none of them contains a newline, so every line number of the submitted
code stays the same. Each hook carries a *site* number; `Instrumented.sites` maps it back to the line,
the kind of construct and its source text.

    if (cond)               ->  if (dpt::br(7, (cond)))
    while (cond)            ->  while (dpt::br(8, (cond)))
    for (int i = 0; c; ++i) ->  for (int i = 0; dpt::loop(9, i, (c)); ++i)
    int f(int i, int j) {   ->  int f(int i, int j) { dpt::Frame dpt_frame_(10, i, j);
    return expr;            ->  return dpt::ret(10, expr);          (scalar return types only)

Constructs that are left alone (and reported in `notes`): range-based for loops, `if constexpr`,
if/switch with an init-statement, and anything inside string literals or comments.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SCALARS = {"int", "long", "long long", "unsigned", "unsigned int", "size_t", "bool", "double", "float",
           "char", "string", "std::string", "long double", "unsigned long long", "int64_t", "uint64_t"}
KEYWORDS = {"if", "for", "while", "switch", "return", "else", "do", "catch", "sizeof", "new", "delete"}


@dataclass
class Site:
    id: int
    line: int
    kind: str                 # if | while | for | fn | ret | var
    text: str                 # condition / loop header / function name
    var: Optional[str] = None # loop variable / assigned scalar variable
    params: List[str] = field(default_factory=list)   # fn: scalar parameter names


@dataclass
class Instrumented:
    code: str
    sites: Dict[int, Site]
    notes: List[str]


def mask(src: str) -> str:
    """Same length as src; comments and the contents of string / char literals become spaces
    (newlines are kept), so regexes and bracket matching only see real code."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            for k in range(i + 1, min(j, n)):
                out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def _match(m: str, i: int, open_c: str = "(", close_c: str = ")") -> int:
    depth = 0
    for k in range(i, len(m)):
        if m[k] == open_c:
            depth += 1
        elif m[k] == close_c:
            depth -= 1
            if depth == 0:
                return k
    return -1


def _top_level(m: str, a: int, b: int, ch: str) -> List[int]:
    """Positions of `ch` in m[a:b] that are not nested in (), [] or {}."""
    out, depth = [], 0
    for k in range(a, b):
        c = m[k]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        elif c == ch and depth == 0:
            out.append(k)
    return out


def _line(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def _norm_type(t: str) -> str:
    t = re.sub(r"\b(static|inline|virtual|constexpr|const|public|private|protected)\b\s*:?", " ", t)
    return re.sub(r"\s+", " ", t).strip()


FUNC_RE = re.compile(r"(?P<ret>[A-Za-z_][\w:<>,\s\*&]*?)\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<params>[^()]*)\)"
                     r"\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>\s]+?)?\s*\{")
LAMBDA_RE = re.compile(r"\]\s*(?:\([^()]*\))?\s*(?:mutable\s*)?(?:->\s*[\w:<>\s]+?)?\s*\{")


def _params(s: str) -> List[Tuple[str, str]]:
    out, depth, cur = [], 0, ""
    for c in s:
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    if cur.strip():
        out.append(cur)
    res = []
    for p in out:
        p = p.split("=")[0].strip()
        m = re.match(r"(.*?)([A-Za-z_]\w*)\s*$", p)
        if m:
            res.append((_norm_type(m.group(1).replace("&", " ")), m.group(2)))
    return res


def instrument(src: str) -> Instrumented:
    src = src.replace("\t", "    ").replace("\r\n", "\n")
    m = mask(src)
    inserts: List[Tuple[int, str]] = []          # (position, text) -- applied right to left
    sites: Dict[int, Site] = {}
    notes: List[str] = []

    def new_site(**kw) -> int:
        sid = len(sites) + 1
        sites[sid] = Site(id=sid, **kw)
        return sid

    # ---------------------------------------------------------------- if / while / for
    for km in re.finditer(r"(?<![\w.])(if|while|for)\b", m):
        kw = km.group(1)
        j = km.end()
        while j < len(m) and m[j] in " \n":
            j += 1
        if j >= len(m) or m[j] != "(":
            if kw == "if" and m.startswith("constexpr", j):
                notes.append(f"line {_line(src, km.start())}: 'if constexpr' is not visualised")
            continue
        close = _match(m, j)
        if close < 0:
            continue
        inner_a, inner_b = j + 1, close
        line = _line(src, km.start())
        semis = _top_level(m, inner_a, inner_b, ";")
        if kw in ("if", "while"):
            if semis:
                notes.append(f"line {line}: {kw} with an init-statement is not visualised")
                continue
            text = src[inner_a:inner_b].strip()
            if re.match(r"\s*(auto|int|long|bool|const|unsigned|size_t|double|char)\b\s*[A-Za-z_]\w*\s*=", text):
                notes.append(f"line {line}: declaration inside a condition is not visualised")
                continue
            sid = new_site(line=line, kind=kw, text=" ".join(text.split()))
            inserts += [(inner_a, f"dpt::br({sid}, ("), (inner_b, "))")]
        else:  # for
            if len(semis) != 2:
                if _top_level(m, inner_a, inner_b, ":"):
                    notes.append(f"line {line}: range-based for loop: its iterations are not shown "
                                 f"(element reads inside it are)")
                continue
            init = src[inner_a:semis[0]]
            cond = src[semis[0] + 1:semis[1]]
            var = None
            vm = re.search(r"([A-Za-z_]\w*)\s*=(?!=)", init)
            if vm:
                var = vm.group(1)
            else:
                vm = re.match(r"\s*([A-Za-z_]\w*)\s*(<=|>=|<|>|!=)", cond)
                var = vm.group(1) if vm else None
            header = " ".join(src[inner_a:inner_b].split())
            sid = new_site(line=line, kind="for", text=header, var=var)
            c = cond.strip() or "true"
            hook = f" dpt::loop({sid}, {var}, ({c}))" if var else f" dpt::loop0({sid}, ({c}))"
            # replace the condition text: delete it by inserting the hook and blanking the original
            inserts.append((semis[0] + 1, hook + " /*" if cond.strip() else hook))
            if cond.strip():
                inserts.append((semis[1], "*/"))
    # ---------------------------------------------------------------- functions
    scalar_params: set = set()
    lambda_spans = []
    for lm in LAMBDA_RE.finditer(m):
        ob = lm.end() - 1
        lambda_spans.append((ob, _match(m, ob, "{", "}")))
    for fm in FUNC_RE.finditer(m):
        name = fm.group("name")
        ret = _norm_type(fm.group("ret"))
        if name in KEYWORDS or not ret or ret.split()[-1] in KEYWORDS or ret in ("else", "return", "new", "main"):
            continue
        if name == "main":
            continue
        ob = fm.end() - 1
        cb = _match(m, ob, "{", "}")
        if cb < 0:
            continue
        params = _params(fm.group("params"))
        scal = [(t, n) for t, n in params if t in SCALARS or t.replace("std::", "") in SCALARS]
        scalar_params.update(n for _, n in scal)
        line = _line(src, fm.start("name"))
        sid = new_site(line=line, kind="fn", text=name, params=[n for _, n in scal])
        args = "".join(f", {n}" for _, n in scal)
        inserts.append((ob + 1, f" dpt::Frame dpt_frame_({sid}{args});"))
        if ret.replace("std::", "") in SCALARS:
            for rm in re.finditer(r"(?<![\w.])return\b", m[ob:cb]):
                p = ob + rm.start()
                if any(a < p < b for a, b in lambda_spans if a > ob):
                    continue
                e = p + len("return")
                semi = _top_level(m, e, cb, ";")
                if not semi or not m[e:semi[0]].strip():
                    continue
                rsid = new_site(line=_line(src, p), kind="ret", text=name)
                inserts += [(e, f" dpt::ret({rsid}, ("), (semi[0], "))")]
    inserts += _scalar_hooks(src, m, new_site, scalar_params)
    code = src
    for pos, text in sorted(inserts, key=lambda t: t[0], reverse=True):
        code = code[:pos] + text + code[pos:]
    return Instrumented(code=code, sites=sites, notes=notes)


# ------------------------------------------------------------------------ scalar variables
DECL_RE = re.compile(r"(?<![\w.:])(?:(?:const|static)\s+)*(?:unsigned\s+|signed\s+)?"
                     r"(long\s+long|long\s+double|long|int|short|double|float|bool|char|size_t|"
                     r"std::string|string|auto|int64_t|uint64_t)\s+(?=[A-Za-z_])")
ASSIGN_RE = re.compile(r"(?<![\w.>\]])(\+\+|--)?\s*([A-Za-z_]\w*)\s*(\+\+|--|<<=|>>=|[-+*/%&|^]?=(?!=))")


def _paren_depth(m: str) -> List[int]:
    depth, out = 0, []
    for c in m:
        if c == "(":
            depth += 1
        out.append(depth)
        if c == ")":
            depth = max(0, depth - 1)
    return out


def _scalar_hooks(src: str, m: str, new_site, params: set) -> List[Tuple[int, str]]:
    """Report every value a scalar variable takes:
         int avg = 0;          ->  int avg = 0; dpt::var(12, avg);
         avg += nums[i];       ->  { avg += nums[i]; dpt::var(13, avg); }
    (the braces keep a single-statement loop / if body a single statement). Only statements are
    changed, never expressions inside for headers or conditions."""
    depth = _paren_depth(m)
    inserts: List[Tuple[int, str]] = []
    tracked = set(params)
    # declarations with an initializer (outside any parentheses: not parameters, not for headers)
    for dm in DECL_RE.finditer(m):
        if depth[dm.start()] != 0:
            continue
        end = _top_level(m, dm.end(), len(m), ";")
        if not end:
            continue
        semi = end[0]
        body = m[dm.end():semi]
        if "(" in body.split("=")[0] or "[" in body.split("=")[0] or "{" in body and "=" not in body:
            continue                                   # function declaration / array / lambda body
        names = []
        for part in _split_top(body):
            nm = re.match(r"\s*\**&?\s*([A-Za-z_]\w*)\s*(=|\{)", part)
            if nm and not re.match(r"\s*\[", part.split("=", 1)[-1] if "=" in part else ""):
                names.append(nm.group(1))
        if not names:
            continue
        line = _line(src, dm.start())
        hooks = ""
        for n in names:
            tracked.add(n)
            sid = new_site(line=line, kind="var", text=" ".join(src[dm.start():semi].split()), var=n)
            hooks += f" dpt::var({sid}, {n});"
        inserts.append((semi + 1, hooks))
    # assignment statements to tracked names
    for am in ASSIGN_RE.finditer(m):
        name = am.group(2)
        if name not in tracked or depth[am.start()] != 0:
            continue
        if am.group(1) and am.group(3) in ("++", "--"):
            continue
        start = am.start() + (len(am.group(0)) - len(am.group(0).lstrip()))
        k = start - 1
        while k >= 0 and m[k] in " \n":
            k -= 1
        before = m[max(0, k - 3):k + 1]
        if not (k < 0 or m[k] in ";{})" or before.endswith("else") or before.endswith("do")):
            continue                                   # part of a larger expression
        if m[k] == ")" and k >= 0:
            # `x) name = ...` only counts after an if / for / while header
            o = _open_paren(m, k)
            head = m[max(0, o - 8):o].rstrip()
            if not re.search(r"\b(if|for|while)$", head):
                continue
        semis = _top_level(m, start, len(m), ";")
        if not semis:
            continue
        semi = semis[0]
        line = _line(src, start)
        sid = new_site(line=line, kind="var", text=" ".join(src[start:semi].split()), var=name)
        inserts += [(start, "{ "), (semi + 1, f" dpt::var({sid}, {name}); }}")]
    return inserts


def _split_top(s: str) -> List[str]:
    out, depth, cur = [], 0, ""
    for c in s:
        if c in "([{<":
            depth += 1
        elif c in ")]}>":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    out.append(cur)
    return out


def _open_paren(m: str, close: int) -> int:
    depth = 0
    for k in range(close, -1, -1):
        if m[k] == ")":
            depth += 1
        elif m[k] == "(":
            depth -= 1
            if depth == 0:
                return k
    return 0