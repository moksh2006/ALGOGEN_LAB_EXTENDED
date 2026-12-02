"""Bug localisation and correction by searching small edits (mutation-based repair).

Each candidate is the submitted code with ONE small edit of a kind that typically breaks DP code:
  bound      loop/if comparison operator (< <= > >=) or loop bound replaced (n -> i, n -> n+1, ...)
  direction  loop direction reversed (0/1 vs unbounded in-place DP, wrong evaluation order)
  init       loop start value, initial/base value (0, 1, -1, INT_MAX, ...)
  index      subscript changed (i -> i-1, j -> i, w-wt -> w-wt-1, ...)
  minmax     max <-> min
  compare    comparison flipped inside an if (a < b -> a > b)
All candidates are compiled into one binary and run on every test; a candidate is accepted only if it
passes ALL tests (examples, edge cases and random inputs checked against the oracle). If no single
edit works, pairs of the most promising edits are tried. If nothing passes, no correction is claimed.
"""
import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import runner
from .cppcode import Function

PRIORITY = {"bound": 0, "index": 1, "init": 2, "direction": 3, "compare": 4, "minmax": 5, "literal": 6}


@dataclass
class Edit:
    start: int
    end: int
    new: str
    old: str
    line: int
    kind: str
    note: str

    def overlaps(self, o: "Edit") -> bool:
        return not (self.end <= o.start or o.end <= self.start)


@dataclass
class Repair:
    found: bool
    edits: List[Edit]
    code: str
    passed: int
    total: int
    alternatives: int
    tried: int
    original_passed: int
    log: List[str] = field(default_factory=list)


def mask(src: str) -> str:
    """Same length as src; comments and string/char literals replaced by spaces."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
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
        elif src[i] in "\"'":
            q = src[i]
            j = i + 1
            while j < n and src[j] != q:
                j += 2 if src[j] == "\\" else 1
            for k in range(i + 1, min(j, n)):
                out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


def line_of(src: str, pos: int) -> int:
    return src.count("\n", 0, pos) + 1


def _paren_end(s: str, open_idx: int) -> int:
    d = 0
    for k in range(open_idx, len(s)):
        if s[k] == "(":
            d += 1
        elif s[k] == ")":
            d -= 1
            if d == 0:
                return k
    return -1


def candidate_edits(src: str) -> List[Edit]:
    m = mask(src)
    edits: List[Edit] = []
    loop_vars = re.findall(r"\bfor\s*\(\s*(?:int|long long|long|size_t|auto)\s+([A-Za-z_]\w*)", m)
    loop_vars = list(dict.fromkeys(loop_vars))
    names = set(re.findall(r"\b([A-Za-z_]\w*)\b", m))

    def add(s, e, new, kind, note):
        old = src[s:e]
        if new != old:
            edits.append(Edit(s, e, new, old, line_of(src, s), kind, note))

    # ---- for-loop headers: condition, start value, direction
    for fm in re.finditer(r"\bfor\s*\(", m):
        po = fm.end() - 1
        pc = _paren_end(m, po)
        if pc < 0:
            continue
        head = m[po + 1:pc]
        parts = head.split(";")
        if len(parts) != 3:
            continue
        base = po + 1
        init, cond, inc = parts
        i0, c0, n0 = base, base + len(init) + 1, base + len(init) + len(cond) + 2
        im = re.match(r"\s*(?:int|long long|long|size_t|auto)?\s*([A-Za-z_]\w*)\s*=\s*(.+?)\s*$", init)
        cm = re.match(r"\s*([A-Za-z_]\w*)\s*(<=|>=|<|>|!=)\s*(.+?)\s*$", cond)
        if cm:
            var, op, bound = cm.group(1), cm.group(2), cm.group(3)
            ops = c0 + cond.index(op, cond.index(var) + len(var))
            for alt in {"<": ["<="], "<=": ["<"], ">": [">="], ">=": [">"], "!=": ["<", "<="]}[op]:
                add(ops, ops + len(op), alt, "bound", f"loop condition `{var} {op} ...` -> `{var} {alt} ...`")
            bs = c0 + cond.rindex(bound)
            alts = [f"{bound} + 1", f"{bound} - 1"]
            alts += [v for v in loop_vars if v != var and v != bound]
            alts += [f"{v} + 1" for v in loop_vars if v != var] + [f"{v} - 1" for v in loop_vars if v != var]
            for a in dict.fromkeys(alts):
                add(bs, bs + len(bound), a, "bound", f"loop bound `{var} {op} {bound}` -> `{var} {op} {a}`")
        if im:
            var, start = im.group(1), im.group(2)
            ss = i0 + init.rindex(start)
            alts = [f"{start} + 1", f"{start} - 1"] + [v for v in loop_vars if v != var] + [f"{v} + 1" for v in loop_vars if v != var]
            if re.fullmatch(r"-?\d+", start):
                alts = [str(int(start) + 1), str(int(start) - 1)] + alts[2:]
            for a in dict.fromkeys(alts):
                add(ss, ss + len(start), a, "init", f"loop start `{var} = {start}` -> `{var} = {a}`")
        if im and cm and im.group(1) == cm.group(1):
            var, start, op, bound = im.group(1), im.group(2), cm.group(2), cm.group(3)
            incs = inc.strip()
            typ = re.match(r"\s*((?:int|long long|long|size_t|auto)\s+)?", init).group(1) or ""
            if op in ("<", "<=") and re.fullmatch(rf"(\+\+{var}|{var}\+\+|{var}\s*\+=\s*1)", incs):
                hi = f"{bound} - 1" if op == "<" else bound
                new = f"{typ}{var} = {hi}; {var} >= {start}; {var}--"
                add(base, pc, new, "direction", f"loop over {var} reversed (count down instead of up)")
            if op in (">", ">=") and re.fullmatch(rf"(--{var}|{var}--|{var}\s*-=\s*1)", incs):
                lo = f"{bound} + 1" if op == ">" else bound
                new = f"{typ}{var} = {lo}; {var} <= {start}; {var}++"
                add(base, pc, new, "direction", f"loop over {var} reversed (count up instead of down)")

    # ---- if / while / ternary comparisons
    for im2 in re.finditer(r"\b(if|while)\s*\(", m):
        po = im2.end() - 1
        pc = _paren_end(m, po)
        if pc < 0:
            continue
        seg = m[po + 1:pc]
        for om in re.finditer(r"(?<![<>=!])(<=|>=|<|>)(?![<>=])", seg):
            pos = po + 1 + om.start()
            prev = seg[:om.start()].rstrip()
            if re.search(r"\b(vector|map|set|pair|unordered_map)\s*$", prev):
                continue
            op = om.group(1)
            swap = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}[op]
            strict = {"<": "<=", "<=": "<", ">": ">=", ">=": ">"}[op]
            add(pos, pos + len(op), swap, "compare", f"comparison `{op}` -> `{swap}`")
            add(pos, pos + len(op), strict, "bound", f"comparison `{op}` -> `{strict}`")

    # ---- subscripts
    for sm in re.finditer(r"\[([^\[\]]+)\]", m):
        expr = sm.group(1)
        es = sm.start(1)
        e = expr.strip()
        lead = len(expr) - len(expr.lstrip())
        es += lead
        sim = re.fullmatch(r"([A-Za-z_]\w*)(?:\s*([+-])\s*(\w+))?", e)
        if not sim:
            continue
        var, sign, off = sim.group(1), sim.group(2), sim.group(3)
        if var not in names or var in ("INT_MAX", "INT_MIN"):
            continue
        alts = []
        if sign is None:
            alts += [f"{var} - 1", f"{var} + 1"] + [v for v in loop_vars if v != var]
        else:
            if re.fullmatch(r"\d+", off):
                k = int(off)
                alts += [var if k == 1 else f"{var} {sign} {k - 1}", f"{var} {sign} {k + 1}"]
            else:
                alts += [var, f"{var} {sign} {off} - 1", f"{var} {sign} {off} + 1"]
            alts += [f"{v} {sign} {off}" for v in loop_vars if v != var]
        for a in dict.fromkeys(alts):
            add(es, es + len(e), a, "index", f"index `[{e}]` -> `[{a}]`")

    # ---- max <-> min
    for mm in re.finditer(r"\b(max|min)\s*\(", m):
        w = mm.group(1)
        add(mm.start(1), mm.end(1), "min" if w == "max" else "max", "minmax", f"`{w}` -> `{'min' if w == 'max' else 'max'}`")

    # ---- initial values / literals
    for lm in re.finditer(r"(?<![\w.])(-?\d+)(?![\w.])", m):
        s0 = lm.start(1)
        if m[max(0, s0 - 1)] == "]" or re.search(r"\[\s*$", m[:s0]):
            continue
        v = int(lm.group(1))
        alts = {v + 1, v - 1, 0, 1, -1} - {v}
        for a in sorted(alts):
            add(s0, lm.end(1), str(a), "literal", f"constant `{v}` -> `{a}`")
        if v != 0:
            add(s0, lm.end(1), "INT_MAX", "literal", f"constant `{v}` -> `INT_MAX`")
    for km in re.finditer(r"\b(INT_MAX|INT_MIN|LLONG_MAX|1e9)\b", m):
        for a in ("0", "-1", "1e9" if km.group(1) != "1e9" else "INT_MAX"):
            add(km.start(1), km.end(1), a, "init", f"`{km.group(1)}` -> `{a}`")

    # ---- base-case assignments: X[const] = <expr>;  ->  0 / 1 / a value read elsewhere
    for bm in re.finditer(r"\b([A-Za-z_]\w*)\s*((?:\[\s*\d+\s*\])+)\s*=(?!=)\s*([^;]+?)\s*;", m):
        rhs = bm.group(3)
        if re.fullmatch(r"-?\d+", rhs.strip()):
            continue                                   # plain literals are handled above
        rs = bm.start(3)
        for a in ("0", "1"):
            add(rs, rs + len(rhs), a, "init", f"base case `{bm.group(1)}{bm.group(2)} = {rhs}` -> `= {a}`")

    seen, out = set(), []
    for e in edits:
        k = (e.start, e.end, e.new)
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def apply(src: str, edits: List[Edit]) -> str:
    for e in sorted(edits, key=lambda x: -x.start):
        src = src[:e.start] + e.new + src[e.end:]
    return src


def _compile_robust(codes: List[str], fn: Function, workdir: Path, log: List[str]):
    """Compile all variants; drop the ones that do not compile (found from the error locations)."""
    alive = list(range(len(codes)))
    for _ in range(6):
        build = runner.compile_mutants([codes[k] for k in alive], fn, workdir)
        if build.ok:
            return build, alive
        src = (workdir / "mutants.cpp").read_text().split("\n")
        starts = [i for i, l in enumerate(src, 1) if l.startswith("namespace m")]
        bad = set()
        for ln in re.findall(r"mutants\.cpp:(\d+):\d+: error", build.log):
            ln = int(ln)
            idx = max([k for k, s in enumerate(starts) if s <= ln], default=None)
            if idx is not None:
                bad.add(idx)
        if not bad:
            log.append("mutant build failed for an unknown reason:\n" + build.log[-800:])
            return None, []
        alive = [a for k, a in enumerate(alive) if k not in bad]
        if not alive:
            return None, []
    return None, []


def search(src: str, fn: Function, cases: List[Dict[str, Any]], expected: List[Any],
           same: Callable[[Any, Any], bool], workdir: Path, original_passed: int,
           max_single: int = 600, max_pairs: int = 240) -> Repair:
    log: List[str] = []
    singles = candidate_edits(src)
    singles.sort(key=lambda e: (PRIORITY[e.kind], e.line))
    singles = singles[:max_single]
    log.append(f"{len(singles)} single-edit candidates")

    def evaluate(edit_sets: List[List[Edit]], tag: str):
        codes = [apply(src, es) for es in edit_sets]
        build, alive = _compile_robust(codes, fn, workdir / tag, log)
        results = []
        if build is None:
            return results
        for slot, k in enumerate(alive):
            outs = runner.run_mutant(build, slot, fn, cases)
            passed = sum(1 for o, x in zip(outs, expected) if o is not None and same(o, x))
            results.append((passed, edit_sets[k]))
        log.append(f"{tag}: {len(alive)}/{len(codes)} compiled")
        return results

    res = evaluate([[e] for e in singles], "single")
    total = len(cases)
    full = [r for r in res if r[0] == total]
    tried = len(res)
    if not full:
        promising = sorted([r for r in res if r[0] > original_passed], key=lambda r: -r[0])[:22]
        pairs = []
        for (p1, a), (p2, b) in itertools.combinations(promising, 2):
            if not a[0].overlaps(b[0]):
                pairs.append(a + b)
        pairs = pairs[:max_pairs]
        if pairs:
            log.append(f"no single edit passes; trying {len(pairs)} pairs")
            res2 = evaluate(pairs, "pairs")
            tried += len(res2)
            full = [r for r in res2 if r[0] == total]
    if not full:
        best = max(res, key=lambda r: r[0], default=(0, []))
        return Repair(False, best[1], apply(src, best[1]) if best[1] else src, best[0], total, 0, tried, original_passed, log)
    full.sort(key=lambda r: (len(r[1]), min(PRIORITY[e.kind] for e in r[1]),
                             sum(abs(len(e.new) - len(e.old)) for e in r[1])))
    best = full[0][1]
    return Repair(True, best, apply(src, best), total, total, len(full), tried, original_passed, log)