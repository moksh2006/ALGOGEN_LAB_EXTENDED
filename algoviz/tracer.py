"""Run C++ code under the ALGOGEN tracer and turn the raw events into a structured JSON trace of
visual operations ("ops"). The ops are what the Manim primitives consume.

Pipeline:  source --instrument.py--> hooks added --dpgen runner--> raw events (container reads/writes,
           map accesses, branches, loop iterations, calls/returns) --convert()--> ops

Op types (all carry "line" when it is known):
  array      {id, name, values, role}             1-D vector / string shown as a row of boxes
  table      {id, name, values}                    2-D vector shown as a grid
  map        {id, name}                            unordered_map / map shown as key -> value rows
  scalars    {values: {name: value}}               scalar parameters of the entry function
  resize     {id, values}                          push_back / resize of an array
  read       {id, idx, value}                      element access that no later op consumed
  write      {id, idx, old, new, deps, choice?}    element assignment; deps = cells read on that line
  swap       {id, i, j, vi, vj}                    two writes that exchange two elements
  branch     {kind, text, value, operands}         if / while condition and its result
  loop       {var, value, cond, text}              one loop-header evaluation (cond false = loop ends)
  call       {name, args}   return {name, value}   user function entry / exit (recursion)
  map_get    {id, key, hit, value}                 map lookup
  map_put    {id, key, old, new}                   map insert / update
  result     {value, cells}                        the function's answer
  error      {message}                             crash / out-of-bounds / timeout
"""
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import exprs
from .engine_path import cppcode, runner
from .instrument import instrument, mask

MAX_EVENTS = 60000


@dataclass
class Trace:
    ok: bool
    ops: List[Dict[str, Any]] = field(default_factory=list)
    result: Any = None
    status: str = ""
    error: str = ""
    notes: List[str] = field(default_factory=list)
    entry: Optional[str] = None
    params: List[Dict[str, str]] = field(default_factory=list)
    instrumented: bool = False

    def to_json(self) -> Dict[str, Any]:
        return {"ok": self.ok, "status": self.status, "error": self.error, "result": self.result,
                "entry": self.entry, "params": self.params, "notes": self.notes,
                "instrumented": self.instrumented, "ops": self.ops}


def clean_compiler_log(log: str) -> str:
    """Keep only the messages about the user's code, without temporary paths."""
    out = []
    for ln in log.splitlines():
        if "solution.cpp" in ln or ln.startswith(" ") and out:
            out.append(re.sub(r"^.*?solution\.cpp:", "line ", ln))
    return "\n".join(out[:30]) or "\n".join(log.splitlines()[-15:])


def unsupported(code: str) -> List[str]:
    """Constructs the tracer cannot see. They are reported, never silently animated."""
    m = mask(code)
    notes = []
    for mm in re.finditer(r"\b(?:int|long long|long|double|bool|char)\s+([A-Za-z_]\w*)\s*\[[^\]]*\]", m):
        notes.append(f"line {m.count(chr(10), 0, mm.start()) + 1}: C-style array '{mm.group(1)}' is not traced "
                     f"(use std::vector to see it in the video)")
    for kw, what in (("goto", "goto"), ("malloc", "malloc"), ("new ", "raw new"), ("set<", "std::set"),
                     ("deque<", "std::deque"), ("stack<", "std::stack"), ("queue<", "std::queue"),
                     ("priority_queue<", "std::priority_queue"), ("array<", "std::array")):
        for mm in re.finditer(r"\b" + re.escape(kw), m):
            notes.append(f"line {m.count(chr(10), 0, mm.start()) + 1}: {what} is not traced; "
                         f"its contents will not appear in the video")
            break
    return notes


def run(code: str, args: Dict[str, Any], workdir: Path, entry_hint: Optional[List[str]] = None) -> Trace:
    info = cppcode.analyse(code, entry_hint)
    fn = info.entry
    if fn is None:
        return Trace(False, status="no_function",
                     error="No function was found in the code. Write the algorithm as a function, e.g. "
                           "`int lengthOfLIS(vector<int>& nums) { ... }`.")
    missing = [p.name for p in fn.params if p.name not in args]
    if missing:
        return Trace(False, status="needs_input", entry=fn.name,
                     params=[{"name": p.name, "type": p.ctype} for p in fn.params],
                     error=f"Input values are needed for: {', '.join(missing)} (function {fn.name}).")
    for p in fn.params:
        if p.ctype not in cppcode.SUPPORTED:
            return Trace(False, status="unsupported", entry=fn.name,
                         error=f"Parameter '{p.name}' has type '{p.ctype}', which the tracer cannot read. Supported: "
                               "int, long long, double, bool, char, string, vector<...> and vector<vector<...>>.")
    notes = list(info.warnings) + unsupported(code)
    inst = instrument(code)
    notes += inst.notes
    driver = runner.make_trace_driver(fn)
    build = runner.compile_cpp(inst.code, driver, workdir / "instrumented", traced=True)
    instrumented = build.ok
    if not build.ok:
        plain = runner.compile_cpp(code, driver, workdir / "plain", traced=True)
        if not plain.ok:
            return Trace(False, status="compile_error", entry=fn.name,
                         error="The code does not compile:\n" + clean_compiler_log(plain.log))
        build = plain
        notes.append("Branch / loop / call hooks could not be added to this code, so only container reads and "
                     "writes are shown.")
    tr = runner.run_traced(build, fn, args)
    t = Trace(True, result=tr.result, status=tr.status, notes=notes, entry=fn.name, instrumented=instrumented,
              params=[{"name": p.name, "type": p.ctype} for p in fn.params])
    t.ops = convert(tr, code, inst.sites if instrumented else {}, fn, args)
    if tr.status == "timeout":
        t.error = "The program did not finish within the time limit (infinite loop?)."
    elif tr.status == "crash":
        t.error = "The program crashed: " + (tr.stderr.strip().splitlines() or ["(no message)"])[-1][:300]
    elif tr.status == "oob":
        t.error = "Out-of-bounds vector access (see the last step of the video)."
    if any(e.get("e") == "truncated" for e in tr.events):
        t.notes.append("The trace was cut off after 400 000 events; use a smaller input.")
    return t


# ---------------------------------------------------------------------------------- conversion
def convert(tr, code: str, sites: Dict[int, Any], fn, args: Dict[str, Any]) -> List[Dict[str, Any]]:
    ev = tr.events[:MAX_EVENTS]
    line_of = lambda e: tr.lines.get(e.get("ra")) if e.get("ra") else None
    src_lines = code.replace("\t", "    ").replace("\r\n", "\n").split("\n")
    names_by_line = cppcode.container_names(code)

    # ---- containers: which ones are used, their names, rows of tables
    info: Dict[int, Dict[str, Any]] = {}
    parent: Dict[int, Tuple[int, int]] = {}
    used = Counter()
    for e in ev:
        t = e.get("e")
        if t == "new":
            info[e["id"]] = {"leaf": e.get("leaf", 1), "vals": list(e.get("vals", [])), "line": line_of(e),
                             "param": e.get("param"), "map": False}
        elif t == "newmap":
            info[e["id"]] = {"leaf": 1, "vals": [], "line": line_of(e), "param": None, "map": True}
        elif t == "link":
            parent[e["id"]] = (e["parent"], e["idx"])
        elif t in ("rd", "wr", "len", "mrd", "mwr"):
            used[e["id"]] += 1
    for cid in list(used):
        if cid in parent:
            used[parent[cid][0]] += used[cid]

    per_line = Counter()
    for cid in sorted(info):
        c = info[cid]
        if c["param"]:
            c["name"] = c["param"].split("[")[0]
            continue
        cands = names_by_line.get(c["line"] or -1, [])
        if cands:
            c["name"] = cands[per_line[c["line"]] % len(cands)]
            per_line[c["line"]] += 1
        elif c["line"] is None and cid not in parent:
            # a by-value copy of a parameter made when the function was called
            same = [o for o in info.values() if o.get("param") and o["vals"] == c["vals"] and o["leaf"] == c["leaf"]]
            c["name"] = same[0]["param"] if same else f"v{cid}"
        else:
            c["name"] = f"v{cid}"

    def logical(cid: int, i) -> Tuple[int, List[Any]]:
        if cid in parent:
            p, r = parent[cid]
            return p, [r, i]
        return cid, [i]

    # ---- environment for evaluating source expressions (labels only)
    values: Dict[int, Any] = {}           # displayed container id -> python list / list of lists / dict
    name_of: Dict[int, str] = {}
    scalars: Dict[str, Any] = {p.name: args[p.name] for p in fn.params if p.kind == "scalar"}
    strings: Dict[str, Any] = {p.name: args[p.name] for p in fn.params if p.kind == "str"}
    loopvars: Dict[str, Any] = {}
    local_vals: Dict[str, Any] = {}           # scalar variables reported by dpt::var hooks
    frames: List[Dict[str, Any]] = []
    decls = simple_decls(code)

    def env() -> Dict[str, Any]:
        e: Dict[str, Any] = {}
        e.update({k: list(v) for k, v in strings.items()})
        for cid, v in values.items():
            e[name_of[cid]] = v
        e.update(scalars)
        if frames:
            e.update(frames[-1]["args"])
        e.update({k: v for k, v in local_vals.items() if isinstance(v, (int, float, bool, str))})
        e.update(loopvars)
        for name, expr in decls.items():
            if name not in e:
                v = exprs.evaluate(expr, e)
                if v is not None:
                    e[name] = v
        return e

    ops: List[Dict[str, Any]] = []
    pending_reads: List[Dict[str, Any]] = []
    shown: set = set()
    pending_tables: Dict[int, int] = {}       # parent id -> number of linked rows

    def emit(op):
        ops.append(op)

    assign_re = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:\[[^\]]*\]\s*)+(?:[-+*/%]?=)(?!=)")

    def assign_target(line):
        if not line or line > len(src_lines):
            return None
        m = assign_re.match(src_lines[line - 1])
        return m.group(1) if m else None

    def make_write(line, reads, cid, idx, old, new, unchanged=False):
        # C++17 evaluates the right-hand side first, so the last access of the target is the assignment itself
        deps = list(reads)
        for k in range(len(deps) - 1, -1, -1):
            if deps[k]["id"] == cid and deps[k]["idx"] == idx:
                del deps[k]
                break
        op = {"op": "write", "id": cid, "idx": idx, "old": old, "new": new, "line": line,
              "deps": [{"id": r["id"], "idx": r["idx"], "value": r["value"]} for r in deps]}
        if unchanged:
            op["unchanged"] = True
        ch = choice_for(src_lines, line, env())
        if ch:
            op["choice"] = ch
        return op

    def settle(keep_line=None):
        """Pending reads of finished lines become either an assignment that kept the value
        (the tracer only logs changes) or plain accesses."""
        keep = [r for r in pending_reads if keep_line is not None and r.get("line") == keep_line]
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        order = []
        for r in pending_reads:
            if keep_line is not None and r.get("line") == keep_line:
                continue
            if r.get("line") not in groups:
                order.append(r.get("line"))
            groups.setdefault(r.get("line"), []).append(r)
        pending_reads[:] = keep
        for ln in order:
            g = groups[ln]
            tname = assign_target(ln)
            tgt = next((r for r in reversed(g) if tname and name_of.get(r["id"]) == tname), None)
            if tgt is not None:
                emit(make_write(ln, g, tgt["id"], tgt["idx"], tgt["value"], tgt["value"], unchanged=True))
            else:
                for r in g:
                    emit(r)

    def flush_reads():
        settle(None)

    def take_reads(line) -> List[Dict[str, Any]]:
        settle(line)
        mine = list(pending_reads)
        pending_reads.clear()
        return mine

    def show_table(pid: int):
        rows = sorted([cid for cid, (p, _) in parent.items() if p == pid and cid in info], key=lambda c: parent[c][1])
        grid = [list(info[r]["vals"]) for r in rows]
        values[pid] = grid
        name_of[pid] = info[pid]["name"]
        emit({"op": "table", "id": pid, "name": info[pid]["name"], "values": [list(r) for r in grid],
              "line": info[pid]["line"]})
        shown.add(pid)

    # input strings and scalar parameters first
    for p in fn.params:
        if p.kind == "str":
            emit({"op": "array", "id": f"s:{p.name}", "name": p.name, "values": list(args[p.name]), "role": "input",
                  "line": fn.line})
    if scalars:
        emit({"op": "scalars", "values": dict(scalars), "line": fn.line})

    seen_lp: Dict[int, int] = defaultdict(int)
    for e in ev:
        t = e.get("e")
        line = line_of(e)
        if t in ("new", "newmap"):
            cid = e["id"]
            c = info[cid]
            if not used[cid]:
                continue
            if t == "newmap":
                values[cid] = {}
                name_of[cid] = c["name"]
                emit({"op": "map", "id": cid, "name": c["name"], "line": line})
                shown.add(cid)
            elif c["leaf"] and cid not in parent:
                values[cid] = list(c["vals"])
                name_of[cid] = c["name"]
                emit({"op": "array", "id": cid, "name": c["name"], "values": list(c["vals"]),
                      "role": "input" if c["param"] else "data", "line": line})
                shown.add(cid)
            elif not c["leaf"]:
                pending_tables[cid] = 0
            continue
        if t == "link":
            continue
        # a table is shown once its rows are linked (first event after construction)
        for pid in list(pending_tables):
            del pending_tables[pid]
            show_table(pid)
        if t == "rd":
            cid, idx = logical(e["id"], e["i"])
            if cid not in shown:
                continue
            settle(line)
            pending_reads.append({"op": "read", "id": cid, "idx": idx, "value": e.get("v"), "line": line})
        elif t == "wr":
            cid, idx = logical(e["id"], e["i"])
            if cid not in shown:
                continue
            deps = take_reads(line)
            op = make_write(line, deps, cid, idx, e.get("old"), e.get("new"))
            emit(op)
            set_value(values, cid, idx, e.get("new"))
        elif t == "len":
            cid = e["id"]
            if cid in shown and cid not in parent:
                flush_reads()
                values[cid] = list(e.get("vals", []))
                emit({"op": "resize", "id": cid, "values": list(e.get("vals", [])), "line": line})
        elif t == "mrd":
            if e["id"] not in shown:
                continue
            flush_reads()
            emit({"op": "map_get", "id": e["id"], "key": e.get("k"), "hit": bool(e.get("hit")),
                  "value": e.get("v"), "line": line, "how": e.get("how")})
        elif t == "mwr":
            if e["id"] not in shown:
                continue
            flush_reads()
            values[e["id"]][key_of(e.get("k"))] = e.get("new")
            put = {"op": "map_put", "id": e["id"], "key": e.get("k"), "old": e.get("old"), "new": e.get("new"),
                   "line": line}
            if frames and frames[-1].get("children"):
                # memoised recursion: the stored value was computed from the calls this frame made
                put["deps"] = [{"key": c["key"], "value": c["value"]} for c in frames[-1]["children"]
                               if c["key"] is not None]
            emit(put)
        elif t == "br":
            s = sites.get(e["s"])
            if not s:
                continue
            operands = take_reads(s.line)
            emit({"op": "branch", "kind": s.kind, "text": s.text, "value": bool(e["v"]), "line": s.line,
                  "operands": [{"id": r["id"], "idx": r["idx"], "value": r["value"]} for r in operands],
                  "detail": condition_detail(s.text, env(), name_of, values, strings)})
        elif t == "lp":
            s = sites.get(e["s"])
            if not s:
                continue
            flush_reads()
            if s.var and "x" in e:
                loopvars[s.var] = e["x"]
            seen_lp[e["s"]] += 1
            emit({"op": "loop", "var": s.var, "value": e.get("x"), "cond": bool(e["v"]), "text": s.text,
                  "line": s.line, "site": s.id})
        elif t == "var":
            s = sites.get(e["s"])
            if not s or not s.var:
                continue
            deps = take_reads(s.line)
            ch = choice_for(src_lines, s.line, env()) if "max" in s.text or "min" in s.text else None
            old = local_vals.get(s.var)
            new = e.get("x")
            if isinstance(new, str) and s.var not in strings:
                new = key_of(new)
            op = {"op": "set", "name": s.var, "value": new, "old": old, "first": s.var not in local_vals,
                  "stmt": s.text, "line": s.line,
                  "deps": [{"id": r["id"], "idx": r["idx"], "value": r["value"]} for r in deps]}
            if ch:
                op["choice"] = ch
            calc = arithmetic(s.text, s.var, old, new, env())
            if calc:
                op["calc"] = calc
            local_vals[s.var] = new
            if s.var in loopvars:
                loopvars[s.var] = new
            emit(op)
        elif t == "fn":
            s = sites.get(e["s"])
            if not s:
                continue
            flush_reads()
            a = dict(zip(s.params, e.get("a", [])))
            frames.append({"name": s.text, "args": a})
            emit({"op": "call", "name": s.text, "args": a, "line": s.line, "depth": len(frames)})
        elif t == "rv":
            s = sites.get(e["s"])
            if s and frames:
                frames[-1]["ret"] = e.get("x")
                frames[-1]["ret_line"] = s.line
                lines_pending = [r.get("line") for r in pending_reads]
                last = lines_pending[-1] if lines_pending else None
                frames[-1]["ret_reads"] = take_reads(last) if last is not None else []
        elif t == "fx":
            s = sites.get(e["s"])
            if not s or not frames:
                continue
            f = frames.pop()
            if frames:
                first = next(iter(f["args"].values()), None) if len(f["args"]) == 1 else (
                    "(" + ",".join(str(v) for v in f["args"].values()) + ")" if f["args"] else None)
                frames[-1].setdefault("children", []).append({"key": first, "value": f.get("ret")})
            cells = [{"id": r["id"], "idx": r["idx"], "value": r["value"]} for r in f.get("ret_reads", [])]
            flush_reads()
            emit({"op": "return", "name": f["name"], "args": f["args"], "value": f.get("ret"),
                  "line": f.get("ret_line"), "depth": len(frames) + 1, "cells": cells})
            if not frames:
                loopvars.clear()
        elif t == "oob":
            flush_reads()
            cid, idx = logical(e["id"], e["i"])
            nm = info.get(e["id"], {}).get("name", "?")
            if e["id"] in parent:
                nm = info.get(parent[e["id"]][0], {}).get("name", nm)
            emit({"op": "error", "line": line,
                  "message": f"out-of-bounds access: {nm} index {e['i']} but size is {e.get('n')}"})
        elif t == "result":
            emit({"op": "result", "value": e.get("value"), "line": None, "cells": []})

    flush_reads()
    return postprocess(ops, src_lines)


ASSIGN_OP = re.compile(r"^\s*(?:[\w:<>\s]+?\s)?([A-Za-z_]\w*)\s*(<<=|>>=|[-+*/%&|^]?=)\s*(.+)$")


def arithmetic(stmt: str, name: str, old, new, env) -> Optional[str]:
    """'avg += nums[i]' -> '0 + 1 = 1' (only when the right-hand side can be evaluated)."""
    st = stmt.strip().rstrip(";")
    if st in (name + "++", "++" + name):
        return f"{fmt_v(old)} + 1 = {fmt_v(new)}"
    if st in (name + "--", "--" + name):
        return f"{fmt_v(old)} - 1 = {fmt_v(new)}"
    m = ASSIGN_OP.match(st)
    if not m or m.group(1) != name:
        return None
    op, rhs = m.group(2), m.group(3)
    v = exprs.evaluate(rhs, env)
    if v is None or isinstance(v, (list, dict)):
        return None
    if op == "=":
        return None if re.fullmatch(r"-?\d+", rhs.strip()) else f"{fmt_v(v)}"
    if old is None:
        return None
    return f"{fmt_v(old)} {op[:-1]} {fmt_v(v)} = {fmt_v(new)}"


def fmt_v(v):
    from .primitives_fmt import fmt
    return fmt(v)


def key_of(k):
    if isinstance(k, str) and re.fullmatch(r"-?\d+", k):
        return int(k)
    return k


def set_value(values, cid, idx, v):
    try:
        if len(idx) == 1:
            values[cid][idx[0]] = v
        else:
            values[cid][idx[0]][idx[1]] = v
    except (KeyError, IndexError, TypeError):
        pass


def simple_decls(code: str) -> Dict[str, str]:
    """`int n = nums.size();` -> {'n': 'nums.size()'} for variables that are never reassigned."""
    m = mask(code)
    out = {}
    for d in re.finditer(r"\b(?:const\s+)?(?:int|long long|long|size_t|unsigned)\s+([A-Za-z_]\w*)\s*=\s*([^;,{]+);", m):
        name, expr = d.group(1), code[d.start(2):d.end(2)]
        rest = m[:d.start()] + m[d.end():]
        if re.search(r"\b%s\s*(\+\+|--|[-+*/%%]?=(?!=))" % re.escape(name), rest) or \
           re.search(r"(\+\+|--)\s*%s\b" % re.escape(name), rest):
            continue
        out[name] = expr.strip()
    return out


def choice_for(src_lines, line, env) -> Optional[Dict[str, Any]]:
    """For `x = max(a, b)` / `min(...)`: the candidate expressions and their values (if evaluable)."""
    if not line or line > len(src_lines):
        return None
    text = src_lines[line - 1].split("//")[0]
    if "=" not in text:
        return None
    rhs = text.split("=", 1)[1]
    ca = exprs.call_args(rhs)
    if not ca or len(ca[1]) < 2:
        return None
    kind, args = ca
    cands = [{"expr": " ".join(a.split()), "value": exprs.evaluate(a, env)} for a in args]
    return {"kind": kind, "candidates": cands}


SUB_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\[")


def condition_detail(text: str, env, name_of, values, strings) -> Dict[str, Any]:
    """Values of the two sides of a simple comparison and the array cells a condition looks at."""
    out: Dict[str, Any] = {}
    m = re.match(r"^(.*?)\s*(<=|>=|==|!=|<|>)\s*(.*)$", text)
    if m and "&&" not in text and "||" not in text:
        lv, rv = exprs.evaluate(m.group(1), env), exprs.evaluate(m.group(3), env)
        if lv is not None and rv is not None:
            out = {"left": m.group(1).strip(), "op": m.group(2), "right": m.group(3).strip(), "lv": lv, "rv": rv}
    cells = []
    by_name = {v: k for k, v in name_of.items()}
    for sm in SUB_RE.finditer(text):
        name = sm.group(1)
        i, depth = sm.end() - 1, 0
        for k in range(i, len(text)):
            if text[k] == "[":
                depth += 1
            elif text[k] == "]":
                depth -= 1
                if depth == 0:
                    break
        idx = exprs.evaluate(text[i + 1:k], env)
        if isinstance(idx, int):
            if name in strings:
                cells.append({"id": f"s:{name}", "idx": [idx]})
            elif name in by_name and isinstance(values.get(by_name[name]), list):
                cells.append({"id": by_name[name], "idx": [idx]})
    out["cells"] = cells
    return out


def postprocess(ops: List[Dict[str, Any]], src_lines) -> List[Dict[str, Any]]:
    """Generic rules: merge exchanged writes into swaps; attach the cells read on a return line to the result."""
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(ops):
        op = ops[i]
        if op["op"] == "write" and len(op["idx"]) == 1:
            # find the next write (skipping reads) on the same container within 2 lines
            j = i + 1
            while j < len(ops) and ops[j]["op"] == "read":
                j += 1
            nxt = ops[j] if j < len(ops) else None
            if (nxt and nxt["op"] == "write" and nxt["id"] == op["id"] and len(nxt["idx"]) == 1
                    and nxt["idx"] != op["idx"] and op["new"] == nxt["old"] and nxt["new"] == op["old"]
                    and op.get("line") and nxt.get("line") and abs(nxt["line"] - op["line"]) <= 2):
                out.append({"op": "swap", "id": op["id"], "i": op["idx"][0], "j": nxt["idx"][0],
                            "vi": op["old"], "vj": nxt["old"], "line": op["line"]})
                i = j + 1
                continue
        if (op["op"] == "map_get" and op.get("how") == "[]" and i + 1 < len(ops) and ops[i + 1]["op"] == "map_put"
                and ops[i + 1]["id"] == op["id"] and ops[i + 1]["key"] == op["key"]):
            i += 1                      # `m[k] = v`: the access is part of the insertion, not a lookup
            continue
        out.append(op)
        i += 1
    # the result: cells read on the entry function's last return line
    res = next((o for o in reversed(out) if o["op"] == "result"), None)
    if res is not None:
        ret = next((o for o in reversed(out) if o["op"] == "return" and o.get("depth") == 1), None)
        if ret and ret.get("line"):
            res["line"] = ret["line"]
        if ret and ret.get("cells"):
            res["cells"] = ret["cells"]
        else:
            k = len(out) - 1
            while k >= 0 and out[k]["op"] in ("read", "result", "return"):
                k -= 1
            tail = [o for o in out[k + 1:] if o["op"] == "read"]
            res["cells"] = [{"id": o["id"], "idx": o["idx"], "value": o["value"]} for o in tail]
    return out