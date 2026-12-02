"""Turn a raw execution trace (runner.TraceRun) into DP-level structure.

Everything here is derived from what the code actually did:
  containers   inputs (parameters), DP tables (written after creation), memo maps; names come
               from the declarations in the source line that created them
  steps        WRITE (state changed; with the states/inputs read to compute it), EVAL (states read,
               nothing changed: a comparison or a candidate that did not win), MEMO (cache check:
               hit or miss), INIT (table created with its initial values), OOB (crash)
  dependencies prerequisite state -> dependent state, from reads (and, for recursion, from the
               state each child call returned) -> registry + dependency graph (dp_lab)
  stale reads  a state read before its final value was written (it changes later)
  summary      state shape, technique (tabulation / memoization), base cases, dependency offsets,
               evaluation order
"""
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cppcode import CodeInfo, container_names

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dp_lab.registry import StateRegistry                      # noqa: E402
from dp_lab.graph import DependencyGraph                        # noqa: E402
from dp_lab.toposort import find_cycle, kahn_topological_sort   # noqa: E402

Cell = Tuple[int, Tuple[Any, ...]]      # (logical container id, index tuple)


@dataclass
class Container:
    id: int
    name: str
    kind: str                 # input | dp | map | aux
    shape: Tuple[int, ...]    # (n,) or (rows, cols) ; maps: ()
    is_map: bool = False
    param: Optional[str] = None
    line: Optional[int] = None
    init: Dict[Tuple[Any, ...], Any] = field(default_factory=dict)
    final: Dict[Tuple[Any, ...], Any] = field(default_factory=dict)
    writes: int = 0
    reads: int = 0

    def label(self, idx: Tuple[Any, ...]) -> str:
        if self.is_map:
            return f"{self.name}[{idx[0]}]"
        return self.name + "".join(f"[{i}]" for i in idx)


@dataclass
class Read:
    cell: Cell
    value: Any
    line: Optional[int]
    seq: int
    stale: bool = False
    child: bool = False       # value came back from a recursive call
    ra: str = ""              # call site (same call site again = next loop iteration)


@dataclass
class Step:
    kind: str                 # INIT | WRITE | EVAL | MEMO | OOB
    line: Optional[int]
    seq: int
    targets: List[Tuple[Cell, Any, Any]] = field(default_factory=list)   # (cell, old, new)
    reads: List[Read] = field(default_factory=list)
    stack: List[str] = field(default_factory=list)
    hit: Optional[bool] = None
    note: str = ""
    extra_lines: List[int] = field(default_factory=list)


@dataclass
class Analysis:
    containers: Dict[int, Container]
    main: Optional[int]
    steps: List[Step]
    result: Any
    status: str
    technique: str
    recursion: bool
    deps: Dict[Cell, List[Cell]]
    order: List[Cell]
    registry: StateRegistry
    graph: DependencyGraph
    cycle: Optional[List[Any]]
    stale_reads: List[Read]
    summary: Dict[str, Any]
    max_depth: int = 0
    truncated: bool = False

    def label(self, cell: Cell) -> str:
        return self.containers[cell[0]].label(cell[1])


def _key(v: Any) -> Any:
    if isinstance(v, str) and re.fullmatch(r"-?\d+", v):
        return int(v)
    return v


def analyse_trace(run, code: str, info: CodeInfo) -> Analysis:
    ev = run.events
    line_of = lambda e: run.lines.get(e.get("ra")) if e.get("ra") else None
    names_by_line = container_names(code)

    # ------------------------------------------------------------ containers
    raw: Dict[int, Dict[str, Any]] = {}
    parent: Dict[int, Tuple[int, int]] = {}
    for e in ev:
        t = e.get("e")
        if t == "new":
            raw[e["id"]] = {"leaf": e.get("leaf", 1), "vals": e.get("vals", []), "line": line_of(e),
                            "param": e.get("param"), "map": False, "used": 0}
        elif t == "newmap":
            raw[e["id"]] = {"leaf": 1, "vals": [], "line": line_of(e), "param": None, "map": True, "used": 0}
        elif t == "link":
            parent[e["id"]] = (e["parent"], e["idx"])

    def logical(cid: int, i: Any) -> Cell:
        if cid in parent:
            p, r = parent[cid]
            return (p, (r, i))
        return (cid, (i,))

    for e in ev:
        if e.get("e") in ("rd", "wr", "mrd", "mwr"):
            cid = e["id"]
            top = parent[cid][0] if cid in parent else cid
            if top in raw:
                raw[top]["used"] += 1
    # names: params by name; others from the declaration on their creation line
    cont: Dict[int, Container] = {}
    by_line: Dict[int, List[int]] = defaultdict(list)
    for cid, r in raw.items():
        if cid in parent:
            continue
        if r["param"]:
            continue
        if r["used"] or any(p == cid for p, _ in parent.values()):
            by_line[r["line"]].append(cid)
    decl_maps = [n for (_l, t, n) in info.containers if "map" in t]
    for cid, r in raw.items():
        if cid in parent:
            continue
        name = r["param"]
        if not name:
            cands = names_by_line.get(r["line"], []) if r["line"] else []
            pos = by_line.get(r["line"], []).index(cid) if cid in by_line.get(r["line"], []) else -1
            if 0 <= pos < len(cands):
                name = cands[pos]
            elif r["map"] and decl_maps:
                name = decl_maps.pop(0)
            else:
                name = f"v{cid}"
        cont[cid] = Container(cid, name, "input" if r["param"] else "aux", (), is_map=r["map"],
                              param=r["param"], line=r["line"])
    # shapes and initial values
    rows: Dict[int, List[int]] = defaultdict(list)
    for cid, (p, idx) in parent.items():
        rows[p].append(cid)
    for cid, c in cont.items():
        if c.is_map:
            continue
        if raw[cid]["leaf"]:
            c.shape = (len(raw[cid]["vals"]),)
            c.init = {(i,): v for i, v in enumerate(raw[cid]["vals"])}
        else:
            kids = sorted(rows.get(cid, []), key=lambda k: parent[k][1])
            ncols = max((len(raw[k]["vals"]) for k in kids if k in raw), default=0)
            c.shape = (len(kids), ncols)
            for k in kids:
                for j, v in enumerate(raw[k]["vals"]):
                    c.init[(parent[k][1], j)] = v
        c.final = dict(c.init)

    # ------------------------------------------------------------ steps
    steps: List[Step] = []
    pending: List[Read] = []
    stack: List[Dict[str, Any]] = []      # frames: {"fn", "line", "state", "children"}
    root_children: List[Cell] = []
    last_line: Optional[int] = None
    max_depth = 0
    status = run.status

    def top_children():
        return stack[-1]["children"] if stack else root_children

    def cur_stack():
        return [f"{f['fn']}" + (f" ({f['state_label']})" if f.get("state_label") else "") for f in stack]

    def note_state(cell: Cell):
        if stack:
            stack[-1]["state"] = cell
            cont_ = cont.get(cell[0])
            if cont_:
                stack[-1]["state_label"] = cont_.label(cell[1])

    def flush(reason: str):
        nonlocal pending
        dp_reads = [r for r in pending if cont.get(r.cell[0]) and cont[r.cell[0]].kind != "input"]
        kids = top_children()
        if dp_reads or kids:
            reads = list(pending) + [Read(c, cont[c[0]].final.get(c[1]), None, -1, child=True) for c in kids]
            steps.append(Step("EVAL", dp_reads[0].line if dp_reads else (pending[-1].line if pending else None),
                              (pending[-1].seq if pending else 0), reads=reads, stack=cur_stack()))
            kids.clear()
        pending = []

    first_write_seen = set()
    for seq, e in enumerate(ev):
        t = e.get("e")
        if t in ("rd", "mrd"):
            cell = logical(e["id"], _key(e["k"]) if t == "mrd" else e["i"])
            if cell[0] not in cont:
                continue
            ln = line_of(e)
            cont[cell[0]].reads += 1
            if t == "mrd" and e.get("how") in ("count", "find", "contains"):
                if pending:
                    flush("memo")
                steps.append(Step("MEMO", ln, seq, reads=[Read(cell, e.get("v"), ln, seq)], stack=cur_stack(),
                                  hit=bool(e.get("hit"))))
                note_state(cell)
                last_line = ln
                continue
            ra = e.get("ra", "")
            if pending and (any(p.ra == ra for p in pending) or
                            (last_line is not None and ln is not None and ln < last_line)):
                flush("loop")          # same call site again, or jumped back: next loop iteration
            pending.append(Read(cell, e.get("v"), ln, seq, ra=ra))
            note_state(cell)
            last_line = ln
        elif t in ("wr", "mwr"):
            cell = logical(e["id"], _key(e["k"]) if t == "mwr" else e["i"])
            if cell[0] not in cont:
                continue
            c = cont[cell[0]]
            c.writes += 1
            c.final[cell[1]] = e.get("new")
            ln = line_of(e)
            # several cells changed in the same sync -> one step
            if steps and steps[-1].kind == "WRITE" and steps[-1].seq == seq - 1 and not pending:
                steps[-1].targets.append((cell, e.get("old"), e.get("new")))
                steps[-1].seq = seq
                continue
            kids = top_children()
            reads = list(pending) + [Read(k, cont[k[0]].final.get(k[1]), None, -1, child=True) for k in kids]
            kids.clear()
            steps.append(Step("WRITE", ln, seq, targets=[(cell, e.get("old"), e.get("new"))], reads=reads,
                              stack=cur_stack()))
            pending = []
            note_state(cell)
            last_line = ln
        elif t == "len":
            cid = e["id"]
            top = parent[cid][0] if cid in parent else cid
            if top in cont and not cont[top].is_map:
                c = cont[top]
                vals = e.get("vals", [])
                if cid in parent:
                    r = parent[cid][1]
                    for j, v in enumerate(vals):
                        c.final[(r, j)] = v
                    c.shape = (max(c.shape[0], r + 1), max(c.shape[1] if len(c.shape) > 1 else 0, len(vals)))
                else:
                    c.final = {(i,): v for i, v in enumerate(vals)}
                    c.shape = (len(vals),)
                c.writes += 1
        elif t == "call":
            if pending:
                flush("call")
            name = run.funcs.get(e["fn"], "f")
            if name == "Solution":
                continue
            stack.append({"fn": name, "line": line_of(e), "state": None, "children": []})
            max_depth = max(max_depth, len(stack))
            last_line = None
        elif t == "ret":
            name = run.funcs.get(e["fn"], "f")
            if name == "Solution" or not stack:
                continue
            if pending:
                flush("ret")
            fr = stack.pop()
            if fr["state"] is not None:
                top_children().append(fr["state"])
            last_line = None
        elif t == "oob":
            cell = logical(e["id"], e["i"])
            if pending:
                flush("oob")
            steps.append(Step("OOB", line_of(e), seq, reads=[Read(cell, None, line_of(e), seq)], stack=cur_stack(),
                              note=f"index {e['i']} with size {e['n']}"))
            status = "oob"
    if pending:
        flush("end")

    # ------------------------------------------------------------ classify containers
    for c in cont.values():
        if c.param:
            c.kind = "input"
        elif c.writes or c.is_map:
            c.kind = "map" if c.is_map else "dp"
    dps = [c for c in cont.values() if c.kind in ("dp", "map")]
    main = max(dps, key=lambda c: (c.writes + c.reads, -c.id)).id if dps else None
    for c in cont.values():
        if c.kind == "aux" and c.reads:
            c.kind = "dp"        # read-only table built by the code (e.g. a copy) - still a state store

    # ------------------------------------------------------------ steps: drop noise, merge re-reads
    is_state = lambda cell: cont[cell[0]].kind in ("dp", "map")
    cleaned: List[Step] = []
    for s in steps:
        if s.kind == "EVAL":
            st = [r for r in s.reads if is_state(r.cell)]
            if not st:
                continue
            if cleaned and cleaned[-1].kind in ("WRITE", "EVAL", "MEMO") and \
                    {r.cell for r in st} <= ({t[0] for t in cleaned[-1].targets} | {r.cell for r in cleaned[-1].reads}):
                if s.line and s.line not in cleaned[-1].extra_lines and s.line != cleaned[-1].line:
                    cleaned[-1].extra_lines.append(s.line)
                continue
        cleaned.append(s)
    steps = cleaned
    # INIT steps: one per DP table, at its creation
    inits = []
    for c in cont.values():
        if c.kind == "dp" and not c.is_map and c.init:
            first = next((k for k, s in enumerate(steps) if any(t[0][0] == c.id for t in s.targets) or
                          any(r.cell[0] == c.id for r in s.reads)), len(steps))
            inits.append((first, Step("INIT", c.line, -1, targets=[((c.id, idx), None, v) for idx, v in sorted(c.init.items())],
                                      note=c.name)))
    for pos, st in sorted(inits, key=lambda x: -x[0]):
        steps.insert(pos, st)

    # ------------------------------------------------------------ stale reads
    last_write_seq: Dict[Cell, int] = {}
    for s in steps:
        if s.kind == "WRITE":
            for cell, _, _ in s.targets:
                last_write_seq[cell] = s.seq
    stale = []
    for s in steps:
        targets = {t[0] for t in s.targets}
        for r in s.reads:
            if r.child or not is_state(r.cell) or r.cell in targets or s.kind == "MEMO" or r.value is None:
                continue
            if last_write_seq.get(r.cell, -1) > r.seq:
                r.stale = True
                stale.append(r)

    # ------------------------------------------------------------ dependency graph
    deps: Dict[Cell, List[Cell]] = defaultdict(list)
    order: List[Cell] = []
    for s in steps:
        if s.kind != "WRITE":
            continue
        for cell, _, _ in s.targets:
            if cell not in order:
                order.append(cell)
            for r in s.reads:
                if is_state(r.cell) and r.cell != cell and r.cell not in deps[cell]:
                    deps[cell].append(r.cell)
    reg = StateRegistry()
    g = DependencyGraph()
    states = []
    for c in cont.values():
        if c.kind in ("dp", "map"):
            for idx in sorted(set(c.init) | set(c.final), key=lambda x: tuple(str(v) for v in x)):
                states.append((c.id, idx))
    for cell in order + [d for v in deps.values() for d in v]:
        if cell not in states:
            states.append(cell)
    for cell in states:
        reg.get_or_create(cell, cont[cell[0]].label(cell[1]))
        g.add_node(cell)
    for cell, ds in deps.items():
        for d in ds:
            g.add_edge(d, cell)
    cycle = find_cycle(g)

    # ------------------------------------------------------------ empirical summary
    summary = _summarise(cont, main, steps, deps, order, stack_seen=max_depth > 0, info=info)
    technique = summary["technique"]
    truncated = any(e.get("e") == "truncated" for e in ev)
    return Analysis(cont, main, steps, run.result, status, technique, max_depth > 1 or bool(info.recursion), dict(deps), order, reg, g,
                    cycle, stale, summary, max_depth, truncated)


def _summarise(cont, main, steps, deps, order, stack_seen, info) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    out["technique"] = ("memoization (top-down recursion with a cache)" if stack_seen and any(
        c.kind == "map" or c.kind == "dp" for c in cont.values()) and info.recursion else
        "tabulation (bottom-up loops filling a table)" if main is not None else "no DP table detected")
    if main is None:
        return out
    m = cont[main]
    out["state"] = (f"{m.name}[key] in a hash map" if m.is_map else
                    f"{m.name}" + "".join(f"[{d}]" for d in ("i", "j", "k")[:len(m.shape)]) +
                    f"  (shape {' x '.join(map(str, m.shape))})")
    # base cases: states that keep their initial value or are written without reading other states
    base = []
    for s in steps:
        if s.kind == "WRITE":
            for cell, _, new in s.targets:
                if cell[0] == main and not [r for r in s.reads if cont[r.cell[0]].kind in ("dp", "map") and r.cell != cell]:
                    base.append((m.label(cell[1]), new))
    out["base_written"] = base[:8]
    untouched = [idx for idx in m.init if not any(t[0] == (main, idx) for s in steps if s.kind == "WRITE" for t in s.targets)]
    read_untouched = sorted({r.cell[1] for s in steps for r in s.reads if r.cell[0] == main and r.cell[1] in untouched})
    out["base_initial"] = [(m.label(i), m.init[i]) for i in read_untouched][:8]
    # dependency offsets
    offs = Counter()
    for cell, ds in deps.items():
        if cell[0] != main:
            continue
        for d in ds:
            if d[0] != main or m.is_map:
                continue
            try:
                offs[tuple(a - b for a, b in zip(d[1], cell[1]))] += 1
            except TypeError:
                pass
    out["offsets"] = offs.most_common(8)
    out["distinct_offsets"] = len(offs)
    # evaluation order of the main table
    seq = [c[1] for c in order if c[0] == main]
    kind = "other"
    if seq and not m.is_map:
        if len(m.shape) == 1:
            idx = [s[0] for s in seq]
            kind = "left to right (increasing index)" if idx == sorted(idx) else (
                "right to left (decreasing index)" if idx == sorted(idx, reverse=True) else "non-monotone")
        elif len(m.shape) == 2:
            kind = "row by row, left to right" if seq == sorted(seq) else (
                "column by column" if seq == sorted(seq, key=lambda x: (x[1], x[0])) else "other order")
    elif m.is_map:
        kind = "on demand (recursion decides the order)"
    out["order"] = kind
    out["n_writes"] = sum(1 for s in steps if s.kind == "WRITE")
    return out


def describe_offsets(a: Analysis) -> str:
    s = a.summary
    if a.main is None:
        return "no DP table was written"
    m = a.containers[a.main]
    if m.is_map:
        return "states are computed from the values returned by recursive calls"
    offs = s.get("offsets", [])
    if not offs:
        return "no state reads another state (only base values)"
    dims = ("i", "j", "k")
    def fmt(o):
        parts = []
        for d, x in zip(dims, o):
            parts.append(d if x == 0 else f"{d}{x:+d}")
        return f"{m.name}[" + "][".join(parts) + "]"
    if s.get("distinct_offsets", 0) > 6 and len(m.shape) == 1:
        neg = all(o[0][0] < 0 for o in offs)
        return f"{m.name}[i] reads many earlier entries {m.name}[j], j {'<' if neg else '!='} i (variable offsets)"
    return "reads " + ", ".join(f"{fmt(o)} ({n}x)" for o, n in offs[:5]) + (" ..." if len(offs) > 5 else "")