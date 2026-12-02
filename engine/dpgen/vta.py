"""Build an ALGOGEN VTA 5.0 trace (for renderer/manim_renderer.py) from an Analysis.

Generic: the layout is chosen from the DP state shape found in the trace, not from the problem.
  main view (table)  1-D table: input rows of the same length + the DP row(s); 2-D table: the grid;
                     memo map: one row of keys
  code panel         the submitted (or corrected) code, current line highlighted
  HashMap panel      state key -> value (all states if few, else the most recently touched)
  DAG panel          prerequisite -> dependent edges from the trace (only if small enough to read)
  call stack         for recursion
  comment box        what the line did, with the values read and written
Frames per step: INIT 1, WRITE 2 (compute, store) or 1 without state reads, EVAL 1, MEMO 1, OOB 1,
then result / bug / reconstruction frames.
"""
import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .analysis import Analysis, Cell, Read, Step

MAX_HASH_ROWS = 24
MAX_DAG_NODES = 24
MAX_ARROWS = 6
STACK_ROWS = 3
MAX_COLS = 20

STYLES = {
    "elementStyles": {
        "current_cell": {"backgroundColor": "#F59E0B", "borderColor": "#FDE68A"},
        "prereq_cell": {"backgroundColor": "#0EA5E9", "borderColor": "#7DD3FC"},
        "input_cell": {"backgroundColor": "#475569", "borderColor": "#94A3B8"},
        "stale_cell": {"backgroundColor": "#DC2626", "borderColor": "#FCA5A5"},
        "written_cell": {"backgroundColor": "#16A34A", "borderColor": "#86EFAC"},
        "init_cell": {"backgroundColor": "#334155", "borderColor": "#64748B"},
        "answer_cell": {"backgroundColor": "#DB2777", "borderColor": "#F9A8D4"},
        "pending_node": {"backgroundColor": "#475569", "textColor": "#F8FAFC", "borderColor": "#94A3B8"},
        "current_node": {"backgroundColor": "#F59E0B", "textColor": "#F8FAFC", "borderColor": "#FDE68A"},
        "prereq_node": {"backgroundColor": "#0EA5E9", "textColor": "#F8FAFC", "borderColor": "#7DD3FC"},
        "stale_node": {"backgroundColor": "#DC2626", "textColor": "#F8FAFC", "borderColor": "#FCA5A5"},
        "done_node": {"backgroundColor": "#16A34A", "textColor": "#F8FAFC", "borderColor": "#86EFAC"},
        "answer_node": {"backgroundColor": "#DB2777", "textColor": "#F8FAFC", "borderColor": "#F9A8D4"},
    },
    "edgeStyles": {
        "dep_edge": {"stroke": "#64748B", "textColor": "#0F172A", "strokeWidth": 2},
        "active_edge": {"stroke": "#38BDF8", "textColor": "#0F172A", "strokeWidth": 5},
        "stale_edge": {"stroke": "#F87171", "textColor": "#0F172A", "strokeWidth": 5},
        "answer_edge": {"stroke": "#F472B6", "textColor": "#0F172A", "strokeWidth": 5},
    },
    "tempStyles": {"dep_arrow": {"color": "#38BDF8", "strokeWidth": 3.5},
                   "dep_stale": {"color": "#F87171", "strokeWidth": 3.5}},
}


def fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, int) and abs(v) >= 10 ** 8:
        return "INF" if v > 0 else "-INF"
    return str(v)


@dataclass
class VideoSpec:
    title: str
    phase_prefix: str               # "A: original code" / "B: corrected code"
    code: str
    args: Dict[str, Any]
    expected: Any = None
    show_stale: bool = False        # mark stale reads as bug evidence
    bug_frames: List[Tuple[int, str]] = field(default_factory=list)   # (line, text) after the run
    reconstruct: bool = False
    intro: List[str] = field(default_factory=list)                     # comment texts before the run
    final_note: str = ""
    result_line: Optional[int] = None


class Builder:
    def __init__(self, a: Analysis, spec: VideoSpec):
        self.a, self.spec = a, spec
        self.deltas: List[Dict] = []
        self.events: List[Dict] = []
        self.code_lines = [l.rstrip().replace("\t", "    ") for l in spec.code.split("\n")]
        while self.code_lines and not self.code_lines[-1].strip():
            self.code_lines.pop()
        self.code_lines = [l if len(l) <= 72 else l[:69] + "..." for l in self.code_lines]
        self._pending: List[Dict] = []
        self.written = set()
        self._shown_stack = None
        self.input_items: List[str] = []
        self._restore: List[Dict] = []
        self._layout()

    # ------------------------------------------------------------------ layout
    def _layout(self):
        a = self.a
        self.main = a.containers.get(a.main) if a.main is not None else None
        self.rows: Dict[int, int] = {}            # container id -> table row (1-D layouts)
        self.cols: Dict[Any, int] = {}             # map key -> column
        self.row_headers: List[str] = []
        self.col_headers: List[str] = []
        self.data: List[List[Any]] = []
        self.table_inputs = set()
        m = self.main
        if m is None:
            self.data = [["-"]]
            return
        if m.is_map:
            keys = sorted(m.final.keys(), key=lambda k: (str(type(k[0])), k[0]))[:MAX_COLS]
            self.cols = {k[0]: c for c, k in enumerate(keys)}
            self.col_headers = [str(k[0]) for k in keys]
            self.row_headers = [m.name]
            self.data = [[None] * len(keys)]
            self.kind = "map"
        elif len(m.shape) == 2:
            R, C = m.shape
            self.row_headers = [f"i={r}" for r in range(R)]
            self.col_headers = [f"j={c}" for c in range(C)]
            self.data = [[None] * C for _ in range(R)]
            self.kind = "2d"
        else:
            L = m.shape[0]
            inputs = [c for c in a.containers.values() if c.kind == "input" and len(c.shape) == 1 and c.shape[0] == L]
            others = [c for c in a.containers.values() if c.kind == "dp" and c.id != m.id and len(c.shape) == 1
                      and c.shape[0] == L and not c.is_map]
            order = inputs + [m] + others
            for r, c in enumerate(order):
                self.rows[c.id] = r
                self.row_headers.append(c.name)
                self.data.append([c.init.get((i,)) if c.kind == "input" else None for i in range(L)])
                if c.kind == "input":
                    self.table_inputs.add(c.id)
            self.col_headers = [f"i={i}" for i in range(L)]
            self.kind = "1d"

    def pos(self, cell: Cell) -> Optional[Dict[str, int]]:
        cid, idx = cell
        if self.main is None:
            return None
        if self.kind == "map":
            if cid == self.main.id and idx[0] in self.cols:
                return {"row": 0, "col": self.cols[idx[0]]}
            return None
        if self.kind == "2d":
            if cid == self.main.id and len(idx) == 2:
                return {"row": idx[0], "col": idx[1]}
            return None
        if cid in self.rows and len(idx) == 1 and idx[0] < len(self.data[0]):
            return {"row": self.rows[cid], "col": idx[0]}
        return None

    def is_state(self, cell: Cell) -> bool:
        return self.a.containers[cell[0]].kind in ("dp", "map")

    # ------------------------------------------------------------------ panels
    def states(self) -> List[Cell]:
        if self.main is None:
            return []
        m = self.main
        keys = sorted(set(m.init) | set(m.final), key=lambda k: tuple((str(type(x)), x) for x in k))
        return [(m.id, k) for k in keys]

    def node_id(self, cell: Cell) -> str:
        return self.a.label(cell)

    def dag_nodes(self) -> List[Cell]:
        sts = [c for c in self.states() if c in self.a.deps or any(c in v for v in self.a.deps.values())]
        return sts if 0 < len(sts) <= MAX_DAG_NODES else []

    def stage(self) -> Dict[Cell, int]:
        nodes = self.dag_nodes()
        if self.kind == "2d":
            return {c: c[1][0] for c in nodes}
        depth: Dict[Cell, int] = {}
        if self.a.cycle is None:
            for c in self.a.order:
                if c in nodes:
                    depth[c] = 1 + max([depth.get(d, 0) for d in self.a.deps.get(c, []) if d in nodes], default=0)
        st = {c: depth.get(c, 0) for c in nodes}
        if len(set(st.values())) > 4 and all(len(c[1]) == 1 and isinstance(c[1][0], int) for c in nodes):
            return {c: c[1][0] % 2 for c in nodes}          # long chain: two staggered rows in index order
        return st

    # ------------------------------------------------------------------ ops helpers
    def hl(self, cells: Sequence[Cell], style: str) -> List[Dict]:
        ps = [p for p in (self.pos(c) for c in cells) if p]
        return [{"op": "highlightTableCell", "params": {"view_id": "data_state", "cells": ps, "styleKey": style}}] if ps else []

    def setv(self, cell: Cell, v: Any) -> List[Dict]:
        p = self.pos(cell)
        return [{"op": "updateTableCell", "params": {"view_id": "data_state", "updates": [dict(p, value=fmt(v))]}}] if p else []

    def arrow(self, src: Cell, dst: Cell, stale: bool) -> List[Dict]:
        ps, pd = self.pos(src), self.pos(dst)
        if not ps or not pd or ps == pd:
            return []
        return [{"op": "showDependency", "params": {"view_id": "data_state", "from_cells": [ps], "to_cell": pd,
                                                    "styleKey": "dep_stale" if stale else "dep_arrow"}}]

    def node(self, cells: Sequence[Cell], style: str) -> List[Dict]:
        nodes = set(self.dag_nodes())
        ids = [self.node_id(c) for c in cells if c in nodes]
        return [{"op": "updateNodeStyle", "params": {"view_id": "dag", "ids": ids, "styleKey": style}}] if ids else []

    def edges(self, pairs: Sequence[Tuple[Cell, Cell]], style: str) -> List[Dict]:
        nodes = set(self.dag_nodes())
        es = [{"from": self.node_id(s), "to": self.node_id(d)} for s, d in pairs
              if s in nodes and d in nodes and s in self.a.deps.get(d, [])]
        return [{"op": "updateEdgeStyle", "params": {"view_id": "dag", "edges": es, "styleKey": style}}] if es else []

    def memo_row(self, cell: Cell) -> Optional[int]:
        return self.hash_rows.get(cell)

    def memo(self, cell: Cell, text: str, temporary: bool = False, restore: str = "") -> List[Dict]:
        r = self.memo_row(cell)
        if r is None:
            return []
        if temporary:
            self._restore.append({"op": "updateTableCell", "params": {"view_id": "vars_panel", "updates": [
                {"row": r, "col": 1, "value": restore}]}})
        return [{"op": "updateTableCell", "params": {"view_id": "vars_panel", "updates": [
            {"row": r, "col": 0, "value": self.a.label(cell)}, {"row": r, "col": 1, "value": text}]}}]

    def emit(self, kind: str, line: Optional[int], ops: List[Dict], text: str, stack: Optional[List[str]] = None):
        if comment_lines(text) <= 3:
            ops = list(self._pending) + list(ops)
            self._pending, self._restore = self._restore, []
        if stack is not None and self.has_stack and stack != self._shown_stack:
            self._shown_stack = list(stack)
            # clearList empties every sub-list of the view, so the inputs are re-added first
            ops.append({"op": "clearList", "params": {"view_id": "inputs"}})
            for v in self.input_items:
                ops.append({"op": "appendToList", "params": {"view_id": "inputs", "list_key": "Input", "value": v}})
            shown = stack[-(STACK_ROWS - 1):] if len(stack) > STACK_ROWS else stack
            if len(stack) > STACK_ROWS:
                shown = [f"... {len(stack) - len(shown)} more below"] + shown
            shown = list(reversed(shown))
            shown += ["( )"] * (STACK_ROWS - len(shown))        # constant height keeps the layout still
            for f in shown:                      # top of the stack first
                ops.append({"op": "appendToList", "params": {"view_id": "inputs", "list_key": "Call stack (top first)",
                                                             "value": f}})
        if comment_lines(text) > 3:                 # long text: continue on the next frame(s)
            words, chunk, chunks = text.split(), [], []
            for w in words:
                if comment_lines(" ".join(chunk + [w, "(cont.)"])) > 3:
                    chunks.append(" ".join(chunk) + " (cont.)")
                    chunk = [w]
                else:
                    chunk.append(w)
            chunks.append(" ".join(chunk))
            self.emit(kind, line, ops, chunks[0], None)
            for c in chunks[1:]:
                self.emit(kind, line, [], c, None)
            return
        ops.append({"op": "showComment", "params": {"text": text, "anchor": "global"}})
        ln = line if (line and 1 <= line <= len(self.code_lines)) else 1
        self.deltas.append({"code_highlight": ln, "operations": [copy.deepcopy(ops)]})
        self.events.append({"seq": len(self.events), "delta_index": len(self.deltas) - 1, "event": kind,
                            "phase": f"{self.spec.phase_prefix} - {kind.lower()}", "code_line": ln, "message": text})

    # ------------------------------------------------------------------ text
    def rlist(self, reads: List[Read], target: Optional[Cell]) -> str:
        seen, parts, n_inputs = set(), [], 0
        for r in reads:
            if r.cell == target or r.cell in seen:
                continue
            seen.add(r.cell)
            if self.is_state(r.cell):
                tag = " (from a recursive call)" if r.child else (" [not final yet]" if (r.stale and self.spec.show_stale) else "")
                parts.append(f"{self.a.label(r.cell)}={fmt(r.value)}{tag}")
            else:
                n_inputs += 1
                if n_inputs <= 2:
                    parts.append(f"{self.a.label(r.cell)}={fmt(r.value)}")
        more = f" (+{n_inputs - 2} input reads)" if n_inputs > 2 else ""
        return ", ".join(parts[:5]) + (" ..." if len(parts) > 5 else "") + more

    # ------------------------------------------------------------------ frames
    def frames(self):
        a, sp = self.a, self.spec
        for t in sp.intro:
            self.emit("INTRO", 1, [], t, stack=[])
        state_cells = set(self.states())
        for s in a.steps:
            stale_reads = [r for r in s.reads if r.stale and sp.show_stale]
            if s.kind == "INIT":
                cells = [t[0] for t in s.targets if t[0] in state_cells or self.pos(t[0])]
                ops = []
                for cell, _, v in s.targets:
                    ops += self.setv(cell, v)
                    ops += self.memo(cell, fmt(v))
                ops += self.hl(cells, "init_cell")
                vals = sorted({fmt(t[2]) for t in s.targets})
                self.emit("INIT", s.line, ops, f"Line {s.line}: {s.note} created with {len(s.targets)} entries, initial value "
                          f"{' / '.join(vals[:3])}.", stack=s.stack)
            elif s.kind == "MEMO":
                r = s.reads[0]
                ops = self.hl([r.cell], "prereq_cell" if s.hit else "current_cell") + \
                      self.memo(r.cell, ("hit " + fmt(r.value)) if s.hit else "miss", temporary=True,
                                restore=fmt(a.containers[r.cell[0]].final.get(r.cell[1])) if s.hit else "-")
                ops += self.node([r.cell], "prereq_node" if s.hit else "current_node")
                if s.hit:
                    self._restore += self.node([r.cell], "done_node")
                txt = (f"Line {s.line}: cache lookup {a.label(r.cell)}: HIT, reuse the stored value {fmt(r.value)} "
                       f"(no recomputation)." if s.hit else
                       f"Line {s.line}: cache lookup {a.label(r.cell)}: MISS, so it must be computed (recursion).")
                self.emit("CACHE_HIT" if s.hit else "CACHE_MISS", s.line, ops, txt, stack=s.stack)
            elif s.kind == "OOB":
                r = s.reads[0]
                self.emit("OOB", s.line, self.hl([r.cell], "stale_cell"),
                          f"Line {s.line}: {a.containers[r.cell[0]].name}[{r.cell[1][-1]}] is out of bounds ({s.note}). "
                          f"Undefined behaviour: the run stops here.", stack=s.stack)
            elif s.kind == "EVAL":
                st = [r for r in s.reads if self.is_state(r.cell)]
                cur = st[-1].cell if st else None
                ops = self.hl([r.cell for r in st if not r.stale or not sp.show_stale], "prereq_cell")
                ops += self.hl([r.cell for r in stale_reads], "stale_cell")
                ops += self.hl([r.cell for r in s.reads if r.cell[0] in self.table_inputs], "input_cell")
                ops += self.node([r.cell for r in st], "prereq_node")
                self._restore += self.node([r.cell for r in st if r.cell in self.written], "done_node")
                self._restore += self.node([r.cell for r in st if r.cell not in self.written], "pending_node")
                warn = " Uses a state that is not final yet." if stale_reads else ""
                self.emit("EVAL", s.line, ops, f"Line {s.line}: reads {self.rlist(s.reads, None)}; no state changes.{warn}",
                          stack=s.stack)
            elif s.kind == "WRITE":
                targets = [t for t in s.targets]
                tcells = [t[0] for t in targets]
                st = [r for r in s.reads if self.is_state(r.cell) and r.cell not in tcells]
                main_t = tcells[0]
                if st:
                    ops = self.hl(tcells, "current_cell")
                    ops += self.hl([r.cell for r in st if not (r.stale and sp.show_stale)], "prereq_cell")
                    ops += self.hl([r.cell for r in stale_reads], "stale_cell")
                    ops += self.hl([r.cell for r in s.reads if r.cell[0] in self.table_inputs], "input_cell")
                    for r in st[:MAX_ARROWS]:
                        ops += self.arrow(r.cell, main_t, r.stale and sp.show_stale)
                    ops += self.node(tcells, "current_node")
                    ops += self.node([r.cell for r in st if not (r.stale and sp.show_stale)], "prereq_node")
                    ops += self.node([r.cell for r in stale_reads], "stale_node")
                    ops += self.edges([(r.cell, main_t) for r in st if not (r.stale and sp.show_stale)], "active_edge")
                    ops += self.edges([(r.cell, main_t) for r in stale_reads], "stale_edge")
                    for r in st[:3]:
                        if not r.child:
                            ops += self.memo(r.cell, f"{fmt(r.value)} <- read", temporary=True,
                                             restore=fmt(a.containers[r.cell[0]].final.get(r.cell[1])))
                    warn = " Warning: it reads a state that is not final yet." if stale_reads else ""
                    self.emit("COMPUTE", s.line, ops, f"Line {s.line}: compute {a.label(main_t)} from "
                              f"{self.rlist(s.reads, main_t)}.{warn}", stack=s.stack)
                self.written.update(tcells)
                ops = self.hl(tcells, "written_cell")
                for cell, old, new in targets:
                    ops += self.setv(cell, new) + self.memo(cell, fmt(new))
                ops += self.node(tcells, "done_node")
                if st:
                    ops += self.node([r.cell for r in st if r.cell in self.written], "done_node")
                    ops += self.node([r.cell for r in st if r.cell not in self.written], "pending_node")
                    ops += self.edges([(r.cell, main_t) for r in st], "dep_edge")
                changes = ", ".join(f"{a.label(c)}: {fmt(o)} -> {fmt(n)}" for c, o, n in targets[:3])
                base = "" if st else " (no other state read: base/initial value)"
                extra = f" (also read on line {', '.join(map(str, s.extra_lines))})" if s.extra_lines else ""
                self.emit("STORE", s.line, ops, f"Line {s.line}: {changes}{base}.{extra}", stack=s.stack)
        self.after_run()

    def after_run(self):
        a, sp = self.a, self.spec
        res = a.result
        cells = [c for c in self.states() if a.containers[c[0]].final.get(c[1]) == res] if res is not None else []
        last = self._last_read_cell(cells)
        rline = next((r.line for s in reversed(a.steps) for r in s.reads if last and r.cell == last and r.line), None)
        if sp.result_line:
            rline = sp.result_line
        if rline is None:
            rline = next((s.line for s in reversed(a.steps) if s.kind == "EVAL" and s.line), 1)
        ops = self.hl([last], "answer_cell") + self.node([last], "answer_node") if last else []
        if a.status == "oob":
            txt = "The program stopped at an out-of-bounds access, so it returned no answer."
        elif a.status in ("crash", "timeout"):
            txt = f"The program did not finish ({a.status})."
        else:
            verdict = ""
            if sp.expected is not None:
                verdict = (" Correct." if res == sp.expected else f" WRONG: the correct answer is {fmt(sp.expected)}.")
            where = f" (the value of {a.label(last)})" if last else ""
            txt = f"Returned {fmt(res)}{where}.{verdict}"
        self.emit("RESULT", rline, ops, txt, stack=[])
        for line, text in sp.bug_frames:
            self.emit("BUG", line, [], text, stack=[])
        if sp.reconstruct and last and a.status == "ok":
            chain = self.chain(last)
            if len(chain) >= 2:
                for k in range(1, len(chain) + 1):
                    part = chain[:k]
                    ops = self.hl(part, "answer_cell") + self.node(part, "answer_node")
                    ops += self.edges(list(zip(part[1:], part[:-1])), "answer_edge")
                    if k == 1:
                        txt = f"Trace back from {a.label(chain[0])}: follow the state each value was last computed from."
                    else:
                        cv = a.containers[chain[k - 2][0]].final.get(chain[k - 2][1])
                        pv = a.containers[chain[k - 1][0]].final.get(chain[k - 1][1])
                        how = ""
                        if isinstance(cv, (int, float)) and isinstance(pv, (int, float)):
                            how = (" (same value: carried over, nothing added)" if cv == pv
                                   else f" (the choice made here adds {fmt(cv - pv)})")
                        txt = f"{a.label(chain[k - 2])} = {fmt(cv)} came from {a.label(chain[k - 1])} = {fmt(pv)}{how}."
                    self.emit("RECONSTRUCT", None, ops, txt, stack=[])
        if sp.final_note:
            self.emit("SUMMARY", 1, ops if last else [], sp.final_note, stack=[])

    def _last_read_cell(self, cells: List[Cell]) -> Optional[Cell]:
        if not cells:
            return None
        best, best_seq = None, -2
        for s in self.a.steps:
            for r in s.reads:
                if r.cell in cells and r.seq >= best_seq:
                    best, best_seq = r.cell, r.seq
            for t in s.targets:
                if t[0] in cells and s.seq >= best_seq:
                    best, best_seq = t[0], s.seq
        return best

    def chain(self, start: Cell) -> List[Cell]:
        """Follow, for each state, the state it was last computed from (the last write that changed it)."""
        a = self.a
        out = [start]
        seen = {start}
        cur = start
        while True:
            last = None
            for s in a.steps:
                if s.kind == "WRITE" and any(t[0] == cur for t in s.targets):
                    last = s
            if last is None:
                break
            new = next(t[2] for t in last.targets if t[0] == cur)
            st = [r for r in last.reads if self.is_state(r.cell) and r.cell != cur and r.cell[0] == cur[0]]
            if not st:
                break
            pick = next((r for r in st if r.value == new), None) or st[-1]
            if pick.cell in seen:
                break
            out.append(pick.cell)
            seen.add(pick.cell)
            cur = pick.cell
        return out

    # ------------------------------------------------------------------ assemble
    def build(self) -> Dict:
        a = self.a
        sts = self.states()
        self.has_stack = a.recursion
        if len(sts) <= MAX_HASH_ROWS:
            hash_cells = sts
        else:
            touched = []
            for s in a.steps:
                for c in [t[0] for t in s.targets] + [r.cell for r in s.reads]:
                    if c in sts and c not in touched:
                        touched.append(c)
            hash_cells = (touched[-MAX_HASH_ROWS:] if touched else sts[:MAX_HASH_ROWS])
        self.hash_rows = {c: k for k, c in enumerate(hash_cells)}
        inp = []
        for name, v in self.spec.args.items():
            c = next((c for c in a.containers.values() if c.param == name), None)
            if c and c.id in self.table_inputs:
                continue
            sv = str(v) if not isinstance(v, str) else f'"{v}"'
            inp.append(f"{name} = {sv if len(sv) <= 40 else sv[:37] + '...'}")
        self.input_items = inp
        self.frames()
        aux = []
        if inp or self.has_stack:
            data = ({"Input": list(inp)} if self.has_stack else {"List": list(inp)}) if inp else {}
            if self.has_stack:
                data["Call stack (top first)"] = ["( )"] * STACK_ROWS
            aux.append({"view_id": "inputs", "type": "list", "title": "Input" + (" / call stack" if self.has_stack else ""),
                        "data": data, "options": {"max_line_chars": 1, "max_item_chars": 44, "font_size": 16}})
        if hash_cells:
            title = "HashMap  key: value" if len(sts) <= MAX_HASH_ROWS else "HashMap (recent keys)"
            aux.append({"view_id": "vars_panel", "type": "table", "title": title,
                        "data": [[a.label(c), "-"] for c in hash_cells],
                        "options": {"row_headers": [a.label(c) for c in hash_cells], "col_headers": ["key", "value"]}})
        nodes = self.dag_nodes()
        if nodes:
            stage = self.stage()
            aux.append({"view_id": "dag", "type": "graph", "title": "Dependency DAG (prerequisite -> dependent)",
                        "structure": {
                            "nodes": [{"id": self.node_id(c), "label": self.short(c), "styleKey": "pending_node",
                                       "stage": stage.get(c, 0)} for c in nodes],
                            "edges": [{"from": self.node_id(d), "to": self.node_id(c), "directed": True, "styleKey": "dep_edge"}
                                      for c in nodes for d in a.deps.get(c, []) if d in set(nodes)]}})
        return {
            "svl_version": "5.0",
            "algorithm": {"name": self.spec.title, "family": "dp"},
            "required_extensions": ["svl-ext-view-table", "svl-ext-view-list", "svl-ext-primitive-graph"],
            "initial_frame": {
                "data_schema": {},
                "data_state": {"type": "table", "data": self.data,
                               "options": {"row_headers": self.row_headers, "col_headers": self.col_headers}},
                "auxiliary_views": aux,
                "variables_schema": [{"name": "state", "initial_value": None}],
                "pseudocode": list(self.code_lines),
                "code_highlight": 1,
                "styles": copy.deepcopy(STYLES),
            },
            "deltas": copy.deepcopy(self.deltas),
        }

    def short(self, c: Cell) -> str:
        idx = c[1]
        return ",".join(str(x) for x in idx) if len(idx) > 1 else str(idx[0])


def build_video_trace(a: Analysis, spec: VideoSpec) -> Tuple[Dict, List[Dict]]:
    b = Builder(a, spec)
    trace = b.build()
    return trace, b.events


def comment_lines(text: str, max_chars: int = 60) -> int:
    lines, cur = 0, ""
    for tok in text.split():
        cand = tok if not cur else cur + " " + tok
        if len(cand) > max_chars:
            lines += 1 if cur else 0
            cur = tok
        else:
            cur = cand
    return lines + (1 if cur else 0)


def check_video_trace(trace: Dict, events: List[Dict], allowed_ops) -> List[str]:
    """VTA rules (dp_lab.tracing.validate_vta_trace) + bounds of every table/DAG reference."""
    from dp_lab.tracing import validate_vta_trace
    errs = list(validate_vta_trace(trace, allowed_ops))
    init = trace["initial_frame"]
    data = init["data_state"]["data"]
    views = {v["view_id"]: v for v in init["auxiliary_views"]}
    nodes = {n["id"] for n in views.get("dag", {}).get("structure", {}).get("nodes", [])}
    edges = {(e["from"], e["to"]) for e in views.get("dag", {}).get("structure", {}).get("edges", [])}
    nrows = len(views["vars_panel"]["data"]) if "vars_panel" in views else 0
    for k, d in enumerate(trace["deltas"]):
        for op in d["operations"][0]:
            p = op["params"]
            if op["op"] in ("highlightTableCell", "updateTableCell", "showDependency") and p.get("view_id") == "data_state":
                cells = p.get("cells") or p.get("updates") or (p.get("from_cells", []) + [p.get("to_cell")])
                for c in cells:
                    if not (0 <= c["row"] < len(data) and 0 <= c["col"] < len(data[0])):
                        errs.append(f"step {k + 1}: table cell out of range {c}")
            if op["op"] == "updateTableCell" and p.get("view_id") == "vars_panel":
                for u in p["updates"]:
                    if not 0 <= u["row"] < nrows:
                        errs.append(f"step {k + 1}: HashMap row out of range {u}")
            if op["op"] == "updateNodeStyle" and p.get("view_id") == "dag":
                errs += [f"step {k + 1}: unknown node {i}" for i in p["ids"] if i not in nodes]
            if op["op"] == "updateEdgeStyle" and p.get("view_id") == "dag":
                errs += [f"step {k + 1}: unknown edge {e}" for e in p["edges"] if (e["from"], e["to"]) not in edges]
    for e in events:
        if comment_lines(e["message"]) > 3:
            errs.append(f"comment of step {e['delta_index'] + 1} is longer than 3 lines")
    return errs