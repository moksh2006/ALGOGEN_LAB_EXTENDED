"""The generic Manim scene: lays out the views for whatever containers the trace contains and plays
every op through the primitives in primitives.py. There is no per-algorithm code here.

Rules (op -> primitive):
  array / table / map   ArrayView / TableView / MapView .appear()
  scalars               VarsPanel.set
  loop                  VarsPanel.set + Pointer move (1-D) or TableView.headers (2-D)
  branch                operand cells -> COMPARE style + DecisionPanel.condition
  write                 deps -> DEP style, dep_arrows (same container), DecisionPanel.choice (max/min),
                        then .assign() and WRITE (or KEEP when the value did not change)
  swap                  ArrayView.swap
  read                  ACCESS style
  resize                ArrayView rebuilt with the new length
  map_get / map_put     MapView.get / MapView.put
  call / return         CallStack.push / CallStack.pop
  result                ANSWER style on the answer cells + DecisionPanel.message
  error                 red message
"""
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from manim import (DOWN, LEFT, RIGHT, UP, FadeIn, FadeOut, Scene, Text, VGroup)

from . import primitives as P
from .storyboard import Story
from .tracer import key_of

# base durations in seconds (scaled down for long traces)
DUR = {"set": 0.8, "create": 1.3, "loop": 0.4, "branch": 0.9, "write_pre": 0.7, "write": 0.6, "swap": 1.0, "read": 0.35,
       "resize": 0.6, "map": 0.6, "call": 0.6, "return": 0.6, "result": 1.2, "error": 1.0}
MIN_RT = 0.12
DETAIL_LIMIT = 450          # ops animated one by one; the rest is fast-forwarded in batches


class TraceScene(Scene):
    def __init__(self, spec: Dict[str, Any], **kw):
        self.spec = spec
        super().__init__(**kw)

    # ------------------------------------------------------------------ helpers
    def rt(self, key: str) -> float:
        return max(MIN_RT, DUR[key] * self.speed)

    def go(self, anims: List, key: str, extra_wait: float = 0.0):
        anims = [a for a in anims if a is not None]
        if anims:
            self.play(*anims, run_time=self.rt(key))
        else:
            self.wait(self.rt(key))
        if extra_wait:
            self.wait(extra_wait * self.speed)

    # ------------------------------------------------------------------ layout
    def plan(self, ops):
        views, order = {}, []
        maxlen: Dict[Any, int] = {}
        for op in ops:
            if op["op"] in ("array", "table", "map"):
                if op["id"] not in views:
                    views[op["id"]] = op
                    order.append(op["id"])
            if op["op"] in ("array", "resize"):
                maxlen[op["id"]] = max(maxlen.get(op["id"], 0), len(op["values"]))
        depth = max([op.get("depth", 0) for op in ops if op["op"] == "call"] + [0])
        names = {o["op"] for o in ops}
        return views, order, maxlen, depth, names

    def pointer_vars(self, name: str, loopvars: List[str]) -> List[str]:
        return [v for v in loopvars if re.search(r"\b%s\s*\[\s*%s\s*\]" % (re.escape(name), re.escape(v)), self.code)]

    def table_vars(self, name: str, loopvars: List[str]) -> Tuple[Optional[str], Optional[str]]:
        row = col = None
        for v in loopvars:
            if row is None and re.search(r"\b%s\s*\[\s*%s\s*\]" % (re.escape(name), re.escape(v)), self.code):
                row = v
            if col is None and re.search(r"\b%s\s*\[[^\]]*\]\s*\[\s*%s\s*\]" % (re.escape(name), re.escape(v)), self.code):
                col = v
        return row, col

    def find_dp(self, ops, views, maxlen):
        """The DP container: the one most often written from its own earlier cells (or a memo map filled
        from recursive calls). Returns (id, node keys, keys written) or (None, [], set())."""
        score: Dict[Any, int] = {}
        for op in ops:
            if op["op"] == "write" and any(d["id"] == op["id"] and d["idx"] != op["idx"] for d in op.get("deps", [])):
                score[op["id"]] = score.get(op["id"], 0) + 1
            elif op["op"] == "map_put" and op.get("deps"):
                score[op["id"]] = score.get(op["id"], 0) + 1
        if not score:
            return None, [], set()
        vid = max(score, key=score.get)
        if score[vid] < 2 or vid not in views:
            return None, [], set()
        v = views[vid]
        if v["op"] == "table":
            keys = [(r, c) for r, row in enumerate(v["values"]) for c in range(len(row))]
            written = {tuple(o["idx"]) for o in ops if o["op"] == "write" and o["id"] == vid}
        elif v["op"] == "array":
            keys = [(i,) for i in range(maxlen.get(vid, len(v["values"])))]
            written = {tuple(o["idx"]) for o in ops if o["op"] == "write" and o["id"] == vid}
        else:
            ks = set()
            written = set()
            for o in ops:
                if o["op"] == "map_put" and o["id"] == vid:
                    ks.add(key_of(o["key"]))
                    written.add((key_of(o["key"]),))
                    ks.update(key_of(d["key"]) for d in o.get("deps", []))
            keys = [(k,) for k in sorted(ks, key=lambda x: (str(type(x)), x))]
        if not 2 <= len(keys) <= 64:
            return None, [], set()
        return vid, keys, written

    def build_layout(self, ops):
        views, order, maxlen, depth, names = self.plan(ops)
        self.dp_id, dp_keys, dp_written = self.find_dp(ops, views, maxlen)
        dp_mode = self.dp_id is not None
        LX = -2.35 if dp_mode else -1.35           # left edge of the data area and the bottom panels
        loopvars = []
        for op in ops:
            if op["op"] == "loop" and op.get("var") and op["var"] not in loopvars:
                loopvars.append(op["var"])
        self.show_stack = depth > 1
        maps = [i for i in order if views[i]["op"] == "map"]
        grids = [i for i in order if views[i]["op"] != "map"]
        # inputs first, then data, keeping creation order inside each group
        grids.sort(key=lambda i: (0 if views[i].get("role") == "input" else 1))

        X0, X1, Y0, Y1 = LX, (2.95 if dp_mode else 6.95), 3.25, -0.55
        if maps:
            map_x0 = 4.35 if grids else X0
            X1m = 4.15 if grids else X1
        else:
            X1m = X1
        W, H = X1m - X0, Y0 - Y1
        name_w = 1.15
        # pointer assignment: each loop variable gets one pointer, under the lowest array that uses it
        ptr_of: Dict[Any, List[str]] = {}
        taken = set()
        for i in reversed(grids):
            v = views[i]
            if v["op"] == "array":
                pv = [x for x in self.pointer_vars(v["name"], loopvars) if x not in taken]
                taken.update(pv)
                ptr_of[i] = pv
        # ---- cell size and arrangement: one column, or inputs | everything else; the larger cells win
        def width_units(i):
            v = views[i]
            if v["op"] == "array":
                return max(1, maxlen.get(i, len(v["values"])))
            return max((len(r) for r in v["values"]), default=1)

        def height_coef(i):          # height = a * s + b
            v = views[i]
            if v["op"] == "array":
                return 1.0, 0.34 + 0.46 * len(ptr_of.get(i, [])) + 0.22
            return len(v["values"]) + 0.62, 0.25

        def fit(col, width):
            if not col:
                return 9.0
            a = sum(height_coef(i)[0] for i in col)
            b = sum(height_coef(i)[1] for i in col)
            s_w = (width - name_w) / max(width_units(i) for i in col)
            return min(0.85, s_w, (H - b) / a if a else 0.85)

        one = fit(grids, W)
        inputs = [i for i in grids if views[i].get("role") == "input"]
        others = [i for i in grids if i not in inputs]
        two, split = -1.0, None
        if inputs and others:
            nl = max(width_units(i) for i in inputs)
            nr = max(width_units(i) for i in others)
            gap = 0.35
            s_guess = (W - 2 * name_w - gap) / (nl + nr)
            wl = name_w + nl * s_guess
            two = min(fit(inputs, wl), fit(others, W - wl - gap))
            split = (wl, gap)
        if two > one * 1.08:
            s = max(0.18, two)
            columns = [(X0, split[0], inputs), (X0 + split[0] + split[1], W - split[0] - split[1], others)]
        else:
            s = max(0.18, one)
            columns = [(X0, W, grids)]
        self.cell = s
        self.views: Dict[Any, Any] = {}
        self.view_kind: Dict[Any, str] = {}
        self.pointers: Dict[str, Tuple[Any, P.Pointer, float]] = {}
        self.table_axes: Dict[Any, Tuple[Optional[str], Optional[str]]] = {}
        for cx0, cw, col in columns:
            total_h = sum(height_coef(i)[0] * s + height_coef(i)[1] for i in col)
            widest = max([name_w + s * width_units(i) for i in col] + [0])
            x_left = cx0 + max(0.0, (cw - widest) / 2) + name_w
            y = Y0 - max(0.0, (H - total_h) / 2)
            for i in col:
                v = views[i]
                if v["op"] == "array":
                    view = P.ArrayView(v["name"], v["values"], cell=s, name_w=name_w, role=v.get("role", "data"))
                    view.shift(np.array([x_left, y - 0.34 - s / 2, 0]))
                    self.views[i], self.view_kind[i] = view, "array"
                    for k, var in enumerate(ptr_of.get(i, [])):
                        self.pointers[var] = (i, P.Pointer(var, P.ACCESS if k == 0 else P.COMPARE), k * 0.46)
                else:
                    view = P.TableView(v["name"], v["values"], cell=s, name_w=name_w)
                    view.shift(np.array([x_left, y - s * 0.62, 0]))
                    self.views[i], self.view_kind[i] = view, "table"
                    self.table_axes[i] = self.table_vars(v["name"], loopvars)
                a_, b_ = height_coef(i)
                y -= a_ * s + b_
        for k, i in enumerate(maps):
            h = (Y0 - Y1) / len(maps) - 0.1
            mv = P.MapView(views[i]["name"], X1 - map_x0, h)
            mv.move_to(np.array([(map_x0 + X1) / 2, Y0 - h / 2 - k * (h + 0.1), 0]))
            self.views[i], self.view_kind[i] = mv, "map"
        # panels
        IY0, IY1 = -0.78, -2.98
        ih = IY0 - IY1
        names = set()
        for op in ops:
            if op["op"] == "scalars":
                names.update(op["values"])
            elif op["op"] == "call":
                names.update(op["args"])
            elif op["op"] == "loop" and op.get("var"):
                names.add(op["var"])
            elif op["op"] == "set":
                names.add(op["name"])
        vw = 2.3 if len(names) <= 4 else 3.0                 # wider when the code has many variables
        self.vars = P.VarsPanel(vw, ih, expected=len(names)).move_to(np.array([LX + vw / 2, (IY0 + IY1) / 2, 0]))
        dx = LX + vw + 0.15
        cy = (IY0 + IY1) / 2
        self.stack = self.states = None
        self.graph = None
        right_w = 2.6 if dp_mode else 2.1
        if self.show_stack:
            self.stack = P.CallStack(right_w, ih).move_to(np.array([6.95 - right_w / 2, cy, 0]))
        elif dp_mode and views[self.dp_id]["op"] != "map":
            self.states = P.MapView("states", right_w, ih)          # state -> value, as a hash map
            self.states.head.become(P.label("states (hash map)", 18, P.MUTED, font=P.SANS).move_to(self.states.head, aligned_edge=LEFT))
            self.states.move_to(np.array([6.95 - right_w / 2, cy, 0]))
        dw = (6.95 - right_w - 0.15 - dx) if (self.stack or self.states) else 6.95 - dx
        self.decision = P.DecisionPanel(dw, ih).move_to(np.array([dx + dw / 2, cy, 0]))
        if dp_mode:
            self.graph = P.DepGraph(6.95 - 3.1, Y0 - Y1, dp_keys, dp_written)
            self.graph.move_to(np.array([(3.1 + 6.95) / 2, (Y0 + Y1) / 2, 0]))
            self.code_panel = P.CodePanel(self.code, 4.45, 6.2).move_to(np.array([-6.95 + 2.225, 0.15, 0]))
        else:
            self.code_panel = P.CodePanel(self.code, 5.4, 6.2).move_to(np.array([-6.95 + 2.7, 0.15, 0]))
        self.narr = P.Narration(13.8, np.array([0, -3.55, 0]))

    # ------------------------------------------------------------------ main
    def construct(self):
        spec = self.spec
        self.camera.background_color = P.BG
        self.code = spec["code"]
        ops = spec["ops"]
        self.story = Story(ops, self.code, spec.get("labels"))
        est = self.estimate(ops)
        self.speed = min(1.0, spec.get("max_seconds", 150) / max(est, 1.0))
        self.build_layout(ops)
        title = P.fit_text(P.label(spec.get("title", "Algorithm"), 30, P.TEXT, font=P.SANS, weight="BOLD"), 9.0, 0.45)
        title.move_to(np.array([-6.95, 3.68, 0]), aligned_edge=LEFT)
        sub_text = (spec.get("subtitle") or "").strip()
        sub = P.fit_text(P.label(sub_text or " ", 20, P.MUTED, font=P.SANS), max(1.0, 13.5 - title.width), 0.32)
        if sub_text:                            # an empty Text has no points to align
            sub.next_to(title, RIGHT, buff=0.35)
        extra = [FadeIn(p) for p in (self.stack, self.states, self.graph) if p is not None]
        self.play(FadeIn(title), FadeIn(sub), FadeIn(self.code_panel), FadeIn(self.vars), FadeIn(self.decision),
                  *extra, run_time=1.0)
        self.arrows: Optional[VGroup] = None
        self.values_now: Dict[Any, Dict[Tuple[int, ...], Any]] = {}
        self.frame_args: List[Dict[str, Any]] = []
        self.answer_cells: List[Tuple[Any, Tuple[int, ...]]] = []
        detailed = ops[:DETAIL_LIMIT]
        k = 0
        while k < len(detailed):
            op = detailed[k]
            if op["op"] == "loop":                      # consecutive loop headers form one step
                j = k
                while j < len(detailed) and detailed[j]["op"] == "loop":
                    j += 1
                self.do_loops(detailed[k:j])
                k = j
                print(f"ALGOVIZ_PROGRESS {k} {len(ops)}", flush=True)
                continue
            self.do(op)
            k += 1
            print(f"ALGOVIZ_PROGRESS {k} {len(ops)}", flush=True)
        rest = ops[DETAIL_LIMIT:]
        if rest:
            self.fast_forward(rest)
        self.wait(2.5)

    def estimate(self, ops) -> float:
        t, prev = 0.0, None
        for op in ops[:DETAIL_LIMIT]:
            o = op["op"]
            if o == "loop":
                t += DUR["loop"] if prev != "loop" else 0
            elif o in ("array", "table", "map"):
                t += DUR["create"]
            elif o == "write":
                t += DUR["write"] + DUR["write_pre"]
            elif o in DUR:
                t += DUR[o]
            elif o in ("map_get", "map_put"):
                t += DUR["map"]
            prev = o
        return t

    # ------------------------------------------------------------------ op handlers
    def common(self, op, text=None, color=P.TEXT) -> List:
        anims = self.code_panel.goto(op.get("line"))
        anims += self.narr.say(text if text is not None else self.story.describe(op), color)
        if self.arrows is not None:
            anims.append(FadeOut(self.arrows, run_time=0.2))
            self.arrows = None
        if self.stack:
            anims += self.stack.clear_ret()
        return anims

    def restyle(self, wanted: Dict[Any, Dict[Tuple[int, ...], Any]]) -> List:
        anims = []
        for vid, view in self.views.items():
            if self.view_kind[vid] in ("array", "table"):
                anims += view.style(wanted.get(vid, {}))
        return anims

    def do_loops(self, ops):
        anims, texts = [], []
        last_of_var = {}
        for op in ops:
            texts.append(self.story.describe(op))
            if op.get("var"):
                last_of_var[op["var"]] = op
        # one update per variable per step (e.g. "j loop ends" followed by "j = 0" -> only "j = 0")
        for op in [o for o in ops if not o.get("var") or last_of_var.get(o["var"]) is o]:
            var, val = op.get("var"), op.get("value")
            if var:
                anims += self.vars.set(var, val, P.ACCESS if op["cond"] else P.MUTED)
                if var in self.pointers:
                    vid, ptr, off = self.pointers[var]
                    view = self.views[vid]
                    if op["cond"] and isinstance(val, int):
                        target = ptr.aim(view, val, off)
                        if not ptr.visible:
                            ptr.move_to(target)
                            anims.append(FadeIn(ptr))
                            ptr.visible = True
                        else:
                            anims.append(ptr.animate.move_to(target))
                    elif ptr.visible:
                        anims.append(FadeOut(ptr))
                        ptr.visible = False
        # table row / column headers follow the loop variables
        for vid, (rv, cv) in self.table_axes.items():
            lv = self.story.loopvars
            anims += self.views[vid].headers(lv.get(rv) if rv else None, lv.get(cv) if cv else None)
        last = ops[-1]
        live = [t for t in texts if not t.startswith("Loop over")] or texts
        text = ",  ".join(t.replace("Loop: ", "") for t in live[-2:]) if live[-1].startswith("Loop:") else live[-1]
        if live[-1].startswith("Loop:"):
            text = "Loop: " + text
        anims = self.common(last, text) + anims + self.decision.clear() + self.restyle({})
        self.go(anims, "loop")

    def track(self, op):
        t = op["op"]
        if t == "array" or t == "resize":
            self.values_now[op["id"]] = {(i,): v for i, v in enumerate(op["values"])}
        elif t == "table":
            self.values_now[op["id"]] = {(r, c): v for r, row in enumerate(op["values"]) for c, v in enumerate(row)}
        elif t == "write":
            self.values_now.setdefault(op["id"], {})[tuple(op["idx"])] = op["new"]
        elif t == "swap":
            d = self.values_now.setdefault(op["id"], {})
            d[(op["i"],)], d[(op["j"],)] = op["vj"], op["vi"]

    def do(self, op):
        t = op["op"]
        self.track(op)
        if t in ("array", "table", "map"):
            view = self.views.get(op["id"])
            text = self.story.describe(op)
            if view is None:
                return
            if getattr(view, "_shown", False):         # re-created (e.g. a new vector each iteration)
                vals = op["values"] if t == "array" else None
                if vals is not None and self.view_kind[op["id"]] == "array" and len(vals) == view.n:
                    self.go(self.common(op, text) + view.set_values_instant({(i,): v for i, v in enumerate(vals)}),
                            "resize")
                return
            view._shown = True
            self.go(self.common(op, text) + view.appear(), "create")
        elif t == "scalars":
            anims = []
            for k, v in op["values"].items():
                anims += self.vars.set(k, v, P.TEXT)
            self.go(self.common(op) + anims, "loop")
        elif t == "branch":
            d = op.get("detail") or {}
            cells = d.get("cells") or op.get("operands") or []
            wanted = {}
            for c in cells:
                wanted.setdefault(c["id"], {})[tuple(c["idx"])] = P.COMPARE
            lhs = f"{P.fmt(d['lv'])} {d['op']} {P.fmt(d['rv'])}" if "lv" in d else None
            anims = self.common(op) + self.restyle(wanted) + \
                self.decision.condition(op["kind"], op["text"], op["value"], lhs)
            self.go(anims, "branch", extra_wait=0.15)
        elif t == "write":
            self.do_write(op)
        elif t == "set":
            self.do_set(op)
        elif t == "swap":
            view = self.views.get(op["id"])
            if view is None:
                return
            wanted = {op["id"]: {(op["i"],): P.ACCESS, (op["j"],): P.ACCESS}}
            self.go(self.common(op) + self.restyle(wanted) + self.decision.message("swap", P.ACCESS), "read")
            self.go(view.swap(op["i"], op["j"]), "swap")
            self.go(self.restyle({op["id"]: {(op["i"],): P.WRITE, (op["j"],): P.WRITE}}), "read")
        elif t == "read":
            if op["id"] not in self.views or self.view_kind.get(op["id"]) == "map":
                return
            self.go(self.common(op) + self.restyle({op["id"]: {tuple(op["idx"]): P.ACCESS}}), "read")
        elif t == "resize":
            self.do_resize(op)
        elif t == "map_get":
            view = self.views.get(op["id"])
            anims = view.get(op["key"], op["hit"]) if view else []
            msg = self.decision.message(("found " + P.fmt(op["value"])) if op["hit"] else "not stored yet",
                                        P.TRUE if op["hit"] else P.MUTED)
            self.go(self.common(op) + msg + anims, "map")
        elif t == "map_put":
            view = self.views.get(op["id"])
            extra = []
            if self.graph is not None and op["id"] == self.dp_id:
                extra = self.graph.compute((key_of(op["key"]),), op["new"],
                                           [((key_of(d["key"]),), d["value"]) for d in op.get("deps", [])])
            self.go(self.common(op) + (view.put(op["key"], op["new"]) if view else []) + extra, "map")
        elif t == "call":
            args = ", ".join(P.fmt(v) for v in op["args"].values())
            anims = self.common(op)
            self.frame_args.append(op["args"])
            for k, v in op["args"].items():             # variables panel follows the current call
                anims += self.vars.set(k, v, P.TEXT)
            if self.stack:
                anims += self.stack.push(f"{op['name']}({args})")
            self.go(anims, "call")
        elif t == "return":
            if op.get("depth", 1) == 1 and not self.stack:
                return
            args = ", ".join(P.fmt(v) for v in op["args"].values())
            ret = f"{op['name']}({args}) = {P.fmt(op['value'])}" if op.get("value") is not None else None
            anims = self.common(op)
            if self.frame_args:
                self.frame_args.pop()
            if self.frame_args:                          # back in the caller: its arguments again
                for k, v in self.frame_args[-1].items():
                    anims += self.vars.set(k, v, P.TEXT)
            if self.stack:
                anims += self.stack.pop(ret)
            wanted = {}
            for c in op.get("cells") or []:
                wanted.setdefault(c["id"], {})[tuple(c["idx"])] = P.ACCESS
            self.go(anims + self.restyle(wanted), "return")
        elif t == "result":
            self.do_result(op)
        elif t == "error":
            self.go(self.common(op, color=P.FALSE) + self.decision.message(op["message"][:60], P.FALSE), "error",
                    extra_wait=1.5)

    def do_set(self, op):
        """Scalar variable update: the variable flashes green in the variables panel, the cells it was
        computed from are highlighted, and the decision panel shows the statement with its numbers."""
        wanted: Dict[Any, Dict[Tuple[int, ...], Any]] = {}
        for d in op.get("deps", []):
            wanted.setdefault(d["id"], {})[tuple(d["idx"])] = P.DEP
        text = self.story.describe(op)
        anims = self.common(op, text) + self.restyle(wanted)
        prev = getattr(self, "last_set", None)
        if prev and prev != op["name"] and prev in self.vars.shown_values:
            anims += self.vars.set(prev, self.vars.shown_values[prev][0], P.TEXT)
        anims += self.vars.set(op["name"], op["value"], P.WRITE)
        self.last_set = op["name"]
        ch = op.get("choice")
        if ch:
            anims += self.decision.choice(ch["kind"], ch["candidates"], self.story.label_choice(ch, op["value"]))
        else:
            calc = op.get("calc")
            detail = f"{op['name']} = {calc}" if calc and "=" in calc else (
                f"{op['name']} = {P.fmt(op['value'])}" if not calc else f"{op['name']} = {calc}")
            anims += self.decision.statement(op["stmt"], detail)
        self.go(anims, "set")

    def do_write(self, op):
        vid, idx = op["id"], tuple(op["idx"])
        view = self.views.get(vid)
        if view is None or self.view_kind.get(vid) not in ("array", "table") or not view.has(idx):
            return
        wanted: Dict[Any, Dict[Tuple[int, ...], Any]] = {}
        same = []
        for d in op.get("deps", []):
            wanted.setdefault(d["id"], {})[tuple(d["idx"])] = P.DEP
            if d["id"] == vid and tuple(d["idx"]) != idx:
                same.append(tuple(d["idx"]))
        wanted.setdefault(vid, {})[idx] = P.ACCESS
        text = self.story.describe(op)          # also labels the choice candidates
        pre = self.common(op, text) + self.restyle(wanted)
        ch = op.get("choice")
        if ch:
            winner = self.story.label_choice(ch, op["new"])
            pre += self.decision.choice(ch["kind"], ch["candidates"], winner)
        else:
            pre += self.decision.clear()
        if same:
            self.arrows = P.dep_arrows(view, same, idx)
            pre.append(FadeIn(self.arrows))
        self.go(pre, "write_pre")
        changed = not op.get("unchanged") and op["old"] != op["new"]
        wanted[vid][idx] = P.WRITE if changed else P.KEEP
        extra = []
        if self.graph is not None and vid == self.dp_id:
            deps = [(tuple(d["idx"]), d["value"]) for d in op.get("deps", []) if d["id"] == vid]
            extra += self.graph.compute(idx, op["new"], deps)
            if self.states is not None:
                extra += self.states.put("(" + ",".join(str(i) for i in idx) + ")", op["new"])
        self.go(view.assign(idx, op["new"], changed) + self.restyle(wanted) + extra, "write")

    def do_resize(self, op):
        vid = op["id"]
        old = self.views.get(vid)
        if old is None or self.view_kind.get(vid) != "array":
            return
        new = P.ArrayView(old.name, op["values"], cell=old.cell, name_w=1.15, role=old.role)
        new.shift(old.title.get_center() - new.title.get_center())
        self.views[vid] = new
        new._shown = True
        self.go(self.common(op) + [FadeOut(old), FadeIn(new)], "resize")

    def do_result(self, op):
        cells = [(c["id"], tuple(c["idx"])) for c in op.get("cells") or []]
        if not cells:
            # fall back: the cells of the last DP container that hold the answer value
            for vid in reversed(list(self.views)):
                view = self.views[vid]
                if self.view_kind[vid] in ("array", "table") and getattr(view, "role", "data") != "input":
                    vals = {idx: t for idx, t in view.vals.items()}
                    hits = [idx for idx in vals if self.current_value(vid, idx) == op["value"]]
                    cells = [(vid, h) for h in hits]
                    break
        wanted: Dict[Any, Dict[Tuple[int, ...], Any]] = {}
        for vid, idx in cells:
            wanted.setdefault(vid, {})[idx] = P.ANSWER
        self.go(self.common(op, color=P.ANSWER) + self.restyle(wanted) +
                self.decision.message(f"answer = {P.fmt(op['value'])}", P.ANSWER), "result")
        if self.graph is not None and self.graph.order:
            red = sum(1 for (a, b), e in self.graph.edges.items() if a in self.graph.written and
                      (a not in self.graph.order or self.graph.order.index(a) > self.graph.order.index(b)))
            text = ("Evaluation order replayed on the graph: every state was computed after its prerequisites "
                    "(a topological order)." if not red else
                    f"Evaluation order replayed: {red} arrow(s) in red read a state before it was computed.")
            self.play(*self.graph.settle(), *self.narr.say(text, P.MUTED if not red else P.FALSE),
                      run_time=self.rt("read"))
            self.play(*self.graph.sweep(), run_time=min(4.0, 0.25 * len(self.graph.order) + 1.0))

    def current_value(self, vid, idx):
        return self.values_now.get(vid, {}).get(idx)

    def fast_forward(self, ops):
        """Long traces: apply the remaining writes in a few batches (stated in the narration)."""
        writes = [o for o in ops if o["op"] in ("write", "swap")]
        n = len(ops)
        chunk = max(1, len(writes) // 6 + 1)
        for k in range(0, len(writes), chunk):
            part = writes[k:k + chunk]
            per_view: Dict[Any, Dict[Tuple[int, ...], Any]] = {}
            for o in part:
                if o["op"] == "write":
                    per_view.setdefault(o["id"], {})[tuple(o["idx"])] = o["new"]
                    self.values_now.setdefault(o["id"], {})[tuple(o["idx"])] = o["new"]
            anims = self.narr.say(f"Fast-forward: the remaining {n} steps follow the same rules "
                                  f"({min(k + chunk, len(writes))}/{len(writes)} updates applied)", P.MUTED)
            for vid, vals in per_view.items():
                view = self.views.get(vid)
                if view is not None and self.view_kind[vid] in ("array", "table"):
                    anims += view.set_values_instant({i: v for i, v in vals.items() if view.has(i)})
            self.go(anims, "write")
        tail = [o for o in ops if o["op"] in ("result", "error")]
        for o in tail:
            self.do(o)