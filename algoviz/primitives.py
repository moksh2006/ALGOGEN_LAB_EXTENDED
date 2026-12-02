"""Reusable Manim visual operations.

Nothing in this file knows about a particular algorithm. Every view exposes small methods that return
Manim animations, and the scene (scene.py) maps each trace op to these methods:

  array initialisation   ArrayView(...) + .appear()             boxes with values and indices
  array access           .style(idx, ACCESS)                    highlight the selected index
  array assignment       .assign(idx, value)                    old value slides out, new value drops in
  swap                   .swap(i, j)                            the two values exchange places on arcs
  comparison             .style(idx, COMPARE) + DecisionPanel   compared cells + "10 < 9 -> false"
  loop                   VarsPanel.set(var, value) + Pointer    current iteration and index pointers
  conditional            DecisionPanel.condition(...)           the condition, its values and the outcome
  DP table init          TableView(...) + .appear()             grid with row / column indices
  DP cell update         .assign(idx, value) + dep_arrows(...)  prerequisite cells, arrows, new value
  TAKE / SKIP            DecisionPanel.choice(...)              both candidates, the winner highlighted
  HashMap insertion      MapView.put(key, value)                key -> value row appears / updates
  recursion              CallStack.push(...) / .pop(...)        frames with arguments and return values

Styles are state-based: a view remembers each cell's style and `style()` only animates real changes, so
several highlights in one step never fight over the same mobject.
"""
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from manim import (DOWN, LEFT, ORIGIN, PI, RIGHT, TAU, UP, AnimationGroup, Arrow, Circle, Create, CurvedArrow, FadeIn,
                   FadeOut, Indicate, LaggedStart, Line, Rectangle, RoundedRectangle, Square, Text, Triangle, VGroup,
                   VMobject, Write)

# ------------------------------------------------------------------------------------------ theme
BG = "#0B1220"
PANEL = "#111A2E"
PANEL_EDGE = "#334155"
CELL = "#1E293B"
CELL_EDGE = "#64748B"
TEXT = "#F1F5F9"
MUTED = "#94A3B8"
ACCESS = "#F59E0B"      # amber: element being read
COMPARE = "#A78BFA"     # violet: operands of a comparison
DEP = "#38BDF8"         # sky: prerequisite of a DP update
WRITE = "#22C55E"       # green: element just written
KEEP = "#64748B"        # grey: assignment that kept the value
TRUE = "#22C55E"
FALSE = "#EF4444"
ANSWER = "#EC4899"
INPUT_FILL = "#26324A"
MONO = "DejaVu Sans Mono"
SANS = "DejaVu Sans"

STYLES = {
    None: (CELL_EDGE, 2.0, CELL, 1.0),
    "input": (CELL_EDGE, 2.0, INPUT_FILL, 1.0),
    ACCESS: (ACCESS, 5.0, "#3B2A0B", 1.0),
    COMPARE: (COMPARE, 5.0, "#2A2148", 1.0),
    DEP: (DEP, 5.0, "#0C2F45", 1.0),
    WRITE: (WRITE, 5.0, "#0F3A22", 1.0),
    KEEP: (KEEP, 5.0, "#1F2937", 1.0),
    ANSWER: (ANSWER, 6.0, "#4A1030", 1.0),
    FALSE: (FALSE, 5.0, "#3A1212", 1.0),
}


from .primitives_fmt import fmt  # noqa: E402


def out_fast(m, **kw):
    """Fade out during the first third of the step (so old and new text never overlap)."""
    return FadeOut(m, rate_func=lambda t: min(1.0, 3.0 * t), **kw)


def in_late(m, **kw):
    """Fade in during the last two thirds of the step."""
    return FadeIn(m, rate_func=lambda t: max(0.0, (t - 0.33) / 0.67), **kw)


def label(s: str, size: float = 24, color: str = TEXT, font: str = MONO, weight: str = "NORMAL") -> Text:
    return Text(s if s else " ", font=font, font_size=size, color=color, weight=weight)


def fit_text(t: Text, max_w: float, max_h: float) -> Text:
    if t.width > max_w:
        t.scale_to_fit_width(max_w)
    if t.height > max_h:
        t.scale_to_fit_height(max_h)
    return t


# ------------------------------------------------------------------------------------------ cells
class CellGrid(VGroup):
    """Common base of ArrayView and TableView: boxes addressed by an index tuple."""

    def __init__(self, cell: float, **kw):
        super().__init__(**kw)
        self.cell = cell
        self.boxes: Dict[Tuple[int, ...], Square] = {}
        self.vals: Dict[Tuple[int, ...], Text] = {}
        self.cur: Dict[Tuple[int, ...], Any] = {}
        self.base: Dict[Tuple[int, ...], Any] = {}
        # all value labels are drawn above all boxes (a moving value must never slide under a box)
        self.box_layer, self.text_layer = VGroup(), VGroup()
        self.add(self.box_layer, self.text_layer)

    def _make_cell(self, idx, value, center, base_style=None) -> None:
        sq = Square(side_length=self.cell)
        sq.move_to(center)
        self._apply(sq, base_style)
        t = self._value_text(value, center)
        self.boxes[idx], self.vals[idx] = sq, t
        self.cur[idx] = self.base[idx] = base_style
        self.box_layer.add(sq)
        self.text_layer.add(t)

    def _value_text(self, value, center) -> Text:
        t = label(fmt(value), size=28, color=TEXT)
        fit_text(t, self.cell * 0.78, self.cell * 0.5)
        if t.height < self.cell * 0.34 and len(fmt(value)) <= 2:
            t.scale_to_fit_height(self.cell * 0.34)
        return t.move_to(center)

    @staticmethod
    def _apply(sq, style):
        stroke, width, fill, op = STYLES[style]
        sq.set_stroke(stroke, width).set_fill(fill, op)

    def has(self, idx) -> bool:
        return tuple(idx) in self.boxes

    def center_of(self, idx) -> np.ndarray:
        return self.boxes[tuple(idx)].get_center()

    def style(self, wanted: Dict[Tuple[int, ...], Any]) -> List:
        """Move every cell to its wanted style (missing cells -> their base style). Only changes animate."""
        anims = []
        for idx, sq in self.boxes.items():
            target = wanted.get(idx, self.base[idx])
            if target != self.cur[idx]:
                stroke, width, fill, op = STYLES[target]
                anims.append(sq.animate.set_stroke(stroke, width).set_fill(fill, op))
                self.cur[idx] = target
        return anims

    def assign(self, idx, value, changed: bool = True) -> List:
        """Assignment: the old value slides up and fades, the new value drops in."""
        idx = tuple(idx)
        old = self.vals[idx]
        c = self.center_of(idx)
        new = self._value_text(value, c)
        self.text_layer.remove(old)
        self.text_layer.add(new)
        self.vals[idx] = new
        d = self.cell * 0.35
        if not changed:
            return [out_fast(old), in_late(new, scale=1.25)]
        return [out_fast(old, shift=UP * d), in_late(new, shift=DOWN * d, scale=1.3)]

    def set_values_instant(self, values: Dict[Tuple[int, ...], Any]) -> List:
        """Bulk update (fast-forward): cross-fade many cells at once."""
        anims = []
        for idx, v in values.items():
            if idx in self.vals:
                old = self.vals[idx]
                new = self._value_text(v, self.center_of(idx))
                self.text_layer.remove(old)
                self.text_layer.add(new)
                self.vals[idx] = new
                anims += [FadeOut(old), FadeIn(new)]
        return anims


class ArrayView(CellGrid):
    """A 1-D array: name, boxes with values, indices above the boxes."""

    def __init__(self, name: str, values: Sequence[Any], cell: float = 0.6, name_w: float = 1.2,
                 role: str = "data", index_labels: bool = True):
        super().__init__(cell)
        self.name, self.n, self.role = name, len(values), role
        self.title = fit_text(label(name, 26, MUTED), name_w - 0.15, cell * 0.6)
        self.title.move_to(ORIGIN + LEFT * (name_w / 2))
        self.add(self.title)
        self.idx_labels: List[Text] = []
        base = "input" if role == "input" else None
        for i, v in enumerate(values):
            c = RIGHT * (cell * (i + 0.5))
            self._make_cell((i,), v, c, base)
            if index_labels:
                il = fit_text(label(str(i), 16, MUTED), cell * 0.8, cell * 0.28)
                il.move_to(c + UP * (cell * 0.5 + 0.16))
                self.idx_labels.append(il)
                self.add(il)
        if not values:
            self.empty = label("(empty)", 18, MUTED).move_to(RIGHT * 0.8)
            self.add(self.empty)

    def appear(self) -> List:
        """Array initialisation: the name, then the boxes one after another, then the indices."""
        # Boxes first, then values, never grouped per cell: Manim draws introduced mobjects in the order
        # they are added, and a value that later moves (swap) must stay above every box.
        boxes = [self.boxes[(i,)] for i in range(self.n)]
        vals = [self.vals[(i,)] for i in range(self.n)]
        anims = [FadeIn(self.title)]
        if boxes:
            anims.append(LaggedStart(*[FadeIn(b, shift=UP * 0.15) for b in boxes], lag_ratio=0.08))
            anims.append(LaggedStart(*[FadeIn(v, shift=UP * 0.15) for v in vals], lag_ratio=0.08))
        else:
            anims.append(FadeIn(self.empty))
        if self.idx_labels:
            anims.append(FadeIn(VGroup(*self.idx_labels)))
        return anims

    def swap(self, i: int, j: int) -> List:
        """Swap: the two values exchange positions along arcs."""
        a, b = self.vals[(i,)], self.vals[(j,)]
        ca, cb = self.center_of((i,)), self.center_of((j,))
        self.vals[(i,)], self.vals[(j,)] = b, a
        return [a.animate(path_arc=-PI * 0.8).move_to(cb), b.animate(path_arc=-PI * 0.8).move_to(ca)]


class TableView(CellGrid):
    """A 2-D DP table: name, grid, row indices on the left and column indices on top."""

    def __init__(self, name: str, grid: Sequence[Sequence[Any]], cell: float = 0.55, name_w: float = 1.2,
                 row_names: Optional[Sequence[str]] = None, col_names: Optional[Sequence[str]] = None):
        super().__init__(cell)
        self.name = name
        self.rows = len(grid)
        self.cols = max((len(r) for r in grid), default=0)
        self.title = fit_text(label(name, 26, MUTED), name_w - 0.15, cell * 0.6)
        self.title.move_to(UP * (cell * 0.5) + LEFT * (name_w / 2))
        self.add(self.title)
        self.row_hdr: List[Text] = []
        self.col_hdr: List[Text] = []
        for r, row in enumerate(grid):
            for c, v in enumerate(row):
                self._make_cell((r, c), v, RIGHT * (cell * (c + 0.5)) + DOWN * (cell * (r + 0.5)))
        for r in range(self.rows):
            t = fit_text(label(row_names[r] if row_names else str(r), 18, MUTED), name_w * 0.45, cell * 0.4)
            t.move_to(LEFT * (cell * 0.45) + DOWN * (cell * (r + 0.5)))
            self.row_hdr.append(t)
        for c in range(self.cols):
            t = fit_text(label(col_names[c] if col_names else str(c), 18, MUTED), cell * 0.85, cell * 0.35)
            t.move_to(RIGHT * (cell * (c + 0.5)) + UP * (cell * 0.32))
            self.col_hdr.append(t)
        self.add(*self.row_hdr, *self.col_hdr)
        self.hdr_cur: Dict[Tuple[str, int], bool] = {}

    def appear(self) -> List:
        box_rows = [VGroup(*[self.boxes[(r, c)] for c in range(self.cols) if (r, c) in self.boxes])
                    for r in range(self.rows)]
        val_rows = [VGroup(*[self.vals[(r, c)] for c in range(self.cols) if (r, c) in self.vals])
                    for r in range(self.rows)]
        return [FadeIn(self.title), FadeIn(VGroup(*self.row_hdr, *self.col_hdr)),
                LaggedStart(*[Create(r) for r in box_rows], lag_ratio=0.15),
                LaggedStart(*[FadeIn(r) for r in val_rows], lag_ratio=0.15)]

    def headers(self, row: Optional[int], col: Optional[int]) -> List:
        """Highlight the current row / column index (driven by loop variables)."""
        anims = []
        for axis, hdrs, k in (("r", self.row_hdr, row), ("c", self.col_hdr, col)):
            for i, h in enumerate(hdrs):
                on = (i == k)
                if self.hdr_cur.get((axis, i), False) != on:
                    anims.append(h.animate.set_color(ACCESS if on else MUTED))
                    self.hdr_cur[(axis, i)] = on
        return anims


def dep_arrows(view: CellGrid, sources: Iterable[Tuple[int, ...]], target: Tuple[int, ...],
               color: str = DEP) -> VGroup:
    """Curved arrows from prerequisite cells to the cell being computed."""
    arrows = VGroup()
    t = view.center_of(target)
    for s in sources:
        s = tuple(s)
        if s == tuple(target) or not view.has(s):
            continue
        a = view.center_of(s)
        d = t - a
        dist = float(np.linalg.norm(d))
        if dist < 1e-6:
            continue
        u = d / dist
        start, end = a + u * view.cell * 0.32, t - u * view.cell * 0.36
        angle = -PI / 3 if abs(d[1]) < 1e-3 else -PI / 5
        arrows.add(CurvedArrow(start, end, angle=angle, color=color, stroke_width=4, tip_length=0.16))
    return arrows


# ------------------------------------------------------------------------------------------ pointers
class Pointer(VGroup):
    """A loop index pointer under an array cell: ▲ + variable name."""

    def __init__(self, var: str, color: str = ACCESS, size: float = 0.22):
        tri = Triangle(color=color, fill_opacity=1, stroke_width=0).scale_to_fit_width(size)
        name = label(var, 20, color)
        name.next_to(tri, DOWN, buff=0.04)
        super().__init__(tri, name)
        self.var = var
        self.visible = False

    def aim(self, view: ArrayView, i: int, offset: float = 0.0) -> np.ndarray:
        """Where the pointer goes to point at cell i (one cell past the end when the loop has finished)."""
        if view.has((i,)):
            c = view.center_of((i,))
        elif view.n:
            c = view.center_of((view.n - 1,)) + RIGHT * view.cell * (i - view.n + 1)
        else:
            c = view.get_center()
        top = c[1] - view.cell / 2 - 0.06 - offset
        return np.array([c[0], top - self.height / 2, 0])


# ------------------------------------------------------------------------------------------ panels
class Panel(VGroup):
    def __init__(self, title: str, width: float, height: float):
        super().__init__()
        self.w, self.h = width, height
        self.frame = RoundedRectangle(corner_radius=0.12, width=width, height=height, stroke_color=PANEL_EDGE,
                                      stroke_width=1.5, fill_color=PANEL, fill_opacity=1)
        self.head = label(title, 18, MUTED, font=SANS)
        self.head.move_to(self.frame.get_corner(UP + LEFT) + RIGHT * (self.head.width / 2 + 0.15) + DOWN * 0.2)
        self.add(self.frame, self.head)

    def top_left(self) -> np.ndarray:
        return self.frame.get_corner(UP + LEFT) + RIGHT * 0.18 + DOWN * 0.45


class VarsPanel(Panel):
    """Scalar variables: loop counters, scalar inputs and local variables, e.g. `avg = 3`.
    `expected` (the number of distinct variables in the trace) decides between one and two columns."""

    ROW = 0.36

    def __init__(self, width: float, height: float, expected: int = 4):
        super().__init__("variables", width, height)
        self.shown_values: Dict[str, Any] = {}
        self.items: Dict[str, Text] = {}
        self.order: List[str] = []
        self.rows = max(1, int((height - 0.62) / self.ROW))
        self.cols = 1 if expected <= self.rows else 2
        self.row_h = self.ROW if expected <= self.rows * self.cols else max(0.24, (height - 0.62) / -(-expected // 2))

    def _pos(self, k: int) -> np.ndarray:
        rows = max(1, int((self.h - 0.62) / self.row_h))
        col, row = divmod(k, rows)
        return self.frame.get_corner(UP + LEFT) + RIGHT * (0.18 + col * self.w / self.cols) + \
            DOWN * (0.62 + row * self.row_h)

    def _text(self, name, value, color) -> Text:
        t = label(f"{name} = {fmt(value)}", 22, color)
        return fit_text(t, self.w / self.cols - 0.3, self.row_h * 0.8)

    def set(self, name: str, value: Any, color: str = TEXT) -> List:
        if self.shown_values.get(name, object()) == (value, color):
            return []                                    # nothing changed
        self.shown_values[name] = (value, color)
        new = self._text(name, value, color)
        if name in self.items:
            old = self.items[name]
            new.move_to(old.get_left(), aligned_edge=LEFT)
            self.remove(old)
            self.add(new)
            self.items[name] = new
            return [out_fast(old, shift=UP * 0.12), in_late(new, shift=UP * 0.12)]
        self.order.append(name)
        new.move_to(self._pos(len(self.order) - 1), aligned_edge=LEFT)
        self.items[name] = new
        self.add(new)
        return [FadeIn(new)]

    def dim(self, name: str) -> List:
        if name in self.items:
            return [self.items[name].animate.set_opacity(0.35)]
        return []


class DecisionPanel(Panel):
    """Shows the current decision: a condition with its values and outcome, or a max/min choice
    between candidates (TAKE / SKIP etc.). Each call replaces the previous content."""

    def __init__(self, width: float, height: float):
        super().__init__("decision", width, height)
        self.content: Optional[VGroup] = None

    def _swap_content(self, group: VGroup) -> List:
        anims = []
        if self.content is not None:
            anims.append(out_fast(self.content))
            self.remove(self.content)
        group.move_to(self.frame.get_center() + DOWN * 0.12)
        self.content = group
        self.add(group)
        anims.append(in_late(group, shift=UP * 0.1))
        return anims

    def clear(self) -> List:
        if self.content is None:
            return []
        old = self.content
        self.remove(old)
        self.content = None
        return [FadeOut(old)]

    def condition(self, kind: str, text: str, result: bool, lhs: Optional[str] = None) -> List:
        w = self.w - 0.4
        head = fit_text(label(f"{kind} ({text})", 22, TEXT), w, 0.34)
        rows = [head]
        if lhs:
            rows.append(fit_text(label(lhs, 24, COMPARE), w, 0.36))
        badge_t = label("true" if result else "false", 24, BG, weight="BOLD")
        badge = RoundedRectangle(corner_radius=0.08, width=badge_t.width + 0.3, height=badge_t.height + 0.16,
                                 fill_color=TRUE if result else FALSE, fill_opacity=1, stroke_width=0)
        badge_t.move_to(badge)
        rows.append(VGroup(badge, badge_t))
        g = VGroup(*rows).arrange(DOWN, buff=0.12)
        return self._swap_content(g)

    def choice(self, kind: str, cands: List[Dict[str, Any]], winner: Optional[int]) -> List:
        """Candidates of a max/min (e.g. TAKE vs SKIP); the winner is outlined in green, the others dimmed.
        Short expressions sit side by side, long ones one per row."""
        n = max(1, len(cands))
        vertical = max((len(c["expr"]) for c in cands), default=0) > 18
        boxes = []
        for k, c in enumerate(cands):
            win = (k == winner)
            name = c.get("label") or f"option {k + 1}"
            val_s = "= " + fmt(c.get("value")) if c.get("value") is not None else "= ?"
            if vertical:
                bw = self.w - 0.35
                bh = min(0.62, (self.h - 0.75) / n - 0.08)
                lab = fit_text(label(name, 22, TRUE if win else MUTED, weight="BOLD"), bw * 0.3, bh * 0.5)
                ex = fit_text(label(c["expr"], 20, TEXT), bw * 0.48, bh * 0.45)
                val = fit_text(label(val_s, 26, TEXT if win else MUTED), bw * 0.18, bh * 0.6)
                frame = RoundedRectangle(corner_radius=0.1, width=bw, height=bh,
                                         stroke_color=TRUE if win else PANEL_EDGE, stroke_width=4 if win else 1.5,
                                         fill_color="#0F2A1B" if win else PANEL, fill_opacity=1)
                lab.move_to(frame.get_left() + RIGHT * (0.12 + lab.width / 2))
                val.move_to(frame.get_right() + LEFT * (0.12 + val.width / 2))
                gap_l = lab.get_right()[0] + 0.15
                gap_r = val.get_left()[0] - 0.15
                fit_text(ex, max(0.3, gap_r - gap_l), bh * 0.45)
                ex.move_to([(gap_l + gap_r) / 2, frame.get_center()[1], 0])
                box = VGroup(frame, lab, ex, val)
            else:
                bw = (self.w - 0.35) / n - 0.12
                lab = fit_text(label(name, 22, TRUE if win else MUTED, weight="BOLD"), bw - 0.15, 0.3)
                ex = fit_text(label(c["expr"], 18, TEXT), bw - 0.15, 0.26)
                val = fit_text(label(val_s, 26, TEXT if win else MUTED), bw - 0.15, 0.36)
                inner = VGroup(lab, ex, val).arrange(DOWN, buff=0.08)
                frame = RoundedRectangle(corner_radius=0.1, width=bw, height=inner.height + 0.25,
                                         stroke_color=TRUE if win else PANEL_EDGE, stroke_width=4 if win else 1.5,
                                         fill_color="#0F2A1B" if win else PANEL, fill_opacity=1)
                inner.move_to(frame)
                box = VGroup(frame, inner)
            if winner is not None and not win:
                box.set_opacity(0.55)
            boxes.append(box)
        row = VGroup(*boxes).arrange(DOWN if vertical else RIGHT, buff=0.1)
        head = label(f"{kind}( ... )", 18, MUTED)
        g = VGroup(head, row).arrange(DOWN, buff=0.08)
        if g.height > self.h - 0.45:
            g.scale_to_fit_height(self.h - 0.45)
        return self._swap_content(g)

    def statement(self, stmt: str, detail: Optional[str], color: str = WRITE) -> List:
        """A scalar assignment: the statement, and the arithmetic with the traced values."""
        w = self.w - 0.4
        rows = [fit_text(label(stmt, 22, TEXT), w, 0.34)]
        if detail:
            rows.append(fit_text(label(detail, 26, color), w, 0.4))
        return self._swap_content(VGroup(*rows).arrange(DOWN, buff=0.16))

    def message(self, text: str, color: str = TEXT) -> List:
        return self._swap_content(VGroup(fit_text(label(text, 24, color), self.w - 0.4, 0.4)))


class CallStack(Panel):
    """Recursion: one frame per active call, newest on top. When the recursion is deeper than the panel,
    the newest frames are drawn and a "+k more" line stands for the rest; a frame shows its return value
    before it disappears."""

    def __init__(self, width: float, height: float, max_frames: int = 6):
        super().__init__("call stack", width, height)
        self.texts: List[str] = []              # every active call, oldest first
        self.shown: Dict[int, VGroup] = {}      # stack position -> drawn frame
        self.max_frames = max(1, min(max_frames, int((height - 0.6) / 0.38)))
        self.more: Optional[Text] = None
        self._ret: Optional[VMobject] = None

    def _frame(self, text: str) -> VGroup:
        t = fit_text(label(text, 20, TEXT), self.w - 0.5, 0.26)
        r = RoundedRectangle(corner_radius=0.06, width=self.w - 0.3, height=0.34, stroke_color=COMPARE,
                             stroke_width=2, fill_color="#1C1636", fill_opacity=1)
        t.move_to(r)
        return VGroup(r, t)

    def _slot(self, k: int) -> np.ndarray:
        return self.frame.get_bottom() + UP * (0.28 + k * 0.38)

    def _layout(self, popped: Optional[VGroup] = None) -> List:
        n = len(self.texts)
        cap = self.max_frames if n <= self.max_frames else self.max_frames - 1
        first = max(0, n - cap)                  # positions [first, n) are drawn
        offset = 1 if first > 0 else 0           # slot 0 holds "+k more" when frames are hidden
        anims = []
        for pos in list(self.shown):
            if pos < first or pos >= n:
                f = self.shown.pop(pos)
                self.remove(f)
                if f is not popped:
                    anims.append(out_fast(f))
        for pos in range(first, n):
            slot = self._slot(pos - first + offset)
            if pos in self.shown:
                f = self.shown[pos]
                if np.linalg.norm(f.get_center() - slot) > 1e-3:
                    anims.append(f.animate.move_to(slot))
            else:
                f = self._frame(self.texts[pos]).move_to(slot)
                self.shown[pos] = f
                self.add(f)
                anims.append(in_late(f, shift=DOWN * 0.15))
        if self.more is not None:
            self.remove(self.more)
            anims.append(out_fast(self.more))
            self.more = None
        if first > 0:
            self.more = fit_text(label(f"+{first} more below", 18, MUTED), self.w - 0.4, 0.24).move_to(self._slot(0))
            self.add(self.more)
            anims.append(in_late(self.more))
        return anims

    def push(self, text: str) -> List:
        self.texts.append(text)
        return self._layout()

    def pop(self, ret_text: Optional[str]) -> List:
        if not self.texts:
            return []
        pos = len(self.texts) - 1
        self.texts.pop()
        f = self.shown.get(pos)
        anims = []
        if f is not None and ret_text:
            r = fit_text(label(ret_text, 20, TRUE), self.w - 0.4, 0.26).move_to(f.get_center())
            self.add(r)
            self._ret = r
            anims += [out_fast(f), in_late(r)]
        elif f is not None:
            anims.append(FadeOut(f, shift=UP * 0.2))
        return anims + self._layout(popped=f)

    def clear_ret(self) -> List:
        r = self._ret
        if r is None:
            return []
        self.remove(r)
        self._ret = None
        return [FadeOut(r)]


class MapView(Panel):
    """A hash map: one `key -> value` row per entry (newest rows at the bottom; oldest scroll away)."""

    def __init__(self, name: str, width: float, height: float):
        super().__init__(f"{name} (hash map)", width, height)
        self.rows: Dict[Any, VGroup] = {}
        self.order: List[Any] = []
        self.max_rows = max(1, int((height - 0.55) / 0.36))

    def appear(self) -> List:
        """Hash-map initialisation: an empty panel with the map's name."""
        return [FadeIn(self)]

    def _row(self, k, v, color=TEXT) -> VGroup:
        kt = fit_text(label(fmt(k), 20, ACCESS), (self.w - 0.5) * 0.45, 0.26)
        at = label("→", 20, MUTED)
        vt = fit_text(label(fmt(v), 20, color), (self.w - 0.5) * 0.4, 0.26)
        g = VGroup(kt, at, vt).arrange(RIGHT, buff=0.15)
        return g

    def _slot(self, k: int) -> np.ndarray:
        return self.top_left() + DOWN * (k * 0.36)

    def put(self, key, value) -> List:
        """Insertion: a new row slides in. Update: the value cross-fades and flashes."""
        if key in self.rows:
            old = self.rows[key]
            new = self._row(key, value, WRITE)
            new.move_to(old.get_left(), aligned_edge=LEFT)
            self.remove(old)
            self.add(new)
            self.rows[key] = new
            return [out_fast(old), in_late(new)]
        anims = []
        if len(self.order) >= self.max_rows:
            gone = self.order.pop(0)
            g = self.rows.pop(gone)
            self.remove(g)
            anims.append(FadeOut(g))
            for i, k in enumerate(self.order):
                anims.append(self.rows[k].animate.move_to(self._slot(i), aligned_edge=LEFT))
        new = self._row(key, value, WRITE)
        new.move_to(self._slot(len(self.order)), aligned_edge=LEFT)
        self.order.append(key)
        self.rows[key] = new
        self.add(new)
        return anims + [FadeIn(new, shift=LEFT * 0.3)]

    def calm(self) -> List:
        return [g[2].animate.set_color(TEXT) for g in self.rows.values() if g[2].color != TEXT]

    def get(self, key, hit: bool) -> List:
        if hit and key in self.rows:
            return [Indicate(self.rows[key], color=TRUE, scale_factor=1.15)]
        return []


# ------------------------------------------------------------------------------------------ DP graph
NODE = {  # state of a node -> (stroke, fill, stroke width)
    "pending": ("#334155", "#0F172A", 1.5),
    "base": ("#64748B", "#1E293B", 2.0),
    "prereq": (DEP, "#0C2F45", 3.5),
    "current": (ACCESS, "#3B2A0B", 4.0),
    "done": (WRITE, "#0F3A22", 2.0),
    "stale": (FALSE, "#3A1212", 3.5),
}


class DepGraph(Panel):
    """Dependency graph of a DP: one node per state, an arrow prerequisite -> state when the state is
    computed. 2-D states sit on a grid (row, column); 1-D states and memo keys on a circle. A read of a
    state that is computed only later is drawn in red (evaluation order violates the dependencies)."""

    def __init__(self, width: float, height: float, keys: List[Tuple], written: set,
                 title: str = "dependency graph"):
        super().__init__(title, width, height)
        self.keys = list(keys)
        self.written = set(written)
        self.done: set = set()
        self.order: List[Tuple] = []
        self.edges: Dict[Tuple, VMobject] = {}
        self.marked: Dict[Tuple, str] = {}
        self.active: List[Tuple] = []
        self.state: Dict[Tuple, str] = {}
        self.nodes: Dict[Tuple, VGroup] = {}
        self.vals: Dict[Tuple, Text] = {}
        top = self.frame.get_corner(UP + LEFT) + RIGHT * 0.25 + DOWN * 0.6
        aw, ah = width - 0.5, height - 0.8
        two_d = all(len(k) == 2 for k in self.keys)
        pos: Dict[Tuple, np.ndarray] = {}
        if two_d:
            rows = sorted({k[0] for k in self.keys})
            cols = sorted({k[1] for k in self.keys})
            dx, dy = aw / max(1, len(cols)), ah / max(1, len(rows))
            for k in self.keys:
                pos[k] = top + RIGHT * (dx * (cols.index(k[1]) + 0.5)) + DOWN * (dy * (rows.index(k[0]) + 0.5))
            r = min(0.22, 0.3 * min(dx, dy))
        else:
            n = max(1, len(self.keys))
            c = top + RIGHT * (aw / 2) + DOWN * (ah / 2)
            if n <= 4:
                dx = aw / n
                for i, k in enumerate(self.keys):
                    pos[k] = top + RIGHT * (dx * (i + 0.5)) + DOWN * (ah / 2)
                r = min(0.24, 0.3 * dx)
            else:
                R = min(aw, ah) / 2 - 0.3
                for i, k in enumerate(self.keys):
                    a = PI / 2 + PI / n - TAU * i / n          # clockwise from the top
                    pos[k] = c + R * np.array([np.cos(a), np.sin(a), 0])
                r = min(0.24, 0.42 * R * np.sin(PI / n))
        self.r = r
        self.pos = pos
        self.edge_layer, self.node_layer = VGroup(), VGroup()
        self.add(self.edge_layer, self.node_layer)
        for k in self.keys:
            circ = Circle(radius=r)
            circ.move_to(pos[k])
            self._style(circ, "pending")
            self.state[k] = "pending"
            lab = fit_text(label(",".join(str(x) for x in k), 14, MUTED), r * 3.2, r * 0.8)
            if two_d:
                lab.next_to(circ, DOWN, buff=0.02)
            else:
                out = pos[k] - (top + RIGHT * (aw / 2) + DOWN * (ah / 2))
                d = out / (np.linalg.norm(out) or 1.0)
                lab.move_to(pos[k] + d * (r + 0.14))
            g = VGroup(circ, lab)
            self.nodes[k] = g
            self.node_layer.add(g)

    @staticmethod
    def _style(circ, state):
        stroke, fill, w = NODE[state]
        circ.set_stroke(stroke, w).set_fill(fill, 1.0)

    def _restyle(self, k, state) -> List:
        if self.state.get(k) == state:
            return []
        self.state[k] = state
        stroke, fill, w = NODE[state]
        return [self.nodes[k][0].animate.set_stroke(stroke, w).set_fill(fill, 1.0)]

    def _value(self, k, v) -> List:
        t = fit_text(label(fmt(v), 20, TEXT), self.r * 1.6, self.r * 0.9).move_to(self._at(k))
        anims = []
        node = self.nodes[k]                 # the value lives inside the node's group: drawn above its circle
        if k in self.vals:
            old = self.vals[k]
            node.remove(old)
            anims.append(out_fast(old))
        self.vals[k] = t
        node.add(t)
        return anims + [in_late(t)]

    def _at(self, k) -> np.ndarray:
        """Current centre of a node (the panel may have been moved since it was built)."""
        return self.nodes[k][0].get_center()

    def _edge(self, a, b) -> VMobject:
        pa, pb = self._at(a), self._at(b)
        d = pb - pa
        dist = float(np.linalg.norm(d)) or 1.0
        u = d / dist
        start, end = pa + u * self.r, pb - u * self.r
        return Arrow(start, end, buff=0, stroke_width=2.5, tip_length=0.1, max_tip_length_to_length_ratio=0.25,
                     color=DEP)

    def compute(self, key: Tuple, value: Any, deps: List[Tuple[Tuple, Any]]) -> List:
        """The state `key` is computed from `deps` [(state, value)]: new arrows appear and light up,
        prerequisites are blue, the state turns amber and shows its value."""
        anims = self.settle()
        if key not in self.nodes:
            return anims
        for d, dv in deps:
            if d not in self.nodes or d == key:
                continue
            stale = d in self.written and d not in self.done
            if d not in self.done and not stale:
                anims += self._restyle(d, "base")
                if d not in self.vals and dv is not None:
                    anims += self._value(d, dv)
            self.marked[d] = "stale" if stale else "prereq"
            anims += self._restyle(d, self.marked[d])
            e = self.edges.get((d, key))
            color = FALSE if stale else DEP
            if e is None:
                e = self._edge(d, key).set_color(color)
                self.edges[(d, key)] = e
                self.edge_layer.add(e)
                anims.append(Create(e))
            else:
                anims.append(e.animate.set_color(color).set_stroke(width=3.5))
            self.active.append((d, key))
        anims += self._restyle(key, "current")
        anims += self._value(key, value)
        if key not in self.done:
            self.done.add(key)
            self.order.append(key)
        self.current = key
        return anims

    def settle(self) -> List:
        """End of a step: the current state becomes 'done', prerequisites and arrows go back to rest."""
        anims = []
        cur = getattr(self, "current", None)
        if cur is not None:
            anims += self._restyle(cur, "done")
            self.current = None
        for d in list(self.marked):
            anims += self._restyle(d, "done" if d in self.done else "base")
        self.marked.clear()
        for e in self.active:
            if e in self.edges:
                anims.append(self.edges[e].animate.set_color("#475569").set_stroke(width=2.0))
        self.active.clear()
        return anims

    def sweep(self) -> List:
        """Replay the evaluation order over the graph (a topological order when no arrow is red)."""
        return [LaggedStart(*[Indicate(self.nodes[k], color=ANSWER, scale_factor=1.3) for k in self.order],
                            lag_ratio=0.35)] if self.order else []


# ------------------------------------------------------------------------------------------ code
KW = r"\b(for|while|if|else|return|break|continue|do|switch|case|auto|const|class|struct|public|private|using|namespace|template|typename)\b"
TYPES = r"\b(int|long|double|float|bool|char|void|string|vector|unordered_map|map|size_t|unsigned|pair|std)\b"


def _markup(line: str) -> str:
    import re
    esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    code, comment = line, ""
    if "//" in line:
        i = line.index("//")
        code, comment = line[:i], line[i:]
    out, pos = [], 0
    pat = re.compile(f"(?P<kw>{KW})|(?P<ty>{TYPES})|(?P<num>\\b\\d+\\b)")
    for m in pat.finditer(code):
        out.append(esc(code[pos:m.start()]))
        color = "#C084FC" if m.group("kw") else ("#7DD3FC" if m.group("ty") else "#FCA5A5")
        out.append(f'<span foreground="{color}">{esc(m.group(0))}</span>')
        pos = m.end()
    out.append(esc(code[pos:]))
    if comment:
        out.append(f'<span foreground="#64748B">{esc(comment)}</span>')
    return "".join(out)


class CodePanel(VGroup):
    """Source code with line numbers; `goto(line)` moves the highlight bar to the executing line."""

    def __init__(self, code: str, width: float, height: float):
        super().__init__()
        from manim import MarkupText
        self.w, self.h = width, height
        lines = code.replace("\t", "    ").rstrip("\n").split("\n")
        self.n = len(lines)
        lines = [self.shorten(ln) for ln in lines]
        self.frame = RoundedRectangle(corner_radius=0.12, width=width, height=height, stroke_color=PANEL_EDGE,
                                      stroke_width=1.5, fill_color=PANEL, fill_opacity=1)
        self.add(self.frame)
        step = 0.42
        char_w = Text("x" * 20, font=MONO, font_size=20).width / 20
        body = VGroup()
        self.line_mobs: List[VMobject] = []
        for k, ln in enumerate(lines):
            num = Text(f"{k + 1:>2}", font=MONO, font_size=20, color="#475569")
            if ln.strip():
                lead = len(ln) - len(ln.lstrip(" "))
                t = MarkupText(_markup(ln.strip()), font=MONO, font_size=20, color=TEXT)
                indent = lead * char_w
            else:
                t, indent = Text("x", font=MONO, font_size=20).set_opacity(0), 0
            y = -k * step
            num.move_to([0, y, 0], aligned_edge=LEFT)
            t.move_to([0.62 + indent, y, 0], aligned_edge=LEFT)
            row = VGroup(num, t)
            self.line_mobs.append(row)
            body.add(row)
        # fit the code into the panel
        avail_w, avail_h = width - 0.3, height - 0.3
        s = min(1.0, avail_w / max(body.width, 1e-6), avail_h / max(body.height + step, 1e-6))
        body.scale(s)
        body.move_to(self.frame.get_center())
        body.align_to(self.frame, LEFT).shift(RIGHT * 0.15)
        body.align_to(self.frame, UP).shift(DOWN * 0.18)
        self.step = step * s
        self.body = body
        self.bar = Rectangle(width=width - 0.12, height=self.step * 1.05, stroke_width=0, fill_color="#2D3B55",
                             fill_opacity=0.0)
        self.bar_edge = Rectangle(width=0.06, height=self.step * 1.05, stroke_width=0, fill_color=ACCESS,
                                  fill_opacity=0.0)
        self.add(self.bar, self.bar_edge, body)
        self.current: Optional[int] = None

    MAX_CHARS = 50

    @classmethod
    def shorten(cls, ln: str) -> str:
        """Keep the panel readable: drop a trailing comment from long lines, then cut what is still too long."""
        if len(ln) > cls.MAX_CHARS and "//" in ln and ln.strip()[:2] != "//":
            ln = ln[:ln.index("//")].rstrip()
        if len(ln) > cls.MAX_CHARS:
            ln = ln[:cls.MAX_CHARS - 1] + "…"
        return ln

    def _y(self, line: int) -> float:
        return self.line_mobs[line - 1].get_center()[1]

    def goto(self, line: Optional[int]) -> List:
        if not line or line < 1 or line > self.n or line == self.current:
            return []
        y = self._y(line)
        x = self.frame.get_center()[0]
        ex = self.frame.get_left()[0] + 0.06
        first = self.current is None
        self.current = line
        if first:
            self.bar.move_to([x, y, 0])
            self.bar_edge.move_to([ex, y, 0])
            return [self.bar.animate.set_fill(opacity=1.0), self.bar_edge.animate.set_fill(opacity=1.0)]
        return [self.bar.animate.move_to([x, y, 0]), self.bar_edge.animate.move_to([ex, y, 0])]


class Narration(VGroup):
    """One line of explanation at the bottom of the frame."""

    def __init__(self, width: float, center: np.ndarray):
        super().__init__()
        self.w, self.c = width, center
        self.cur: Optional[Text] = None

    def say(self, text: str, color: str = TEXT) -> List:
        new = fit_text(label(text, 24, color, font=SANS), self.w, 0.42).move_to(self.c)
        anims = []
        if self.cur is not None:
            anims.append(out_fast(self.cur))
            self.remove(self.cur)
        self.cur = new
        self.add(new)
        anims.append(in_late(new))
        return anims