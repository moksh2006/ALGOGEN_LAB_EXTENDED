"""Turn trace ops into narrated steps (no Manim here, so the text is also shown on the web page).

The only problem-specific input is an optional `labels` profile from library.py, e.g. for 0/1 knapsack
{"choice": ["TAKE item {i}", "SKIP item {i}"]}: in a max/min choice the candidate that adds something
('+') gets the first label and the other one the second. Without a profile, candidates are shown by
their expressions only.
"""
import re
from typing import Any, Dict, List, Optional

from .primitives_fmt import fmt


def cell_name(names: Dict[Any, str], cid, idx) -> str:
    return names.get(cid, "?") + "".join(f"[{i}]" for i in idx)


class Story:
    def __init__(self, ops: List[Dict[str, Any]], code: str, labels: Optional[Dict[str, Any]] = None):
        self.ops = ops
        self.src = code.replace("\t", "    ").replace("\r\n", "\n").split("\n")
        self.labels = labels or {}
        self.names: Dict[Any, str] = {}
        self.loopvars: Dict[str, Any] = {}

    def comment(self, line: Optional[int]) -> str:
        if line and 0 < line <= len(self.src) and "//" in self.src[line - 1]:
            return self.src[line - 1].split("//", 1)[1].strip()
        return ""

    def fill(self, text: str) -> str:
        def rep(m):
            v = self.loopvars.get(m.group(1))
            return fmt(v) if v is not None else m.group(0)
        return re.sub(r"\{(\w+)\}", rep, text)

    def label_choice(self, choice: Dict[str, Any], new: Any) -> Optional[int]:
        """Adds 'label' to each candidate; returns the index of the winner (value equal to the result)."""
        cands = choice["candidates"]
        by_expr = {re.sub(r"\s+", "", k): v for k, v in (self.labels.get("exprs") or {}).items()}
        for c in cands:
            key = re.sub(r"\s+", "", c["expr"])
            if key in by_expr:
                c["label"] = self.fill(by_expr[key])
        lab = self.labels.get("choice")
        if lab and len(cands) == 2:
            plus = [("+" in c["expr"]) for c in cands]
            if plus[0] != plus[1]:
                for c, p in zip(cands, plus):
                    c["label"] = self.fill(lab[0] if p else lab[1])
        winner = None
        for k, c in enumerate(cands):
            if c.get("value") is not None and c["value"] == new:
                winner = k
                break
        return winner

    def describe(self, op: Dict[str, Any]) -> str:
        t = op["op"]
        n = self.names
        if t == "array":
            n[op["id"]] = op["name"]
            vals = op["values"]
            if op.get("role") == "input":
                return f"Input {op['name']} = [{', '.join(fmt(v) for v in vals)}]"
            if vals and all(v == vals[0] for v in vals):
                return f"Create {op['name']}: {len(vals)} cells, all {fmt(vals[0])}"
            return f"Create {op['name']} = [{', '.join(fmt(v) for v in vals)}]"
        if t == "table":
            n[op["id"]] = op["name"]
            g = op["values"]
            flat = [v for r in g for v in r]
            fill = f", filled with {fmt(flat[0])}" if flat and all(v == flat[0] for v in flat) else ""
            return f"Create the DP table {op['name']}: {len(g)} rows x {max((len(r) for r in g), default=0)} columns{fill}"
        if t == "map":
            n[op["id"]] = op["name"]
            return f"Create an empty hash map {op['name']}"
        if t == "scalars":
            return "Inputs: " + ", ".join(f"{k} = {fmt(v)}" for k, v in op["values"].items())
        if t == "loop":
            if op.get("var"):
                if op["cond"]:
                    self.loopvars[op["var"]] = op["value"]
                    return f"Loop: {op['var']} = {fmt(op['value'])}"
                return f"Loop over {op['var']} ends ({op['var']} = {fmt(op['value'])}: condition is false)"
            return "Loop condition is " + ("true" if op["cond"] else "false: loop ends")
        if t == "branch":
            d = op.get("detail") or {}
            res = "true" if op["value"] else "false"
            if "lv" in d:
                return f"Check {d['left']} {d['op']} {d['right']}:  {fmt(d['lv'])} {d['op']} {fmt(d['rv'])}  ->  {res}"
            return f"Check {op['text']}  ->  {res}"
        if t == "write":
            tgt = cell_name(n, op["id"], op["idx"])
            note = self.comment(op.get("line"))
            note = f"   ({note})" if note else ""
            ch = op.get("choice")
            if ch:
                win = self.label_choice(ch, op["new"])
                vals = ", ".join(fmt(c.get("value")) if c.get("value") is not None else c["expr"]
                                 for c in ch["candidates"])
                verdict = ""
                if win is not None:
                    w = ch["candidates"][win]
                    verdict = f"  ->  {w.get('label') or w['expr']}"
                kept = "  (unchanged)" if op.get("unchanged") else ""
                return f"{tgt} = {ch['kind']}({vals}) = {fmt(op['new'])}{verdict}{kept}"
            deps = [cell_name(n, d["id"], d["idx"]) for d in op.get("deps", [])]
            src = f" from {', '.join(deps[:3])}" if deps else ""
            if op.get("unchanged"):
                return f"{tgt} = {fmt(op['new'])}{src} (value unchanged){note}"
            return f"{tgt} = {fmt(op['new'])}{src}   (was {fmt(op['old'])}){note}"
        if t == "set":
            name, v = op["name"], op["value"]
            ch = op.get("choice")
            if ch:
                win = self.label_choice(ch, v)
                vals = ", ".join(fmt(c.get("value")) if c.get("value") is not None else c["expr"]
                                 for c in ch["candidates"])
                verdict = ""
                if win is not None:
                    w = ch["candidates"][win]
                    verdict = f"  ->  {w.get('label') or w['expr']}"
                return f"{name} = {ch['kind']}({vals}) = {fmt(v)}{verdict}"
            calc = f":   {op['calc']}" if op.get("calc") and op["calc"] != fmt(v) else ""
            if op.get("first"):
                return f"{op['stmt']}{calc}   ->   {name} = {fmt(v)}"
            if op.get("old") == v and not calc:
                return f"{op['stmt']}   ->   {name} stays {fmt(v)}"
            return f"{op['stmt']}{calc}   ->   {name} = {fmt(v)}"
        if t == "swap":
            nm = n.get(op["id"], "?")
            return f"Swap {nm}[{op['i']}] = {fmt(op['vi'])} and {nm}[{op['j']}] = {fmt(op['vj'])}"
        if t == "read":
            return f"Read {cell_name(n, op['id'], op['idx'])} = {fmt(op['value'])}"
        if t == "resize":
            return f"{n.get(op['id'], '?')} now has {len(op['values'])} elements"
        if t == "map_get":
            nm = n.get(op["id"], "?")
            return (f"Look up {nm}[{fmt(op['key'])}]: found {fmt(op['value'])}" if op["hit"]
                    else f"Look up {nm}[{fmt(op['key'])}]: not stored yet")
        if t == "map_put":
            nm = n.get(op["id"], "?")
            if op.get("old") is None:
                return f"Insert {nm}[{fmt(op['key'])}] = {fmt(op['new'])}"
            return f"Update {nm}[{fmt(op['key'])}] = {fmt(op['new'])} (was {fmt(op['old'])})"
        if t == "call":
            args = ", ".join(f"{k} = {fmt(v)}" for k, v in op["args"].items())
            return f"Call {op['name']}({args})"
        if t == "return":
            args = ", ".join(fmt(v) for v in op["args"].values())
            if op.get("value") is None:
                return f"{op['name']}({args}) returns"
            return f"{op['name']}({args}) returns {fmt(op['value'])}"
        if t == "result":
            return f"Answer: {fmt(op['value'])}"
        if t == "error":
            return "Stopped: " + op["message"]
        return t

    def steps(self) -> List[Dict[str, Any]]:
        """[{op index, line, text}] for the web page transcript."""
        out = []
        saved = dict(self.names), dict(self.loopvars)
        for k, op in enumerate(self.ops):
            out.append({"i": k, "op": op["op"], "line": op.get("line"), "text": self.describe(op)})
        self.names, self.loopvars = saved
        return out