"""Evaluate small C++ expressions (as written in the source) against traced values.

Used only to *label* the animation, e.g. to show the two candidates of `max(dp[i-1][w], dp[i-1][w-wt[i-1]] + val[i-1])`
with their numbers. If anything is not understood, `evaluate` returns None and the caller falls back to
showing the traced values only; it never guesses.
"""
import ast
import re
from typing import Any, Dict, List, Optional

LIMITS = {"INT_MAX": 2 ** 31 - 1, "INT_MIN": -2 ** 31, "LLONG_MAX": 2 ** 63 - 1, "LLONG_MIN": -2 ** 63,
          "true": True, "false": False}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
        ast.FloorDiv: lambda a, b: int(a / b) if isinstance(a, int) and isinstance(b, int) else a / b,
        ast.Div: lambda a, b: int(a / b) if isinstance(a, int) and isinstance(b, int) else a / b,
        ast.Mod: lambda a, b: a - b * int(a / b)}
_CMP = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
        ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}


def to_python(expr: str) -> str:
    e = expr.strip()
    e = re.sub(r"\bstd::", "", e)
    e = re.sub(r"\b([A-Za-z_]\w*)\s*\.\s*(size|length)\s*\(\s*\)", r"len(\1)", e)
    e = e.replace("&&", " and ").replace("||", " or ")
    e = re.sub(r"!(?!=)", " not ", e)
    e = re.sub(r"(\d)(LL|ll|L|l|u|U)\b", r"\1", e)
    return e


def split_args(s: str) -> List[str]:
    out, depth, cur = [], 0, ""
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += c
    if cur.strip():
        out.append(cur.strip())
    return out


def call_args(text: str, fname_re: str = r"(?:std::)?(max|min)") -> Optional[tuple]:
    """('max', [arg1, arg2, ...]) for the first max(...)/min(...) call in `text`."""
    m = re.search(r"\b" + fname_re + r"\s*\(", text)
    if not m:
        return None
    i, depth = m.end() - 1, 0
    for k in range(i, len(text)):
        if text[k] == "(":
            depth += 1
        elif text[k] == ")":
            depth -= 1
            if depth == 0:
                inner = text[i + 1:k]
                args = split_args(inner)
                if len(args) == 1 and args[0].startswith("{"):          # max({a, b, c})
                    args = split_args(args[0].strip("{} "))
                return m.group(1), args
    return None


def evaluate(expr: str, env: Dict[str, Any]) -> Optional[Any]:
    try:
        tree = ast.parse(to_python(expr), mode="eval")
        return _ev(tree.body, env)
    except Exception:
        return None


def _ev(n, env):
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, bool, str)):
        return n.value
    if isinstance(n, ast.Name):
        if n.id in env:
            v = env[n.id]
            if v is None:
                raise KeyError(n.id)
            return v
        if n.id in LIMITS:
            return LIMITS[n.id]
        raise KeyError(n.id)
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        return _BIN[type(n.op)](_ev(n.left, env), _ev(n.right, env))
    if isinstance(n, ast.UnaryOp):
        v = _ev(n.operand, env)
        if isinstance(n.op, ast.USub):
            return -v
        if isinstance(n.op, ast.UAdd):
            return v
        if isinstance(n.op, ast.Not):
            return not v
    if isinstance(n, ast.Compare):
        left = _ev(n.left, env)
        for op, right in zip(n.ops, n.comparators):
            r = _ev(right, env)
            if not _CMP[type(op)](left, r):
                return False
            left = r
        return True
    if isinstance(n, ast.BoolOp):
        vals = [_ev(v, env) for v in n.values]
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.Subscript):
        base = _ev(n.value, env)
        idx = _ev(n.slice, env)
        if isinstance(base, dict):
            return base[idx]
        if not isinstance(idx, int) or idx < 0:
            raise IndexError(idx)
        return base[idx]
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
        args = [_ev(a, env) for a in n.args]
        f = n.func.id
        if f in ("max", "min") and args:
            return max(args) if f == "max" else min(args)
        if f == "abs" and len(args) == 1:
            return abs(args[0])
        if f == "len" and len(args) == 1:
            return len(args[0])
    raise ValueError(ast.dump(n))