"""Static analysis of submitted C++ DP code (no execution).

* find the entry function (LeetCode-style `class Solution` method or a free function)
* parse its parameters into a small set of supported types
* describe the code: loops, recursion, memo containers, DP containers (best-effort, textual)

The runtime tracer (dp_trace.hpp) is the source of truth for what the code *does*;
this module only finds what to call and gives the static context.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

SUPPORTED = {"int", "long long", "long", "double", "bool", "string", "char",
             "vector<int>", "vector<long long>", "vector<long>", "vector<double>", "vector<bool>",
             "vector<char>", "vector<string>",
             "vector<vector<int>>", "vector<vector<long long>>", "vector<vector<char>>"}


@dataclass
class Param:
    name: str
    ctype: str          # normalised type, e.g. "vector<int>"
    raw: str            # as written

    @property
    def kind(self) -> str:
        t = self.ctype
        if t.startswith("vector<vector<"):
            return "vec2"
        if t == "vector<string>":
            return "vecstr"
        if t.startswith("vector<"):
            return "vec"
        if t == "string":
            return "str"
        return "scalar"

    @property
    def elem(self) -> str:
        t = self.ctype
        while t.startswith("vector<"):
            t = t[len("vector<"):-1]
        return t


@dataclass
class Function:
    name: str
    ret: str
    params: List[Param]
    line: int
    is_method: bool
    body: str = ""
    calls_self: bool = False


@dataclass
class CodeInfo:
    source: str
    functions: List[Function]
    entry: Optional[Function]
    has_class_solution: bool
    has_main: bool
    loops: List[Tuple[int, str]] = field(default_factory=list)       # (line, header)
    recursion: List[str] = field(default_factory=list)                # recursive function names
    memo_hints: List[Tuple[int, str]] = field(default_factory=list)   # (line, text)
    containers: List[Tuple[int, str, str]] = field(default_factory=list)  # (line, type, name)
    warnings: List[str] = field(default_factory=list)


def strip_comments(src: str) -> str:
    """Remove comments but keep line structure (so line numbers stay valid)."""
    out, i, n = [], 0, len(src)
    while i < n:
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j < 0 else j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            chunk = src[i:(n if j < 0 else j + 2)]
            out.append("\n" * chunk.count("\n"))
            i = n if j < 0 else j + 2
        elif src[i] in "\"'":
            q = src[i]
            j = i + 1
            while j < n and src[j] != q:
                j += 2 if src[j] == "\\" else 1
            out.append(src[i:j + 1])
            i = j + 1
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def normalise_type(t: str) -> str:
    t = re.sub(r"\bconst\b", "", t)
    t = t.replace("std::", "").replace("&", "").replace("*", "")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"\s*([<>,])\s*", r"\1", t)
    t = t.replace("long long int", "long long").replace("unsigned ", "")
    return t


def split_params(s: str) -> List[str]:
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts if p.strip()]


def parse_param(p: str) -> Optional[Param]:
    p = p.split("=")[0].strip()
    m = re.match(r"^(.*?)([A-Za-z_]\w*)\s*(\[\s*\])?$", p)
    if not m:
        return None
    t, name = m.group(1), m.group(2)
    return Param(name=name, ctype=normalise_type(t), raw=p)


FUNC_RE = re.compile(
    r"(?P<ret>[A-Za-z_][\w:<>,\s\*&]*?)\s+(?P<name>[A-Za-z_]\w*)\s*\((?P<params>[^()]*)\)\s*(const)?\s*\{")
KEYWORDS = {"if", "for", "while", "switch", "return", "else", "do", "catch", "sizeof"}


def matching_brace(s: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return len(s) - 1


def analyse(source: str, entry_hint: Optional[List[str]] = None) -> CodeInfo:
    src = strip_comments(source.replace("\t", "    "))
    funcs: List[Function] = []
    cls = re.search(r"\b(class|struct)\s+Solution\b", src)
    cls_span = None
    if cls:
        ob = src.find("{", cls.end())
        cls_span = (ob, matching_brace(src, ob))
    for m in FUNC_RE.finditer(src):
        name = m.group("name")
        ret = normalise_type(re.sub(r"\b(public|private|protected)\s*:", " ", m.group("ret")))
        ret = re.sub(r"^(static|inline|virtual|constexpr|explicit)\s+", "", ret).strip()
        if name in KEYWORDS or ret.split()[-1] in KEYWORDS or ret in ("else", "return", "new"):
            continue
        params = [parse_param(p) for p in split_params(m.group("params"))]
        if any(p is None for p in params):
            continue
        ob = m.end() - 1
        body = src[ob:matching_brace(src, ob) + 1]
        line = src.count("\n", 0, m.start("name")) + 1
        is_method = bool(cls_span and cls_span[0] < m.start() < cls_span[1])
        f = Function(name=name, ret=ret, params=params, line=line, is_method=is_method, body=body)
        f.calls_self = len(re.findall(r"\b%s\s*\(" % re.escape(name), body)) > 0
        funcs.append(f)
    # entry: not main, prefer hint, prefer methods not called by other functions
    cands = [f for f in funcs if f.name != "main"]
    called = {f.name for f in cands for g in cands if g is not f and re.search(r"\b%s\s*\(" % re.escape(f.name), g.body)}
    entry = None
    if entry_hint:
        hints = [h.lower() for h in entry_hint]
        for f in cands:
            if f.name.lower() in hints:
                entry = f
                break
    if entry is None:
        roots = [f for f in cands if f.name not in called]
        pool = [f for f in roots if f.is_method] or roots or cands
        entry = pool[0] if pool else None
    info = CodeInfo(source=source, functions=funcs, entry=entry, has_class_solution=bool(cls),
                    has_main=any(f.name == "main" for f in funcs))
    lines = src.split("\n")
    for k, ln in enumerate(lines, 1):
        if re.search(r"\bfor\s*\(", ln) or re.search(r"\bwhile\s*\(", ln):
            info.loops.append((k, ln.strip()))
        if re.search(r"\b(unordered_map|map)\s*<", ln) or re.search(r"!=\s*-1|==\s*-1|\bmemo\b|\bcache\b", ln):
            info.memo_hints.append((k, ln.strip()))
        for cm in re.finditer(r"\b(vector\s*<(?:[^<>]|<[^<>]*>)*>|unordered_map\s*<[^;{]*?>|map\s*<[^;{]*?>)\s+([A-Za-z_]\w*)", ln):
            info.containers.append((k, normalise_type(cm.group(1)), cm.group(2)))
    info.recursion = [f.name for f in funcs if f.calls_self]
    if re.search(r"\bfunction\s*<", src) and re.search(r"\[\s*&\s*\]", src):
        info.recursion.append("(recursive lambda)")
    if entry:
        for p in entry.params:
            if p.ctype not in SUPPORTED:
                info.warnings.append(f"parameter '{p.name}' has unsupported type '{p.ctype}'")
        if normalise_type(entry.ret) not in SUPPORTED:
            info.warnings.append(f"return type '{entry.ret}' is not supported for output comparison")
    if re.search(r"\b\w+\s*\[\s*\w+[^\]]*\]\s*(\[\s*\w+[^\]]*\]\s*)?(;|=|\{)", src) and re.search(r"\bint\s+\w+\s*\[", src):
        info.warnings.append("raw C arrays are not traced; use std::vector for the DP table to see it in the video")
    return info


def container_names(source: str) -> Dict[int, List[str]]:
    """line -> container variable names declared on that line (in order)."""
    out: Dict[int, List[str]] = {}
    src = strip_comments(source.replace("\t", "    "))
    for k, ln in enumerate(src.split("\n"), 1):
        for cm in re.finditer(r"\b(?:vector\s*<(?:[^<>]|<(?:[^<>]|<[^<>]*>)*>)*>|unordered_map\s*<[^;{]*?>|map\s*<[^;{]*?>)\s*&?\s*([A-Za-z_]\w*)", ln):
            out.setdefault(k, []).append(cm.group(1))
        m = re.search(r"\b([A-Za-z_]\w*)\s*(?:\.assign|\.resize)\s*\(", ln)
        if m:
            out.setdefault(k, []).append(m.group(1))
        m = re.search(r"\b([A-Za-z_]\w*)\s*=\s*(?:std::)?vector\s*<", ln)
        if m:
            out.setdefault(k, []).append(m.group(1))
    return out