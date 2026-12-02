"""Compile and run submitted C++ code.

fast build   : plain std containers, -O2 -D_GLIBCXX_ASSERTIONS (out-of-bounds -> abort), many test
               cases per process; used for testing against the oracle.
trace build  : dp_trace.hpp instrumentation, -O0 -g -no-pie -finstrument-functions; one input; writes
               an event log; return addresses are mapped to source lines with addr2line.
mutant build : many variants of the code compiled into one binary (one namespace each); used by repair.
"""
import json
import os
import re
import shutil
import subprocess

from . import sandbox
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cppcode import CodeInfo, Function, Param

HERE = Path(__file__).resolve().parent
HEADER = HERE / "dp_trace.hpp"
COMPILE_TIMEOUT = 90.0
CXX = os.environ.get("CXX", "g++")


# ---------------------------------------------------------------------- input encoding
def encode_value(p: Param, v: Any) -> str:
    k, e = p.kind, p.elem
    def scal(x):
        if e == "char" or p.ctype == "char":
            return str(ord(x) if isinstance(x, str) else int(x))
        if e == "bool" or p.ctype == "bool":
            return "1" if x else "0"
        if e == "double" or p.ctype == "double":
            return repr(float(x))
        return str(int(x))
    def s(x):
        x = str(x)
        return f"{len(x.encode())} {x}"
    if k == "scalar":
        return scal(v)
    if k == "str":
        return s(v)
    if k == "vec":
        return " ".join([str(len(v))] + [scal(x) for x in v])
    if k == "vecstr":
        return " ".join([str(len(v))] + [s(x) for x in v])
    if k == "vec2":
        return " ".join([str(len(v))] + [" ".join([str(len(r))] + [scal(x) for x in r]) for r in v])
    raise ValueError(p.ctype)


def encode_case(fn: Function, args: Dict[str, Any]) -> str:
    return "\n".join(encode_value(p, args[p.name]) for p in fn.params) + "\n"


def parse_output(line: str) -> Any:
    line = line.strip()
    try:
        return json.loads(line)
    except Exception:
        return line


# ---------------------------------------------------------------------- driver generation
READERS = r'''
template <class T> static void dpg_read(std::istream& in, T& x) {
    if constexpr (std::is_same_v<T, std::string>) { size_t n; in >> n; in.get(); x.assign(n, ' '); if (n) in.read(&x[0], n); }
    else if constexpr (std::is_same_v<T, char>) { int c; in >> c; x = (char)c; }
    else if constexpr (std::is_same_v<T, bool>) { int b; in >> b; x = b != 0; }
    else if constexpr (std::is_arithmetic_v<T>) { in >> x; }
    else { size_t n; in >> n; x.clear(); for (size_t i = 0; i < n; ++i) { typename T::value_type e{}; dpg_read(in, e); x.push_back(e); } }
}
static void dpg_print(std::ostream& o, const std::string& s) { o << '"'; for (char c : s) { if (c == '"' || c == '\\') o << '\\'; o << c; } o << '"'; }
static void dpg_print(std::ostream& o, char c) { dpg_print(o, std::string(1, c)); }
static void dpg_print(std::ostream& o, bool b) { o << (b ? "true" : "false"); }
template <class T> static void dpg_print(std::ostream& o, const T& x) {
    if constexpr (std::is_floating_point_v<T>) { o << std::setprecision(12) << x; }
    else if constexpr (std::is_arithmetic_v<T>) { o << +x; }
    else { o << '['; bool f = true; for (const auto& e : x) { if (!f) o << ','; f = false; dpg_print(o, e); } o << ']'; }
}
'''


def _decl_type(ctype: str, traced: bool) -> str:
    rep = "std::dpt_vector" if traced else "std::vector"
    t = re.sub(r"\bvector\b", rep, ctype)
    t = re.sub(r"(?<![\w:])string\b", "std::string", t)
    return t


def _call(fn: Function, ns: str = "") -> str:
    args = ", ".join(f"a_{p.name}" for p in fn.params)
    pre = f"{ns}::" if ns else ""
    if fn.is_method:
        return f"{pre}Solution().{fn.name}({args})"
    return f"{pre}{fn.name}({args})"


def _neutralise_main(code: str) -> str:
    return re.sub(r"\bint\s+main\s*\(", "int dpgen_user_main(", code)


def make_fast_driver(fn: Function) -> str:
    decl = "\n".join(f"        {_decl_type(p.ctype, False)} a_{p.name}{{}}; dpg_read(in, a_{p.name});" for p in fn.params)
    return f'''#include <bits/stdc++.h>
using namespace std;
#include "solution.cpp"
{READERS}
int main(int argc, char** argv) {{
    std::ifstream in(argv[1]);
    int T; in >> T;
    for (int t = 0; t < T; ++t) {{
{decl}
        auto r = {_call(fn)};
        dpg_print(std::cout, r); std::cout << std::endl;
    }}
}}
'''


def make_trace_driver(fn: Function) -> str:
    decl = "\n".join(f"    {_decl_type(p.ctype, True)} a_{p.name}{{}}; dpg_read(in, a_{p.name});" for p in fn.params)
    ann = "\n".join(f'    dpt::announce(a_{p.name}, "{p.name}");' for p in fn.params)
    return f'''#include "dp_trace.hpp"
using namespace std;
#include "solution.cpp"
#undef vector
#undef map
#undef unordered_map
{READERS}
int main(int argc, char** argv) {{
    std::ifstream in(argv[1]);
{decl}
    dpt::start(argv[2]);
{ann}
    auto r = {_call(fn)};
    dpt::stop();
    std::ostringstream os; dpg_print(os, r);
    std::fprintf(dpt::out(), "{{\\"e\\":\\"result\\",\\"value\\":%s}}\\n", os.str().c_str());
    std::fclose(dpt::out());
    std::cout << os.str() << std::endl;
}}
'''


@dataclass
class Build:
    ok: bool
    exe: Optional[Path]
    log: str
    workdir: Path


def compile_cpp(code: str, driver: str, workdir: Path, traced: bool, extra_flags: Sequence[str] = ()) -> Build:
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "solution.cpp").write_text(_neutralise_main(code))
    (workdir / "driver.cpp").write_text(driver)
    exe = workdir / ("traced" if traced else "fast")
    if traced:
        shutil.copy(HEADER, workdir / "dp_trace.hpp")
        flags = ["-std=c++20", "-O0", "-g", "-fno-pie", "-no-pie", "-fno-inline", "-finstrument-functions",
                 "-finstrument-functions-exclude-file-list=driver.cpp,dp_trace.hpp,/usr/"]
    else:
        flags = ["-std=c++20", "-O2", "-D_GLIBCXX_ASSERTIONS"]
    cmd = [CXX, *flags, *extra_flags, "driver.cpp", "-o", exe.name]
    r = sandbox.run(cmd, workdir, timeout=COMPILE_TIMEOUT)
    log = r.stderr[-6000:] + ("\ncompilation timed out" if r.timed_out else "")
    return Build(r.returncode == 0, exe if r.returncode == 0 else None, log, workdir)


@dataclass
class RunResult:
    outputs: List[Any]            # one per case; None if not reached
    status: List[str]             # "ok" | "crash" | "timeout"
    detail: List[str]


def run_fast(build: Build, fn: Function, cases: List[Dict[str, Any]], timeout: float = 4.0) -> RunResult:
    """Run all cases in one process; on crash/timeout, re-run the remaining cases one by one."""
    outs: List[Any] = [None] * len(cases)
    status = ["pending"] * len(cases)
    detail = [""] * len(cases)

    def run_batch(idx: List[int], to: float) -> Tuple[int, str, str]:
        inp = build.workdir / "cases.txt"
        inp.write_text(f"{len(idx)}\n" + "".join(encode_case(fn, cases[i]) for i in idx))
        r = sandbox.run([str(build.exe), str(inp)], build.workdir, timeout=to)
        got = r.stdout.splitlines()
        if r.timed_out or r.returncode != 0:
            got = got[:-1] if got and not r.stdout.endswith("\n") else got     # drop a half-written line
        for k, line in enumerate(got[:len(idx)]):
            outs[idx[k]] = parse_output(line)
            status[idx[k]] = "ok"
        if r.timed_out:
            return len(got), "timeout", ""
        return len(got), ("ok" if r.returncode == 0 else "crash"), r.stderr[-400:]

    todo = list(range(len(cases)))
    done, st, err = run_batch(todo, timeout * 3)
    if st != "ok":
        for i in todo[done:]:
            d, s1, e1 = run_batch([i], timeout)
            if s1 != "ok" or d == 0:
                status[i] = "timeout" if s1 == "timeout" else "crash"
                detail[i] = e1.strip()[-300:]
    return RunResult(outs, status, detail)


# ---------------------------------------------------------------------- traced run
@dataclass
class TraceRun:
    ok: bool
    events: List[Dict[str, Any]]
    result: Any
    status: str                   # ok | crash | timeout | oob
    stderr: str
    lines: Dict[str, Optional[int]] = field(default_factory=dict)      # address -> user line
    funcs: Dict[str, str] = field(default_factory=dict)               # address -> function name


def run_traced(build: Build, fn: Function, args: Dict[str, Any], timeout: float = 20.0) -> TraceRun:
    inp = build.workdir / "trace_input.txt"
    inp.write_text(encode_case(fn, args))
    log = build.workdir / "events.jsonl"
    if log.exists():
        log.unlink()
    status, err = "ok", ""
    r = sandbox.run([str(build.exe), str(inp), str(log)], build.workdir, timeout=timeout)
    err = r.stderr
    if r.timed_out:
        status = "timeout"
    elif r.returncode == 87:
        status = "oob"
    elif r.returncode != 0:
        status = "crash"
    events = []
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    result = next((e["value"] for e in events if e.get("e") == "result"), None)
    lines, funcs = resolve_addresses(build.exe, events)
    return TraceRun(status == "ok", events, result, status, err[-2000:], lines, funcs)


def resolve_addresses(exe: Path, events: List[Dict[str, Any]]) -> Tuple[Dict[str, Optional[int]], Dict[str, str]]:
    """Map return addresses to solution.cpp line numbers and function addresses to names."""
    ras = sorted({e["ra"] for e in events if "ra" in e and e["ra"] not in ("0x0", "(nil)")})
    fns = sorted({e["fn"] for e in events if "fn" in e})
    lines: Dict[str, Optional[int]] = {}
    funcs: Dict[str, str] = {}
    if ras:
        q = [hex(int(a, 16) - 1) for a in ras]
        r = sandbox.run(["addr2line", "-e", str(exe)] + q, exe.parent, timeout=60)
        for a, out in zip(ras, r.stdout.splitlines()):
            m = re.match(r"(.*):(\d+)", out.split(" (discriminator")[0])
            lines[a] = int(m.group(2)) if m and m.group(1).endswith("solution.cpp") else None
    if fns:
        r = sandbox.run(["addr2line", "-f", "-C", "-e", str(exe)] + fns, exe.parent, timeout=60)
        out = r.stdout.splitlines()
        for k, a in enumerate(fns):
            funcs[a] = simplify_name(out[2 * k] if 2 * k < len(out) else a)
    return lines, funcs


def simplify_name(n: str) -> str:
    n = re.sub(r"std::[\w:]*dpt_vector|dpt::tvec<[^>]*>", "vector", n)
    if "{lambda" in n:
        base = n.split("::{lambda")[0].split("::")[-1]
        return f"lambda in {base.split('(')[0]}"
    n = n.split("(")[0]
    return n.split("::")[-1]


# ---------------------------------------------------------------------- mutants
def make_mutant_driver(fn: Function, n_mut: int) -> str:
    decl = "\n".join(f"        {_decl_type(p.ctype, False)} a_{p.name}{{}}; dpg_read(in, a_{p.name});" for p in fn.params)
    cases = "\n".join(f"            case {k}: {{ auto r = {_call(fn, f'm{k}')}; dpg_print(std::cout, r); break; }}"
                      for k in range(n_mut))
    return f'''
{READERS}
int main(int argc, char** argv) {{
    int which = std::atoi(argv[2]);
    std::ifstream in(argv[1]);
    int T; in >> T;
    for (int t = 0; t < T; ++t) {{
{decl}
        switch (which) {{
{cases}
        }}
        std::cout << std::endl;
    }}
}}
'''


def compile_mutants(codes: List[str], fn: Function, workdir: Path) -> Build:
    workdir.mkdir(parents=True, exist_ok=True)
    parts = ["#include <bits/stdc++.h>", "using namespace std;"]
    for k, c in enumerate(codes):
        parts.append(f"namespace m{k} {{\nusing namespace std;\n{_neutralise_main(c)}\n}}")
    src = "\n".join(parts) + make_mutant_driver(fn, len(codes))
    (workdir / "mutants.cpp").write_text(src)
    exe = workdir / "mutants"
    r = sandbox.run([CXX, "-std=c++20", "-O1", "-D_GLIBCXX_ASSERTIONS", "-w", "mutants.cpp", "-o", exe.name],
                    workdir, timeout=COMPILE_TIMEOUT * 3)
    return Build(r.returncode == 0, exe if r.returncode == 0 else None, r.stderr[-6000:], workdir)


def run_mutant(build: Build, k: int, fn: Function, cases: List[Dict[str, Any]], timeout: float = 4.0) -> List[Any]:
    inp = build.workdir / "mcases.txt"
    if not inp.exists() or getattr(build, "_ncases", None) != len(cases):
        inp.write_text(f"{len(cases)}\n" + "".join(encode_case(fn, c) for c in cases))
        build._ncases = len(cases)
    r = sandbox.run([str(build.exe), str(inp), str(k)], build.workdir, timeout=timeout)
    got = [] if r.timed_out else [parse_output(x) for x in r.stdout.splitlines()]
    return got + [None] * (len(cases) - len(got))