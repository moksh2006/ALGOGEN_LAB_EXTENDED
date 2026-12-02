"""DP code -> analysis -> two videos.

    from dpgen.pipeline import Job, run
    rep = run(Job(code=open("my.cpp").read(), problem_name="0/1 knapsack", pdf_index=idx, out_dir="out"))

Stages (each recorded in the report):
  1 parse the C++ and find the entry function           cppcode.analyse
  2 identify the problem (name or signature)            catalog.identify   -> NeedsInput if ambiguous
  3 build the oracle: catalog reference / user TESTS / REFERENCE_CPP
  4 run the ORIGINAL code on all tests                  runner.run_fast
  5 if any test fails: search for the smallest edit that passes every test   repair.search
  6 choose ONE demo input (a failing one if the code is buggy) used by both videos
  7 trace original and corrected code on it             runner.run_traced + analysis.analyse_trace
  8 PDF coverage + citations                            pdfref.coverage
  9 build VTA traces, validate, render with the ALGOGEN renderer, verify the MP4s
"""
import difflib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import analysis, catalog, cppcode, repair, runner, vta
from .cppcode import Function

FRAME_BUDGET = 170


class NeedsInput(Exception):
    """The problem cannot be determined without the user (ambiguous or unknown problem)."""

    def __init__(self, msg: str, candidates: List[str]):
        super().__init__(msg)
        self.candidates = candidates


@dataclass
class Job:
    code: str
    problem_name: str = ""
    out_dir: str = "dp_out"
    pdf_index: Any = None                         # pdfref.BookIndex or None
    tests: Optional[List[Tuple[Dict[str, Any], Any]]] = None   # [(args, expected)] from the user
    reference_cpp: Optional[str] = None           # a trusted solution with the same signature
    demo_args: Optional[Dict[str, Any]] = None    # input for the videos (else chosen automatically)
    entry: Optional[str] = None                   # function name if several candidates
    render: bool = True
    repo: Optional[str] = None                    # ALGOGEN-lab checkout (renderer)
    render_py: Optional[str] = None               # python of the manim environment
    render_script: Optional[str] = None           # dp_lab/render_video.py
    quality: str = "medium_quality"
    log: Callable[[str], None] = print
    progress: Optional[Callable[[str, str], None]] = None     # (stage key, message) at each stage start


@dataclass
class Report:
    problem: str = ""
    identified_by: str = ""
    entry: str = ""
    oracle: str = ""
    n_tests: int = 0
    original_passed: int = 0
    failing: List[Dict[str, Any]] = field(default_factory=list)
    robustness: List[str] = field(default_factory=list)
    buggy: bool = False
    repair: Any = None
    repair_src: str = ""
    corrected_code: str = ""
    diff: str = ""
    demo_args: Dict[str, Any] = field(default_factory=dict)
    expected: Any = None
    analysis_a: Any = None
    analysis_b: Any = None
    coverage: Any = None
    bug_notes: List[Tuple[int, str]] = field(default_factory=list)
    videos: Dict[str, str] = field(default_factory=dict)
    video_checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    files: Dict[str, str] = field(default_factory=dict)
    markdown: str = ""


# ---------------------------------------------------------------- generic inputs (no catalog)
def generic_inputs(fn: Function, n: int = 150, seed: int = 11) -> List[Dict[str, Any]]:
    """Small random inputs from the parameter types; length-like ints follow the first vector."""
    r = random.Random(seed)
    out = []
    for _ in range(n):
        args: Dict[str, Any] = {}
        vecs = [p for p in fn.params if p.kind in ("vec", "str", "vec2", "vecstr")]
        for p in fn.params:
            if p.kind == "vec":
                args[p.name] = [r.randint(0, 9) for _ in range(r.randint(1, 6))]
            elif p.kind == "str":
                args[p.name] = "".join(r.choice("abc") for _ in range(r.randint(0, 5)))
            elif p.kind == "vecstr":
                args[p.name] = ["".join(r.choice("ab") for _ in range(r.randint(1, 3))) for _ in range(r.randint(1, 4))]
            elif p.kind == "vec2":
                R, C = r.randint(1, 4), r.randint(1, 4)
                args[p.name] = [[r.randint(0, 9) for _ in range(C)] for _ in range(R)]
        for p in fn.params:
            if p.kind == "scalar":
                if vecs and re.fullmatch(r"n|len|length|size|sz|count|num", p.name.lower()):
                    args[p.name] = len(args[vecs[0].name])
                elif p.ctype == "bool":
                    args[p.name] = r.random() < 0.5
                else:
                    args[p.name] = r.randint(0, 10)
        out.append(args)
    return out


def size_of(args: Dict[str, Any]) -> int:
    s = 0
    for v in args.values():
        if isinstance(v, (list, str)):
            s += sum(len(x) if isinstance(x, (list, str)) else 1 for x in v) if v and isinstance(v[0], (list, str)) else len(v)
        elif isinstance(v, bool):
            s += 0
        elif isinstance(v, int):
            s += abs(v)
    return s


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except Exception:
            return False
    return a == b


def return_line(code: str, fn: Function) -> Optional[int]:
    """Last `return` line inside the entry function body."""
    lines = code.split("\n")
    depth, started, last = 0, False, None
    for i in range(fn.line - 1, len(lines)):
        t = lines[i]
        if re.search(r"\breturn\b", t) and started:
            last = i + 1
        for ch in t:
            if ch == "{":
                depth += 1
                started = True
            elif ch == "}":
                depth -= 1
        if started and depth <= 0:
            if re.search(r"\breturn\b", t):
                last = i + 1
            break
    return last


def tidy(code: str) -> str:
    """Whitespace-only clean-up (clang-format if available, else trailing spaces / blank runs)."""
    if shutil.which("clang-format"):
        r = subprocess.run(["clang-format", "--style={BasedOnStyle: LLVM, IndentWidth: 4, ColumnLimit: 100}"],
                           input=code, capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout
    out, blank = [], 0
    for l in code.replace("\t", "    ").split("\n"):
        l = l.rstrip()
        blank = blank + 1 if not l else 0
        if blank <= 1:
            out.append(l)
    return "\n".join(out).strip("\n") + "\n"


def fmt_args(args: Dict[str, Any]) -> str:
    return ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())


# ---------------------------------------------------------------- bug explanation
CATEGORY = {
    "bound": "loop boundary / range",
    "direction": "iteration order",
    "init": "initialisation / base case",
    "index": "indexing (which earlier state is read)",
    "minmax": "transition (min vs max)",
    "compare": "comparison in the transition",
    "literal": "constant / boundary value",
}


def explain_bugs(rep: Report, a_orig: analysis.Analysis, a_fix: Optional[analysis.Analysis]) -> List[Tuple[int, str]]:
    notes: List[Tuple[int, str]] = []
    if rep.repair and rep.repair.found:
        ol, nl = rep.repair_src.split("\n"), rep.repair.code.split("\n")
        n_e = len(rep.repair.edits)
        for e in rep.repair.edits:
            cat = CATEGORY.get(e.kind, e.kind)
            before = ol[e.line - 1].strip() if e.line <= len(ol) else e.old
            after = nl[e.line - 1].strip() if e.line <= len(nl) else e.new
            notes.append((e.line, f"Bug ({cat}) on line {e.line}: '{before}' should be '{after}'. "
                                  f"With {'this change' if n_e == 1 else 'these changes'} every test passes."))
    # trace evidence on the demo input
    stale = [r for r in a_orig.stale_reads]
    stale_fix = {(r.cell, r.line) for r in (a_fix.stale_reads if a_fix else [])}
    if stale and not stale_fix:
        r = stale[0]
        notes.append((r.line or 1, f"Evidence: line {r.line} read {a_orig.label(r.cell)}={vta.fmt(r.value)} before that "
                                   f"state was final ({len(stale)} such read(s) on this input)."))
    if a_orig.status == "oob":
        oob = next((s for s in a_orig.steps if s.kind == "OOB"), None)
        if oob:
            notes.append((oob.line or 1, f"Evidence: out-of-bounds access on line {oob.line} ({oob.note})."))
    if a_fix and a_orig.main is not None and a_fix.main is not None:
        m0 = a_orig.containers[a_orig.main]
        written0 = {t[0][1] for s in a_orig.steps if s.kind == "WRITE" for t in s.targets if t[0][0] == a_orig.main}
        written1 = {t[0][1] for s in a_fix.steps if s.kind == "WRITE" for t in s.targets if t[0][0] == a_fix.main}
        missing = sorted(written1 - written0, key=lambda k: tuple(str(x) for x in k))
        if missing and not m0.is_map:
            labels = ", ".join(m0.label(k) for k in missing[:4])
            notes.append((notes[0][0] if notes else 1, f"Evidence: the original never computes {labels}"
                                                       f"{' ...' if len(missing) > 4 else ''}; the corrected code does."))
        o0, o1 = a_orig.summary.get("offsets", []), a_fix.summary.get("offsets", [])
        extra = [o for o, _ in o0 if o not in {x for x, _ in o1}]
        if extra and not m0.is_map:
            dims = ("i", "j", "k")
            def lab(o):
                return m0.name + "".join(f"[{d}]" if x == 0 else f"[{d}{x:+d}]" for d, x in zip(dims, o))
            notes.append((notes[0][0] if notes else 1, "Evidence: the original reads " + ", ".join(lab(o) for o in extra[:3]) +
                          " when computing a state; the corrected code never reads that pattern."))
    return notes


def disambiguate(code: str, fn: Function, cands: List[Any], work: Path, log) -> Optional[Any]:
    """Several catalog problems fit the signature: run the code against each reference and keep a candidate
    only if it agrees clearly more often (>= 40% of tests and at least twice the runner-up)."""
    if len(cands) < 2:
        return cands[0] if cands else None
    fb = runner.compile_cpp(code, runner.make_fast_driver(fn), work / "ident_fast", traced=False)
    if not fb.ok:
        return None
    rates = []
    for p in cands:
        mp = catalog.bind(p, fn)
        roles = catalog.test_inputs(p, n_random=60)
        cs = [catalog.to_args(p, mp, r) for r in roles]
        rr = runner.run_fast(fb, fn, cs)
        agree = sum(1 for r, o, st in zip(roles, rr.outputs, rr.status) if st == "ok" and same_value(o, p.reference(**r)))
        rates.append((agree / max(1, len(cs)), p))
    rates.sort(key=lambda t: -t[0])
    log("    behaviour check: " + ", ".join(f"{p.title} {r:.0%}" for r, p in rates))
    if rates[0][0] >= 0.4 and rates[0][0] >= 2 * rates[1][0]:
        return rates[0][1]
    return None


# ---------------------------------------------------------------- main
def run(job: Job) -> Report:
    log = job.log

    def stage(key: str, msg: str) -> None:
        if job.progress:
            job.progress(key, msg)

    stage("parse", "Parsing the C++ code")
    rep = Report()
    out = Path(job.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)

    # 1 parse
    info = cppcode.analyse(job.code, [job.entry] if job.entry else None)
    fn = info.entry
    if fn is None:
        raise NeedsInput("no callable entry function found (expected a LeetCode-style function with "
                         "vector/int/string parameters)", [f.name for f in info.functions])
    rep.entry = f"{fn.ret} {fn.name}({', '.join(p.ctype + ' ' + p.name for p in fn.params)})"
    log(f"[1] entry function: {rep.entry}")
    stage("identify", "Identifying the problem and building the test oracle")
    for w in info.warnings:
        log(f"    note: {w}")

    # compile first: a submission that does not build is reported before anything else
    fb = runner.compile_cpp(job.code, runner.make_fast_driver(fn), work / "orig_fast", traced=False)
    if not fb.ok:
        raise RuntimeError("the submitted code does not compile:\n" + fb.log[-3000:])

    # 2-3 identify + oracle
    prob, cands, why = catalog.identify(job.problem_name, fn)
    rep.identified_by = why
    cases: List[Dict[str, Any]]
    expected: List[Any]
    outside: List[Dict[str, Any]] = []
    if job.tests:
        cases = [dict(a) for a, _ in job.tests]
        expected = [e for _, e in job.tests]
        rep.oracle = f"{len(cases)} test(s) supplied by the user"
        rep.problem = prob.title if prob else (job.problem_name or fn.name)
    elif job.reference_cpp:
        rinfo = cppcode.analyse(job.reference_cpp, [fn.name])
        rfn = rinfo.entry
        if prob is not None:
            mp = catalog.bind(prob, fn)
            cases = [catalog.to_args(prob, mp, r) for r in catalog.test_inputs(prob)]
        else:
            cases = generic_inputs(fn)
        rb = runner.compile_cpp(job.reference_cpp, runner.make_fast_driver(rfn), work / "ref_fast", traced=False)
        if not rb.ok:
            raise RuntimeError("REFERENCE_CPP does not compile:\n" + rb.log[-2000:])
        rr = runner.run_fast(rb, rfn, cases)
        keep = [i for i, s in enumerate(rr.status) if s == "ok"]
        cases, expected = [cases[i] for i in keep], [rr.outputs[i] for i in keep]
        rep.oracle = f"reference C++ solution on {len(cases)} generated inputs"
        rep.problem = prob.title if prob else (job.problem_name or fn.name)
    elif prob is not None:
        mp = catalog.bind(prob, fn)
        roles = catalog.test_inputs(prob)
        cases = [catalog.to_args(prob, mp, r) for r in roles]
        expected = [prob.reference(**r) for r in roles]
        outside = [catalog.to_args(prob, mp, r) for r in prob.outside]
        rep.oracle = (f"built-in reference for '{prob.title}' on {len(cases)} inputs "
                      f"(example + edge cases + random, all within the problem's constraints)")
        rep.problem = prob.title
    else:
        prob = disambiguate(job.code, fn, [p for p in cands if catalog.bind(p, fn)], work, log)
        if prob is None:
            raise NeedsInput(why + ". Give PROBLEM_NAME, or TESTS / REFERENCE_CPP for a problem outside the catalog.",
                             [p.title for p in cands])
        why = rep.identified_by = (why + f"; chosen by behaviour: the code agrees with the '{prob.title}' reference "
                                         f"far more often than with the other candidates")
        mp = catalog.bind(prob, fn)
        roles = catalog.test_inputs(prob)
        cases = [catalog.to_args(prob, mp, r) for r in roles]
        expected = [prob.reference(**r) for r in roles]
        outside = [catalog.to_args(prob, mp, r) for r in prob.outside]
        rep.oracle = (f"built-in reference for '{prob.title}' on {len(cases)} inputs "
                      f"(example + edge cases + random, all within the problem's constraints)")
        rep.problem = prob.title
    rep.n_tests = len(cases)
    log(f"[2] problem: {rep.problem}  ({why})")
    log(f"[3] oracle: {rep.oracle}")
    stage("test", f"Running the original code on {len(cases)} tests in the sandbox")

    # 4 run original
    rr = runner.run_fast(fb, fn, cases)
    ok = [rr.status[i] == "ok" and same_value(rr.outputs[i], expected[i]) for i in range(len(cases))]
    rep.original_passed = sum(ok)
    fails = [i for i in range(len(cases)) if not ok[i]]
    rep.failing = [{"input": cases[i], "expected": expected[i], "got": rr.outputs[i], "status": rr.status[i],
                    "detail": rr.detail[i]} for i in sorted(fails, key=lambda i: size_of(cases[i]))[:6]]
    rep.buggy = bool(fails)
    log(f"[4] original code passes {rep.original_passed}/{len(cases)} tests")
    if fails:
        stage("repair", f"{len(fails)} test(s) fail: searching for the smallest fix")
    if outside:
        ro = runner.run_fast(fb, fn, outside)
        for c, st, o in zip(outside, ro.status, ro.outputs):
            rep.robustness.append(f"input {fmt_args(c)} is outside the problem's stated constraints; the code "
                                  f"{'returns ' + json.dumps(o) if st == 'ok' else 'ends with ' + st} (not counted as a bug)")

    # 5 repair
    corrected = job.code
    if rep.buggy:
        t0 = time.time()
        rp = repair.search(job.code, fn, cases, expected, same_value, work / "repair", rep.original_passed)
        rep.repair = rp
        rep.repair_src = job.code
        log(f"[5] repair search: {'found' if rp.found else 'NOT found'} after {rp.tried} candidates "
            f"({time.time() - t0:.1f}s)")
        if rp.found:
            corrected = rp.code
            for e in rp.edits:
                log(f"    line {e.line}: {e.old.strip()!r} -> {e.new.strip()!r}  [{e.kind}] {e.note}")
    else:
        log("[5] no failing test: the code is treated as correct (no bug is invented)")
    fixed_ok = (not rep.buggy) or (rep.repair is not None and rep.repair.found)
    rep.corrected_code = tidy(corrected) if fixed_ok else ""
    stage("trace", "Tracing the original and corrected code (DP table, HashMap, dependency graph)")
    if fixed_ok:
        # tidy() must not change behaviour: re-check
        cb = runner.compile_cpp(rep.corrected_code, runner.make_fast_driver(fn), work / "fixed_fast", traced=False)
        cr = runner.run_fast(cb, fn, cases) if cb.ok else None
        if not cb.ok or not all(s == "ok" and same_value(o, x) for s, o, x in zip(cr.status, cr.outputs, expected)):
            rep.corrected_code = corrected if corrected.endswith("\n") else corrected + "\n"
        # the diff shows the fix itself (before whitespace tidying), so it stays readable
        rep.diff = "".join(difflib.unified_diff(job.code.splitlines(True), corrected.splitlines(True),
                                                "original.cpp", "fixed (before formatting)"))

    # 6 demo input
    tb_o = runner.compile_cpp(job.code, runner.make_trace_driver(fn), work / "orig_trace", traced=True)
    if not tb_o.ok:
        raise RuntimeError("traced build failed (unsupported construct?):\n" + tb_o.log[-3000:])
    tb_f = None
    if fixed_ok:
        tb_f = runner.compile_cpp(rep.corrected_code, runner.make_trace_driver(fn), work / "fixed_trace", traced=True)
        if not tb_f.ok:
            raise RuntimeError("traced build of the corrected code failed:\n" + tb_f.log[-3000:])

    def frames_for(args) -> Tuple[int, Any, Any]:
        tr = runner.run_traced(tb_o, fn, args)
        ao = analysis.analyse_trace(tr, job.code, info)
        n = len(ao.steps) * 2
        af = None
        if tb_f:
            tf = runner.run_traced(tb_f, fn, args)
            af = analysis.analyse_trace(tf, rep.corrected_code, cppcode.analyse(rep.corrected_code, [fn.name]))
            n = max(n, len(af.steps) * 2)
        return n, ao, af

    if job.demo_args is not None:
        demo = dict(job.demo_args)
        if fn.name and prob is not None and not job.tests:
            pass
        chosen = frames_for(demo)
    else:
        pool = [cases[i] for i in fails] if rep.buggy else list(cases)
        example = cases[0] if pool and pool[0] is cases[0] else None   # catalog example / first user test
        pool = sorted(pool, key=size_of)
        cand = ([example] if example is not None else []) + (lambda q: q[::max(1, len(q) // 30)][:30])([c for c in pool if c is not example and size_of(c) >= 2])
        scored = []
        for c in cand:
            n, ao, af = frames_for(c)
            if ao.main is None or n > FRAME_BUDGET:
                continue
            if c is example and n >= 16:
                scored = [(-1, c, (n, ao, af))]
                break
            scored.append((abs(n - 50), c, (n, ao, af)))
        if scored:
            _, demo, chosen = min(scored, key=lambda t: t[0])
        else:
            demo = pool[0] if pool else cases[0]
            chosen = frames_for(demo)
    _, a_orig, a_fix = chosen
    rep.demo_args = demo
    if job.tests:
        rep.expected = next((x for c, x in zip(cases, expected) if c == demo), None)
    elif prob is not None and not job.reference_cpp:
        roles = {}
        mp = catalog.bind(prob, fn)
        for pname, rname in mp.items():
            if not isinstance(rname, tuple):
                roles[rname] = demo[pname]
        rep.expected = prob.reference(**roles)
    else:
        rep.expected = next((x for c, x in zip(cases, expected) if c == demo), None)
    rep.analysis_a, rep.analysis_b = a_orig, a_fix
    log(f"[6] demo input: {fmt_args(demo)}  expected {rep.expected}; original returns {a_orig.result} ({a_orig.status})")
    stage("book", "Retrieving textbook passages")

    # 8 PDF
    if job.pdf_index is not None:
        from . import pdfref
        terms = prob.book_terms if prob else (job.problem_name,)
        rel = prob.related_terms if prob else ()
        rep.coverage = pdfref.coverage(job.pdf_index, rep.problem, [t for t in terms if t], rel)
        log(f"[8] book: {rep.coverage.verdict}")

    # bug explanation
    rep.bug_notes = explain_bugs(rep, a_orig, a_fix) if rep.buggy else []

    # 9 traces
    stage("visualize", "Building the visualization traces")
    title = re.sub(r"\s*\(.*?\)", "", rep.problem).split(":")[0].strip()
    if len(title) > 24:                     # the renderer scales the whole frame to fit the title
        words = [w for w in re.findall(r"[A-Za-z0-9/]+", title)]
        acr = "".join(w[0].upper() for w in words if w[0].isalpha())
        title = acr if len(acr) >= 2 else title[:24]
    rl_o = return_line(job.code, fn)
    if rep.buggy:
        verdict = f"{rep.original_passed}/{rep.n_tests} tests pass"
        intro_a = [f"{rep.problem}: the ORIGINAL code, run unchanged on {fmt_args(demo)}.",
                   f"Test result: {verdict}. Expected answer for this input: {vta.fmt(rep.expected)}."]
    else:
        intro_a = [f"{rep.problem}: the ORIGINAL code, run unchanged on {fmt_args(demo)}.",
                   f"All {rep.n_tests} tests pass; this video shows how it computes the answer."]
    bug_frames = list(rep.bug_notes)
    if rep.buggy and not (rep.repair and rep.repair.found):
        bug_frames.append((1, "No small edit made every test pass, so no corrected code is generated automatically."))
    spec_a = vta.VideoSpec(f"{title} - original code", "A: original", job.code, demo, rep.expected,
                           show_stale=bool(rep.buggy and a_orig.stale_reads and not (a_fix and a_fix.stale_reads)),
                           bug_frames=bug_frames, intro=intro_a, result_line=rl_o)
    tA, evA = vta.build_video_trace(a_orig, spec_a)
    traces = {"original_code_analysis": (tA, evA)}
    if a_fix is not None:
        s = a_fix.summary
        intro_b = [f"{rep.problem}: {'corrected' if rep.buggy else 'cleaned-up (behaviour unchanged)'} code on {fmt_args(demo)}."]
        state_txt = f"State: {s.get('state', '?')}. Technique: {s.get('technique', '?')}."
        intro_b.append(state_txt)
        base = s.get("base_written", []) + s.get("base_initial", [])
        if base:
            intro_b.append("Base values (from the trace): " + ", ".join(f"{k}={vta.fmt(v)}" for k, v in base[:5]) +
                           (" ..." if len(base) > 5 else ""))
        wl = Counter(st.line for st in a_fix.steps if st.kind == "WRITE" and st.line and any(
            r.cell[0] == a_fix.main for r in st.reads if r.cell not in [t[0] for t in st.targets]))
        cl = rep.corrected_code.split("\n")
        if wl:
            ln = wl.most_common(1)[0][0]
            intro_b.append(f"Recurrence = line {ln} of the code: {cl[ln - 1].strip()[:90]}")
        intro_b.append(f"Evaluation order (from the trace): {s.get('order', '?')}.")
        if rep.coverage is not None:
            intro_b.append("Book: " + rep.coverage.verdict.split(". Its relation")[0].split(". The DP principles")[0].rstrip(".") + ".")
        rl_f = return_line(rep.corrected_code, fn)
        spec_b = vta.VideoSpec(f"{title} - {'corrected' if rep.buggy else 'reference'} algorithm", "B: corrected",
                               rep.corrected_code, demo, rep.expected, reconstruct=True, intro=intro_b, result_line=rl_f,
                               final_note=(f"Answer {vta.fmt(a_fix.result)} for {fmt_args(demo)}." +
                                           (f" Fixed line(s): {', '.join(str(e.line) for e in rep.repair.edits)} (see the bug summary in video A)."
                                            if rep.buggy else "")))
        tB, evB = vta.build_video_trace(a_fix, spec_b)
        traces["corrected_algorithm"] = (tB, evB)
    for name, (t, ev) in traces.items():
        (out / f"{name}_trace.json").write_text(json.dumps(t, indent=1))
        (out / f"{name}_events.json").write_text(json.dumps(ev, indent=1))
        rep.files[name + "_trace"] = str(out / f"{name}_trace.json")
    (out / "original.cpp").write_text(job.code)
    if rep.corrected_code:
        (out / "corrected.cpp").write_text(rep.corrected_code)
    log(f"[9] traces: " + ", ".join(f"{k} {len(v[0]['deltas'])} frames" for k, v in traces.items()))

    if job.render:
        render_all(job, rep, traces, out)
    rep.markdown = report_markdown(rep, job)
    (out / "report.md").write_text(rep.markdown)
    rep.files["report"] = str(out / "report.md")
    return rep


# ---------------------------------------------------------------- render
def make_rsl() -> Dict:
    return {"meta": {"rsl_version": "0.1", "notes": "dpgen: DP table centred, code panel, readable pacing"},
            "theme": {"background": "#1A1A1A", "text": "#F8FAFC", "primary": "#3B82F6",
                      "secondary": "#16A34A", "accent": "#F59E0B"},
            "timeline": {"coalesce_minor_frames": False, "max_fps_for_changes": 24, "transition": 0.6, "pause": 1.0},
            "layout": {"main": {"type": "grid", "params": {"cell_size": 0.8, "spacing": 0.5}}},
            "rules": [], "annotations": []}


def render_args(trace: Dict) -> List[str]:
    data = trace["initial_frame"]["data_state"]["data"]
    R, C = len(data), len(data[0])
    scale = max(0.8, min(1.6, 11.5 / max(C, 1), 5.0 / max(R, 1)))
    args = ["--table-scale", f"{scale:.2f}"]
    if any(v["view_id"] == "dag" for v in trace["initial_frame"]["auxiliary_views"]):
        args += ["--graph-below", "--graph-ratio", "1.3" if R <= 3 else "1.0"]
    return args


def render_all(job: Job, rep: Report, traces: Dict[str, Tuple[Dict, List[Dict]]], out: Path):
    repo = Path(job.repo)
    for p in (str(repo), str(repo / "renderer")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from renderer.rsl_style_controller.rsl_semantic_checks import ALLOWED_OPS, semantic_check_rsl
    from renderer.rsl_style_controller.rsl_interpreter import rsl_to_render_config
    rsl = make_rsl()
    problems = semantic_check_rsl(rsl)
    try:
        import jsonschema
        jsonschema.validate(rsl, json.loads((repo / "renderer/rsl_style_controller/rsl_schema.json").read_text()))
    except ImportError:
        pass
    ok_rsl = problems[0] if isinstance(problems, tuple) else not problems
    if not ok_rsl:
        raise RuntimeError(f"RSL rejected by the repo checks: {problems}")
    script = job.render_script or str(Path(__file__).resolve().parent.parent / "dp_lab" / "render_video.py")
    for name, (trace, events) in traces.items():
        errs = vta.check_video_trace(trace, events, ALLOWED_OPS)
        if errs:
            raise RuntimeError(f"{name}: trace failed validation: {errs[:5]}")
        cfg = rsl_to_render_config(rsl)
        cfg["algorithm_info"] = {"name": trace["algorithm"]["name"], "family": "dp", "data_type": "table"}
        cfg_path = out / f"{name}_render_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=1))
        video = out / f"{name}.mp4"
        if video.exists():
            video.unlink()
        cmd = [job.render_py or sys.executable, "-W", "ignore", script, "--repo", str(repo),
               "--trace", rep.files[name + "_trace"], "--config", str(cfg_path),
               "--events", str(out / f"{name}_events.json"), "--out", str(video), "--quality", job.quality] + render_args(trace)
        job.log(f"    rendering {name}.mp4 ({len(trace['deltas'])} steps) ...")
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True)
        (out / f"{name}_render.log").write_text(r.stdout[-20000:] + "\n" + r.stderr[-20000:])
        if r.returncode != 0 or not video.exists():
            raise RuntimeError(f"rendering {name} failed (exit {r.returncode}); see {name}_render.log:\n" + r.stderr[-2500:])
        chk = verify_mp4(video)
        rep.video_checks[name] = chk
        if not chk["ok"]:
            raise RuntimeError(f"{name}.mp4 failed verification: {chk}")
        rep.videos[name] = str(video)
        job.log(f"    {name}.mp4: {chk['duration']:.1f}s, {chk['width']}x{chk['height']}, {chk['frames']} frames, "
                f"decoded OK ({time.time() - t0:.0f}s)")


def verify_mp4(path: Path) -> Dict[str, Any]:
    pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                         "stream=width,height,nb_read_frames,codec_name:format=duration", "-of", "json", str(path)],
                        capture_output=True, text=True)
    info = json.loads(pr.stdout or "{}")
    st = (info.get("streams") or [{}])[0]
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True, text=True)
    res = {"codec": st.get("codec_name"), "width": st.get("width"), "height": st.get("height"),
           "frames": int(st.get("nb_read_frames") or 0), "duration": float(info.get("format", {}).get("duration") or 0),
           "decode_errors": dec.stderr.strip()[:300], "size_bytes": path.stat().st_size}
    res["ok"] = bool(res["frames"] > 0 and res["duration"] > 1 and not res["decode_errors"])
    return res


# ---------------------------------------------------------------- report
def report_markdown(rep: Report, job: Job) -> str:
    L = [f"# {rep.problem}: DP code analysis", ""]
    L += ["## 1. Problem", f"* Entry function: `{rep.entry}`", f"* Identification: {rep.identified_by}",
          f"* Oracle: {rep.oracle}", ""]
    L += ["## 2. What the book says (retrieved from the PDF, verbatim)"]
    cov = rep.coverage
    if cov is None:
        L += ["No PDF index was supplied.", ""]
    else:
        idx = job.pdf_index
        L += [f"**Coverage:** {cov.verdict}", ""]
        for h in cov.problem_hits:
            for s in h.sentences[:2]:
                L.append(f"> \"{s}\"  \n> -- {idx.cite(h.passage)}")
            L.append("")
        L += ["DP principles from the book (verbatim; how they apply to this code is derived, not quoted):", ""]
        for label, h in cov.principles:
            if h.sentences:
                L.append(f"* **{label}:** \"{h.sentences[0]}\" ({idx.cite(h.passage)})")
        L.append("")
    a = rep.analysis_a
    L += ["## 3. How the submitted code works (derived from its execution trace)"]
    if a is not None:
        s = a.summary
        L += [f"* Technique: {s.get('technique')}", f"* State: {s.get('state')}",
              f"* Base values written: {s.get('base_written') or 'none'}; initial values read as base: {s.get('base_initial') or 'none'}",
              f"* Dependencies: {analysis.describe_offsets(a)}", f"* Evaluation order: {s.get('order')}",
              f"* HashMap registry: {len(a.registry)} unique state keys; "
              f"dependency graph {a.graph.num_edges()} edges; {'cycle: ' + str(a.cycle) if a.cycle else 'acyclic'}",
              f"* Stale reads (state read before its final value): {len(a.stale_reads)}"]
        if a.recursion:
            L.append(f"* Maximum recursion depth: {a.max_depth}")
    L += ["", "## 4. Tests", f"Original code passes **{rep.original_passed}/{rep.n_tests}**."]
    if rep.failing:
        L += ["", "| input | expected | got |", "|---|---|---|"]
        for f in rep.failing:
            got = json.dumps(f["got"]) if f["status"] == "ok" else f"{f['status']} {f['detail'][:60]}"
            L.append(f"| `{fmt_args(f['input'])}` | {json.dumps(f['expected'])} | {got} |")
    for r in rep.robustness:
        L.append(f"* Robustness note: {r}")
    L += ["", "## 5. Bugs"]
    if not rep.buggy:
        L.append("No test fails, so no bug is reported. A whitespace-tidied copy is given as `corrected.cpp`.")
    elif rep.repair and rep.repair.found:
        L += [f"* {n}" for _, n in rep.bug_notes]
        L += ["", f"Repair search tried {rep.repair.tried} candidate edits; {rep.repair.alternatives} other edit(s) also pass.",
              "", "```diff", rep.diff.rstrip(), "```"]
    else:
        L.append("Tests fail but no edit of up to two small changes passes them all; the bug needs a manual fix. "
                 "Video A still shows the original execution.")
    L += ["", "## 6. Videos", f"Demo input (same for both): `{fmt_args(rep.demo_args)}`, expected `{rep.expected}`.", ""]
    for k, v in rep.videos.items():
        c = rep.video_checks[k]
        L.append(f"* `{Path(v).name}`: {c['duration']:.1f} s, {c['width']}x{c['height']}, {c['frames']} frames, decoded without errors")
    if not rep.videos:
        L.append("Not rendered in this run.")
    return "\n".join(L) + "\n"