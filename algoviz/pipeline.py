"""One request -> one result folder.

    problem name (+ optional C++ code, optional input values)
      1. code      the user's code, or the built-in reference implementation from library.py
      2. tests     the user's code against the reference answers (when the problem is known)
      3. trace     instrumented run -> ops (tracer.py)
      4. book      what the uploaded textbook says (textbook.py)
      5. explain   algorithm, recurrence, evaluation order, complexity
      6. render    Manim video from the ops (render.py, separate process)

Everything is written to <run_dir>: request.json, trace.json, spec.json, result.json, video.mp4.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import library, textbook, tracer
from .engine_path import catalog, cppcode, explain, runner
from .storyboard import Story

ROOT = Path(__file__).resolve().parent.parent
Progress = Callable[[str, int, str], None]


class Failed(Exception):
    def __init__(self, status: str, message: str, extra: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.status, self.message, self.extra = status, message, extra or {}


def _catalog_problem(entry):
    if entry and entry.catalog_key:
        return next((p for p in catalog.CATALOG if p.key == entry.catalog_key), None)
    return None


def map_example(entry: library.Entry, fn) -> Optional[Dict[str, Any]]:
    """The entry's example input expressed with the parameter names of `fn` (the user's function)."""
    lib_fn = cppcode.analyse(entry.code).entry
    if [p.name for p in fn.params] == [p.name for p in lib_fn.params]:
        return dict(entry.example)
    prob = _catalog_problem(entry)
    if prob:
        lib_map = catalog.bind(prob, lib_fn) or {}
        roles = {r: entry.example[pn] for pn, r in lib_map.items() if not isinstance(r, tuple)}
        user_map = catalog.bind(prob, fn)
        if user_map:
            return catalog.to_args(prob, user_map, roles)
    if len(fn.params) == len(lib_fn.params) and all(catalog.kind_of(a) == catalog.kind_of(b)
                                                    for a, b in zip(fn.params, lib_fn.params)):
        return {u.name: entry.example[l.name] for u, l in zip(fn.params, lib_fn.params)}
    return None


def same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return str(a).lower() == str(b).lower()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-6 * max(1.0, abs(b))
    return a == b


def check_code(code: str, fn, entry: Optional[library.Entry], work: Path) -> Dict[str, Any]:
    """Run the user's code on many inputs and compare with the reference answers."""
    prob = _catalog_problem(entry)
    cases, expected = [], []
    if prob:
        mapping = catalog.bind(prob, fn)
        if not mapping:
            return {"status": "skipped", "message": f"The function signature does not match {prob.title}, so it "
                                                    f"could not be tested against the reference answers."}
        roles = catalog.test_inputs(prob, n_random=150)
        cases = [catalog.to_args(prob, mapping, r) for r in roles]
        expected = [prob.reference(**r) for r in roles]
    elif entry and entry.reference:
        ex = map_example(entry, fn)
        if ex is None:
            return {"status": "skipped", "message": "The signature differs from the reference; not tested."}
        lib_fn = cppcode.analyse(entry.code).entry
        lib_cases = [dict(entry.example)]
        if entry.gen:
            import random
            r = random.Random(7)
            lib_cases += [entry.gen(r) for _ in range(150)]
        cases = [{u.name: c[l.name] for u, l in zip(fn.params, lib_fn.params)} for c in lib_cases]
        expected = [entry.reference(**c) for c in lib_cases]
    else:
        return {"status": "skipped", "message": "Unknown problem: there are no reference answers to test against."}
    build = runner.compile_cpp(code, runner.make_fast_driver(fn), work / "tests", traced=False)
    if not build.ok:
        raise Failed("compile_error", "The code does not compile:\n" + tracer.clean_compiler_log(build.log))
    res = runner.run_fast(build, fn, cases)
    fails = []
    for c, exp, got, st in zip(cases, expected, res.outputs, res.status):
        if st != "ok" or not same(got, exp):
            fails.append({"input": c, "expected": exp, "got": got if st == "ok" else st})
    n = len(cases)
    return {"status": "passed" if not fails else "failed", "passed": n - len(fails), "total": n,
            "failures": fails[:3],
            "message": (f"All {n} test inputs give the reference answer." if not fails else
                        f"{len(fails)} of {n} test inputs give a wrong answer (or crash). "
                        f"The video shows what the code actually does.")}


# ------------------------------------------------------------------------------ explanation
def evaluation_order(ops: List[Dict[str, Any]], main_id) -> str:
    seq, seen = [], set()
    for o in ops:
        if o["op"] == "write" and o["id"] == main_id and tuple(o["idx"]) not in seen:
            seen.add(tuple(o["idx"]))
            seq.append(tuple(o["idx"]))
    if len(seq) < 2:
        return "not enough writes to tell"
    if len(seq[0]) == 1:
        xs = [s[0] for s in seq]
        if xs == sorted(xs):
            return "left to right (each cell is written after the cells it reads)"
        if xs == sorted(xs, reverse=True):
            return "right to left"
        return "mixed (see the video)"
    if seq == sorted(seq):
        return "row by row, left to right within each row"
    if seq == sorted(seq, key=lambda t: (t[1], t[0])):
        return "column by column, top to bottom"
    if seq == sorted(seq, key=lambda t: (t[1] - t[0], t[0])):
        return "diagonal by diagonal (by increasing interval length)"
    return "mixed (see the video)"


def explanation(entry: Optional[library.Entry], code: str, trace: tracer.Trace) -> Dict[str, Any]:
    ops = trace.ops
    items = []

    def item(key, label, value, source, note=""):
        items.append({"key": key, "label": label, "value": value, "source": source, "note": note})

    known = explain.KNOWN.get(entry.catalog_key) if entry and entry.catalog_key else None
    containers = {o["id"]: o for o in ops if o["op"] in ("array", "table", "map")}
    writes: Dict[Any, int] = {}
    for o in ops:
        if o["op"] in ("write", "swap", "map_put"):
            writes[o["id"]] = writes.get(o["id"], 0) + 1
    main_id = max(writes, key=writes.get) if writes else None
    main = containers.get(main_id)
    depth = max([o.get("depth", 0) for o in ops if o["op"] == "call"] + [0])
    maps = [c for c in containers.values() if c["op"] == "map"]
    if depth > 1 and maps:
        tech = "top-down: recursion with a memo hash map (memoization)"
    elif depth > 1:
        tech = "recursion"
    elif main and main["op"] in ("array", "table") and (entry is None or entry.kind == "dp"):
        tech = f"bottom-up: iterative filling of the {'table' if main['op'] == 'table' else 'array'} {main['name']}"
    elif main:
        tech = f"iterative, updating {main['name']}"
    else:
        tech = "no traced container was written"
    item("algorithm", "Algorithm", entry.title if entry else "(problem not in the library)",
         "known" if entry else "code")
    item("technique", "Technique", tech, "trace")
    if known:
        item("subproblem", "Subproblem", known["subproblem"], "known")
        item("recurrence", "Recurrence", known["recurrence"], "known")
    # the line that implements the recurrence: most writes that read the same container
    by_line: Dict[int, int] = {}
    for o in ops:
        if o["op"] == "write" and o.get("line") and any(d["id"] == o["id"] for d in o.get("deps", [])):
            # a max/min decision line is the recurrence; plain copies (e.g. the SKIP case) rank lower
            by_line[o["line"]] = by_line.get(o["line"], 0) + (1000 if o.get("choice") else 1)
    rl = max(by_line, key=by_line.get) if by_line else None
    lines = code.replace("\t", "    ").split("\n")
    if rl:
        item("recurrence_code", "Recurrence in the code", f"line {rl}: {lines[rl - 1].strip()}", "code")
    if main and main["op"] != "map":
        item("order", "Evaluation order", evaluation_order(ops, main_id), "trace")
    if known:
        item("time", "Time complexity", known["time"], "known")
        item("space", "Space complexity", known["space"], "known")
    else:
        loops = explain.loop_nesting(code, rl) if rl else []
        k = len(loops)
        if depth > 1:
            item("time", "Time complexity", "O(number of distinct calls x work per call)", "estimate",
                 "recursive code; with memoization each state is computed once")
        else:
            item("time", "Time complexity", "O(1)" if k == 0 else ("O(n)" if k == 1 else f"O(n^{k})"), "estimate",
                 (f"{k} nested loop(s) around line {rl}" if rl else "no recurrence line found") +
                 " (n = the range of each loop)")
        if main:
            dims = 2 if main["op"] == "table" else 1
            item("space", "Space complexity", "O(n)" if dims == 1 else "O(n^2)", "estimate",
                 f"{main['name']} is a {'2-D table' if dims == 2 else '1-D array/map'}")
    n_cmp = sum(1 for o in ops if o["op"] == "branch")
    n_wr = sum(1 for o in ops if o["op"] == "write")
    n_sw = sum(1 for o in ops if o["op"] == "swap")
    n_call = sum(1 for o in ops if o["op"] == "call")
    item("measured", "Measured on this input",
         f"{n_wr} assignments, {n_cmp} condition checks" + (f", {n_sw} swaps" if n_sw else "") +
         (f", {n_call} calls" if n_call > 1 else ""), "trace")
    return {"items": items}


# ------------------------------------------------------------------------------ main
def generate(req: Dict[str, Any], run_dir: Path, data_dir: Path, progress: Optional[Progress] = None,
             render: bool = True) -> Dict[str, Any]:
    """req = {problem, code?, inputs?, quality?}. Returns (and writes) result.json."""
    say = progress or (lambda s, p, m: None)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "request.json").write_text(json.dumps(req, indent=2))
    result: Dict[str, Any] = {"status": "running", "problem": req.get("problem", "")}
    try:
        _generate(req, run_dir, data_dir, say, render, result)
        result["status"] = "done" if result.get("video") or not render else result.get("status", "done")
    except Failed as e:
        result.update(status=e.status, error=e.message, **e.extra)
    except Exception as e:  # noqa: BLE001
        result.update(status="error", error=f"Internal error: {type(e).__name__}: {e}")
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, default=str))
    return result


def _generate(req, run_dir: Path, data_dir: Path, say: Progress, render: bool, result: Dict[str, Any]):
    name = (req.get("problem") or "").strip()
    user_code = (req.get("code") or "").strip()
    entry = library.find(name) if name else None
    say("code", 5, "Reading the code")
    if user_code:
        if len(user_code) > 64_000:
            raise Failed("bad_request", "The code is longer than 64 KB.")
        code, source = user_code + "\n", "user"
    elif entry:
        code, source = entry.code, "library"
    else:
        known = ", ".join(e.title for e in library.ENTRIES)
        raise Failed("unknown_problem", f"'{name}' is not in the built-in library, so code cannot be generated. "
                                        f"Paste your C++ code, or choose one of: {known}.")
    result.update(code=code, code_source=source, title=entry.title if entry else (name or "Your algorithm"),
                  library_key=entry.key if entry else None)
    hints = None
    if entry:
        lib_fn = cppcode.analyse(entry.code).entry
        hints = [lib_fn.name] + list(_catalog_problem(entry).fn_hints if _catalog_problem(entry) else [])
    info = cppcode.analyse(code, hints)
    fn = info.entry
    if fn is None:
        raise Failed("no_function", "No function was found. Write the algorithm as a C++ function, e.g. "
                                    "`int lengthOfLIS(vector<int>& nums) { ... }`.")
    result["function"] = {"name": fn.name, "params": [{"name": p.name, "type": p.ctype} for p in fn.params]}
    # ---- input values
    inputs = req.get("inputs")
    if isinstance(inputs, str) and inputs.strip():
        try:
            inputs = json.loads(inputs)
        except json.JSONDecodeError as e:
            raise Failed("bad_request", f"The input values are not valid JSON: {e}")
    if inputs:
        if not isinstance(inputs, dict):
            raise Failed("bad_request", 'Input values must be a JSON object, e.g. {"nums": [3, 1, 2]}.')
        args = {p.name: inputs[p.name] for p in fn.params if p.name in inputs}
    elif entry:
        args = map_example(entry, fn) or {}
    else:
        args = {}
    missing = [p.name for p in fn.params if p.name not in args]
    if missing:
        build = runner.compile_cpp(code, runner.make_fast_driver(fn), run_dir / "work" / "check", traced=False)
        if not build.ok:
            raise Failed("compile_error", "The code does not compile:\n" + tracer.clean_compiler_log(build.log))
        raise Failed("needs_input", f"Please give input values for: {', '.join(missing)} "
                                    f'(as JSON, e.g. {{"{missing[0]}": ...}}).', {"function": result["function"]})
    if sum(len(v) if isinstance(v, (list, str)) else 0 for v in args.values()) > 60:
        result.setdefault("warnings", []).append("Large input: the video will fast-forward after the first steps.")
    result["inputs"] = args
    # ---- tests
    if source == "user":
        say("tests", 12, "Testing the code against reference answers")
        result["tests"] = check_code(code, fn, entry, run_dir / "work")
    else:
        result["tests"] = {"status": "reference", "message": "Built-in reference implementation (tested)."}
    # ---- trace
    say("trace", 25, "Running the instrumented code")
    t = tracer.run(code, args, run_dir / "work", hints)
    if not t.ok:
        raise Failed(t.status, t.error)
    (run_dir / "trace.json").write_text(json.dumps(t.to_json(), default=str))
    result.update(answer=t.result, run_status=t.status, notes=t.notes)
    if t.error:
        result["run_error"] = t.error
    if not any(o["op"] in ("write", "swap", "map_put") for o in t.ops):
        result.setdefault("warnings", []).append(
            "No vector / map element was assigned while running. Only std::vector, std::string inputs, "
            "std::map and std::unordered_map are traced, so the video can show little of this code.")
    story = Story(t.ops, code, entry.labels if entry else None)
    result["steps"] = story.steps()
    # ---- book + explanation
    say("book", 32, "Looking the problem up in the textbook")
    result["textbook"] = textbook.retrieve(data_dir, entry.title if entry else name,
                                           entry.book_terms if entry else (name.lower(),),
                                           entry.related_terms if entry else ()) if (entry or name) else None
    result["explanation"] = explanation(entry, code, t)
    if not render:
        return
    # ---- render
    spec = {"title": result["title"] + ("  (your code)" if source == "user" else ""),
            "subtitle": "input: " + ", ".join(f"{k} = {_short(v)}" for k, v in args.items()),
            "code": code, "ops": t.ops, "labels": entry.labels if entry else None,
            "max_seconds": int(req.get("max_seconds") or 150)}
    (run_dir / "spec.json").write_text(json.dumps(spec, default=str))
    say("render", 40, "Rendering the video with Manim")
    quality = req.get("quality") or "medium"
    if quality not in ("low", "medium", "high"):
        quality = "medium"
    out = run_dir / "video.mp4"
    render_video(run_dir / "spec.json", out, quality, lambda k, n: say("render", 40 + int(58 * k / max(n, 1)),
                                                                        f"Rendering step {k}/{n}"))
    result["video"] = {"file": "video.mp4", **probe(out)}
    say("done", 100, "Done")


def _short(v) -> str:
    s = json.dumps(v) if not isinstance(v, str) else repr(v)
    return s if len(s) <= 60 else s[:57] + "..."


def render_video(spec: Path, out: Path, quality: str, on_step=None, timeout: int = 3600) -> None:
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    proc = subprocess.Popen([sys.executable, "-m", "algoviz.render", str(spec), str(out), "--quality", quality],
                            cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    for line in proc.stdout:
        m = re.match(r"ALGOVIZ_PROGRESS (\d+) (\d+)", line)
        if m and on_step:
            on_step(int(m.group(1)), int(m.group(2)))
    err = proc.stderr.read()
    rc = proc.wait(timeout=timeout)
    if rc != 0 or not out.exists() or out.stat().st_size == 0:
        tail = "\n".join(l for l in err.strip().splitlines()[-8:])
        raise Failed("render_failed", "Video rendering failed. You can retry.\n" + tail[-1500:])


def probe(path: Path) -> Dict[str, Any]:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height:format=duration", "-of", "json", str(path)],
                           capture_output=True, text=True, timeout=30)
        j = json.loads(r.stdout)
        st = j["streams"][0]
        return {"duration": round(float(j["format"]["duration"]), 1), "width": st["width"], "height": st["height"],
                "bytes": path.stat().st_size}
    except Exception:  # noqa: BLE001
        return {"bytes": path.stat().st_size if path.exists() else 0}