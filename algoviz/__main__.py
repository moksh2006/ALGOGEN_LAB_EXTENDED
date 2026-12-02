"""Command line:

    python -m algoviz "LIS"                                   # built-in code, example input
    python -m algoviz "0/1 knapsack" --code my_knapsack.cpp --inputs '{"W": 5, "wt": [1,2,3], "val": [6,10,12]}'
    python -m algoviz --book AlgorithmsIlluminated3.pdf      # index the textbook once
"""
import argparse
import json
import sys
import time
from pathlib import Path

from . import pipeline, textbook

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> int:
    ap = argparse.ArgumentParser(prog="algoviz")
    ap.add_argument("problem", nargs="?", default="")
    ap.add_argument("--code", help="C++ file (optional: the built-in implementation is used otherwise)")
    ap.add_argument("--inputs", help='input values as JSON, e.g. \'{"nums": [3, 1, 2]}\'')
    ap.add_argument("--quality", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--out", help="output folder (default: data/runs/<time>)")
    ap.add_argument("--book", help="index this textbook PDF and exit")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    if a.book:
        meta = textbook.install(Path(a.book).read_bytes(), Path(a.book).name, DATA)
        print(json.dumps(meta, indent=2))
        return 0
    if not a.problem and not a.code:
        ap.error("give a problem name and/or --code")
    req = {"problem": a.problem, "quality": a.quality,
           "code": Path(a.code).read_text() if a.code else "", "inputs": a.inputs or None}
    out = Path(a.out) if a.out else DATA / "runs" / time.strftime("%Y%m%d-%H%M%S")
    res = pipeline.generate(req, out, DATA, lambda s, p, m: print(f"[{p:3d}%] {m}", flush=True),
                            render=not a.no_video)
    print(json.dumps({k: res.get(k) for k in ("status", "title", "answer", "tests", "video", "error", "notes")},
                     indent=2, default=str))
    print(f"results in {out}")
    return 0 if res["status"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())