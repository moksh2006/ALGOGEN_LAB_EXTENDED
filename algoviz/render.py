"""Render a trace to MP4 with Manim.

    python -m algoviz.render spec.json out.mp4 [--quality low|medium|high]

spec.json = {"title", "subtitle", "code", "ops", "labels", "max_seconds"} (written by pipeline.py).
Runs in its own process because Manim's configuration is global.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

QUALITY = {"low": "low_quality", "medium": "medium_quality", "high": "high_quality"}


def render(spec: dict, out: Path, quality: str = "medium", progress=None) -> Path:
    from manim import config, tempconfig
    from .scene import TraceScene
    out = Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="manim_", dir=str(out.parent)))
    try:
        with tempconfig({"quality": QUALITY[quality], "media_dir": str(work), "output_file": "video",
                         "disable_caching": True, "verbosity": "WARNING", "progress_bar": "none",
                         "write_to_movie": True}):
            scene = TraceScene(spec)
            scene.render()
            produced = Path(scene.renderer.file_writer.movie_file_path)
        if not produced.exists() or produced.stat().st_size == 0:
            raise RuntimeError("Manim did not produce a video file")
        shutil.move(str(produced), str(out))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("spec")
    ap.add_argument("out")
    ap.add_argument("--quality", default="medium", choices=list(QUALITY))
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    render(spec, Path(a.out), a.quality)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())