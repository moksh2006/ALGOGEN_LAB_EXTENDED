"""Make the vendored ALGOGEN engine (engine/dpgen, engine/dp_lab) importable."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from dpgen import catalog, cppcode, explain, pdfref, runner, sandbox  # noqa: E402,F401