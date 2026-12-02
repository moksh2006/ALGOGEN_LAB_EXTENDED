"""Value formatting shared by the storyboard and the Manim primitives."""
from typing import Any


def fmt(v: Any) -> str:
    if v is None:
        return "·"
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        if v != v:
            return "nan"
        if v.is_integer():
            v = int(v)
        else:
            return f"{v:.3g}"
    if isinstance(v, int):
        if v >= 10 ** 9:
            return "INF"
        if v <= -10 ** 9:
            return "-INF"
        return str(v)
    s = str(v)
    if s in ("inf", "-inf"):
        return s.upper()
    return s