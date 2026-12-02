"""The uploaded textbook: text extraction + a small TF-IDF retrieval index (ALGOGEN's pdfref, reused).

Only text that is actually in the PDF is returned, always with the page it came from. If the book does
not treat a problem, that is said explicitly; nothing is paraphrased as if it were a quotation.
"""
import hashlib
import json
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

from .engine_path import pdfref

MAX_MB = 80


class BadPdf(ValueError):
    pass


def validate(data: bytes, filename: str) -> None:
    if not filename.lower().endswith(".pdf"):
        raise BadPdf("Please upload a .pdf file.")
    if not data.startswith(b"%PDF-"):
        raise BadPdf("This file is not a PDF (it does not start with %PDF-).")
    if len(data) > MAX_MB * 1024 * 1024:
        raise BadPdf(f"The PDF is larger than {MAX_MB} MB.")


def install(data: bytes, filename: str, data_dir: Path) -> Dict[str, Any]:
    """Store the PDF and build its index (a few seconds for a 200-page book)."""
    validate(data, filename)
    d = data_dir / "textbook"
    tmp = data_dir / "textbook.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    pdf = tmp / "book.pdf"
    pdf.write_bytes(data)
    idx = pdfref.build_index(str(pdf))
    if not idx.passages:
        shutil.rmtree(tmp, ignore_errors=True)
        raise BadPdf("No text could be extracted from this PDF (is it a scanned image?).")
    with open(tmp / "index.pkl", "wb") as f:
        pickle.dump(idx, f)
    meta = {"filename": Path(filename).name, "sha256": hashlib.sha256(data).hexdigest(), "pages": len(idx.pages),
            "passages": len(idx.passages), "sections": len(idx.sections)}
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(d, ignore_errors=True)
    tmp.rename(d)
    _CACHE.clear()
    return meta


_CACHE: Dict[str, Any] = {}


def load(data_dir: Path):
    p = data_dir / "textbook" / "index.pkl"
    if not p.exists():
        return None
    key = str(p.stat().st_mtime)
    if _CACHE.get("key") != key:
        with open(p, "rb") as f:
            _CACHE.update(key=key, idx=pickle.load(f))
    return _CACHE["idx"]


def meta(data_dir: Path) -> Optional[Dict[str, Any]]:
    p = data_dir / "textbook" / "meta.json"
    return json.loads(p.read_text()) if p.exists() else None


def _hit(idx, h) -> Dict[str, Any]:
    return {"citation": idx.cite(h.passage), "section": h.passage.section,
            "page": h.passage.printed, "pdf_page": h.passage.pdf_index + 1,
            "quotes": h.sentences, "score": round(h.score, 3)}


def retrieve(data_dir: Path, title: str, terms=(), related=()) -> Optional[Dict[str, Any]]:
    """What the book says about this problem, plus the general DP principles it states."""
    idx = load(data_dir)
    if idx is None:
        return None
    cov = pdfref.coverage(idx, title, list(terms) or [title.lower()], list(related))
    return {"covered": cov.covered, "verdict": cov.verdict,
            "sections": [{"heading": h, "page": p} for h, p in cov.heading_matches[:4]],
            "passages": [_hit(idx, h) for h in cov.problem_hits],
            "principles": [dict(_hit(idx, h), principle=lab) for lab, h in cov.principles]}


def search(data_dir: Path, query: str, k: int = 5):
    idx = load(data_dir)
    if idx is None:
        return []
    return [_hit(idx, h) for h in pdfref.search(idx, query, k=k)]