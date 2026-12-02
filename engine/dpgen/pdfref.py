"""Index a reference PDF (e.g. Algorithms Illuminated, Part 3) and retrieve passages for a DP problem.

* text per PDF page (pdftotext if installed, else pypdf); the book's own printed page number is read
  from the running header/footer, so citations use printed pages, not PDF page indices
* sections from numbered headings (e.g. "16.4 The Principles of Dynamic Programming")
* TF-IDF search over paragraphs; results are VERBATIM text with section + printed page
* coverage verdict: "covered" only if a problem term occurs in a section heading or in several
  passages; otherwise the closest DP-principle passages are returned and labelled as such.
Nothing is paraphrased or invented: every quote is a span of extracted text.
"""
import math
import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from . import sandbox

STOP = set("""a an the of to and or in on for is are be by with as that this it its at from we our you
your can will not but if then than so such these those there their which what when where who how
into each any all one two may also more most just only very use used using about over after before
""".split())

PRINCIPLE_QUERIES = [
    ("Three-step recipe", "dynamic programming paradigm identify relatively small collection of subproblems larger smaller infer final solution"),
    ("Optimal substructure / recurrence", "optimal substructure recurrence optimal solution constructed from optimal solutions smaller subproblems thought experiment"),
    ("Caching / memoization", "cache memoization recursion with a cache subproblem solved once look up"),
    ("Bottom-up iteration", "iterative bottom-up implementation base cases array subproblem solutions smallest to largest"),
    ("Reconstruction", "reconstruction algorithm reconstruct optimal solution backward pass array"),
    ("Running time", "running time number of subproblems time per subproblem postprocessing"),
]


@dataclass
class Page:
    pdf_index: int
    printed: Optional[str]
    text: str


@dataclass
class Passage:
    text: str
    pdf_index: int
    printed: Optional[str]
    section: str


@dataclass
class Hit:
    passage: Passage
    score: float
    sentences: List[str]


@dataclass
class BookIndex:
    path: str
    pages: List[Page]
    passages: List[Passage]
    sections: List[Tuple[str, int, Optional[str]]]          # (heading, pdf page, printed page)
    df: Counter = field(default_factory=Counter)
    vecs: List[Dict[str, float]] = field(default_factory=list)

    def cite(self, p: Passage) -> str:
        page = f"p. {p.printed}" if p.printed else f"PDF page {p.pdf_index + 1}"
        return f"{p.section}, {page}" if p.section else page


def _pages_text(path: str) -> List[str]:
    sb = sandbox.current()
    if sb.name != "local" or shutil.which("pdftotext"):
        # untrusted PDF: parsed by poppler inside the sandbox when one is active
        r = sandbox.run(["pdftotext", "-layout", str(Path(path).resolve()), "-"], Path(path).resolve().parent, timeout=300)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.split("\f")
        if sb.name != "local":
            raise RuntimeError("the PDF could not be read (is it a text PDF, not a scan?)")
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise RuntimeError("install poppler-utils (pdftotext) or `pip install pypdf` to read the PDF") from e
    return [pg.extract_text() or "" for pg in PdfReader(path).pages]


def _printed_number(text: str) -> Optional[str]:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for l in lines[:2] + lines[-2:]:
        m = re.match(r"^(\d{1,4})\s{2,}\S", l) or re.search(r"\S\s{2,}(\d{1,4})$", l) or re.fullmatch(r"(\d{1,4})", l)
        if m:
            return m.group(1)
    return None


def tokens(s: str) -> List[str]:
    s = s.lower().replace("ﬀ", "ff").replace("ﬁ", "fi").replace("ﬂ", "fl")
    out = []
    for t in re.findall(r"[a-z][a-z\-]+", s):
        t = t.strip("-")
        if t in STOP or len(t) < 3:
            continue
        for suf in ("ings", "ing", "ies", "es", "s"):
            if len(t) > 5 and t.endswith(suf):
                t = t[: -len(suf)] + ("y" if suf == "ies" else "")
                break
        out.append(t)
    return out


HEAD_RE = re.compile(r"^\s*(\d{1,2}\.\d{1,2}(?:\.\d{1,2})?)\s{1,}([A-Z][^\n]{2,80}?)\s*$")


def build_index(path: str) -> BookIndex:
    raw = _pages_text(path)
    pages = [Page(i, _printed_number(t), t) for i, t in enumerate(raw)]
    offsets = Counter(int(p.printed) - p.pdf_index for p in pages if p.printed and p.printed.isdigit())
    if offsets:
        off, _ = offsets.most_common(1)[0]
        for k, p in enumerate(pages):
            near = [q for q in pages[max(0, k - 3):k + 4] if q.printed and q.printed.isdigit()]
            if not p.printed and near and all(int(q.printed) - q.pdf_index == off for q in near) and p.pdf_index + off > 0:
                p.printed = str(p.pdf_index + off)
    passages: List[Passage] = []
    sections: List[Tuple[str, int, Optional[str]]] = []
    current = ""
    for pg in pages:
        buf: List[str] = []
        def push():
            text = re.sub(r"\s+", " ", " ".join(buf)).strip()
            if len(text) > 80:
                passages.append(Passage(text, pg.pdf_index, pg.printed, current))
            buf.clear()
        for line in pg.text.splitlines():
            um = re.fullmatch(r"\s*(The Upshot|Problems)\s*", line)
            if um:
                push()
                chap = re.match(r"§(\d+)", current)
                current = f"Chapter {chap.group(1)}: {um.group(1)}" if chap else um.group(1)
                sections.append((current, pg.pdf_index, pg.printed))
                continue
            m = HEAD_RE.match(line)
            if m and not re.search(r"\s{2,}\d{1,4}\s*$", line):
                push()
                current = f"§{m.group(1)} {m.group(2).strip()}"
                sections.append((current, pg.pdf_index, pg.printed))
                continue
            if not line.strip():
                push()
            else:
                buf.append(line.strip())
        push()
    idx = BookIndex(path, pages, passages, sections)
    for p in passages:
        idx.df.update(set(tokens(p.text)))
    n = len(passages)
    for p in passages:
        tf = Counter(tokens(p.text))
        vec = {t: (1 + math.log(c)) * math.log((n + 1) / (idx.df[t] + 1)) for t, c in tf.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        idx.vecs.append({t: v / norm for t, v in vec.items()})
    return idx


def search(idx: BookIndex, query: str, k: int = 3, section_filter: Optional[str] = None) -> List[Hit]:
    q = Counter(tokens(query))
    n = len(idx.passages)
    qv = {t: (1 + math.log(c)) * math.log((n + 1) / (idx.df[t] + 1)) for t, c in q.items() if idx.df[t]}
    norm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scored = []
    for p, v in zip(idx.passages, idx.vecs):
        if section_filter and not p.section.startswith(section_filter):
            continue
        s = sum(w / norm * v.get(t, 0.0) for t, w in qv.items())
        if s > 0:
            scored.append((s, p))
    scored.sort(key=lambda x: -x[0])
    hits = []
    for s, p in scored[:k]:
        sents = re.split(r"(?<=[.!?])\s+", p.text)
        qt = set(qv)
        best = sorted(sents, key=lambda x: -len(set(tokens(x)) & qt))[:2]
        hits.append(Hit(p, s, [b for b in best if len(b) > 30]))
    return hits


@dataclass
class Coverage:
    covered: bool
    verdict: str
    problem_hits: List[Hit]
    heading_matches: List[Tuple[str, Optional[str]]]
    principles: List[Tuple[str, Hit]]


def coverage(idx: BookIndex, title: str, problem_terms: Sequence[str], related_terms: Sequence[str] = ()) -> Coverage:
    """problem_terms: names of THIS problem (e.g. "coin change"); related_terms: problems the book may
    treat that are closely related (e.g. "sequence alignment" for edit distance)."""
    def find(terms):
        heads = [(h, pp) for h, _, pp in idx.sections
                 if any(re.search(r"\b" + re.escape(t.lower()) + r"\b", h.lower()) for t in terms)]
        ps = []
        for t in terms:
            rx = re.compile(r"\b" + re.escape(t.lower()) + r"\b")
            ps += [p for p in idx.passages if rx.search(p.text.lower()) and p not in ps]
        return heads, ps
    ph, pp_ = find([t for t in problem_terms if t])
    rh, rp = find([t for t in related_terms if t])
    covered = bool(ph)
    def hits_for(passages, terms):
        out = []
        q = " ".join(terms)
        for h in search(idx, title + " " + q, k=12):
            if h.passage in passages and h.passage.section:      # skip front matter / table of contents
                out.append(h)
        return out[:3]
    if ph:
        verdict = "The book treats this problem directly: " + ", ".join(f"{h} (p. {p})" for h, p in ph[:3]) + "."
        hits = hits_for(pp_, problem_terms)
    elif rh:
        verdict = ("The book does not treat this problem itself, but covers a closely related one: " +
                   ", ".join(f"{h} (p. {p})" for h, p in rh[:3]) + ". Its relation to this problem is explained, not quoted.")
        hits = hits_for(rp, related_terms)
    elif pp_:
        verdict = (f"The book mentions '{problem_terms[0]}' only in passing ({len(pp_)} passage(s), e.g. "
                   f"{idx.cite(pp_[0])}); it does not develop it. The DP principles below are the closest material.")
        hits = hits_for(pp_, problem_terms)
    else:
        verdict = ("The book does not cover this problem. The DP principles below are the closest relevant "
                   "material; how they apply to this problem is derived, not quoted.")
        hits = []
    principles = []
    for label, q in PRINCIPLE_QUERIES:
        h = search(idx, q, k=1, section_filter=None)
        if h:
            principles.append((label, h[0]))
    return Coverage(covered, verdict, hits, ph or rh, principles)