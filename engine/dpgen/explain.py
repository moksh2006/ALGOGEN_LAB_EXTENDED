"""Human-readable explanation of a DP solution: subproblem, recurrence, base cases, order, complexity.

Every field records where it comes from:
  "trace"   measured from the program's own execution (state shape, base values, order, counts)
  "code"    read from the submitted / corrected source (the line that implements the recurrence, loop nesting)
  "known"   standard textbook result for a catalog problem (derived knowledge, NOT quoted from the PDF)
  "estimate" heuristic estimate for problems outside the catalog (loop nesting / table dimensions)
  "book"    verbatim passages retrieved from the uploaded PDF (see pdfref)
"""
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from . import analysis
from .repair import mask

# Standard results (derived knowledge; shown with source "known").
KNOWN: Dict[str, Dict[str, str]] = {
    "lis": {"subproblem": "L[i] = length of the longest increasing subsequence that ends at index i",
            "recurrence": "L[i] = 1 + max{ L[j] : j < i and a[j] < a[i] }  (1 if no such j); answer = max_i L[i]",
            "time": "O(n^2)", "space": "O(n)"},
    "lcs": {"subproblem": "C[i][j] = LCS length of the prefixes a[0..i) and b[0..j)",
            "recurrence": "C[i][j] = C[i-1][j-1] + 1 if a[i-1] = b[j-1], else max(C[i-1][j], C[i][j-1])",
            "time": "O(m·n)", "space": "O(m·n)"},
    "knapsack01": {"subproblem": "V[i][c] = best value using the first i items with capacity c",
                   "recurrence": "V[i][c] = max( V[i-1][c],  V[i-1][c - w_i] + v_i  if w_i <= c )",
                   "time": "O(n·W)", "space": "O(n·W)  (O(W) with a single row filled right to left)"},
    "unbounded_knapsack": {"subproblem": "V[c] = best value with capacity c, items reusable",
                           "recurrence": "V[c] = max( V[c-1]?, max_i { V[c - w_i] + v_i : w_i <= c } )",
                           "time": "O(n·W)", "space": "O(W)"},
    "coin_change": {"subproblem": "D[a] = fewest coins that make amount a (infinity if impossible)",
                    "recurrence": "D[0] = 0;  D[a] = 1 + min{ D[a - c] : coin c <= a }",
                    "time": "O(amount · #coins)", "space": "O(amount)"},
    "coin_change_ways": {"subproblem": "W[a] = number of coin combinations that make amount a (coins in a fixed order)",
                         "recurrence": "W[0] = 1;  for each coin c, for a = c..amount: W[a] += W[a - c]",
                         "time": "O(amount · #coins)", "space": "O(amount)"},
    "rod_cutting": {"subproblem": "R[k] = best revenue for a rod of length k",
                    "recurrence": "R[0] = 0;  R[k] = max{ p[i] + R[k - i] : 1 <= i <= k }",
                    "time": "O(n^2)", "space": "O(n)"},
    "matrix_chain": {"subproblem": "M[i][j] = fewest scalar multiplications for the product A_i..A_j",
                     "recurrence": "M[i][i] = 0;  M[i][j] = min{ M[i][k] + M[k+1][j] + d[i-1]·d[k]·d[j] : i <= k < j }",
                     "time": "O(n^3)", "space": "O(n^2)"},
    "edit_distance": {"subproblem": "E[i][j] = edit distance between prefixes a[0..i) and b[0..j)",
                      "recurrence": "E[i][j] = E[i-1][j-1] if a[i-1] = b[j-1], else 1 + min(E[i-1][j], E[i][j-1], E[i-1][j-1])",
                      "time": "O(m·n)", "space": "O(m·n)"},
    "house_robber": {"subproblem": "B[i] = best loot from houses 0..i",
                     "recurrence": "B[i] = max( B[i-1],  B[i-2] + nums[i] )",
                     "time": "O(n)", "space": "O(n)  (O(1) with two variables)"},
    "partition_equal_subset_sum": {"subproblem": "P[s] = true if some subset of the items seen so far sums to s",
                                   "recurrence": "P[0] = true;  for each x, for s = target..x: P[s] |= P[s - x]",
                                   "time": "O(n · sum/2)", "space": "O(sum/2)"},
    "unique_paths": {"subproblem": "U[i][j] = number of paths from (0,0) to (i,j)",
                     "recurrence": "U[0][*] = U[*][0] = 1;  U[i][j] = U[i-1][j] + U[i][j-1]",
                     "time": "O(m·n)", "space": "O(m·n)  (O(n) with one row)"},
    "climbing_stairs": {"subproblem": "S[i] = number of ways to reach step i",
                        "recurrence": "S[0] = S[1] = 1;  S[i] = S[i-1] + S[i-2]",
                        "time": "O(n)", "space": "O(n)  (O(1) with two variables)"},
    "fibonacci": {"subproblem": "F[i] = i-th Fibonacci number",
                  "recurrence": "F[0] = 0, F[1] = 1;  F[i] = F[i-1] + F[i-2]",
                  "time": "O(n)", "space": "O(n)  (O(1) with two variables)"},
}

LOOP_RE = re.compile(r"\b(for|while)\s*\(")


def _paren_end(s: str, i: int) -> int:
    depth = 0
    for k in range(i, len(s)):
        if s[k] == "(":
            depth += 1
        elif s[k] == ")":
            depth -= 1
            if depth == 0:
                return k
    return len(s) - 1


def _stmt_end(s: str, i: int) -> int:
    """End index of the statement starting at or after i (block, control statement, or simple statement)."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s):
        return len(s) - 1
    if s[i] == "{":
        depth = 0
        for k in range(i, len(s)):
            if s[k] == "{":
                depth += 1
            elif s[k] == "}":
                depth -= 1
                if depth == 0:
                    return k
        return len(s) - 1
    m = re.match(r"(for|while|if|switch)\s*\(", s[i:])
    if m:
        pe = _paren_end(s, i + m.end() - 1)
        end = _stmt_end(s, pe + 1)
        if m.group(1) == "if":
            em = re.match(r"\s*else\b", s[end + 1:])
            if em:
                end = _stmt_end(s, end + 1 + em.end())
        return end
    depth = 0
    for k in range(i, len(s)):
        if s[k] in "([{":
            depth += 1
        elif s[k] in ")]}":
            depth -= 1
        elif s[k] == ";" and depth <= 0:
            return k
    return len(s) - 1


def loop_nesting(code: str, line: int) -> List[Tuple[int, str]]:
    """Loops (line, header) whose body contains the given 1-based line."""
    m = mask(code)
    starts = [0]
    for k, ch in enumerate(code):
        if ch == "\n":
            starts.append(k + 1)
    if line - 1 >= len(starts):
        return []
    pos = starts[line - 1]
    out = []
    for lm in LOOP_RE.finditer(m):
        pe = _paren_end(m, lm.end() - 1)
        end = _stmt_end(m, pe + 1)
        if lm.start() < pos <= end:
            ln = code.count("\n", 0, lm.start()) + 1
            out.append((ln, " ".join(code[lm.start():pe + 1].split())))
    return out


def recurrence_line(a: analysis.Analysis) -> Optional[int]:
    if a is None or a.main is None:
        return None
    wl = Counter(st.line for st in a.steps if st.kind == "WRITE" and st.line and any(
        r.cell[0] == a.main for r in st.reads if r.cell not in [t[0] for t in st.targets]))
    return wl.most_common(1)[0][0] if wl else None


def explain(rep, problem_key: Optional[str] = None) -> Dict[str, Any]:
    """Build the explanation from a pipeline Report (uses the corrected run if there is one)."""
    a = rep.analysis_b or rep.analysis_a
    code = rep.corrected_code or ""
    out: Dict[str, Any] = {"problem": rep.problem, "items": []}

    def item(key, label, value, source, note=""):
        out["items"].append({"key": key, "label": label, "value": value, "source": source, "note": note})

    known = KNOWN.get(problem_key or "")
    if known:
        item("subproblem", "Subproblem (state meaning)", known["subproblem"], "known")
    if a is not None:
        s = a.summary
        item("state", "State in the code", s.get("state", "?"), "trace")
        item("technique", "Technique", s.get("technique", "?"), "trace")
        base = (s.get("base_written") or []) + (s.get("base_initial") or [])
        if base:
            item("base", "Base values", ", ".join(f"{k} = {v}" for k, v in base[:6]) + (" ..." if len(base) > 6 else ""),
                 "trace", "states written without reading another state, or initial values that are read")
    if known:
        item("recurrence", "Recurrence", known["recurrence"], "known")
    rl = recurrence_line(a)
    if rl and code:
        item("recurrence_code", "Recurrence in the code", f"line {rl}: {code.split(chr(10))[rl - 1].strip()}", "code")
    if a is not None:
        item("dependencies", "Dependencies observed", analysis.describe_offsets(a), "trace")
        item("order", "Evaluation order", a.summary.get("order", "?"), "trace")
    # complexity
    if known:
        item("time", "Time complexity", known["time"], "known")
        item("space", "Space complexity", known["space"], "known")
    elif a is not None and a.main is not None:
        loops = loop_nesting(code, rl) if (rl and code) else []
        m = a.containers[a.main]
        if a.recursion:
            t = "O(#states × work per state)"
            note = f"memoized recursion: {len(a.order)} states computed on this input"
        else:
            k = len(loops)
            t = "O(1)" if k == 0 else ("O(n)" if k == 1 else f"O(n^{k})")
            note = (f"{k} nested loop(s) around line {rl}: " + "; ".join(h for _, h in loops)) if loops else "no loop found"
        item("time", "Time complexity", t, "estimate", note + " (n = the size each loop ranges over)")
        dims = len(m.shape) if not m.is_map else 1
        item("space", "Space complexity", "O(n)" if dims == 1 else f"O(n^{dims})", "estimate",
             f"table {m.name} has {dims} dimension(s)" + (f", shape {' x '.join(map(str, m.shape))} on this input"
                                                         if m.shape else ""))
    if a is not None:
        n_states = len(a.order)
        item("measured", "Measured on the demo input",
             f"{n_states} states computed, {a.graph.num_edges()} dependency edges, "
             f"{sum(1 for st in a.steps if st.kind == 'WRITE')} table writes"
             + (f", {sum(1 for st in a.steps if st.kind == 'MEMO' and st.hit)} cache hits" if a.recursion else ""),
             "trace")
    return out