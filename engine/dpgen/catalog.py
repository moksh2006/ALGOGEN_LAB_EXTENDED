"""Reference oracles for common DP problems (used ONLY to decide right/wrong answers).

Nothing here drives the animation: videos come from the traced execution of the submitted code.
A catalog entry gives:
    aliases / function-name hints   -> identify the problem from a name or the code
    roles                           -> the problem's inputs, matched to the user's parameters by
                                       type and name (so any parameter order/naming works)
    reference(**roles)              -> correct answer (small, independent Python implementation)
    gen(rng)                        -> random small input (dict role -> value)
    edge cases, a standard example, and search terms for the book index.

Problems that are not in the catalog are still supported: supply TESTS (inputs + expected
outputs) or a trusted REFERENCE_CPP with the same signature (see pipeline.Oracle).
To add a problem, append one Problem(...) to CATALOG.
"""
import itertools
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .cppcode import Function, Param


@dataclass
class Role:
    name: str
    kind: str                      # "int" | "vec" | "vec2" | "str"
    hints: Tuple[str, ...]         # parameter-name hints, lower case


@dataclass
class Problem:
    key: str
    title: str
    aliases: Tuple[str, ...]
    fn_hints: Tuple[str, ...]
    roles: List[Role]
    reference: Callable[..., Any]
    gen: Callable[[random.Random], Dict[str, Any]]
    example: Dict[str, Any]
    edge: List[Dict[str, Any]] = field(default_factory=list)
    book_terms: Tuple[str, ...] = ()     # names of THIS problem as the book might write them
    related_terms: Tuple[str, ...] = ()  # closely related problems the book may treat
    kind: str = "optimization"     # optimization | counting | decision
    notes: str = ""
    outside: List[Dict[str, Any]] = field(default_factory=list)   # valid-looking inputs outside the
                                                                  # problem's constraints: reported as
                                                                  # robustness notes, never as bugs


# ---------------------------------------------------------------------- references
def lis(nums):
    d = []
    for i, x in enumerate(nums):
        d.append(1 + max([d[j] for j in range(i) if nums[j] < x], default=0))
    return max(d, default=0)


def lcs(a, b):
    m, n = len(a), len(b)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = d[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(d[i - 1][j], d[i][j - 1])
    return d[m][n]


def knap01(weights, values, capacity):
    d = [0] * (capacity + 1)
    for w, v in zip(weights, values):
        for c in range(capacity, w - 1, -1):
            d[c] = max(d[c], d[c - w] + v)
    return d[capacity]


def knap_unbounded(weights, values, capacity):
    d = [0] * (capacity + 1)
    for c in range(capacity + 1):
        for w, v in zip(weights, values):
            if 0 < w <= c:
                d[c] = max(d[c], d[c - w] + v)
    return d[capacity]


def coin_min(coins, amount):
    INF = float("inf")
    d = [0] + [INF] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if 0 < c <= a:
                d[a] = min(d[a], d[a - c] + 1)
    return -1 if d[amount] == INF else d[amount]


def coin_ways(coins, amount):
    d = [1] + [0] * amount
    for c in coins:
        for a in range(c, amount + 1):
            d[a] += d[a - c]
    return d[amount]


def rod(prices, n):
    d = [0] * (n + 1)
    for L in range(1, n + 1):
        d[L] = max([prices[k - 1] + d[L - k] for k in range(1, min(L, len(prices)) + 1)], default=0)
    return d[n]


def matrix_chain(dims):
    n = len(dims) - 1
    if n <= 1:
        return 0
    d = [[0] * n for _ in range(n)]
    for length in range(2, n + 1):
        for i in range(n - length + 1):
            j = i + length - 1
            d[i][j] = min(d[i][k] + d[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1] for k in range(i, j))
    return d[0][n - 1]


def edit_distance(a, b):
    m, n = len(a), len(b)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        d[i][0] = i
    for j in range(n + 1):
        d[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d[i][j] = d[i - 1][j - 1] if a[i - 1] == b[j - 1] else 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1])
    return d[m][n]


def house_robber(nums):
    a = b = 0
    for x in nums:
        a, b = b, max(b, a + x)
    return b


def partition_equal(nums):
    s = sum(nums)
    if s % 2:
        return False
    t = s // 2
    d = [True] + [False] * t
    for x in nums:
        for c in range(t, x - 1, -1):
            d[c] = d[c] or d[c - x]
    return d[t]


def unique_paths(m, n):
    d = [[1] * n for _ in range(m)]
    for i in range(1, m):
        for j in range(1, n):
            d[i][j] = d[i - 1][j] + d[i][j - 1]
    return d[m - 1][n - 1]


def climb(n):
    a, b = 1, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


# ---------------------------------------------------------------------- generators
def _vec(r, lo, hi, nmin=0, nmax=7):
    return [r.randint(lo, hi) for _ in range(r.randint(nmin, nmax))]


def _word(r, alpha="abc", nmin=0, nmax=5):
    return "".join(r.choice(alpha) for _ in range(r.randint(nmin, nmax)))


def _knap_gen(r):
    n = r.randint(0, 5)
    return {"weights": [r.randint(1, 5) for _ in range(n)], "values": [r.randint(1, 20) for _ in range(n)],
            "capacity": r.randint(0, 9)}


V, I, S, V2 = "vec", "int", "str", "vec2"
CATALOG: List[Problem] = [
    Problem("lis", "Longest Increasing Subsequence (LeetCode 300)",
            ("longest increasing subsequence", "lis", "leetcode 300"), ("lengthoflis", "lis", "longestincreasingsubsequence"),
            [Role("nums", V, ("nums", "arr", "a", "v", "seq"))], lis,
            lambda r: {"nums": _vec(r, 0, 9, 1, 8)}, {"nums": [10, 9, 2, 5, 3, 7, 101, 18]},
            [{"nums": [5]}, {"nums": [2, 1]}, {"nums": [7, 7, 7]}, {"nums": [3, 2, 1]}],
            ("longest increasing subsequence",), "optimization",
            "LeetCode constraint: 1 <= nums.length", [{"nums": []}]),
    Problem("lcs", "Longest Common Subsequence (LeetCode 1143)",
            ("longest common subsequence", "lcs", "leetcode 1143"), ("longestcommonsubsequence", "lcs"),
            [Role("a", S, ("text1", "a", "s", "s1", "x")), Role("b", S, ("text2", "b", "t", "s2", "y"))], lcs,
            lambda r: {"a": _word(r, nmin=1), "b": _word(r, nmin=1)}, {"a": "abcde", "b": "ace"},
            [{"a": "a", "b": "abc"}, {"a": "abc", "b": "abc"}, {"a": "abc", "b": "def"}],
            ("longest common subsequence",), "optimization",
            "LeetCode constraint: 1 <= text length", [{"a": "", "b": "abc"}]),
    Problem("knapsack01", "0/1 Knapsack",
            ("0/1 knapsack", "knapsack", "01 knapsack", "zero one knapsack"), ("knapsack", "knapsack01", "maxvalue"),
            [Role("weights", V, ("wt", "weights", "weight", "w", "wts")), Role("values", V, ("val", "values", "value", "v", "profit", "vals")),
             Role("capacity", I, ("capacity", "cap", "w", "maxweight", "limit", "c", "bag"))], knap01, _knap_gen,
            {"weights": [1, 2, 3], "values": [10, 15, 40], "capacity": 3},
            [{"weights": [], "values": [], "capacity": 5}, {"weights": [4], "values": [7], "capacity": 3},
             {"weights": [1, 1], "values": [5, 5], "capacity": 1}, {"weights": [2, 3], "values": [3, 4], "capacity": 5}],
            ("knapsack",), "optimization"),
    Problem("unbounded_knapsack", "Unbounded Knapsack",
            ("unbounded knapsack", "complete knapsack"), ("unboundedknapsack",),
            [Role("weights", V, ("wt", "weights", "weight", "w")), Role("values", V, ("val", "values", "value", "v", "profit")),
             Role("capacity", I, ("capacity", "cap", "w", "limit", "c"))], knap_unbounded, _knap_gen,
            {"weights": [1, 3, 4], "values": [15, 50, 60], "capacity": 8}, [{"weights": [], "values": [], "capacity": 4}],
            ("knapsack",), "optimization"),
    Problem("coin_change", "Coin Change: fewest coins (LeetCode 322)",
            ("coin change", "coin change 1", "minimum coins", "fewest coins", "leetcode 322"), ("coinchange", "mincoins"),
            [Role("coins", V, ("coins", "coin", "c", "denominations")), Role("amount", I, ("amount", "target", "sum", "n", "a"))],
            coin_min, lambda r: {"coins": sorted(set(r.randint(1, 7) for _ in range(r.randint(1, 3)))), "amount": r.randint(0, 12)},
            {"coins": [1, 2, 5], "amount": 11},
            [{"coins": [2], "amount": 3}, {"coins": [1], "amount": 0}, {"coins": [3, 7], "amount": 5}, {"coins": [5], "amount": 5}],
            ("coin change",), "optimization"),
    Problem("coin_change_ways", "Coin Change II: number of ways (LeetCode 518)",
            ("coin change 2", "coin change ii", "number of ways coins", "leetcode 518"), ("change", "countways"),
            [Role("amount", I, ("amount", "target", "n")), Role("coins", V, ("coins", "coin", "c"))], coin_ways,
            lambda r: {"coins": sorted(set(r.randint(1, 6) for _ in range(r.randint(1, 3)))), "amount": r.randint(0, 10)},
            {"coins": [1, 2, 5], "amount": 5}, [{"coins": [2], "amount": 3}, {"coins": [10], "amount": 10}],
            ("coin change",), "counting"),
    Problem("rod_cutting", "Rod Cutting",
            ("rod cutting", "cut rod", "rod"), ("rodcutting", "cutrod", "maxprofit"),
            [Role("prices", V, ("price", "prices", "p", "val")), Role("n", I, ("n", "length", "len", "rod"))], rod,
            lambda r: (lambda p: {"prices": p, "n": r.randint(0, len(p))})(_vec(r, 1, 12, 1, 7)),
            {"prices": [1, 5, 8, 9, 10, 17, 17, 20], "n": 8}, [{"prices": [3], "n": 1}, {"prices": [2, 5], "n": 0}],
            ("rod cutting",), "optimization"),
    Problem("matrix_chain", "Matrix Chain Multiplication",
            ("matrix chain multiplication", "matrix chain", "mcm"), ("matrixchainorder", "matrixchain", "mcm", "matrixmultiplication"),
            [Role("dims", V, ("dims", "p", "arr", "d", "dimensions"))], matrix_chain,
            lambda r: {"dims": _vec(r, 1, 6, 2, 6)}, {"dims": [10, 30, 5, 60]}, [{"dims": [5, 4]}, {"dims": [2, 3, 4]}],
            ("matrix chain",), "optimization"),
    Problem("edit_distance", "Edit Distance (LeetCode 72)",
            ("edit distance", "levenshtein", "leetcode 72"), ("mindistance", "editdistance"),
            [Role("a", S, ("word1", "a", "s", "s1")), Role("b", S, ("word2", "b", "t", "s2"))], edit_distance,
            lambda r: {"a": _word(r), "b": _word(r)}, {"a": "horse", "b": "ros"},
            [{"a": "", "b": "ab"}, {"a": "abc", "b": "abc"}], ("edit distance",), "optimization"),
    Problem("house_robber", "House Robber (LeetCode 198)",
            ("house robber", "leetcode 198"), ("rob",),
            [Role("nums", V, ("nums", "houses", "arr", "money"))], house_robber,
            lambda r: {"nums": _vec(r, 0, 9, 1, 7)}, {"nums": [2, 7, 9, 3, 1]},
            [{"nums": [5]}, {"nums": [2, 1]}], ("house robber",), "optimization",
            "LeetCode constraint: 1 <= nums.length", [{"nums": []}]),
    Problem("partition_equal_subset_sum", "Partition Equal Subset Sum (LeetCode 416)",
            ("partition equal subset sum", "equal partition", "leetcode 416"), ("canpartition",),
            [Role("nums", V, ("nums", "arr"))], partition_equal,
            lambda r: {"nums": _vec(r, 1, 8, 1, 6)}, {"nums": [1, 5, 11, 5]}, [{"nums": [1]}, {"nums": [2, 2]}],
            ("partition",), "decision"),
    Problem("unique_paths", "Unique Paths (LeetCode 62)",
            ("unique paths", "grid paths", "leetcode 62"), ("uniquepaths",),
            [Role("m", I, ("m", "rows", "r")), Role("n", I, ("n", "cols", "c"))], unique_paths,
            lambda r: {"m": r.randint(1, 5), "n": r.randint(1, 5)}, {"m": 3, "n": 4}, [{"m": 1, "n": 1}, {"m": 1, "n": 5}],
            ("unique paths",), "counting"),
    Problem("climbing_stairs", "Climbing Stairs (LeetCode 70)",
            ("climbing stairs", "climb stairs", "leetcode 70"), ("climbstairs",),
            [Role("n", I, ("n",))], climb, lambda r: {"n": r.randint(1, 15)}, {"n": 5}, [{"n": 1}, {"n": 2}],
            ("climbing stairs",), "counting"),
    Problem("fibonacci", "Fibonacci Number (LeetCode 509)",
            ("fibonacci", "fib", "leetcode 509"), ("fib", "fibonacci"),
            [Role("n", I, ("n",))], fib, lambda r: {"n": r.randint(0, 15)}, {"n": 6}, [{"n": 0}, {"n": 1}],
            ("fibonacci",), "counting"),
]


# ---------------------------------------------------------------------- identification
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


def match_name(name: str) -> List[Tuple[float, Problem]]:
    n = _norm(name)
    if not n:
        return []
    out = []
    toks = set(n.split())
    for p in CATALOG:
        best = 0.0
        for a in p.aliases + (p.key.replace("_", " "), _norm(p.title)):
            a = _norm(a)
            if n == a:
                best = max(best, 1.0)
            elif a and (a in n or n in a):
                best = max(best, 0.85 * min(len(a), len(n)) / max(len(a), len(n)) + 0.1)
            else:
                at = set(a.split())
                if at:
                    best = max(best, 0.6 * len(toks & at) / len(toks | at))
        if best > 0:
            out.append((best, p))
    return sorted(out, key=lambda t: -t[0])


def kind_of(p: Param) -> str:
    if p.kind == "vec2":
        return "vec2"
    if p.kind == "vec":
        return "vec"
    if p.kind == "str":
        return "str"
    if p.kind == "scalar" and p.ctype in ("int", "long", "long long"):
        return "int"
    return p.kind


def bind(problem: Problem, fn: Function) -> Optional[Dict[str, Any]]:
    """Map the problem's roles onto the function's parameters.
    Returns {param_name: role_name | ('len', role_name)} or None if it cannot be matched."""
    params = list(fn.params)
    roles = list(problem.roles)
    best = None
    for perm in itertools.permutations(range(len(params)), min(len(roles), len(params))):
        if len(perm) < len(roles):
            continue
        score, ok = 0.0, True
        for r, pi in zip(roles, perm):
            p = params[pi]
            if kind_of(p) != r.kind:
                ok = False
                break
            pn = p.name.lower()
            if pn in r.hints:
                score += 2 + (1 if pn == r.hints[0] else 0)
            elif any(h in pn for h in r.hints if len(h) > 1):
                score += 1
        if not ok:
            continue
        score -= 0.01 * sum(abs(a - b) for a, b in enumerate(perm))   # prefer the natural order on ties
        if best is None or score > best[0]:
            best = (score, perm)
    if best is None:
        return None
    mapping: Dict[str, Any] = {}
    used = set(best[1])
    for r, pi in zip(roles, best[1]):
        mapping[params[pi].name] = r.name
    vec_roles = [r.name for r in roles if r.kind in ("vec", "vec2", "str")]
    for k, p in enumerate(params):
        if k in used:
            continue
        if kind_of(p) == "int" and vec_roles and re.fullmatch(r"n|len|length|size|sz|m|count|num", p.name.lower()):
            mapping[p.name] = ("len", vec_roles[0])
        else:
            return None
    return mapping


def identify(problem_name: str, fn: Function) -> Tuple[Optional[Problem], List[Problem], str]:
    """Return (problem, candidates, explanation)."""
    if problem_name:
        cands = [p for s, p in match_name(problem_name) if s >= 0.45]
        bound = [p for p in cands if bind(p, fn) is not None]
        if bound:
            return bound[0], bound, f"matched the given name '{problem_name}' to '{bound[0].title}'"
        if cands:
            return None, cands, (f"'{problem_name}' looks like {cands[0].title}, but the function signature "
                                 f"{fn.name}({', '.join(p.ctype for p in fn.params)}) does not fit its inputs")
        return None, [], f"'{problem_name}' is not in the catalog; supply TESTS or REFERENCE_CPP"
    fname = fn.name.lower()
    by_fn = [p for p in CATALOG if any(h == fname or (len(h) > 3 and h in fname) for h in p.fn_hints) and bind(p, fn)]
    if len(by_fn) == 1:
        return by_fn[0], by_fn, f"identified from the function name '{fn.name}'"
    if len(by_fn) > 1:
        return None, by_fn, f"function name '{fn.name}' is ambiguous: " + ", ".join(p.title for p in by_fn)
    sig = [p for p in CATALOG if bind(p, fn)]
    return None, sig, ("no problem name given and the function name is not recognised; signature fits: " +
                       (", ".join(p.title for p in sig) or "nothing in the catalog"))


def to_args(problem: Problem, mapping: Dict[str, Any], role_values: Dict[str, Any]) -> Dict[str, Any]:
    args = {}
    for pname, r in mapping.items():
        if isinstance(r, tuple) and r[0] == "len":
            args[pname] = len(role_values[r[1]])
        else:
            args[pname] = role_values[r]
    return args


def test_inputs(problem: Problem, n_random: int = 200, seed: int = 7) -> List[Dict[str, Any]]:
    r = random.Random(seed)
    cases = [dict(problem.example)] + [dict(e) for e in problem.edge]
    seen = set()
    out = []
    for c in cases + [problem.gen(r) for _ in range(n_random)]:
        key = repr(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


RELATED = {
    "lcs": ("sequence alignment",),
    "edit_distance": ("sequence alignment",),
    "house_robber": ("weighted independent set",),
    "unbounded_knapsack": ("knapsack",),
    "partition_equal_subset_sum": ("knapsack",),
    "coin_change": ("knapsack",),
    "coin_change_ways": ("knapsack",),
}
for _p in CATALOG:
    _p.related_terms = RELATED.get(_p.key, ())