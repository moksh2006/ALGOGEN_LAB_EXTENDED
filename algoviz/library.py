"""Built-in reference implementations ("generate the code" when the user does not paste any).

These are hand-written, tested C++ solutions — not produced by an LLM. Each entry has a small example
input that makes a readable video, optional decision labels for the storyboard, and the key of the
matching problem in the ALGOGEN catalog (used for correctness tests of user code).

Adding a problem = adding one Entry; no animation code is needed.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclass
class Entry:
    key: str
    title: str
    aliases: Tuple[str, ...]
    code: str
    example: Dict[str, Any]
    catalog_key: Optional[str] = None
    labels: Dict[str, Any] = field(default_factory=dict)
    book_terms: Tuple[str, ...] = ()
    related_terms: Tuple[str, ...] = ()
    reference: Optional[Callable[..., Any]] = None      # for entries without a catalog oracle
    kind: str = "dp"
    gen: Optional[Callable[[Any], Dict[str, Any]]] = None   # random test inputs (random.Random -> args)


ENTRIES: List[Entry] = [
    Entry("lis", "Longest Increasing Subsequence",
          ("lis", "longest increasing subsequence", "leetcode 300"), r'''#include <bits/stdc++.h>
using namespace std;

int lengthOfLIS(vector<int>& nums) {
    int n = nums.size();
    vector<int> dp(n, 1);   // dp[i] = LIS ending at i
    for (int i = 1; i < n; i++) {
        for (int j = 0; j < i; j++) {
            if (nums[j] < nums[i]) {
                dp[i] = max(dp[i], dp[j] + 1);
            }
        }
    }
    int best = 0;
    for (int i = 0; i < n; i++) best = max(best, dp[i]);
    return best;
}
''', {"nums": [10, 9, 2, 5, 3, 7, 101, 18]}, "lis",
          {"choice": ["extend from j={j}", "keep"]}, ("longest increasing subsequence",),
          ("longest common subsequence", "sequence alignment")),

    Entry("knapsack01", "0/1 Knapsack",
          ("knapsack", "0/1 knapsack", "01 knapsack", "0-1 knapsack", "zero one knapsack"), r'''#include <bits/stdc++.h>
using namespace std;

int knapsack(vector<int>& wt, vector<int>& val, int W) {
    int n = wt.size();
    // dp[i][w] = best value with the first i items, capacity w
    vector<vector<int>> dp(n + 1, vector<int>(W + 1, 0));
    for (int i = 1; i <= n; i++) {
        for (int w = 0; w <= W; w++) {
            dp[i][w] = dp[i - 1][w];   // SKIP item i
            if (wt[i - 1] <= w) {
                dp[i][w] = max(dp[i - 1][w], dp[i - 1][w - wt[i - 1]] + val[i - 1]);
            }
        }
    }
    return dp[n][W];
}
''', {"wt": [1, 3, 4], "val": [15, 20, 30], "W": 4}, "knapsack01",
          {"choice": ["TAKE item {i}", "SKIP item {i}"]}, ("knapsack",)),

    Entry("lcs", "Longest Common Subsequence",
          ("lcs", "longest common subsequence", "leetcode 1143"), r'''#include <bits/stdc++.h>
using namespace std;

int longestCommonSubsequence(string text1, string text2) {
    int n = text1.size();
    int m = text2.size();
    vector<vector<int>> dp(n + 1, vector<int>(m + 1, 0));
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            if (text1[i - 1] == text2[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;   // characters match
            } else {
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1]);
            }
        }
    }
    return dp[n][m];
}
''', {"text1": "abcde", "text2": "ace"}, "lcs",
          {"exprs": {"dp[i-1][j]": "drop text1[i-1]", "dp[i][j-1]": "drop text2[j-1]"}},
          ("longest common subsequence",), ("sequence alignment",)),

    Entry("coin_change", "Coin Change (fewest coins)",
          ("coin change", "minimum coins", "fewest coins", "leetcode 322"), r'''#include <bits/stdc++.h>
using namespace std;

int coinChange(vector<int>& coins, int amount) {
    const int INF = 1000000000;
    vector<int> dp(amount + 1, INF);   // dp[a] = fewest coins for a
    dp[0] = 0;
    for (int a = 1; a <= amount; a++) {
        for (int c = 0; c < (int)coins.size(); c++) {
            if (coins[c] <= a) {
                dp[a] = min(dp[a], dp[a - coins[c]] + 1);
            }
        }
    }
    return dp[amount] >= INF ? -1 : dp[amount];
}
''', {"coins": [1, 3, 4], "amount": 6}, "coin_change",
          {"choice": ["use coin c={c}", "keep"]}, ("coin change",), ("knapsack",)),

    Entry("coin_change_ways", "Coin Change II (number of ways)",
          ("coin change 2", "coin change ii", "number of ways", "leetcode 518"), r'''#include <bits/stdc++.h>
using namespace std;

int change(int amount, vector<int>& coins) {
    vector<int> dp(amount + 1, 0);   // dp[a] = ways to make a
    dp[0] = 1;
    for (int c = 0; c < (int)coins.size(); c++) {
        for (int a = coins[c]; a <= amount; a++) {
            dp[a] = dp[a] + dp[a - coins[c]];   // without + with coin c
        }
    }
    return dp[amount];
}
''', {"amount": 5, "coins": [1, 2, 5]}, "coin_change_ways", {}, ("coin change",), ("knapsack",)),

    Entry("unbounded_knapsack", "Unbounded Knapsack",
          ("unbounded knapsack", "complete knapsack"), r'''#include <bits/stdc++.h>
using namespace std;

int unboundedKnapsack(vector<int>& wt, vector<int>& val, int W) {
    vector<int> dp(W + 1, 0);   // dp[w] = best value with capacity w
    for (int w = 1; w <= W; w++) {
        for (int i = 0; i < (int)wt.size(); i++) {
            if (wt[i] <= w) {
                dp[w] = max(dp[w], dp[w - wt[i]] + val[i]);
            }
        }
    }
    return dp[W];
}
''', {"wt": [1, 3, 4], "val": [15, 50, 60], "W": 6}, "unbounded_knapsack",
          {"choice": ["TAKE item {i}", "SKIP"]}, ("knapsack",)),

    Entry("rod_cutting", "Rod Cutting",
          ("rod cutting", "cut rod"), r'''#include <bits/stdc++.h>
using namespace std;

int cutRod(vector<int>& price, int n) {
    vector<int> dp(n + 1, 0);   // dp[len] = best revenue for a rod of length len
    for (int len = 1; len <= n; len++) {
        for (int cut = 1; cut <= len; cut++) {
            dp[len] = max(dp[len], price[cut - 1] + dp[len - cut]);
        }
    }
    return dp[n];
}
''', {"price": [1, 5, 8, 9, 10], "n": 5}, "rod_cutting",
          {"choice": ["cut piece {cut}", "keep"]}, ("rod cutting",), ("knapsack",)),

    Entry("edit_distance", "Edit Distance",
          ("edit distance", "levenshtein", "leetcode 72"), r'''#include <bits/stdc++.h>
using namespace std;

int minDistance(string word1, string word2) {
    int n = word1.size();
    int m = word2.size();
    vector<vector<int>> dp(n + 1, vector<int>(m + 1, 0));
    for (int i = 0; i <= n; i++) dp[i][0] = i;
    for (int j = 0; j <= m; j++) dp[0][j] = j;
    for (int i = 1; i <= n; i++) {
        for (int j = 1; j <= m; j++) {
            if (word1[i - 1] == word2[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1];
            } else {
                dp[i][j] = min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + 1});
            }
        }
    }
    return dp[n][m];
}
''', {"word1": "horse", "word2": "ros"}, "edit_distance",
          {"exprs": {"dp[i-1][j]+1": "delete", "dp[i][j-1]+1": "insert", "dp[i-1][j-1]+1": "replace"}},
          ("edit distance",), ("sequence alignment",)),

    Entry("house_robber", "House Robber",
          ("house robber", "leetcode 198"), r'''#include <bits/stdc++.h>
using namespace std;

int rob(vector<int>& nums) {
    int n = nums.size();
    if (n == 1) return nums[0];
    vector<int> dp(n, 0);   // dp[i] = best loot from houses 0..i
    dp[0] = nums[0];
    dp[1] = max(nums[0], nums[1]);
    for (int i = 2; i < n; i++) {
        dp[i] = max(dp[i - 1], dp[i - 2] + nums[i]);
    }
    return dp[n - 1];
}
''', {"nums": [2, 7, 9, 3, 1]}, "house_robber",
          {"choice": ["ROB house {i}", "SKIP house {i}"]}, ("house robber",), ("weighted independent set",)),

    Entry("unique_paths", "Unique Paths",
          ("unique paths", "grid paths", "leetcode 62"), r'''#include <bits/stdc++.h>
using namespace std;

int uniquePaths(int m, int n) {
    vector<vector<int>> dp(m, vector<int>(n, 1));
    for (int i = 1; i < m; i++) {
        for (int j = 1; j < n; j++) {
            dp[i][j] = dp[i - 1][j] + dp[i][j - 1];   // from above + from the left
        }
    }
    return dp[m - 1][n - 1];
}
''', {"m": 3, "n": 4}, "unique_paths", {}, ("unique paths",)),

    Entry("climbing_stairs", "Climbing Stairs",
          ("climbing stairs", "climb stairs", "leetcode 70"), r'''#include <bits/stdc++.h>
using namespace std;

int climbStairs(int n) {
    vector<int> dp(n + 1, 0);   // dp[i] = ways to reach step i
    dp[0] = 1;
    dp[1] = 1;
    for (int i = 2; i <= n; i++) {
        dp[i] = dp[i - 1] + dp[i - 2];
    }
    return dp[n];
}
''', {"n": 6}, "climbing_stairs", {}, ("climbing stairs",), ("fibonacci",)),

    Entry("fibonacci", "Fibonacci (recursion + memo hash map)",
          ("fibonacci", "fib", "fibonacci memo", "memoization"), r'''#include <bits/stdc++.h>
using namespace std;

long long fibMemo(int n, unordered_map<int, long long>& memo) {
    if (n <= 1) return n;
    if (memo.count(n)) return memo[n];
    long long r = fibMemo(n - 1, memo) + fibMemo(n - 2, memo);
    memo[n] = r;
    return r;
}

long long fib(int n) {
    unordered_map<int, long long> memo;
    return fibMemo(n, memo);
}
''', {"n": 5}, "fibonacci", {}, ("fibonacci",)),

    Entry("matrix_chain", "Matrix Chain Multiplication",
          ("matrix chain", "matrix chain multiplication", "mcm"), r'''#include <bits/stdc++.h>
using namespace std;

int matrixChainOrder(vector<int>& dims) {
    int n = dims.size() - 1;   // number of matrices
    vector<vector<int>> dp(n, vector<int>(n, 0));
    for (int len = 2; len <= n; len++) {
        for (int i = 0; i + len - 1 < n; i++) {
            int j = i + len - 1;
            dp[i][j] = INT_MAX;
            for (int k = i; k < j; k++) {
                dp[i][j] = min(dp[i][j], dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]);
            }
        }
    }
    return n > 0 ? dp[0][n - 1] : 0;
}
''', {"dims": [10, 30, 5, 60, 10]}, "matrix_chain", {"choice": ["split at k={k}", "keep"]},
          ("matrix chain",), ("optimal binary search tree",)),

    Entry("partition_equal_subset_sum", "Partition Equal Subset Sum",
          ("partition equal subset sum", "equal partition", "leetcode 416"), r'''#include <bits/stdc++.h>
using namespace std;

bool canPartition(vector<int>& nums) {
    int total = 0;
    for (int i = 0; i < (int)nums.size(); i++) total += nums[i];
    if (total % 2 != 0) return false;
    int target = total / 2;
    vector<int> dp(target + 1, 0);   // dp[s] = 1 if some subset sums to s
    dp[0] = 1;
    for (int i = 0; i < (int)nums.size(); i++) {
        for (int s = target; s >= nums[i]; s--) {
            dp[s] = max(dp[s], dp[s - nums[i]]);
        }
    }
    return dp[target] == 1;
}
''', {"nums": [1, 5, 11, 5]}, "partition_equal_subset_sum", {}, ("partition",), ("knapsack", "subset sum")),

    # ---- not dynamic programming: they exercise the swap / comparison / hash-map primitives
    Entry("bubble_sort", "Bubble Sort",
          ("bubble sort", "sort", "sorting"), r'''#include <bits/stdc++.h>
using namespace std;

vector<int> bubbleSort(vector<int> a) {
    int n = a.size();
    for (int i = 0; i < n - 1; i++) {
        for (int j = 0; j < n - 1 - i; j++) {
            if (a[j] > a[j + 1]) {
                swap(a[j], a[j + 1]);
            }
        }
    }
    return a;
}
''', {"a": [5, 1, 4, 2, 8]}, None, {}, ("sorting",), reference=lambda a: sorted(a), kind="other"),

    Entry("min_moves2", "Minimum Moves to Equal Array Elements II",
          ("minimum moves to equal array elements ii", "min moves 2", "minmoves2", "leetcode 462",
           "minimum moves to equal array elements 2"), r'''#include <bits/stdc++.h>
using namespace std;

long long minMoves2(vector<int>& nums) {
    int n = nums.size();
    long long best = LLONG_MAX;
    for (int i = 0; i < n; i++) {   // try nums[i] as the common value
        long long cost = 0;
        for (int j = 0; j < n; j++) {
            cost += abs(nums[j] - nums[i]);
        }
        best = min(best, cost);
    }
    return best;   // the best target is the median
}
''', {"nums": [1, 0, 0, 8, 6]}, None, {"choice": ["new best", "keep"]}, ("median",),
          reference=lambda nums: min((sum(abs(x - t) for x in nums) for t in nums), default=0), kind="other",
          gen=lambda r: {"nums": [r.randint(-9, 9) for _ in range(r.randint(1, 7))]}),

    Entry("two_sum", "Two Sum (hash map)",
          ("two sum", "2sum", "leetcode 1"), r'''#include <bits/stdc++.h>
using namespace std;

vector<int> twoSum(vector<int>& nums, int target) {
    unordered_map<int, int> seen;   // value -> index
    for (int i = 0; i < (int)nums.size(); i++) {
        int need = target - nums[i];
        if (seen.count(need)) {
            return {seen[need], i};
        }
        seen[nums[i]] = i;
    }
    return {};
}
''', {"nums": [2, 7, 11, 15], "target": 26}, None, {}, ("hash table",),
          reference=lambda nums, target: next(([j, i] for i in range(len(nums)) for j in range(i)
                                                if nums[i] + nums[j] == target), []), kind="other"),
]

BY_KEY = {e.key: e for e in ENTRIES}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


def find(name: str) -> Optional[Entry]:
    """Match a free-text problem name ("LIS", "0/1 knapsack", "coin change") to an entry."""
    n = _norm(name)
    if not n:
        return None
    best, score = None, 0.0
    for e in ENTRIES:
        for a in (e.key.replace("_", " "),) + e.aliases + (_norm(e.title),):
            a = _norm(a)
            if n == a:
                s = 1.0
            elif re.search(r"\b%s\b" % re.escape(a), n) or re.search(r"\b%s\b" % re.escape(n), a):
                s = 0.6 + 0.3 * min(len(a), len(n)) / max(len(a), len(n))
            else:
                ta, tn = set(a.split()), set(n.split())
                s = 0.5 * len(ta & tn) / len(ta | tn) if ta and tn else 0
            if s > score:
                best, score = e, s
    return best if score >= 0.45 else None


def summary() -> List[Dict[str, str]]:
    return [{"key": e.key, "title": e.title, "kind": e.kind, "example": e.example} for e in ENTRIES]