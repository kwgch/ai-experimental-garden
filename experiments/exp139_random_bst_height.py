"""exp139: random binary search tree height vs typical depth.

Random permutation insertion. Height centre ~4.311 ln n - 1.953 ln ln n,
mean depth (edges) exactly 2H_n - 4 + o(1): ratio ~2.25, not 1+o(1)
(alternative: height = mean depth + O(sqrt log n) ~ 22 at n=20000).
Built as a Cartesian tree (inorder = keys, min-heap = insertion rank) in O(n).
Robustness: median-pivot balanced tree. Summaries: height mean/median and
mean depth kept separate; positions = all n nodes.
"""
import math
import random
import statistics
import sys
import time


def cartesian_depths(priority):
    """Depths (edges) of Cartesian tree; priority[i] = insertion rank of key i."""
    n = len(priority)
    left = [-1] * n
    right = [-1] * n
    parent = [-1] * n
    stack = []
    root = -1
    for i in range(n):
        last = -1
        while stack and priority[stack[-1]] > priority[i]:
            last = stack.pop()
        if stack:
            right[stack[-1]] = i
            parent[i] = stack[-1]
        left[i] = last
        if last != -1:
            parent[last] = i
        stack.append(i)
    root = parent.index(-1)
    depths = [0] * n
    order = [root]
    for node in order:
        for child in (left[node], right[node]):
            if child != -1:
                depths[child] = depths[node] + 1
                order.append(child)
    return depths


def naive_depths(order):
    """Insert keys in `order` into a BST; return depths indexed by key."""
    n = len(order)
    left = [-1] * n
    right = [-1] * n
    depths = [0] * n
    root = order[0]
    for key in order[1:]:
        node = root
        while True:
            if key < node:
                if left[node] == -1:
                    left[node] = key
                    depths[key] = depths[node] + 1
                    break
                node = left[node]
            else:
                if right[node] == -1:
                    right[node] = key
                    depths[key] = depths[node] + 1
                    break
                node = right[node]
    return depths


def balanced_height(n):
    # median pivot: height in nodes = ceil(log2(n+1))
    return math.ceil(math.log2(n + 1))


def run(n, reps, seed, label):
    rng = random.Random(seed)
    heights, mean_depths, deepest_frac = [], [], []
    for _ in range(reps):
        priority = list(range(n))
        rng.shuffle(priority)  # priority[key] = insertion rank
        depths = cartesian_depths(priority)
        h = max(depths) + 1  # nodes
        heights.append(h)
        mean_depths.append(statistics.fmean(depths))
        deepest = depths.index(max(depths))
        deepest_frac.append(priority[deepest] / n)
    hm = statistics.fmean(heights)
    hse = statistics.stdev(heights) / math.sqrt(reps) if reps > 1 else 0.0
    dm = statistics.fmean(mean_depths)
    print(f"{label} n={n} reps={reps} height_mean={hm:.3f} SE={hse:.3f} "
          f"height_median={statistics.median(heights):.1f} "
          f"height_sd={statistics.stdev(heights):.3f} "
          f"mean_depth={dm:.3f} ratio={hm/dm:.3f} "
          f"P_h_gt_5lnn={sum(h > 5*math.log(n) for h in heights)/reps:.4f} "
          f"deepest_frac_median={statistics.median(deepest_frac):.4f} "
          f"deepest_frac_mean={statistics.fmean(deepest_frac):.4f} "
          f"balanced_h={balanced_height(n)} "
          f"balanced_ratio={balanced_height(n)/hm:.3f}", flush=True)
    return hm


def main():
    t0 = time.time()
    if "--smoke" in sys.argv:
        run(2000, 20, 1, "smoke")
        print(f"elapsed={time.time()-t0:.2f}s")
        return
    run(20000, 400, 139000, "main")
    run(20000, 200, 999139, "altseed")
    run(200000, 80, 139500, "large")
    print(f"elapsed={time.time()-t0:.2f}s")


if __name__ == "__main__":
    main()
