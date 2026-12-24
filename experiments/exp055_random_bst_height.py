"""Exp055: random BST average depth vs height; median-of-3 variant.

Random-permutation BST = recursive rank split: root rank uniform in
[0, n), left size = rank, right = n-1-rank. Median-of-3: root rank is
median of 3 distinct uniform ranks (approx via 3 draws, ties negligible
at these n but handled by resampling in exact small case via set).
"""
import random, statistics, sys

def tree_stats(n, rng, median3=False):
    """Return (height, mean_depth, root_imbalance). Iterative stack."""
    if n == 0:
        return -1, 0.0, 0.0
    height = 0
    depth_sum = 0
    root_imb = None
    stack = [(n, 0)]
    while stack:
        size, depth = stack.pop()
        if size == 0:
            continue
        depth_sum += depth
        if depth > height:
            height = depth
        if size == 1:
            left = 0
        elif median3:
            a = rng.randrange(size); b = rng.randrange(size); c = rng.randrange(size)
            left = a + b + c - min(a, b, c) - max(a, b, c)
        else:
            left = rng.randrange(size)
        right = size - 1 - left
        if root_imb is None:
            root_imb = abs(left - right) / size
        if left:
            stack.append((left, depth + 1))
        if right:
            stack.append((right, depth + 1))
    return height, depth_sum / n, root_imb

def run(n, trials, seed, median3=False):
    rng = random.Random(seed)
    hs, ads, imbs = [], [], []
    for _ in range(trials):
        h, ad, imb = tree_stats(n, rng, median3)
        hs.append(h); ads.append(ad); imbs.append(imb)
    def summ(name, xs):
        sd = statistics.pstdev(xs)
        print(f"{name} mean={statistics.mean(xs):.4f} sd={sd:.4f} "
              f"se={sd/len(xs)**0.5:.4f} trials={len(xs)}")
        return statistics.mean(xs)
    tag = "median3" if median3 else "plain"
    mh = summ(f"bst {tag} n={n} height", hs)
    mad = summ(f"bst {tag} n={n} avg_depth", ads)
    summ(f"bst {tag} n={n} root_imbalance", imbs)
    print(f"bst {tag} n={n} height/avg_depth={mh/mad:.4f} "
          f"P(height>50)={sum(h>50 for h in hs)/len(hs):.4f}")
    return mh, mad

if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(10, int(x * scale))
    h20000, _ = run(20000, t(600), 55001)
    run(20000, t(300), 55002)            # second seed
    hmed, _ = run(20000, t(600), 55003, median3=True)
    h2000, _ = run(2000, t(1500), 55004)
    print(f"ratio median3/plain height={hmed/h20000:.4f}")
    print(f"ratio height n2000/n20000={h2000/h20000:.4f}")
