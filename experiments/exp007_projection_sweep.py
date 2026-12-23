"""Exp007: Projection sweep.

Exp004 showed prediction error is relative to the predictor's projection:
above-cell {0} gave Spearman 0.804 vs incompressibility, left+right {-1,1}
gave 0.306. Here we sweep a family of projections: all non-empty subsets of
offsets {-2,-1,0,1,2} except the 4 that contain the full true input
{-1,0,1} (those predict perfectly by construction), leaving 27 projections.
For each, predict cell(t+1,i) by in-sample majority over the context
(row t at those offsets). Same CA setup as exp002/004 (256 rules, W=128,
T=128, seed=42).

Questions: does the projection-averaged error recover the compression axis?
How much do projection rankings agree with each other? Is per-rule rank
disagreement itself correlated with incompressibility?
"""
import itertools
import math
import random
import statistics
import zlib

W, T, SEED = 128, 128, 42
OFFSETS = (-2, -1, 0, 1, 2)


def projections():
    out = []
    for r in range(1, 6):
        for combo in itertools.combinations(OFFSETS, r):
            if {-1, 0, 1} <= set(combo):
                continue  # full true input: error 0 by construction
            out.append(combo)
    return out


def run_rule(rule):
    rng = random.Random(SEED)
    row = [rng.randrange(2) for _ in range(W)]
    grid = [row]
    for _ in range(T - 1):
        prev = grid[-1]
        grid.append([
            (rule >> ((prev[i - 1] << 2) | (prev[i] << 1) | prev[(i + 1) % W])) & 1
            for i in range(W)
        ])
    return grid


def incompressibility(grid):
    flat = [c for row in grid for c in row]
    packed = bytearray()
    for i in range(0, len(flat), 8):
        b = 0
        for j, c in enumerate(flat[i:i + 8]):
            b |= c << (7 - j)
        packed.append(b)
    return len(zlib.compress(bytes(packed), 9)) / len(packed)


def projection_errors(grid, projs):
    """In-sample majority-vote error for each projection."""
    counts = [[ [0, 0] for _ in range(1 << len(p))] for p in projs]
    for t in range(T - 1):
        row, nxt = grid[t], grid[t + 1]
        for i in range(W):
            y = nxt[i]
            for pi, p in enumerate(projs):
                ctx = 0
                for off in p:
                    ctx = (ctx << 1) | row[(i + off) % W]
                counts[pi][ctx][y] += 1
    n = (T - 1) * W
    return [sum(min(c) for c in cnt) / n for cnt in counts]


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def main():
    projs = projections()
    assert len(projs) == 27, len(projs)
    incomp, errs = [], []  # errs[rule][proj]
    for rule in range(256):
        grid = run_rule(rule)
        incomp.append(incompressibility(grid))
        errs.append(projection_errors(grid, projs))

    by_proj = [[errs[r][pi] for r in range(256)] for pi in range(len(projs))]
    print("per-projection Spearman(incomp, err):")
    for p, col in zip(projs, by_proj):
        print(f"  {str(p):16s} {spearman(incomp, col):+.4f}  mean_err={statistics.mean(col):.4f}")

    mean_err = [statistics.mean(errs[r]) for r in range(256)]
    min_err = [min(errs[r]) for r in range(256)]
    print(f"spearman(incomp, mean_err over 27) = {spearman(incomp, mean_err):.4f}")
    print(f"spearman(incomp, min_err  over 27) = {spearman(incomp, min_err):.4f}")
    top_incomp = set(sorted(range(256), key=lambda r: -incomp[r])[:20])
    top_mean = set(sorted(range(256), key=lambda r: -mean_err[r])[:20])
    print("overlap incomp/mean_err top20:", len(top_incomp & top_mean), "/20")

    pair = [spearman(by_proj[a], by_proj[b])
            for a in range(len(projs)) for b in range(a + 1, len(projs))]
    print(f"pairwise projection rank Spearman: mean={statistics.mean(pair):.4f} "
          f"min={min(pair):.4f} max={max(pair):.4f} (n={len(pair)} pairs)")

    proj_ranks = [ranks(col) for col in by_proj]  # proj_ranks[pi][rule]
    rank_std = [statistics.pstdev([proj_ranks[pi][r] for pi in range(len(projs))])
                for r in range(256)]
    print(f"spearman(incomp, rank_std) = {spearman(incomp, rank_std):.4f}")
    top_std = sorted(range(256), key=lambda r: -rank_std[r])[:10]
    print("highest rank_std rules:", [(r, round(rank_std[r], 1), round(incomp[r], 3))
                                      for r in top_std])
    low_std = sorted(range(256), key=lambda r: rank_std[r])[:10]
    print("lowest rank_std rules:", [(r, round(rank_std[r], 1), round(incomp[r], 3))
                                     for r in low_std])

    for rule in (30, 51, 90, 105, 110, 150, 170, 204, 240):
        print(f"rule {rule:3d}: incomp={incomp[rule]:.3f} mean_err={mean_err[rule]:.3f} "
              f"min_err={min_err[rule]:.3f} rank_std={rank_std[rule]:.1f}")


if __name__ == "__main__":
    main()
