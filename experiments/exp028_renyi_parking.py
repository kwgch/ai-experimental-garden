#!/usr/bin/env python3
"""Experiment 028: Renyi car parking (random sequential adsorption in 1D).

Fixed car length 1 on [0, L]: first car uniform, left/right subsegments
recurse independently (exact for the jammed set). Robustness variant:
each attempt draws a car length U[0.5, 1.5] and a start uniform on
[0, L] (protruding/overlapping attempts rejected); simulated
event-driven, choosing a gap with rate int (g - len)+ dlen and the
length conditional on landing in that gap. Jamming when every gap
is < 0.5. Alternative mechanism: iid uniform[0,1] gaps would give
coverage 2/3 instead of ~0.748.
"""
import math
import random


def simulate_fixed(L, rng):
    """Return dict for one jammed fixed-length configuration."""
    cars = 0
    interior_gaps = []
    edge_gaps = []
    # stack of (segment_length, left_is_wall, right_is_wall)
    stack = [(float(L), True, True)]
    while stack:
        x, lw, rw = stack.pop()
        if x < 1.0:
            if lw or rw:
                edge_gaps.append(x)
            else:
                interior_gaps.append(x)
            continue
        u = rng.random() * (x - 1.0)
        cars += 1
        stack.append((u, lw, False))
        stack.append((x - 1.0 - u, False, rw))
    return {"cars": cars, "coverage": cars / L,
            "interior_gaps": interior_gaps, "edge_gaps": edge_gaps}


def gap_rate(g):
    """Rate (up to a common factor) of a successful variable-length
    placement into a gap of length g, lengths U[0.5, 1.5]."""
    if g <= 0.5:
        return 0.0
    if g >= 1.5:
        return g - 1.0
    return (g - 0.5) ** 2 / 2.0


def draw_length(g, rng):
    """Length conditional on landing in gap g: density prop. to g-len
    on [0.5, min(1.5, g)]."""
    b = min(1.5, g)
    a = 0.5
    denom = (g - a) ** 2 - (g - b) ** 2
    return g - math.sqrt((g - a) ** 2 - rng.random() * denom)


class BIT:
    """Fenwick tree for weighted gap choice with appends."""

    def __init__(self, capacity):
        self.n = capacity
        self.tree = [0.0] * (capacity + 1)

    def add(self, idx, delta):  # 0-based
        i = idx + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def total(self):
        s, i = 0.0, self.n
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def find(self, target):
        """Smallest idx with prefix sum > target (target < total)."""
        idx = 0
        bit = 1
        while bit << 1 <= self.n:
            bit <<= 1
        while bit:
            nxt = idx + bit
            if nxt <= self.n and self.tree[nxt] <= target:
                target -= self.tree[nxt]
                idx = nxt
            bit >>= 1
        return idx  # 0-based index = idx (since idx is count <= target)


def simulate_variable(L, rng):
    gaps = [float(L)]
    bit = BIT(4096)
    total = gap_rate(L)
    bit.add(0, total)
    cars = 0
    covered = 0.0
    length_sum = 0.0
    while True:
        # Float residual can keep total tiny-positive after every gap
        # is < 0.5; rates below 1e-9 mean excess gap < ~5e-5 total.
        if total <= 1e-9:
            break
        idx = bit.find(rng.random() * total)
        # Guard against float rounding making target >= total, which
        # would walk past the last positive-weight gap.
        idx = min(idx, len(gaps) - 1)
        while idx > 0 and gap_rate(gaps[idx]) <= 0.0:
            idx -= 1
        g = gaps[idx]
        if g <= 0.5:
            break
        length = draw_length(g, rng)
        u = rng.random() * (g - length)
        left, right = u, g - length - u
        delta = gap_rate(left) + gap_rate(right) - gap_rate(g)
        total += delta
        bit.add(idx, gap_rate(left) - gap_rate(g))
        gaps[idx] = left
        gaps.append(right)
        bit.add(len(gaps) - 1, gap_rate(right))
        cars += 1
        covered += length
        length_sum += length
    return {"cars": cars, "coverage": covered / L,
            "mean_length": length_sum / cars if cars else 0.0,
            "max_gap": max(gaps)}


def _mean_sd(vals):
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / len(vals)
    return m, math.sqrt(var)


def run(L=1000, trials=2000, var_trials=250, seed=42):
    rng = random.Random(seed)
    cov, gap_means, gap_gt_half, max_gaps = [], [], [], []
    for _ in range(trials):
        r = simulate_fixed(L, rng)
        cov.append(r["coverage"])
        ig = r["interior_gaps"]
        gap_means.append(sum(ig) / len(ig))
        gap_gt_half.append(sum(1 for g in ig if g > 0.5) / len(ig))
        max_gaps.append(max(ig + r["edge_gaps"]))
    rng_v = random.Random(seed + 1)
    var_cov, var_len, var_cars = [], [], []
    for _ in range(var_trials):
        r = simulate_variable(L, rng_v)
        var_cov.append(r["coverage"])
        var_len.append(r["mean_length"])
        var_cars.append(r["cars"])
    cm, csd = _mean_sd(cov)
    vm, vsd = _mean_sd(var_cov)
    return {
        "coverage_mean": cm, "coverage_sd": csd,
        "coverage_se": csd / math.sqrt(trials),
        "gap_mean": _mean_sd(gap_means)[0],
        "gap_gt_half": _mean_sd(gap_gt_half)[0],
        "max_gap_mean": _mean_sd(max_gaps)[0],
        "var_coverage_mean": vm, "var_coverage_sd": vsd,
        "var_coverage_se": vsd / math.sqrt(var_trials),
        "var_diff": vm - cm,
        "var_mean_length": _mean_sd(var_len)[0],
        "var_cars_mean": _mean_sd(var_cars)[0],
    }


def main():
    for seed, trials, var_trials in ((42, 2000, 250), (1234, 500, 125)):
        r = run(trials=trials, var_trials=var_trials, seed=seed)
        print(f"seed={seed}")
        for k, v in r.items():
            print(f"  {k}: {v:.5f}")


if __name__ == "__main__":
    main()
