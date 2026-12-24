#!/usr/bin/env python3
"""Experiment 032 (follow-up to 028 / Uncertainty 37): Renyi parking
with car length U[1-w, 1+w], w swept. Coverage was 0.747 at w=0 and
0.847 at w=0.5 (exp028). Does coverage keep rising toward 1 as the
minimum length shrinks, or does waste from large cars cap it?
Event-driven gap choice as in exp028, generalized rate/draw.
"""
import math
import random
import statistics


def gap_rate(g, lo, hi):
    """Rate (up to scale) of a successful placement into gap g,
    lengths U[lo, hi] with mean 1."""
    if g <= lo:
        return 0.0
    if g >= hi:
        return (hi - lo) * (g - 1.0)
    return (g - lo) ** 2 / 2.0


def draw_length(g, lo, hi, rng):
    b = min(hi, g)
    denom = (g - lo) ** 2 - (g - b) ** 2
    return g - math.sqrt((g - lo) ** 2 - rng.random() * denom)


class BIT:
    def __init__(self, capacity):
        self.n = capacity
        self.tree = [0.0] * (capacity + 1)

    def add(self, idx, delta):
        i = idx + 1
        while i <= self.n:
            self.tree[i] += delta
            i += i & -i

    def find(self, target):
        idx, bit = 0, 1
        while bit << 1 <= self.n:
            bit <<= 1
        while bit:
            nxt = idx + bit
            if nxt <= self.n and self.tree[nxt] <= target:
                target -= self.tree[nxt]
                idx = nxt
            bit >>= 1
        return idx


def simulate(L, w, rng):
    lo, hi = 1.0 - w, 1.0 + w
    gaps = [float(L)]
    bit = BIT(65536)
    total = gap_rate(L, lo, hi)
    bit.add(0, total)
    cars, covered, length_sum = 0, 0.0, 0.0
    while total > 1e-9:
        idx = min(bit.find(rng.random() * total), len(gaps) - 1)
        while idx > 0 and gap_rate(gaps[idx], lo, hi) <= 0.0:
            idx -= 1
        g = gaps[idx]
        if g <= lo:
            break
        length = draw_length(g, lo, hi, rng)
        u = rng.random() * (g - length)
        left, right = u, g - length - u
        total += gap_rate(left, lo, hi) + gap_rate(right, lo, hi) \
            - gap_rate(g, lo, hi)
        bit.add(idx, gap_rate(left, lo, hi) - gap_rate(g, lo, hi))
        gaps[idx] = left
        gaps.append(right)
        bit.add(len(gaps) - 1, gap_rate(right, lo, hi))
        cars += 1
        covered += length
        length_sum += length
    return {"cars": cars, "coverage": covered / L,
            "mean_length": length_sum / cars if cars else 0.0,
            "max_gap": max(gaps)}


def run(L=1000, trials=120, seed=42):
    rng = random.Random(seed)
    res = {}
    for w in (0.25, 0.5, 0.75, 0.9):
        cov, lens, cars = [], [], []
        for _ in range(trials):
            r = simulate(L, w, rng)
            cov.append(r["coverage"])
            lens.append(r["mean_length"])
            cars.append(r["cars"])
        res[f"w{w}_coverage"] = statistics.mean(cov)
        res[f"w{w}_coverage_se"] = statistics.pstdev(cov) / math.sqrt(trials)
        res[f"w{w}_mean_length"] = statistics.mean(lens)
        res[f"w{w}_cars"] = statistics.mean(cars)
    # Robustness: L=200 at w=0.75.
    cov200 = [simulate(200, 0.75, rng)["coverage"] for _ in range(200)]
    res["w0.75_L200_coverage"] = statistics.mean(cov200)
    res["w0.75_L200_minus_L1000"] = res["w0.75_L200_coverage"] \
        - res["w0.75_coverage"]
    return res


def main():
    for seed, trials in ((42, 120), (1234, 60)):
        r = run(trials=trials, seed=seed)
        print(f"seed={seed} trials={trials}")
        for k, v in r.items():
            print(f"  {k}: {v:.5f}")


if __name__ == "__main__":
    main()
