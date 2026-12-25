#!/usr/bin/env python3
"""Uniform random Dyck paths: height, area, argmax, first return.

Generator: cycle lemma in its correct form. Shuffle n+1 up-steps and
n down-steps (total sum +1, so the minimum prefix is unique), rotate
at the minimum, drop the first (up) step. Each Dyck path of semilength
n then has exactly 2n+1 preimages. (Rotating equal numbers of up/down
steps would bias periodic paths such as UDUD... .)

Robustness generator: sequential sampling with log-DP completion counts.
"""
import math
import random
import statistics


def dyck_cycle(rng, n):
    steps = [1] * (n + 1) + [-1] * n
    rng.shuffle(steps)
    s = 0
    best = 0
    best_pos = 0
    for i, st in enumerate(steps):
        s += st
        if s <= best:  # last minimum position (first-minimum breaks UDU-type ties)
            best = s
            best_pos = i + 1
    rot = steps[best_pos:] + steps[:best_pos]
    assert rot[0] == 1
    return rot[1:]


def log_ways(n):
    """log ways[h][u]: completions from height h with u up-steps left
    (downs left = u + h), staying >= 0 and ending at 0."""
    max_h = 2 * n + 2
    neg = float("-inf")
    # ways[h][0] = 1 if h>=0 (only downs remain, forced)
    ways = [[0.0] * (n + 1) for _ in range(max_h)]
    for u in range(1, n + 1):
        for h in range(max_h - 1):
            # up to h+1 with u-1 ups, or down to h-1 with u ups (if h>0)
            a = ways[h + 1][u - 1]
            if h == 0:
                ways[h][u] = a
            else:
                b = ways[h - 1][u]
                m = max(a, b)
                ways[h][u] = m + math.log(math.exp(a - m) + math.exp(b - m))
    return ways


def dyck_dp(rng, n, ways):
    steps = []
    h = 0
    u = n
    while u > 0 or h > 0:
        if u == 0:
            steps.append(-1)
            h -= 1
        elif h == 0:
            steps.append(1)
            h += 1
            u -= 1
        else:
            log_up = ways[h + 1][u - 1]
            log_down = ways[h - 1][u]
            p_up = 1.0 / (1.0 + math.exp(log_down - log_up))
            if rng.random() < p_up:
                steps.append(1)
                h += 1
                u -= 1
            else:
                steps.append(-1)
                h -= 1
    return steps


def stats_of(steps):
    h = 0
    height = 0
    area = 0
    argmax = 0
    first_return = None
    for t, st in enumerate(steps, start=1):
        h += st
        assert h >= 0
        area += h
        if h > height:
            height = h
            argmax = t
        if h == 0 and first_return is None:
            first_return = t // 2
    assert h == 0
    return height, area, argmax, first_return


def run(gen, n, trials, seed):
    rng = random.Random(seed)
    heights, areas, argmaxes, firsts = [], [], [], []
    for _ in range(trials):
        height, area, argmax, first = stats_of(gen(rng, n))
        heights.append(height)
        areas.append(area)
        argmaxes.append(argmax / (2 * n))
        firsts.append(first)
    def mean_se(xs):
        m = statistics.fmean(xs)
        return m, statistics.pstdev(xs) / math.sqrt(len(xs))
    hm, hse = mean_se(heights)
    am, ase = mean_se(areas)
    print("n=%d trials=%d seed=%d" % (n, trials, seed))
    print("  height mean=%.3f SE=%.3f coeff=%.4f" % (hm, hse, hm / math.sqrt(n)))
    print("  area mean=%.1f SE=%.1f coeff=%.4f" % (am, ase, am / n ** 1.5))
    print("  argmax frac mean=%.4f sd=%.4f middle-third=%.4f"
          % (statistics.fmean(argmaxes), statistics.pstdev(argmaxes),
             sum(1 for x in argmaxes if 1 / 3 <= x <= 2 / 3) / trials))
    edge = max(1, round(0.01 * n))
    print("  first K: P(K=1)=%.4f P(K<=%d or K>=%d)=%.4f median=%s P(0.1n<K<0.9n)=%.4f"
          % (sum(1 for k in firsts if k == 1) / trials, edge, n - edge + 1,
             sum(1 for k in firsts if k <= edge or k >= n - edge + 1) / trials,
             statistics.median(firsts),
             sum(1 for k in firsts if 0.1 * n < k < 0.9 * n) / trials))
    return hm


def main():
    h100 = run(dyck_cycle, 100, 4000, 113001)
    h400 = run(dyck_cycle, 400, 4000, 113002)
    h1600 = run(dyck_cycle, 1600, 4000, 113003)
    run(dyck_cycle, 1600, 2000, 113004)
    print("height ratio 1600/100=%.4f 400/100=%.4f" % (h1600 / h100, h400 / h100))
    ways = log_ways(400)
    h400dp = run(lambda rng, n: dyck_dp(rng, n, ways), 400, 4000, 113005)
    print("DP/cycle height ratio n=400: %.4f" % (h400dp / h400))


if __name__ == "__main__":
    main()
