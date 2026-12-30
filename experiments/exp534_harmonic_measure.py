#!/usr/bin/env python3
"""exp534: harmonic measure concentration on a frozen DLA cluster.

Grow DLA / Eden clusters to M=3000, freeze them, enumerate perimeter
sites P, then launch W walkers and record the first-contact empty
site (where a p=1 particle would stick). Report participation ratio
Neff = 1/sum(p_i^2) with the finite-W unbiased estimator
sum c_i(c_i-1)/(W(W-1)) for sum(p_i^2), entropy effective number
exp(H) (plug-in, biased down), top-1% share and max p_i (both
selection-biased up at finite W), and never-hit perimeter fraction.
Uniform-perimeter (Eden-like) growth would give Neff/P ~ 1.
"""
import math
import random
import statistics
from collections import Counter

DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]


def perimeter(occ):
    per = set()
    for x, y in occ:
        for dx, dy in DIRS:
            nb = (x + dx, y + dy)
            if nb not in occ:
                per.add(nb)
    return per


def participation(counts, w):
    """Unbiased Neff from contact counts; uniform over n sites -> ~n."""
    s2 = sum(c * (c - 1) for c in counts) / (w * (w - 1))
    return 1.0 / s2 if s2 > 0 else float(w)


def grow_dla(m_target, seed):
    rng = random.Random(seed)
    occ = {(0, 0)}
    rmax = 0.0
    while len(occ) < m_target:
        x, y, rl = _start(rng, rmax)
        kill = rl * 3 + 20
        while True:
            if (x + 1, y) in occ or (x - 1, y) in occ or (x, y + 1) in occ or (x, y - 1) in occ:
                break
            x, y, rl, kill = _step(rng, occ, x, y, rmax, rl, kill)
        occ.add((x, y))
        rmax = max(rmax, math.hypot(x, y))
    return occ, rmax


def grow_eden(m_target, seed):
    rng = random.Random(seed)
    occ = {(0, 0)}
    per = {(1, 0), (-1, 0), (0, 1), (0, -1)}
    per_list = list(per)
    rmax = 0.0
    while len(occ) < m_target:
        i = rng.randrange(len(per_list))
        x, y = per_list[i]
        per_list[i] = per_list[-1]
        per_list.pop()
        per.discard((x, y))
        occ.add((x, y))
        rmax = max(rmax, math.hypot(x, y))
        for dx, dy in DIRS:
            nb = (x + dx, y + dy)
            if nb not in occ and nb not in per:
                per.add(nb)
                per_list.append(nb)
    return occ, rmax


def _start(rng, rmax):
    rl = rmax + 4.0
    a = rng.uniform(0, 2 * math.pi)
    return int(round(rl * math.cos(a))), int(round(rl * math.sin(a))), rl


def _step(rng, occ, x, y, rmax, rl, kill):
    r = math.hypot(x, y)
    if r > kill:
        x, y, rl = _start(rng, rmax)
        return x, y, rl, rl * 3 + 20
    if r > rmax + 8:
        jump = int(r - rmax - 4)
        if jump > 1:
            a = rng.uniform(0, 2 * math.pi)
            return x + int(round(jump * math.cos(a))), y + int(round(jump * math.sin(a))), rl, kill
    dx, dy = DIRS[rng.randrange(4)]
    x += dx
    y += dy
    if (x, y) in occ:
        x -= dx
        y -= dy
    return x, y, rl, kill


def harmonic(occ, rmax, w, seed):
    rng = random.Random(seed)
    counts = Counter()
    land_r = []
    for _ in range(w):
        x, y, rl = _start(rng, rmax)
        kill = rl * 3 + 20
        while True:
            if (x + 1, y) in occ or (x - 1, y) in occ or (x, y + 1) in occ or (x, y - 1) in occ:
                break
            x, y, rl, kill = _step(rng, occ, x, y, rmax, rl, kill)
        counts[(x, y)] += 1
        land_r.append(math.hypot(x, y) / rmax)
    per = perimeter(occ)
    p_count = len(per)
    cs = sorted(counts.values(), reverse=True)
    neff = participation(cs, w)
    entropy = -sum((c / w) * math.log(c / w) for c in cs)
    k_top = max(1, int(0.01 * p_count))
    return {
        "P": p_count,
        "P_over_M": p_count / len(occ),
        "neff": neff,
        "neff_over_P": neff / p_count,
        "expH_over_P": math.exp(entropy) / p_count,
        "top1pct_share": sum(cs[:k_top]) / w,
        "max_p": cs[0] / w,
        "never_hit_frac": 1 - len(counts) / p_count,
        "land_median_ratio": statistics.median(land_r),
    }


def _report(name, rows):
    def ms(key):
        vals = [r[key] for r in rows]
        se = statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return f"{statistics.mean(vals):.4f}(SE{se:.4f})"
    print(f"{name}: P={ms('P')} P/M={ms('P_over_M')} Neff={ms('neff')} "
          f"Neff/P={ms('neff_over_P')} expH/P={ms('expH_over_P')} "
          f"top1%={ms('top1pct_share')} max_p={ms('max_p')} "
          f"never_hit={ms('never_hit_frac')} land_med={ms('land_median_ratio')}")
    for r in rows:
        print(f"  seed P={r['P']} Neff={r['neff']:.1f} Neff/P={r['neff_over_P']:.4f} "
              f"top1%={r['top1pct_share']:.3f} max_p={r['max_p']:.4f}")


def main():
    dla_rows = []
    for i in range(3):
        occ, rmax = grow_dla(3000, seed=5340 + i)
        dla_rows.append(harmonic(occ, rmax, w=8000, seed=5350 + i))
    _report("DLA frozen M3000 W8000 x3", dla_rows)
    eden_rows = []
    for i in range(3):
        occ, rmax = grow_eden(3000, seed=5340 + i)
        eden_rows.append(harmonic(occ, rmax, w=8000, seed=5350 + i))
    _report("Eden frozen M3000 W8000 x3", eden_rows)


if __name__ == "__main__":
    main()
