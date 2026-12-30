#!/usr/bin/env python3
"""Transfer J x E: random knapsack LP-IP gap is O(1) (boundary item) or sqrt(n) (bulk)?

Motif J quantitative form carried over: exp193 (single max edge O(1) residual
explains the constant shift) and exp316 (collapse when max share > 0.5).
Bet: LP-IP gap mean stays O(1) as n grows 100 -> 1600 (ratio ~1), against
the bulk-fluctuation alternative (ratio ~4). Motif E: 1-swap local rescue
(exp294 rescue-threshold form) cuts the density-greedy gap.

Items w,v iid integers 1..100 (scale 0.01), capacity C = c*n in scaled units
(c=0.1 main, c=0.05 robustness). Exact IP by DP, LP by fractional fill.
Theory centers (script-checked before predictions): threshold density
t = sqrt(1/(6c)) = 1.291 at c=0.1, LP/n = 1/(3t) = 0.2582,
selected fraction 1/(2t) = 0.387.
"""
import math
import statistics

import numpy as np

SCALE = 100.0


def lp_solve(w, v, cap):
    """Fractional knapsack. Returns (value, threshold_density, selected_frac_count)."""
    order = np.argsort(-(v / w))
    total = 0.0
    room = float(cap)
    taken = 0.0
    thr = float(v[order[-1]] / w[order[-1]])
    for i in order:
        if room <= 0:
            break
        if w[i] <= room:
            total += v[i]
            room -= w[i]
            taken += 1.0
            thr = float(v[i] / w[i])
        else:
            frac = room / w[i]
            total += frac * v[i]
            taken += frac
            thr = float(v[i] / w[i])
            room = 0.0
    return total, thr, taken


def ip_dp(w, v, cap):
    """Exact 0/1 knapsack value by DP over integer capacity."""
    dp = np.zeros(cap + 1, dtype=np.int64)
    for wi, vi in zip(w, v):
        cand = dp[:-wi] + vi  # snapshot copy: 0/1, not unbounded
        np.maximum(dp[wi:], cand, out=dp[wi:])
    return int(dp[cap])


def greedy(w, v, cap):
    """Density greedy, skip items that do not fit. Returns (value, chosen mask)."""
    order = np.argsort(-(v / w))
    chosen = np.zeros(len(w), dtype=bool)
    room = cap
    total = 0
    for i in order:
        if w[i] <= room:
            chosen[i] = True
            room -= int(w[i])
            total += int(v[i])
    return total, chosen


def swap_rescue(w, v, cap, chosen):
    """Iterated best 1-for-1 swap + refill. Never worsens the greedy value."""
    chosen = chosen.copy()
    w = np.asarray(w)
    v = np.asarray(v)
    for _ in range(200):
        room = cap - int(w[chosen].sum())
        # refill with any fitting item, best density first
        improved = False
        for i in np.argsort(-(v / w)):
            if not chosen[i] and w[i] <= room:
                chosen[i] = True
                room -= int(w[i])
                improved = True
        sel = np.where(chosen)[0]
        unsel = np.where(~chosen)[0]
        if len(sel) == 0 or len(unsel) == 0:
            break
        # selected sorted by weight; suffix minimum value (cheapest to drop)
        srt = sel[np.argsort(w[sel])]
        sw = w[srt]
        suf_min_v = np.minimum.accumulate(v[srt][::-1])[::-1]
        suf_arg = np.empty(len(srt), dtype=int)
        best_i = len(srt) - 1
        for k in range(len(srt) - 1, -1, -1):
            if v[srt[k]] <= v[srt[best_i]]:
                best_i = k
            suf_arg[k] = best_i
        best_gain = 0
        best_pair = None
        for u in unsel:
            need = int(w[u]) - room
            if need <= 0:
                continue
            k = int(np.searchsorted(sw, need))
            if k >= len(srt):
                continue
            gain = int(v[u]) - int(suf_min_v[k])
            if gain > best_gain:
                best_gain = gain
                best_pair = (u, srt[suf_arg[k]])
        if best_pair is None:
            if not improved:
                break
            continue
        u, s = best_pair
        chosen[u] = True
        chosen[s] = False
    return int(v[chosen].sum()), chosen


def run_config(n, c, instances, seed, with_greedy=False, swap_instances=0):
    rng = np.random.default_rng(seed)
    cap = int(round(c * n * SCALE))
    gaps, lp_per_n, thrs, sel_frac = [], [], [], []
    greedy_gaps, swap_gaps = [], []
    for inst in range(instances):
        w = rng.integers(1, 101, n)
        v = rng.integers(1, 101, n)
        lp, thr, taken = lp_solve(w, v, cap)
        ip = ip_dp(w, v, cap)
        gaps.append((lp - ip) / SCALE)
        lp_per_n.append(lp / SCALE / n)
        thrs.append(thr)
        sel_frac.append(taken / n)
        if with_greedy:
            g, chosen = greedy(w, v, cap)
            greedy_gaps.append((lp - g) / SCALE)
            if inst < swap_instances:
                s, _ = swap_rescue(w, v, cap, chosen)
                swap_gaps.append((lp - s) / SCALE)
    return {
        "n": n, "c": c, "instances": instances,
        "gap_mean": statistics.mean(gaps),
        "gap_median": statistics.median(gaps),
        "gap_se": statistics.stdev(gaps) / math.sqrt(len(gaps)) if len(gaps) > 1 else 0.0,
        "gap_max": max(gaps),
        "lp_per_n": statistics.mean(lp_per_n),
        "thr_mean": statistics.mean(thrs),
        "sel_frac": statistics.mean(sel_frac),
        "greedy_gap_mean": statistics.mean(greedy_gaps) if greedy_gaps else None,
        "swap_gap_mean": statistics.mean(swap_gaps) if swap_gaps else None,
        "swap_instances": len(swap_gaps),
    }


def main():
    for n, inst, seed in [(100, 400, 55301), (400, 200, 55302), (1600, 200, 55303)]:
        r = run_config(n, 0.1, inst, seed, with_greedy=(n == 1600), swap_instances=60)
        print(f"n={r['n']} c=0.10 inst={inst} gap_mean={r['gap_mean']:.4f} "
              f"gap_median={r['gap_median']:.4f} gap_se={r['gap_se']:.4f} "
              f"gap_max={r['gap_max']:.4f} mean/median={r['gap_mean']/r['gap_median']:.3f} "
              f"LP/n={r['lp_per_n']:.4f} thr={r['thr_mean']:.4f} sel={r['sel_frac']:.4f}")
        if r["greedy_gap_mean"] is not None:
            print(f"  greedy_gap_mean={r['greedy_gap_mean']:.4f} "
                  f"swap_gap_mean(first{r['swap_instances']})={r['swap_gap_mean']:.4f}")
    r = run_config(1600, 0.05, 200, 55304)
    print(f"n=1600 c=0.05 inst=200 gap_mean={r['gap_mean']:.4f} "
          f"gap_median={r['gap_median']:.4f} gap_se={r['gap_se']:.4f} "
          f"gap_max={r['gap_max']:.4f} LP/n={r['lp_per_n']:.4f} thr={r['thr_mean']:.4f}")


if __name__ == "__main__":
    main()
