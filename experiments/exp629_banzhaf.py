#!/usr/bin/env python3
"""exp629: voting power (Banzhaf) vs weight share.

Exact subset-sum DP for swing counts; Shapley-Shubik via (count,sum) DP.
Random-weight games: n=20, integer weights uniform 1..20, quota=ceil(T/2).
"""
import math
import random
import statistics


def swing_counts(weights, quota):
    """Exact swing count per player via subset-sum DP excluding each player."""
    n = len(weights)
    total = sum(weights)
    # full DP: counts of subsets by sum
    full = [0] * (total + 1)
    full[0] = 1
    for w in weights:
        for s in range(total - w, -1, -1):
            full[s + w] += full[s]
    swings = []
    for w in weights:
        # remove player w from full DP (subset-sum removal)
        excl = full[:]
        for s in range(total + 1):
            if s >= w:
                excl[s] -= excl[s - w]
        # swing: others sum s with s < quota <= s + w
        lo = max(0, quota - w)
        swings.append(sum(excl[lo:quota]))
    return swings


def banzhaf(weights, quota):
    sw = swing_counts(weights, quota)
    n = len(weights)
    absolute = [s / 2 ** (n - 1) for s in sw]
    tot = sum(sw)
    normalized = [s / tot if tot else 0.0 for s in sw]
    return absolute, normalized


def shapley(weights, quota):
    """Exact Shapley-Shubik via DP over (subset size, sum) excluding player."""
    n = len(weights)
    total = sum(weights)
    # dp[k][s] for all players
    dp = [[0] * (total + 1) for _ in range(n + 1)]
    dp[0][0] = 1
    for w in weights:
        for k in range(n - 1, -1, -1):
            for s in range(total - w, -1, -1):
                dp[k + 1][s + w] += dp[k][s]
    fact = [math.factorial(i) for i in range(n + 1)]
    out = []
    for w in weights:
        # remove player: excl[k][s] = dp[k][s] - excl[k-1][s-w]
        excl = [[0] * (total + 1) for _ in range(n + 1)]
        for k in range(n + 1):
            for s in range(total + 1):
                v = dp[k][s]
                if k > 0 and s >= w:
                    v -= excl[k - 1][s - w]
                excl[k][s] = v
        val = 0.0
        lo = max(0, quota - w)
        for k in range(n):
            cnt = sum(excl[k][lo:quota])
            val += cnt * fact[k] * fact[n - 1 - k] / fact[n]
        out.append(val)
    return out


def random_games(reps=2000, n=20, seed=629):
    rng = random.Random(seed)
    ratios, top_ratios, bottom_ratios, dummy_frac = [], [], [], []
    max_power, max_weight_share = [], []
    for _ in range(reps):
        w = [rng.randint(1, 20) for _ in range(n)]
        total = sum(w)
        quota = (total + 1) // 2
        _, norm = banzhaf(w, quota)
        r = [norm[i] / (w[i] / total) for i in range(n)]
        ratios.extend(r)
        top = max(range(n), key=lambda i: w[i])
        bottom = min(range(n), key=lambda i: w[i])
        top_ratios.append(r[top])
        bottom_ratios.append(r[bottom])
        dummy_frac.append(sum(1 for x in norm if x == 0) / n)
        max_power.append(max(norm))
        max_weight_share.append(max(w) / total)
    ratios_sorted = sorted(ratios)
    return {
        "ratio_mean": statistics.fmean(ratios),
        "ratio_median": statistics.median(ratios),
        "ratio_p10": ratios_sorted[len(ratios) // 10],
        "ratio_p90": ratios_sorted[9 * len(ratios) // 10],
        "top_ratio_mean": statistics.fmean(top_ratios),
        "bottom_ratio_mean": statistics.fmean(bottom_ratios),
        "dummy_frac_mean": statistics.fmean(dummy_frac),
        "max_power_mean": statistics.fmean(max_power),
        "max_weight_share_mean": statistics.fmean(max_weight_share),
    }


def main():
    for weights, quota, label in [
        ([49, 49, 2], 51, "49/49/2 q51"),
        ([60, 30, 10], 51, "60/30/10 q51"),
        ([40] + [1] * 60, 51, "40+60x1 q51"),
        ([40] + [1] * 60, 67, "40+60x1 q67"),
        ([30] + [1] * 70, 51, "30+70x1 q51"),
    ]:
        absolute, norm = banzhaf(weights, quota)
        total = sum(weights)
        print(f"{label}: norm_large={norm[0]:.6f} abs_large={absolute[0]:.6g} "
              f"norm_second={norm[1]:.6g} abs_second={absolute[1]:.6g} "
              f"weight_share_large={weights[0]/total:.3f}")
        if len(weights) == 3:
            print(f"  norm_all={[round(x,6) for x in norm]}")
    ss = shapley([40] + [1] * 60, 51)
    print(f"shapley 40+60x1 q51: large={ss[0]:.6f} small={ss[1]:.6f} sum={sum(ss):.6f}")
    # equal voters n=101: absolute = C(100,50)/2^100 (DP with unit weights)
    absolute, norm = banzhaf([1] * 101, 51)
    print(f"equal101: abs={absolute[0]:.6f} norm={norm[0]:.6f} "
          f"binom_check={math.comb(100,50)/2**100:.6f}")
    rg = random_games()
    for k, v in rg.items():
        print(f"random {k}={v:.4f}")


if __name__ == "__main__":
    main()
