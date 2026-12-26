"""exp150 followup (Uncertainty148): Penney patterns L=8..10, exact.

Mean wait via autocorrelation sum; median wait via automaton DP on
survival probability; race strength at L=8 via Conway leading numbers.
Check whether median/race orders collapse to mean-wait order.
"""
import itertools
import statistics


def mean_wait(pat):
    L = len(pat)
    total = 0
    for j in range(1, L + 1):
        if pat[:j] == pat[L - j:]:
            total += 2 ** j
    return total


def median_wait(pat):
    """Smallest t with P(wait <= t) >= 0.5. State = length of longest
    prefix of pat matched as suffix so far (0..L-1)."""
    L = len(pat)
    # transitions[state][bit] -> next state or L (absorbed)
    trans = []
    for s in range(L):
        row = []
        for b in (0, 1):
            cand = pat[:s] + (b,)
            nxt = 0
            for k in range(min(L, s + 1), 0, -1):
                if cand[len(cand) - k:] == pat[:k]:
                    nxt = k
                    break
            row.append(nxt)
        trans.append(row)
    dist = [0.0] * L
    dist[0] = 1.0
    t = 0
    while True:
        t += 1
        nd = [0.0] * L
        absorbed = 0.0
        for s, p in enumerate(dist):
            if p == 0.0:
                continue
            for b in (0, 1):
                nxt = trans[s][b]
                if nxt == L:
                    absorbed += 0.5 * p
                else:
                    nd[nxt] += 0.5 * p
        dist = nd
        if 1.0 - sum(dist) >= 0.5:
            return t
        if t > 100 * 2 ** L:
            raise RuntimeError("median DP did not converge")


def leading(a, b):
    """Conway leading number a*b: sum over overlaps."""
    L = len(a)
    total = 0
    for j in range(1, L + 1):
        if a[L - j:] == b[:j]:
            total += 2 ** (j - 1)
    return total


def race_win(a, b):
    aa, ab, ba, bb = leading(a, a), leading(a, b), leading(b, a), leading(b, b)
    return (bb - ba) / ((aa - ab) + (bb - ba))


def discordant(xs, ys):
    """Pairs (i,j) with strict order in x opposite strict order in y."""
    n = len(xs)
    disc = strict = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx != 0 and dy != 0:
                strict += 1
                if dx != dy:
                    disc += 1
    return disc, strict


def main():
    for L in (8, 9, 10):
        pats = list(itertools.product((0, 1), repeat=L))
        means = [mean_wait(p) for p in pats]
        medians = [median_wait(p) for p in pats]
        disc, strict = discordant(means, medians)
        ratios = [md / mn for md, mn in zip(medians, means)]
        groups = {}
        for mn, md in zip(means, medians):
            groups.setdefault(mn, []).append(md)
        max_spread = max(max(v) - min(v) for v in groups.values())
        print(f"L={L}: patterns={len(pats)} distinct_means={len(groups)} "
              f"mean_range=[{min(means)},{max(means)}] "
              f"discordant={disc}/{strict} "
              f"median_mean_ratio=[{min(ratios):.4f},{max(ratios):.4f}] "
              f"ratio_mean={statistics.mean(ratios):.4f} "
              f"max_equal_mean_median_spread={max_spread}", flush=True)
        if L == 8:
            strengths = []
            for a in pats:
                s = statistics.mean(race_win(a, b) for b in pats if b != a)
                strengths.append(s)
            # lower mean wait should mean higher strength: discordant if
            # mean order and strength order agree in sign
            disc_r, strict_r = discordant(means, [-s for s in strengths])
            print(f"L=8 race: discordant_vs_mean={disc_r}/{strict_r} "
                  f"strength_range=[{min(strengths):.4f},{max(strengths):.4f}]",
                  flush=True)


if __name__ == "__main__":
    main()
