#!/usr/bin/env python3
"""exp565 転移I: (1+1)EA on OneMax, mutation rate p=c/n.

Transfer bet: motif I (flat optimum) quantitative form from exp489
(newsvendor): the 5% flat interval's log hi/lo tilt 1.42 does NOT
carry over (predicted ~1.06); optimum c* sits at 1.1, not 1.0, at
finite n; halving c hurts more than doubling it.

State reduction: only d = #zeros matters. Offspring flips
X~Bin(d,p) zeros and Y~Bin(n-d,p) ones; accepted iff X>=Y (neutral)
or X>Y (strict) -- both give the same d-chain, since neutral moves
keep d. Exact expected runtime by DP over d; Monte Carlo by
level-waiting-time jumps; independent bitstring simulation for the
neutral/strict robustness check. Alternative mechanism: RLS
(flip exactly one bit), exact mean n*E[H_d], d~Bin(n,1/2).
"""
import bisect
import math
import random
import statistics


def binom_pmf_trunc(n, p, tol=1e-15):
    """pmf list truncated where terms fall below tol past the mean."""
    if p == 0:
        return [1.0]
    if p >= 1.0:
        return [0.0] * n + [1.0]
    pmf = [(1.0 - p) ** n]
    k = 0
    while True:
        nxt = pmf[-1] * (n - k) / (k + 1) * p / (1.0 - p)
        pmf.append(nxt)
        k += 1
        if k > n * p + 2 and nxt < tol:
            break
        if k >= n:
            break
    return pmf


def net_probs(n, d, p):
    """P(net improvement = k) for k>=1, and P(stay)."""
    px = binom_pmf_trunc(d, p)
    py = binom_pmf_trunc(n - d, p)
    pk = {}
    for x, vx in enumerate(px):
        if vx < 1e-17:
            continue
        for y, vy in enumerate(py):
            if x > y:
                pk[x - y] = pk.get(x - y, 0.0) + vx * vy
    p_move = sum(pk.values())
    return pk, 1.0 - p_move


def exact_mean(n, c):
    """E[T] from random init d~Bin(n,1/2), exact DP over d."""
    p = c / n
    E = [0.0] * (n + 1)
    for d in range(1, n + 1):
        pk, p_stay = net_probs(n, d, p)
        E[d] = (1.0 + sum(pr * E[d - k] for k, pr in pk.items())) / (1.0 - p_stay)
    # full init pmf via recurrence without truncation
    pmf = [0.5 ** n]
    for k in range(n):
        pmf.append(pmf[-1] * (n - k) / (k + 1))
    return sum(pmf[d] * E[d] for d in range(n + 1)), E


def mc_level_jump(n, c, trials, seed):
    """Exact-distribution MC: geometric wait per level, then jump."""
    p = c / n
    rng = random.Random(seed)
    trans = []
    for d in range(n + 1):
        if d == 0:
            trans.append(None)
            continue
        pk, p_stay = net_probs(n, d, p)
        ks = sorted(pk)
        cum = []
        s = 0.0
        for k in ks:
            s += pk[k]
            cum.append(s)
        trans.append((p_stay, ks, cum, s))
    out = []
    for _ in range(trials):
        d = rng.binomialvariate(n, 0.5)
        t = 0
        while d > 0:
            p_stay, ks, cum, s = trans[d]
            if p_stay > 0:
                t += int(math.log(1.0 - rng.random()) / math.log(p_stay)) + 1
            else:
                t += 1
            u = rng.random() * s
            d -= ks[bisect.bisect_left(cum, u)]
        out.append(t)
    return out


def rls_exact_mean(n):
    H = [0.0] * (n + 1)
    for d in range(1, n + 1):
        H[d] = H[d - 1] + 1.0 / d
    pmf = [0.5 ** n]
    for k in range(n):
        pmf.append(pmf[-1] * (n - k) / (k + 1))
    return sum(pmf[d] * n * H[d] for d in range(n + 1))


def bitstring_run(n, c, strict, rng):
    """Independent implementation on an actual bitstring."""
    p = c / n
    bits = [rng.random() < 0.5 for _ in range(n)]
    fit = sum(bits)
    log1mp = math.log(1.0 - p)
    t = 0
    while fit < n:
        t += 1
        pos = -1
        flips = []
        while True:
            pos += 1 + int(math.log(1.0 - rng.random()) / log1mp)
            if pos >= n:
                break
            flips.append(pos)
        delta = sum(-1 if bits[i] else 1 for i in flips)
        if delta > 0 or (delta == 0 and not strict):
            for i in flips:
                bits[i] = not bits[i]
            fit += delta
    return t


def flat_interval(cs, vals, frac):
    """c-range where val <= (1+frac)*min, linear interp on log c."""
    vmin = min(vals)
    thr = (1.0 + frac) * vmin
    imin = vals.index(vmin)
    lo = cs[0]
    for i in range(imin, 0, -1):
        if vals[i - 1] > thr:
            w = (thr - vals[i]) / (vals[i - 1] - vals[i])
            lo = math.exp(math.log(cs[i]) + w * (math.log(cs[i - 1]) - math.log(cs[i])))
            break
    hi = cs[-1]
    for i in range(imin, len(cs) - 1):
        if vals[i + 1] > thr:
            w = (thr - vals[i]) / (vals[i + 1] - vals[i])
            hi = math.exp(math.log(cs[i]) + w * (math.log(cs[i + 1]) - math.log(cs[i])))
            break
    return lo, hi, cs[imin]


def main():
    n = 200
    cs = [0.25, 0.5, 0.75, 1.0, 1.1, 1.25, 1.5, 2.0, 4.0]
    exact = {}
    for c in cs:
        m, _ = exact_mean(n, c)
        exact[c] = m
        print(f"c={c}: exact E[T]={m:.2f}", flush=True)
    cbest = min(cs, key=lambda c: exact[c])
    print(f"grid optimum c={cbest} E[T]={exact[cbest]:.2f} "
          f"c=1 penalty={exact[1.0]/exact[cbest]-1:.4f}")
    print(f"halving ratio T(0.5)/T({cbest})={exact[0.5]/exact[cbest]:.4f} "
          f"doubling ratio T(2)/T({cbest})={exact[2.0]/exact[cbest]:.4f} "
          f"ratio-of-ratios={(exact[0.5]/exact[2.0]):.4f}")
    for frac in (0.01, 0.05):
        lo, hi, cmid = flat_interval(cs, [exact[c] for c in cs], frac)
        print(f"{frac:.0%} flat interval [{lo:.3f},{hi:.3f}] grid-min c={cmid} "
              f"log hi/lo widths {math.log(hi/cmid):.3f}/{math.log(cmid/lo):.3f} "
              f"ratio={math.log(hi/cmid)/math.log(cmid/lo):.3f}")
    rls = rls_exact_mean(n)
    print(f"RLS exact E[T]={rls:.2f} EAmin/RLS={exact[cbest]/rls:.4f}")
    for c in cs:
        ts = mc_level_jump(n, c, 8000, seed=56500 + int(c * 100))
        mean = statistics.fmean(ts)
        se = statistics.pstdev(ts) / math.sqrt(len(ts))
        med = statistics.median(ts)
        print(f"MC c={c}: mean={mean:.1f} SE={se:.1f} median={med} "
              f"median/mean={med/mean:.4f} exact={exact[c]:.1f} "
              f"z={(mean-exact[c])/se:+.2f}", flush=True)
    # robustness: neutral vs strict on actual bitstrings, n=100
    for strict in (False, True):
        rng = random.Random(56599 if strict else 56598)
        ts = [bitstring_run(100, 1.0, strict, rng) for _ in range(2000)]
        mean = statistics.fmean(ts)
        se = statistics.pstdev(ts) / math.sqrt(len(ts))
        print(f"bitstring n=100 c=1 {'strict' if strict else 'neutral'}: "
              f"mean={mean:.1f} SE={se:.1f} median={statistics.median(ts)}",
              flush=True)
    m100, _ = exact_mean(100, 1.0)
    print(f"exact E[T] n=100 c=1: {m100:.2f}")


if __name__ == "__main__":
    main()
