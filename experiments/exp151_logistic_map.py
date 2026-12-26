"""exp151: logistic map r=4 -- deterministic, yet zero lag-1 correlation,
hollow (arcsine) invariant density, Lyapunov ln2, separation horizon.
Robustness: r=3.9 and tent map mu=2 (uniform invariant).
Alternative mechanism: iid draws from the invariant density would match
marginal/autocorrelation but not conditional next-step geometry.
"""
import math
import random
import statistics
import sys


def logistic(x, r=4.0):
    return r * x * (1.0 - x)


def tent(x):
    return 1.0 - abs(1.0 - 2.0 * x)


def arcsine_cdf(x):
    return (2.0 / math.pi) * math.asin(math.sqrt(x))


def orbit_stats(step, deriv_log, x0, n, burn=1000, restart_every=None, rng=None):
    x = x0
    for _ in range(burn):
        x = step(x)
    xs = []
    lyap_sum = 0.0
    cond_lo = cond_lo_next_half = cond_lo_next_lo = 0
    prev = None
    for i in range(n):
        if restart_every and i and i % restart_every == 0:
            # tent map in float is a binary shift: bits exhaust and x->0
            # in ~53 steps. Restart from uniform (invariant) every block.
            x = rng.random()
        nxt = step(x)
        if x < 0.1:
            cond_lo += 1
            if nxt < 0.5:
                cond_lo_next_half += 1
            if nxt < 0.1:
                cond_lo_next_lo += 1
        d = deriv_log(x)
        if d is not None:
            lyap_sum += d
        xs.append(x)
        prev = x
        x = nxt
    mean = statistics.mean(xs)
    var = statistics.pvariance(xs)
    # lag-1 autocorrelation
    num = sum((xs[i] - mean) * (xs[i + 1] - mean) for i in range(n - 1))
    den = sum((v - mean) ** 2 for v in xs)
    return dict(
        n=n, mean=mean, var=var, median=statistics.median(xs),
        p_lt_01=sum(1 for v in xs if v < 0.1) / n,
        p_center=sum(1 for v in xs if 0.4 < v < 0.6) / n,
        lag1=num / den, lyap=lyap_sum / n,
        cond_next_half=(cond_lo_next_half / cond_lo if cond_lo else float("nan")),
        cond_next_lo=(cond_lo_next_lo / cond_lo if cond_lo else float("nan")),
        cond_n=cond_lo,
    )


def separation(rng, pairs, delta0=1e-8, thresh=0.1, cap=200):
    times = []
    for _ in range(pairs):
        x = rng.random() * 0.98 + 0.01
        y = x + delta0
        t = cap
        for step_i in range(1, cap + 1):
            x = logistic(x)
            y = logistic(y)
            if abs(x - y) > thresh:
                t = step_i
                break
        times.append(t)
    return times


def show(label, s):
    print(f"{label}: n={s['n']} mean={s['mean']:.5f} var={s['var']:.5f} "
          f"median={s['median']:.5f} P(<0.1)={s['p_lt_01']:.5f} "
          f"P(0.4-0.6)={s['p_center']:.5f} lag1={s['lag1']:+.5f} "
          f"lyap={s['lyap']:.5f} P(next<0.5|x<0.1)={s['cond_next_half']:.5f} "
          f"P(next<0.1|x<0.1)={s['cond_next_lo']:.5f} (cond_n={s['cond_n']})",
          flush=True)


def main():
    smoke = "--smoke" in sys.argv
    n_main = 20000 if smoke else 2000000
    n_alt = 10000 if smoke else 500000
    pairs = 500 if smoke else 20000
    rng = random.Random(151001)
    print(f"theory: arcsine P(<0.1)={arcsine_cdf(0.1):.5f} "
          f"P(0.4-0.6)={arcsine_cdf(0.6)-arcsine_cdf(0.4):.5f} "
          f"ln2={math.log(2):.5f} log2(1e7)={math.log2(1e7):.2f}", flush=True)
    show("logistic r=4", orbit_stats(
        lambda x: logistic(x, 4.0),
        lambda x: math.log(abs(4.0 * (1.0 - 2.0 * x))) if x != 0.5 else None,
        rng.random(), n_main))
    show("logistic r=4 altseed", orbit_stats(
        lambda x: logistic(x, 4.0),
        lambda x: math.log(abs(4.0 * (1.0 - 2.0 * x))) if x != 0.5 else None,
        random.Random(777151).random(), n_alt))
    show("logistic r=3.9 (robustness)", orbit_stats(
        lambda x: logistic(x, 3.9),
        lambda x: math.log(abs(3.9 * (1.0 - 2.0 * x))) if x != 0.5 else None,
        rng.random(), n_alt))
    show("tent mu=2 (robustness, restart40)", orbit_stats(
        tent, lambda x: math.log(2.0), rng.random(), n_alt,
        restart_every=40, rng=rng))
    times = separation(rng, pairs)
    print(f"separation delta0=1e-8 thresh=0.1: pairs={pairs} "
          f"median={statistics.median(times):.1f} mean={statistics.mean(times):.2f} "
          f"q10={sorted(times)[len(times)//10]} q90={sorted(times)[9*len(times)//10]} "
          f"max={max(times)} capped={sum(1 for t in times if t >= 200)}", flush=True)


if __name__ == "__main__":
    main()
