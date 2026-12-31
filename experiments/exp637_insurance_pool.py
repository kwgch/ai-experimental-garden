#!/usr/bin/env python3
"""exp637 transfer H x C: insurance pool death spiral.

Risk p in [0,1], willingness to pay p + r, pooled premium
(1+lam) * E[p | enrolled]. Enroll iff p + r >= premium.
Question: does the H motif (self-reinforcing amplification,
exp631 bus bunching eigenvalue > 1) transfer, i.e. is the
threshold map slope > 1, or is it (1+lam)/2 = 0.55 (decay),
with a C cliff at r = lam?
Alternative mechanism: risk-rated premium (1+lam) p.
Robustness: bimodal risk distribution.
"""
import random
import statistics


def sample_ps(rng, n, dist="uniform"):
    if dist == "uniform":
        return [rng.random() for _ in range(n)]
    if dist == "bimodal":
        return [rng.uniform(0.0, 0.2) if rng.random() < 0.5
                else rng.uniform(0.8, 1.0) for _ in range(n)]
    raise ValueError(dist)


def iterate_pool(ps, r, lam=0.1, subsidy=0.0, start="full",
                 max_rounds=500):
    """Iterate pooled premium from a starting enrolled set.

    Returns dict with final share/premium/enrolled stats and the
    threshold trajectory. Collapse = empty enrolled set.
    """
    ps_sorted = sorted(ps)
    n = len(ps_sorted)
    if start == "full":
        enrolled = ps_sorted[:]
    elif start == "high":
        enrolled = [p for p in ps_sorted if p >= 0.8]
    else:
        raise ValueError(start)
    thresholds = []
    premium = None
    for _ in range(max_rounds):
        if not enrolled:
            break
        premium = (1.0 + lam) * statistics.fmean(enrolled) - subsidy
        t = premium - r
        thresholds.append(t)
        new = [p for p in ps_sorted if p >= t]
        if len(new) == len(enrolled) and new == enrolled:
            enrolled = new
            break
        enrolled = new
    share = len(enrolled) / n
    return {
        "share": share,
        "premium": premium if enrolled else None,
        "enrolled_mean_p": statistics.fmean(enrolled) if enrolled else None,
        "enrolled_median_p": (statistics.median(enrolled)
                              if enrolled else None),
        "thresholds": thresholds,
        "rounds": len(thresholds),
    }


def condition(r, dist="uniform", lam=0.1, n=20000, reps=40, seed0=6370):
    shares, premiums, means, medians = [], [], [], []
    for rep in range(reps):
        rng = random.Random(seed0 + rep)
        ps = sample_ps(rng, n, dist)
        res = iterate_pool(ps, r, lam=lam)
        shares.append(res["share"])
        if res["premium"] is not None:
            premiums.append(res["premium"])
            means.append(res["enrolled_mean_p"])
            medians.append(res["enrolled_median_p"])
    return {
        "r": r, "dist": dist, "lam": lam, "n": n, "reps": reps,
        "share_mean": statistics.fmean(shares),
        "share_median": statistics.median(shares),
        "share_sd": statistics.pstdev(shares),
        "premium_mean": statistics.fmean(premiums) if premiums else None,
        "enrolled_mean_p": statistics.fmean(means) if means else None,
        "enrolled_median_p": statistics.fmean(medians) if medians else None,
    }


def slope_and_steps(r=0.2, lam=0.1):
    """Deterministic quantile grid: threshold map slope + steps."""
    n = 200000
    ps = [(i + 0.5) / n for i in range(n)]
    res = iterate_pool(ps, r, lam=lam)
    th = res["thresholds"]
    t_star = ((1 + lam) / 2 - r) / ((1 - lam) / 2)
    ratios = []
    for a, b in zip(th, th[1:]):
        if abs(a - t_star) > 0.01:
            ratios.append((b - t_star) / (a - t_star))
    steps = next((i + 1 for i, t in enumerate(th)
                  if abs(t - t_star) < 0.01), None)
    return {"t_star": t_star, "slope_mean": statistics.fmean(ratios),
            "steps_to_0.01": steps, "share": res["share"],
            "premium": res["premium"]}


def risk_rated_share(r=0.2, lam=0.1, n=200000):
    ps = [(i + 0.5) / n for i in range(n)]
    return sum(1 for p in ps if p + r >= (1 + lam) * p) / n


def main():
    print("slope/steps r=0.2:", slope_and_steps())
    for r in [0.05, 0.1, 0.2, 0.3, 0.6]:
        print("uniform", condition(r), flush=True)
    print("risk-rated share r=0.2:", risk_rated_share())
    print("bimodal r=0.2:", condition(0.2, dist="bimodal"), flush=True)


if __name__ == "__main__":
    main()
