"""exp228: d-dimensional orthant occupation of independent-coordinate RW.

Follow-up to Uncertainty 224 (d=2: mean 0.244, median 0.115).
Occupation = fraction of steps 1..n with all coordinates > 0.
Mean is 2^-d by symmetry (minus zero-tie corrections). Each coordinate's
sign process has arcsine-type long sojourns; intersecting d of them
should crush the median relative to the mean and give mass at exactly 0
(never all-positive in n steps) for larger d.
Alternative mechanism: iid signs in time -> occupation concentrates,
median/mean ~ 1 (control included).
Robustness: Gaussian increments (no zero ties), start offset +2,
n=1000 vs 20000 scale invariance.
Centre check: step count n, dimension d; mean/median/quantiles/P(=0)
reported separately (distribution is extreme, mean is not typical).
"""
import sys

import numpy as np

DMAX = 8


def orthant_occupations(trials, n, seed, kind="rw", offset=0):
    """Nested: one d=DMAX walk set, occupation for each prefix d."""
    rng = np.random.default_rng(seed)
    occ = {d: np.empty(trials) for d in range(1, DMAX + 1)}
    chunk = 100
    done = 0
    while done < trials:
        m = min(chunk, trials - done)
        if kind == "rw":
            steps = rng.choice(np.array([-1, 1], dtype=np.int32),
                               size=(m, n, DMAX))
            pos = np.cumsum(steps, axis=1) + offset
        else:  # gaussian
            pos = np.cumsum(rng.standard_normal((m, n, DMAX)), axis=1) + offset
        positive = pos > 0
        all_pos = np.ones((m, n), dtype=bool)
        for d in range(DMAX):
            all_pos &= positive[:, :, d]
            occ[d + 1][done:done + m] = all_pos.mean(axis=1)
        done += m
        print(f"  {kind} n={n} offset={offset} {done}/{trials}", flush=True)
    return occ


def summarise(label, occ):
    for d in sorted(occ):
        x = occ[d]
        print(f"{label} d={d} mean={x.mean():.5f} (2^-d={2.0**-d:.5f}) "
              f"median={np.median(x):.5f} q10={np.quantile(x, 0.1):.5f} "
              f"q90={np.quantile(x, 0.9):.5f} sd={x.std(ddof=1):.5f} "
              f"P0={(x == 0).mean():.4f} "
              f"P(<mean/10)={(x < 2.0**-d / 10).mean():.4f} "
              f"median/mean={np.median(x) / x.mean():.4f}", flush=True)


if __name__ == "__main__":
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    if smoke:
        summarise("smoke", orthant_occupations(200, 2000, seed=1))
    else:
        occ = orthant_occupations(3000, 20000, seed=228001)
        summarise("rw n=20000", occ)
        occ2 = orthant_occupations(1500, 20000, seed=228002)
        summarise("rw n=20000 seed2 (d<=4 check)",
                  {d: occ2[d] for d in (2, 3, 4)})
        occ_small = orthant_occupations(3000, 1000, seed=228003)
        summarise("rw n=1000", {d: occ_small[d] for d in (2, 3, 4)})
        occ_g = orthant_occupations(1500, 20000, seed=228004, kind="gauss")
        summarise("gauss n=20000", {d: occ_g[d] for d in (2, 3, 4)})
        occ_off = orthant_occupations(1500, 20000, seed=228005, offset=2)
        summarise("rw offset+2", {d: occ_off[d] for d in (2, 3, 4)})
        # iid-sign control, d=4: occupation ~ Binomial(n, 1/16)/n
        rng = np.random.default_rng(228006)
        ctrl = rng.binomial(20000, 1 / 16, size=20000) / 20000
        print(f"iid-sign control d=4 mean={ctrl.mean():.5f} "
              f"median={np.median(ctrl):.5f} "
              f"median/mean={np.median(ctrl) / ctrl.mean():.4f} "
              f"sd={ctrl.std(ddof=1):.5f}", flush=True)
