#!/usr/bin/env python3
"""Random walk in random environment (exp721, transfer K x D).

Environment: at each site p = a with prob q, else p = 1-a (a=0.7).
rho=(1-p)/p.  E log rho = (1-2q) log(a/(1-a)); E rho = 1 at q=0.7.
Three regimes: q=0.5 recurrent Sinai ((log t)^2), q=0.6 zero-speed
sub-ballistic t^kappa with E rho^kappa=1 (kappa=0.4785), q=0.8 ballistic
v=(1-E rho)/(1+E rho)=0.105.  Alternative mechanism: homogeneous
pbar=0.3+0.4q.  Robustness: a=0.8, q=0.6 (kappa=0.292).

Quenched environment is generated deterministically from (walker, site)
by a splitmix64 hash, so revisiting a site sees the same p.
"""
import argparse
import json
import math

import numpy as np

MASK = (1 << 64) - 1


def env_u(seeds, pos):
    """Deterministic uniform in [0,1) per (walker seed, site)."""
    z = (seeds + pos.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) & np.uint64(MASK)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def kappa(q, a=0.7):
    r1, r2 = (1 - a) / a, a / (1 - a)
    lo, hi = 1e-12, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if q * r1 ** mid + (1 - q) * r2 ** mid < 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def speed(q, a=0.7):
    er = q * (1 - a) / a + (1 - q) * a / (1 - a)
    return (1 - er) / (1 + er) if er < 1 else 0.0


def stats(x):
    return {
        "mean": float(np.mean(x)),
        "se_mean": float(np.std(x) / math.sqrt(len(x))),
        "median": float(np.median(x)),
        "q10": float(np.quantile(x, 0.1)),
        "q90": float(np.quantile(x, 0.9)),
        "p_neg": float(np.mean(x < 0)),
        "median_abs": float(np.median(np.abs(x))),
        "mean_abs": float(np.mean(np.abs(x))),
    }


def run(walkers, steps, checkpoints, seed, q=None, a=0.7, pbar=None):
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 1 << 63, size=walkers, dtype=np.uint64)
    pos = np.zeros(walkers, dtype=np.int64)
    out = {}
    cps = sorted(checkpoints)
    for t in range(1, steps + 1):
        if pbar is not None:
            p = pbar
        else:
            p = np.where(env_u(seeds, pos) < q, a, 1 - a)
        pos += np.where(rng.random(walkers) < p, 1, -1)
        if t in cps:
            out[t] = stats(pos)
            print(f"  t={t} mean={out[t]['mean']:.2f} median={out[t]['median']:.1f} "
                  f"median_abs={out[t]['median_abs']:.1f} p_neg={out[t]['p_neg']:.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--walkers", type=int, default=6000)
    ap.add_argument("--steps", type=int, default=30000)
    args = ap.parse_args()
    cps = [c for c in (300, 3000, 30000) if c <= args.steps]
    configs = [
        ("q0.5_a0.7", dict(q=0.5, a=0.7, seed=72101)),
        ("q0.6_a0.7", dict(q=0.6, a=0.7, seed=72102)),
        ("q0.8_a0.7", dict(q=0.8, a=0.7, seed=72103)),
        ("uniform_p0.54", dict(pbar=0.54, seed=72104)),
        ("q0.6_a0.8", dict(q=0.6, a=0.8, seed=72105)),
    ]
    result = {}
    for name, kw in configs:
        print(name, kw, flush=True)
        result[name] = {str(t): s for t, s in run(args.walkers, args.steps, cps, **kw).items()}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
