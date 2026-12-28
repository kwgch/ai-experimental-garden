#!/usr/bin/env python3
"""exp396: is capped Poisson the whole occupancy distribution, or only
the full-group rate?  (Uncertainty396, follow-up to exp394.)

exp394: random-overflow group probing has full-group rate matching
capped Poisson occupancy min(Pois(lam), b), E[min] = a*b, within
0.006 at every load.  Mean-field derivation: with x_k the fraction of
groups at occupancy k and f = x_b, arrivals per unit load a are
b per group; a home arrival at a full group overflows to a uniform
non-full group, so for k < b,
    dx_k/da = b/(1-f) * (x_{k-1} - x_k),   dx_b/da = b/(1-f) * x_{b-1}.
The time change tau = int b/(1-f) da makes x_k = Pois(tau) for k < b
and x_b = P(Pois(tau) >= b): capped Poisson is the exact mean-field
limit of the whole distribution, not just of f.  This experiment
tests the distribution shape (TV distance, variance, P(occ=b-1))
for random overflow, and how triangular / linear overflow (exp394's
locality) deform the shape.  Alternative mechanism: the f match is a
one-number coincidence and the shape deviates systematically
(TV >> multinomial noise ~0.011 at ngroups=8192).

Centre check (script-verified before recording predictions):
a0.9 b16 lam=15.973 var=4.981 P(15)=0.0994 E[TV noise]=0.0108;
a0.7 var=9.303; b4 var=0.644; b32 var=13.591.  Pilot m=32768:
random TV 0.015/0.026, triangular 0.033, linear 0.053 at a0.9.
Centre check: m, a, b, reps explicit; occupancy mean is fixed by
conservation (a*b) so shape statistics are variance / TV / bin
probabilities, reported with rep_sd.
"""
import math
import os
import random
import sys
from statistics import mean, pstdev

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp394_group_full_rate import build, capped_poisson_f

SCALE = float(os.environ.get("SCALE", "1"))


def capped_dist(a, b):
    """(lam, dist[0..b], mean, var) for min(Pois(lam), b), mean = a*b."""
    lam, f = capped_poisson_f(a, b)
    p = math.exp(-lam)
    dist = [p]
    for k in range(1, b):
        p *= lam / k
        dist.append(p)
    dist.append(f)
    mu = sum(k * d for k, d in enumerate(dist))
    var = sum((k - mu) ** 2 * d for k, d in enumerate(dist))
    return lam, dist, mu, var


def tv_noise(dist, ngroups):
    """Approx E[TV] between empirical and true dist under multinomial."""
    return 0.5 * sum(math.sqrt(2 * d * (1 - d) / (math.pi * ngroups))
                     for d in dist)


def run_case(scheme, m, a, b, reps, seed0=396):
    ngroups = m // b
    n = int(a * m)
    lam, dist, mu, var_model = capped_dist(a, b)
    rows = []
    for rep in range(reps):
        rng = random.Random(seed0 * 1000 + rep)
        homes = [rng.randrange(ngroups) for _ in range(n)]
        occ, _ = build(scheme, homes, ngroups, b, rng)
        assert sum(occ) == n
        emp = [sum(1 for c in occ if c == k) / ngroups
               for k in range(b + 1)]
        rows.append({
            "tv": 0.5 * sum(abs(e - d) for e, d in zip(emp, dist)),
            "var": pstdev(occ) ** 2,
            "p_b_1": emp[b - 1],
            "p_full": emp[b],
            "mean_occ": mean(occ),
        })
    print(f"{scheme} m={m} a={a} b={b} reps={reps} lam={lam:.3f} "
          f"model_var={var_model:.3f} model_P(b-1)={dist[b-1]:.4f} "
          f"model_f={dist[b]:.4f} tv_noise~{tv_noise(dist, ngroups):.4f}",
          flush=True)
    for key in rows[0]:
        vals = [r[key] for r in rows]
        print(f"{scheme} m={m} a={a} b={b} {key}={mean(vals):.4f}"
              f"(rep_sd{pstdev(vals):.4f})", flush=True)
    return rows


def main():
    big = SCALE >= 0.5
    m = 131072 if big else 16384
    reps = 6 if big else 2
    for scheme in ("random", "triangular", "linear"):
        run_case(scheme, m, 0.9, 16, reps)
    run_case("random", m, 0.7, 16, reps)
    run_case("random", m, 0.9, 4, reps)
    run_case("random", m, 0.9, 32, reps)
    # finite-m robustness: TV should grow like 1/sqrt(ngroups)
    run_case("random", 32768 if big else 8192, 0.9, 16, reps)


if __name__ == "__main__":
    main()
