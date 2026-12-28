#!/usr/bin/env python3
"""exp394: group-probing full-group rate -- capped Poisson or overflow locality?
(Uncertainty394, follow-up to exp392.)

exp392: Swiss-style group probing (b=16, load a=0.9) had full-group rate
f=0.548, vs naive independent-slot a^16=0.185, and unsuccessful search
2.578 groups vs geometric 1/(1-f)=2.21.
Centre-check models (script-verified before recording predictions):
- truncated Poisson P(X=b|X<=b) with mean a*b gives f=0.333, but that is
  below the first-choice lower bound P(Pois(a*b)>=b)=0.371, so it is
  impossible: a group receiving >=b first-choice keys ends full.
- capped Poisson: occupancy = min(Pois(lam), b) with E[min]=a*b gives
  f=P(Pois(lam)>=b)=0.531 at a=0.9,b=16 -- mean-field overflow model.
- Lindley overflow queue (linear next-group probing): overflow
  O' = max(0, O + Pois(a*b) - b), full iff O + A >= b, gives f=0.563.
Experiment: three overflow destinations (random group / triangular
jumps as in exp392 / linear next group), load sweep a, group-size
sweep b, finite-m robustness. Measure f, unsuccessful visits,
insertion (successful) visits.
Centre check: m, a, b, reps explicit; f is a group fraction (bounded),
visits reported as mean over trials with rep_sd.
"""
import math
import os
import random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))


def capped_poisson_f(a, b):
    """lam with E[min(Pois(lam),b)] = a*b; return (lam, P(Pois(lam)>=b))."""
    target = a * b
    lo, hi = 1e-9, 300.0
    lam = f = 0.0
    for _ in range(200):
        lam = (lo + hi) / 2
        p = math.exp(-lam)
        s = p
        m = 0.0
        for k in range(1, b):
            p *= lam / k
            s += p
            m += k * p
        f = 1.0 - s  # P(X >= b)
        if m + b * f < target:
            lo = lam
        else:
            hi = lam
    return lam, f


def first_choice_bound(a, b):
    """P(Pois(a*b) >= b): lower bound on the full-group rate."""
    lam = a * b
    p = math.exp(-lam)
    s = p
    for k in range(1, b):
        p *= lam / k
        s += p
    return 1.0 - s


def probe_groups(scheme, home, ngroups, rng):
    """Yield group indices in probe order (home first)."""
    if scheme == "linear":
        g = home
        while True:
            yield g
            g = (g + 1) % ngroups
    elif scheme == "triangular":
        g, jump = home, 1
        while True:
            yield g
            g = (g + jump) % ngroups
            jump += 1
    else:  # random: home, then uniform random groups
        yield home
        while True:
            yield rng.randrange(ngroups)


def build(scheme, homes, ngroups, b, rng):
    occ = [0] * ngroups
    visits = []
    for home in homes:
        v = 0
        for g in probe_groups(scheme, home, ngroups, rng):
            v += 1
            if occ[g] < b:
                occ[g] += 1
                break
        visits.append(v)
    return occ, visits


def unsuccessful(scheme, occ, ngroups, b, starts, rng):
    out = []
    for home in starts:
        v = 0
        for g in probe_groups(scheme, home, ngroups, rng):
            v += 1
            if occ[g] < b:
                break
        out.append(v)
    return out


def run_case(scheme, m, a, b, reps, trials, seed0=394):
    ngroups = m // b
    n = int(a * m)
    rows = []
    for rep in range(reps):
        rng = random.Random(seed0 * 1000 + rep)
        homes = [rng.randrange(ngroups) for _ in range(n)]
        occ, ins = build(scheme, homes, ngroups, b, rng)
        assert sum(occ) == n
        f = sum(1 for c in occ if c == b) / ngroups
        starts = [rng.randrange(ngroups) for _ in range(trials)]
        uns = unsuccessful(scheme, occ, ngroups, b, starts, rng)
        rows.append({
            "f": f,
            "unsucc": mean(uns),
            "unsucc_med": median(uns),
            "ins_visits": mean(ins),
            "geom": 1.0 / (1.0 - f),
        })
    lam, f_model = capped_poisson_f(a, b)
    print(f"{scheme} m={m} a={a} b={b} reps={reps} "
          f"capped_model_f={f_model:.4f} first_choice>={first_choice_bound(a, b):.4f} "
          f"naive_a^b={a ** b:.4f}", flush=True)
    for key in rows[0]:
        vals = [r[key] for r in rows]
        print(f"{scheme} m={m} a={a} b={b} {key}={mean(vals):.4f}"
              f"(rep_sd{pstdev(vals):.4f})", flush=True)
    return rows


def main():
    m = 131072 if SCALE >= 0.5 else 16384
    reps = 4 if SCALE >= 0.5 else 2
    trials = 8000 if SCALE >= 0.5 else 2000
    for a in (0.7, 0.875, 0.9, 0.95):
        for scheme in ("random", "triangular", "linear"):
            run_case(scheme, m, a, 16, reps, trials)
    for b in (4, 32):
        for scheme in ("random", "triangular", "linear"):
            run_case(scheme, m, 0.9, b, reps, trials)
    # finite-m robustness
    run_case("triangular", 32768 if SCALE >= 0.5 else 8192, 0.9, 16,
             reps, trials)


if __name__ == "__main__":
    main()
