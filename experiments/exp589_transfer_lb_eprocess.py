#!/usr/bin/env python3
"""exp589 transfer LxB: Ville e-process, conditioning on ever crossing.

Fair coin, M_t = prod(1+lam*(2X-1)). Ville: P(sup M >= level) <= 1/level.
Conditioning on crossing tilts step probabilities to (1+lam)/2 heads
(Doob h-transform), so selected paths look biased. Alternative mechanism:
fixed-horizon crossing. Robustness: lam=0.25.
"""
import math
from math import comb, log

import numpy as np


def simulate(lam, level, reps, seed, floor=-14.0, max_steps=200000):
    """Return dict of hit stats. Paths stop on hit or logM<floor
    (remaining hit prob from floor is < exp(floor)/level, negligible)."""
    rng = np.random.default_rng(seed)
    up, dn = log(1 + lam), log(1 - lam)
    target = log(level)
    logm = np.zeros(reps)
    heads = np.zeros(reps, dtype=np.int64)
    tau = np.full(reps, -1, dtype=np.int64)
    hit_m = np.zeros(reps)
    active = np.ones(reps, dtype=bool)
    for t in range(1, max_steps + 1):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        x = rng.random(idx.size) < 0.5
        logm[idx] += np.where(x, up, dn)
        heads[idx] += x
        hit = idx[logm[idx] >= target]
        tau[hit] = t
        hit_m[hit] = np.exp(logm[hit])
        active[hit] = False
        active[idx[logm[idx] < floor]] = False
    h = tau > 0
    n_hit = int(h.sum())
    p = n_hit / reps
    out = {
        "lam": lam, "level": level, "reps": reps, "n_hit": n_hit,
        "p_hit": p, "se": math.sqrt(p * (1 - p) / reps),
        "unresolved": int(active.sum()),
    }
    if n_hit:
        frac = heads[h] / tau[h]
        out.update(
            head_frac_mean=float(frac.mean()),
            head_frac_median=float(np.median(frac)),
            head_frac_se=float(frac.std(ddof=1) / math.sqrt(n_hit)),
            tau_mean=float(tau[h].mean()), tau_median=float(np.median(tau[h])),
            tau_q90=float(np.quantile(tau[h], 0.9)),
            m_tau_mean=float(hit_m[h].mean()),
            m_tau_median=float(np.median(hit_m[h])),
            inv_p=1.0 / p,
        )
    return out


def tilted(lam, level):
    up, dn = log(1 + lam), log(1 - lam)
    p = (1 + lam) / 2
    drift = p * up + (1 - p) * dn
    return p, drift, log(level) / drift


def fixed_horizon(lam, level, t):
    up, dn = log(1 + lam), log(1 - lam)
    ks = [k for k in range(t + 1) if k * up + (t - k) * dn >= log(level)]
    p = sum(comb(t, k) for k in ks) / 2**t
    return min(ks), p


def show(tag, r):
    print(f"{tag}: lam={r['lam']} level={r['level']} reps={r['reps']} "
          f"hits={r['n_hit']} p_hit={r['p_hit']:.5f} (SE {r['se']:.5f}) "
          f"unresolved={r['unresolved']}")
    if r["n_hit"]:
        print(f"  cond head_frac mean={r['head_frac_mean']:.4f} "
              f"(SE {r['head_frac_se']:.4f}) median={r['head_frac_median']:.4f}")
        print(f"  cond tau mean={r['tau_mean']:.2f} median={r['tau_median']:.1f} "
              f"q90={r['tau_q90']:.0f} mean/median={r['tau_mean']/r['tau_median']:.3f}")
        print(f"  cond M_tau mean={r['m_tau_mean']:.3f} median={r['m_tau_median']:.3f} "
              f"1/p={r['inv_p']:.3f}")


def main():
    for lam, reps, seed in [(0.5, 200000, 589), (0.5, 100000, 1590), (0.25, 100000, 590)]:
        p_t, drift, tau_pred = tilted(lam, 20)
        print(f"theory lam={lam}: tilted p={p_t} drift={drift:.4f} tau~{tau_pred:.1f}")
        show("sim", simulate(lam, 20, reps, seed))
    k, p = fixed_horizon(0.5, 20, 23)
    print(f"fixed horizon t=23: need heads>={k} frac={k/23:.4f} P={p:.6f} exact")


if __name__ == "__main__":
    main()
