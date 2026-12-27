#!/usr/bin/env python3
"""Exp306 (follow-up Uncertainty305): Kalman R mismatch and Huber breakdown.

True Q=0.01, R=1. Steady gain depends only on Qhat/Rhat. Huber clip
swept over outlier rate/size and threshold; best retuned linear as
alternative-mechanism control.
"""
import math, random, sys

Q, R = 0.01, 1.0

def steady_gain(qhat, rhat=R):
    p = (qhat + math.sqrt(qhat*qhat + 4*qhat*rhat)) / 2
    return p/(p+rhat), p

def err_var(k, q=Q, r=R):
    return ((1-k)**2*q + k*k*r) / (1-(1-k)**2)

def run(seed=1, T=200000, k=None, eps=0.0, sd_mult=10.0, huber_c=None):
    rng = random.Random(seed)
    if k is None:
        k, _ = steady_gain(Q)
    lim = huber_c*math.sqrt(1.1051) if huber_c else None
    x = est = 0.0
    se = 0.0; n = 0
    sq = math.sqrt(Q)
    for t in range(T):
        x += rng.gauss(0, sq)
        v = rng.gauss(0, sd_mult) if rng.random() < eps \
            else rng.gauss(0, 1.0)
        innov = x + v - est
        if lim is not None:
            innov = max(-lim, min(lim, innov))
        est += k*innov
        if t >= 2000:
            e = est - x; se += e*e; n += 1
    return math.sqrt(se/n)

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    T = int(200000*scale)
    k_opt, _ = steady_gain(Q)
    print(f"K_opt={k_opt:.5f} theoryRMSE={math.sqrt(err_var(k_opt)):.4f}")
    conds = [
        ("Rhat100x", dict(k=steady_gain(Q, 100.0)[0])),
        ("Rhat0.01x", dict(k=steady_gain(Q, 0.01)[0])),
        ("Qhat100_Rhat100", dict(k=steady_gain(1.0, 100.0)[0])),
        ("eps05_linear", dict(eps=0.05)),
        ("eps05_huber3", dict(eps=0.05, huber_c=3.0)),
        ("eps20_linear", dict(eps=0.20)),
        ("eps20_huber3", dict(eps=0.20, huber_c=3.0)),
        ("eps50_huber3", dict(eps=0.50, huber_c=3.0)),
        ("eps01_sd100_linear", dict(eps=0.01, sd_mult=100.0)),
        ("eps01_sd100_huber3", dict(eps=0.01, sd_mult=100.0, huber_c=3.0)),
        ("eps01_sd3_linear", dict(eps=0.01, sd_mult=3.0)),
        ("eps01_sd3_huber3", dict(eps=0.01, sd_mult=3.0, huber_c=3.0)),
        ("eps05_bestlinear", dict(eps=0.05, k=steady_gain(Q, 5.95)[0])),
        ("eps05_huber2", dict(eps=0.05, huber_c=2.0)),
        ("eps05_huber5", dict(eps=0.05, huber_c=5.0)),
        ("clean_huber2", dict(huber_c=2.0)),
        ("clean_huber3", dict(huber_c=3.0)),
    ]
    for name, kw in conds:
        r1 = run(1, T, **kw); r2 = run(2, T, **kw)
        print(f"{name}: RMSE={r1:.4f} seed2={r2:.4f} "
              f"K={kw.get('k', k_opt):.5f}")
    print(f"theory Rhat100={math.sqrt(err_var(steady_gain(Q,100.0)[0])):.4f} "
          f"Rhat0.01={math.sqrt(err_var(steady_gain(Q,0.01)[0])):.4f} "
          f"eps05_linear={math.sqrt(err_var(k_opt, r=5.95)):.4f} "
          f"eps20_linear={math.sqrt(err_var(k_opt, r=20.8)):.4f} "
          f"bestlinear_k={steady_gain(Q,5.95)[0]:.4f} "
          f"bestlinear_RMSE={math.sqrt(err_var(steady_gain(Q,5.95)[0], r=5.95)):.4f}")

if __name__ == "__main__":
    main()
