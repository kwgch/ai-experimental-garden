#!/usr/bin/env python3
"""Exp303: Kalman steady state, Q mismatch, outliers, missing, drift."""
import math, random, statistics, sys

Q, R = 0.01, 1.0

def steady_gain(qhat, r=R):
    p = (qhat + math.sqrt(qhat*qhat + 4*qhat*r)) / 2  # prior var
    return p/(p+r), p

def err_var(k, q=Q, r=R):
    return ((1-k)**2*q + k*k*r) / (1-(1-k)**2)

def run(seed=1, T=200000, k=None, outlier=False, huber=False,
        missing=0.0, drift=0.0, velocity=False):
    rng = random.Random(seed)
    if k is None:
        k, _ = steady_gain(Q)
    x = 0.0; est = 0.0; vel = 0.0
    # velocity model: state [pos, vel], Qv small; gains from steady iteration
    P = [[1.0,0.0],[0.0,0.01]]
    se = 0.0; n = 0; bias_sum = 0.0
    for t in range(T):
        x += drift + rng.gauss(0, math.sqrt(Q))
        if velocity:
            est += vel
            # predict P = F P F^T + diag(0, qv)
            qv = 1e-6
            P = [[P[0][0]+2*P[0][1]+P[1][1], P[0][1]+P[1][1]],
                 [P[0][1]+P[1][1], P[1][1]+qv]]
        if rng.random() >= missing:
            v = rng.gauss(0, 10.0) if (outlier and rng.random() < 0.01) \
                else rng.gauss(0, math.sqrt(R))
            y = x + v
            innov = y - est
            if velocity:
                S = P[0][0] + R
                k0, k1 = P[0][0]/S, P[1][0]/S
                est += k0*innov; vel += k1*innov
                P = [[(1-k0)*P[0][0], (1-k0)*P[0][1]],
                     [P[1][0]-k1*P[0][0], P[1][1]-k1*P[0][1]]]
            else:
                if huber:
                    lim = 3*math.sqrt(0.1051+R)
                    innov = max(-lim, min(lim, innov))
                est += k*innov
        if t >= 2000:
            e = est - x; se += e*e; bias_sum += e; n += 1
    return math.sqrt(se/n), bias_sum/n

def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    T = int(200000*scale)
    k, p = steady_gain(Q)
    print(f"steady K={k:.5f} Pprior={p:.5f} postvar={err_var(k):.5f} "
          f"theoryRMSE={math.sqrt(err_var(k)):.4f}")
    for name, kw in [("optimal", {}),
                     ("Qhat100x", {"k": steady_gain(1.0)[0]}),
                     ("Qhat0.01x", {"k": steady_gain(0.0001)[0]}),
                     ("outlier_linear", {"outlier": True}),
                     ("outlier_huber", {"outlier": True, "huber": True}),
                     ("missing50", {"missing": 0.5}),
                     ("drift0.05", {"drift": 0.05}),
                     ("drift_velocity", {"drift": 0.05, "velocity": True})]:
        r1, b1 = run(1, T, **kw); r2, _ = run(2, T, **kw)
        kk = kw.get("k", k)
        print(f"{name}: RMSE={r1:.4f} seed2={r2:.4f} bias={b1:.4f} K={kk:.5f}")
    print(f"theory Qhat100x RMSE={math.sqrt(err_var(steady_gain(1.0)[0])):.4f} "
          f"Qhat0.01x RMSE={math.sqrt(err_var(steady_gain(0.0001)[0])):.4f} "
          f"outlier RMSE={math.sqrt(err_var(k, r=1.99)):.4f}")

if __name__ == "__main__":
    main()
