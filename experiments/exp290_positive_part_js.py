#!/usr/bin/env python3
"""Follow-up 290 (Uncertainty 289): positive-part James-Stein improvement.

X ~ N(theta, I_d) unless equicorrelated. Estimators: JS factor
f = 1 - (d-2)/||X||^2 and positive part max(0, f). At theta=0 the loss is
f^2 ||X||^2, so only r2 = ||X||^2 is needed.
Scale via env EXP290_SCALE for smoke runs.
"""
import math
import os
import random
import statistics


def losses_theta0(r2, d):
    f = 1.0 - (d - 2) / r2
    return f * f * r2, max(0.0, f) ** 2 * r2, 1.0 if f < 0 else 0.0


def run_d_sweep(reps, seed, ds=(3, 5, 10, 20, 50)):
    rng = random.Random(seed)
    out = {}
    for d in ds:
        js, pos, neg = [], [], []
        for _ in range(reps):
            r2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(d))
            a, b, c = losses_theta0(r2, d)
            js.append(a); pos.append(b); neg.append(c)
        out[d] = (statistics.fmean(js), statistics.fmean(pos),
                  statistics.pstdev(pos) / math.sqrt(reps), statistics.fmean(neg))
    return out


def run_theta_sweep(reps, seed, d=10, theta2s=(2.0, 10.0, 50.0)):
    rng = random.Random(seed)
    out = {}
    for t2 in theta2s:
        tc = math.sqrt(t2)
        js, pos = [], []
        for _ in range(reps):
            z = [rng.gauss(0.0, 1.0) for _ in range(d)]
            r2 = sum(v * v for v in z) + 2.0 * tc * z[0] + t2
            tdx = tc * z[0] + t2
            f = 1.0 - (d - 2) / r2
            js.append(f * f * r2 - 2.0 * f * tdx + t2)
            fp = max(0.0, f)
            pos.append(fp * fp * r2 - 2.0 * fp * tdx + t2)
        out[t2] = (statistics.fmean(js), statistics.fmean(pos),
                   statistics.pstdev(js) / math.sqrt(reps))
    return out


def run_rho_sweep(reps, seed, d=10, rhos=(0.25, 0.5, 0.75, 0.9)):
    rng = random.Random(seed)
    out = {}
    for rho in rhos:
        a, b = math.sqrt(rho), math.sqrt(1.0 - rho)
        js, pos, neg = [], [], []
        for _ in range(reps):
            g0 = rng.gauss(0.0, 1.0)
            r2 = sum((a * g0 + b * rng.gauss(0.0, 1.0)) ** 2 for _ in range(d))
            x, y, c = losses_theta0(r2, d)
            js.append(x); pos.append(y); neg.append(c)
        out[rho] = (statistics.fmean(js), statistics.fmean(pos),
                    statistics.pstdev(js) / math.sqrt(reps), statistics.fmean(neg))
    return out


def main():
    scale = float(os.environ.get("EXP290_SCALE", "1"))
    reps = max(200, int(100000 * scale))
    print(f"scale={scale} reps={reps}")
    for d, (js, pos, se, neg) in run_d_sweep(reps, 29001).items():
        print(f"d={d} theta0 js={js:.4f} pos={pos:.4f} pos_se={se:.4f} "
              f"improve={js-pos:.4f} p_neg_factor={neg:.4f}")
    d2 = run_d_sweep(max(200, reps // 2), 29002, ds=(3, 50))
    for d, (js, pos, se, neg) in d2.items():
        print(f"seed2 d={d} js={js:.4f} pos={pos:.4f}")
    for t2, (js, pos, se) in run_theta_sweep(reps * 2, 29003).items():
        print(f"d=10 theta2={t2} js={js:.4f} js_se={se:.4f} pos={pos:.4f} "
              f"improve={js-pos:.4f}")
    for rho, (js, pos, se, neg) in run_rho_sweep(reps * 2, 29004).items():
        d_eff = 100.0 / ((1 + 9 * rho) ** 2 + 9 * (1 - rho) ** 2)
        print(f"rho={rho} d_eff={d_eff:.3f} js={js:.4f} js_se={se:.4f} "
              f"pos={pos:.4f} improve={js-pos:.4f} p_neg_factor={neg:.4f} mle=10")


if __name__ == "__main__":
    main()
