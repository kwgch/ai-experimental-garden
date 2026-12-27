#!/usr/bin/env python3
"""Experiment 287: James-Stein shrinkage risk.

X ~ N(theta, I_d). Estimators: MLE X, James-Stein (1-(d-2)/||X||^2)X,
positive-part JS, fixed shrinkage 0.8X. Risk = E||est-theta||^2.
Theory: JS risk = d - (d-2)^2 E[1/||X||^2]; at theta=0 this is exactly 2
for any d>=3. Fixed shrinkage risk = c^2 d + (1-c)^2 ||theta||^2.
Robustness: equicorrelated noise rho=0.5 (unit diagonal).
Scale via env EXP287_SCALE (fraction of reps) for smoke runs.
"""
import math
import os
import random
import statistics


def js_factor(r2, d):
    return 1.0 - (d - 2) / r2


def loss_from(f, r2x, theta_dot_x, theta2):
    return f * f * r2x - 2.0 * f * theta_dot_x + theta2


def run_d10(reps, seed):
    rng = random.Random(seed)
    # theta configs: (theta2, per-coordinate theta)
    configs = [(0.0, 0.0), (10.0, 1.0), (100.0, math.sqrt(10.0))]
    acc = {t2: {"mle": [], "js": [], "pos": [], "fixed": []} for t2, _ in configs}
    for _ in range(reps):
        z = [rng.gauss(0.0, 1.0) for _ in range(10)]
        sz = sum(z)
        r2z = sum(v * v for v in z)
        for t2, tc in configs:
            r2x = r2z + 2.0 * tc * sz + t2
            tdx = tc * sz + t2
            a = acc[t2]
            a["mle"].append(loss_from(1.0, r2x, tdx, t2))
            f = js_factor(r2x, 10)
            a["js"].append(loss_from(f, r2x, tdx, t2))
            a["pos"].append(loss_from(max(0.0, f), r2x, tdx, t2))
            a["fixed"].append(loss_from(0.8, r2x, tdx, t2))
    return acc


def run_d3(reps, seed):
    rng = random.Random(seed)
    losses = []
    for _ in range(reps):
        r2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(3))
        f = js_factor(r2, 3)
        losses.append(f * f * r2)
    return losses


def run_corr(reps, seed, rho=0.5, d=10):
    rng = random.Random(seed)
    a = math.sqrt(rho)
    b = math.sqrt(1.0 - rho)
    js, mle = [], []
    for _ in range(reps):
        g = rng.gauss(0.0, 1.0)
        r2 = sum((a * g + b * rng.gauss(0.0, 1.0)) ** 2 for _ in range(d))
        f = js_factor(r2, d)
        js.append(f * f * r2)
        mle.append(r2)
    return js, mle


def summ(name, xs):
    m = statistics.fmean(xs)
    se = statistics.pstdev(xs) / math.sqrt(len(xs))
    print(f"{name}: risk={m:.4f} SE={se:.4f} median_loss={statistics.median(xs):.4f} n={len(xs)}")
    return m


def main():
    scale = float(os.environ.get("EXP287_SCALE", "1.0"))
    reps = max(1000, int(200000 * scale))
    print(f"exp287 James-Stein reps={reps} seed=20261228")
    acc = run_d10(reps, 20261228)
    for t2 in (0.0, 10.0, 100.0):
        print(f"-- d=10 ||theta||^2={t2:g}")
        for est in ("mle", "js", "pos", "fixed"):
            summ(f"  {est}", acc[t2][est])
    print("-- d=3 theta=0")
    summ("  js", run_d3(reps, 20261229))
    print("-- d=10 equicorr rho=0.5 theta=0")
    js, mle = run_corr(reps, 20261230)
    summ("  mle", mle)
    summ("  js", js)
    print("-- alt seed d=10 theta=0 js")
    alt = run_d10(max(1000, reps // 4), 777)
    summ("  js_alt", alt[0.0]["js"])


if __name__ == "__main__":
    main()
