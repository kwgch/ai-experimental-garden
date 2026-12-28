#!/usr/bin/env python3
"""exp401: naive / pairwise / Kahan / Neumaier / sorted summation error.

Centres script-checked before recording predictions (Evolution 13):
u=2^-53, ulp(1)=2.22e-16, so 1e-16 < ulp(1)/2 and naive [1]+[1e-16]*1e6
stays exactly 1.0 (abs error 1e-10).  Uniform naive relative error
random-walk centre: median ~ 0.674*u*sqrt(n)/3 (2.55e-14 at n=2^20;
pilot n=2^16 gave 4.66e-15 vs theory 6.39e-15).
Alternative mechanism: sorting ascending always rescues naive summation
(rejected in advance for uniform data, where partial-sum growth path is
similar); Kahan compensation is order-independent (counterexample
[1e16, 1, -1e16]: Kahan returns 0, Neumaier returns 1).
Robustness: float32 tiny accumulation (struct-rounded arithmetic).
Reference: math.fsum (correctly rounded).  Errors reported as median
absolute relative error over seeds, with seed quartiles (heavy tail of
the error distribution itself: mean would be dominated by rare seeds).
"""
import math
import os
import random
import struct
from statistics import median

SCALE = float(os.environ.get("SCALE", "1"))


def naive(xs):
    s = 0.0
    for x in xs:
        s += x
    return s


def pairwise(xs):
    # iterative tree reduction (blocks of 8 summed naively, then paired)
    cur = []
    for i in range(0, len(xs), 8):
        s = 0.0
        for x in xs[i:i + 8]:
            s += x
        cur.append(s)
    while len(cur) > 1:
        nxt = []
        for i in range(0, len(cur) - 1, 2):
            nxt.append(cur[i] + cur[i + 1])
        if len(cur) % 2:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0] if cur else 0.0


def kahan(xs):
    s = 0.0
    c = 0.0
    for x in xs:
        y = x - c
        t = s + y
        c = (t - s) - y
        s = t
    return s


def neumaier(xs):
    s = 0.0
    c = 0.0
    for x in xs:
        t = s + x
        if abs(s) >= abs(x):
            c += (s - t) + x
        else:
            c += (x - t) + s
        s = t
    return s + c


METHODS = {"naive": naive, "pairwise": pairwise, "kahan": kahan,
           "neumaier": neumaier, "sorted": lambda xs: naive(sorted(xs))}


def rel_err(got, exact):
    return abs(got - exact) / abs(exact)


def summarize(name, errs):
    errs_sorted = sorted(errs)
    q1 = errs_sorted[len(errs) // 4]
    q3 = errs_sorted[(3 * len(errs)) // 4]
    print(f"  {name}: median_rel_err={median(errs):.3e} "
          f"q1={q1:.3e} q3={q3:.3e} max={max(errs):.3e}")
    return median(errs)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def main():
    # 1. tiny accumulation
    m = int(1_000_000 * SCALE)
    xs = [1.0] + [1e-16] * m
    exact = math.fsum(xs)
    print(f"tiny: n={m + 1} exact={exact:.17g}")
    for name, fn in METHODS.items():
        got = fn(xs)
        print(f"  {name}: sum={got:.17g} abs_err={abs(got - exact):.3e}")

    # 2. random positive, uniform and lognormal
    n = int(2 ** 20 * SCALE)
    reps = max(4, int(16 * SCALE))
    for dist in ("uniform", "lognormal"):
        errs = {k: [] for k in METHODS}
        for seed in range(reps):
            rng = random.Random(40100 + seed)
            if dist == "uniform":
                data = [rng.random() for _ in range(n)]
            else:
                data = [math.exp(rng.gauss(0, 2)) for _ in range(n)]
            exact = math.fsum(data)
            for name, fn in METHODS.items():
                errs[name].append(rel_err(fn(data), exact))
        print(f"random {dist}: n={n} reps={reps}")
        med = {k: summarize(k, v) for k, v in errs.items()}
        if med["naive"] > 0:
            print(f"  sorted/naive median ratio={med['sorted'] / med['naive']:.3f}")

    # 3. cancellation pairs
    pairs = int(50_000 * SCALE)
    for mode in ("adjacent", "shuffled", "sorted"):
        errs = {k: [] for k in METHODS}
        for seed in range(max(4, int(12 * SCALE))):
            rng = random.Random(40200 + seed)
            data = []
            for _ in range(pairs):
                a = math.exp(rng.gauss(0, 1))
                data += [a, -a + 1e-6]
            if mode == "shuffled":
                rng.shuffle(data)
            elif mode == "sorted":
                data = sorted(data)
            exact = math.fsum(data)
            for name, fn in METHODS.items():
                errs[name].append(rel_err(fn(data), exact))
        print(f"cancel {mode}: pairs={pairs} exact~{pairs * 1e-6:.3f}")
        summarize_all = {k: summarize(k, v) for k, v in errs.items()}
        _ = summarize_all

    # 4. Kahan counterexample + repetition
    for reps_blk in (1, 1000):
        data = [1e16, 1.0, -1e16] * reps_blk
        print(f"counterexample x{reps_blk}: exact={math.fsum(data):.1f} "
              f"naive={naive(data):.1f} kahan={kahan(data):.1f} "
              f"neumaier={neumaier(data):.1f} pairwise={pairwise(data):.1f}")

    # 5. float32 robustness
    m32 = int(1_000_000 * SCALE)
    s = f32(1.0)
    tiny = f32(1e-8)
    for _ in range(m32):
        s = f32(s + tiny)
    exact32 = 1.0 + m32 * float(tiny)
    print(f"f32 tiny: naive={s:.9g} exact={exact32:.9g} abs_err={abs(s - exact32):.3e}")
    s = f32(1.0)
    c = f32(0.0)
    for _ in range(m32):
        y = f32(tiny - c)
        t = f32(s + y)
        c = f32(f32(t - s) - y)
        s = t
    print(f"f32 tiny: kahan={s:.9g} rel_err={abs(s - exact32) / exact32:.3e}")


if __name__ == "__main__":
    main()
