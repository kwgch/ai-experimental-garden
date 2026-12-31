"""Exp689: sequential peeking inflates type-I error.

Null increments are standard normal; S_n is the partial sum, z_n = S_n/sqrt(n).
One pass over each path evaluates fixed-n, peek-every-1, peek-every-25,
one-sided peeking, and the delta=0.1 shifted versions (S_n + delta*n).
"""
import math
import random
import statistics
import sys

CRIT = 1.959964
CRIT1 = 1.644854


def simulate(reps=60000, seed=689, n_min=10, n_max=500, crit=CRIT, delta=0.1):
    rng = random.Random(seed)
    gauss = rng.gauss
    sqrt_n = [0.0] + [math.sqrt(n) for n in range(1, n_max + 1)]
    fixed = peek1 = peek25 = one_sided = delta_peek = delta_fixed = 0
    stops, abs_z, abs_hat = [], [], []
    for _ in range(reps):
        s = 0.0
        hit1 = hit25 = hit_one = hit_delta = False
        for n in range(1, n_max + 1):
            s += gauss(0.0, 1.0)
            if n < n_min:
                continue
            thr = crit * sqrt_n[n]
            if not hit1 and abs(s) > thr:
                hit1 = True
                stops.append(n)
                abs_z.append(abs(s) / sqrt_n[n])
                abs_hat.append(abs(s) / n)
            if not hit25 and n % 25 == 0 and abs(s) > thr:
                hit25 = True
            if not hit_one and s > CRIT1 * sqrt_n[n]:
                hit_one = True
            if not hit_delta and abs(s + delta * n) > thr:
                hit_delta = True
        if abs(s) > crit * sqrt_n[n_max]:
            fixed += 1
        if abs(s + delta * n_max) > crit * sqrt_n[n_max]:
            delta_fixed += 1
        peek1 += hit1
        peek25 += hit25
        one_sided += hit_one
        delta_peek += hit_delta

    def rate(k):
        p = k / reps
        return p, math.sqrt(p * (1 - p) / reps)

    out = {"reps": reps}
    for name, k in [("fixed", fixed), ("peek1", peek1), ("peek25", peek25),
                    ("one_sided", one_sided), ("delta_peek", delta_peek),
                    ("delta_fixed", delta_fixed)]:
        out[name], out[name + "_se"] = rate(k)
    out["stop_mean"] = statistics.mean(stops) if stops else float("nan")
    out["stop_median"] = statistics.median(stops) if stops else float("nan")
    out["abs_z_mean"] = statistics.mean(abs_z) if abs_z else float("nan")
    out["abs_z_median"] = statistics.median(abs_z) if abs_z else float("nan")
    out["abs_hat_mean"] = statistics.mean(abs_hat) if abs_hat else float("nan")
    out["abs_hat_median"] = statistics.median(abs_hat) if abs_hat else float("nan")
    return out


def independent_peeks(reps=5000, peeks=491, seed=690, crit=CRIT):
    """Alternative mechanism: every peek is a fresh independent test."""
    rng = random.Random(seed)
    hits = 0
    for _ in range(reps):
        if any(abs(rng.gauss(0.0, 1.0)) > crit for _ in range(peeks)):
            hits += 1
    return hits / reps


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    r = simulate(reps=max(200, int(60000 * scale)))
    for k in ("fixed", "peek1", "peek25", "one_sided", "delta_peek", "delta_fixed"):
        print(f"{k} rate={r[k]:.4f} se={r[k + '_se']:.4f}", flush=True)
    print(f"stop_mean={r['stop_mean']:.1f} stop_median={r['stop_median']:.1f}")
    print(f"abs_z_mean={r['abs_z_mean']:.3f} abs_z_median={r['abs_z_median']:.3f}")
    print(f"abs_hat_mean={r['abs_hat_mean']:.3f} abs_hat_median={r['abs_hat_median']:.3f}")
    print(f"independent_peeks rate={independent_peeks(reps=max(200, int(5000 * scale))):.4f} "
          f"analytic={1 - 0.95 ** 491:.6f}")


if __name__ == "__main__":
    main()
