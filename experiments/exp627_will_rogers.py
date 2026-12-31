"""exp627: Will Rogers phenomenon -- moving the worst decile of group A
into group B raises both group means (and medians), pooled mean fixed.

Analytic: A~N(mu_A, sigma^2), B~N(mu_B, sigma^2), equal sizes, move the
bottom fraction q of A.  Moved mean = mu_A - sigma*phi(z_q)/q where
z_q = Phi^{-1}(q).  Both means rise iff mu_B < moved mean < mu_A.
MC checks the analytic values and finite-sample behaviour.
"""
import math
import random
import statistics

ND = statistics.NormalDist()


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def moved_mean(mu_a, sigma, q):
    return mu_a - sigma * phi(ND.inv_cdf(q)) / q


def analytic_gains(mu_a=5.0, mu_b=0.0, sigma=1.0, q=0.1, size_b=1.0):
    """size_b = n_B / n_A. Returns (gain_a, gain_b, moved)."""
    m = moved_mean(mu_a, sigma, q)
    new_a = (mu_a - q * m) / (1 - q)
    new_b = (size_b * mu_b + q * m) / (size_b + q)
    return new_a - mu_a, new_b - mu_b, m


def mc_once(rng, n_a, n_b, mu_a, mu_b, sigma, q, dist="normal"):
    if dist == "normal":
        a = [rng.gauss(mu_a, sigma) for _ in range(n_a)]
        b = [rng.gauss(mu_b, sigma) for _ in range(n_b)]
    else:  # lognormal: mu_* are log-means, sigma is log-sd
        a = [math.exp(rng.gauss(mu_a, sigma)) for _ in range(n_a)]
        b = [math.exp(rng.gauss(mu_b, sigma)) for _ in range(n_b)]
    a.sort()
    k = int(round(q * n_a))
    moved, kept = a[:k], a[k:]
    new_b = b + moved
    return {
        "gain_a": statistics.fmean(kept) - statistics.fmean(a),
        "gain_b": statistics.fmean(new_b) - statistics.fmean(b),
        "med_gain_a": statistics.median(kept) - statistics.median(a),
        "med_gain_b": statistics.median(new_b) - statistics.median(b),
        "pooled_change": statistics.fmean(kept + new_b)
        - statistics.fmean(a + b),
    }


def mc(rng, reps, **kw):
    rows = [mc_once(rng, **kw) for _ in range(reps)]
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        out[key] = (statistics.fmean(vals),
                    statistics.pstdev(vals) / math.sqrt(reps))
    out["p_both_rise"] = sum(
        1 for r in rows if r["gain_a"] > 0 and r["gain_b"] > 0) / reps
    return out


def main():
    rng = random.Random(627)
    ga, gb, m = analytic_gains()
    print(f"analytic main: moved={m:.4f} gain_a={ga:.4f} gain_b={gb:.4f}")
    r = mc(rng, 200, n_a=20000, n_b=20000, mu_a=5.0, mu_b=0.0,
           sigma=1.0, q=0.1)
    for k, v in r.items():
        print(f"mc main {k}: {v}")
    ga, gb, m = analytic_gains(sigma=2.0)
    print(f"analytic sigma2: moved={m:.4f} gain_a={ga:.4f} gain_b={gb:.4f}")
    r = mc(rng, 200, n_a=20000, n_b=20000, mu_a=5.0, mu_b=0.0,
           sigma=2.0, q=0.1)
    print(f"mc sigma2 gain_a={r['gain_a']} gain_b={r['gain_b']}")
    ga, gb, m = analytic_gains(size_b=5.0)
    print(f"analytic B5x: gain_a={ga:.4f} gain_b={gb:.4f}")
    r = mc(rng, 100, n_a=10000, n_b=50000, mu_a=5.0, mu_b=0.0,
           sigma=1.0, q=0.1)
    print(f"mc B5x gain_a={r['gain_a']} gain_b={r['gain_b']}")
    r = mc(rng, 4000, n_a=200, n_b=200, mu_a=5.0, mu_b=0.0,
           sigma=1.0, q=0.1)
    print(f"mc n200 p_both_rise={r['p_both_rise']:.4f} "
          f"gain_a={r['gain_a']} gain_b={r['gain_b']}")
    # lognormal robustness: analytic moved mean via partial expectation
    mu_a, mu_b, s, q = 1.6, 0.0, 0.5, 0.1
    mean_a = math.exp(mu_a + s * s / 2)
    mean_b = math.exp(mu_b + s * s / 2)
    thr = mu_a + s * ND.inv_cdf(q)
    moved = mean_a * ND.cdf((thr - mu_a - s * s) / s) / q
    ga = (mean_a - q * moved) / (1 - q) - mean_a
    gb = (mean_b + q * moved) / (1 + q) - mean_b
    print(f"analytic lognormal: mean_a={mean_a:.4f} mean_b={mean_b:.4f} "
          f"moved={moved:.4f} gain_a={ga:.4f} gain_b={gb:.4f}")
    r = mc(rng, 200, n_a=20000, n_b=20000, mu_a=mu_a, mu_b=mu_b,
           sigma=s, q=q, dist="lognormal")
    print(f"mc lognormal gain_a={r['gain_a']} gain_b={r['gain_b']} "
          f"med_gain_a={r['med_gain_a']} med_gain_b={r['med_gain_b']}")


if __name__ == "__main__":
    main()
