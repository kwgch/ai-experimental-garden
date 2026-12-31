"""exp628 (follow-up to exp627): phase boundary of the Will Rogers
both-rise effect, finite-sample behaviour on the boundary, binary
survival version, reverse migration, and iterated migration.

Boundary: B's mean rises iff moved mean > mu_B, i.e.
gap = mu_A - mu_B > sigma * phi(z_q) / q.
"""
import math
import random
import statistics

ND = statistics.NormalDist()


def phi(z):
    return math.exp(-z * z / 2) / math.sqrt(2 * math.pi)


def boundary_gap(q, sigma=1.0):
    return sigma * phi(ND.inv_cdf(q)) / q


def gains(gap, q, sigma=1.0):
    """mu_B = 0, mu_A = gap, equal sizes, move bottom q of A."""
    moved = gap - boundary_gap(q, sigma)
    gain_a = (gap - q * moved) / (1 - q) - gap
    gain_b = q * moved / (1 + q)
    return gain_a, gain_b, moved


def p_b_rises_mc(rng, reps, n, gap, q=0.1):
    hits = 0
    for _ in range(reps):
        a = sorted(rng.gauss(gap, 1.0) for _ in range(n))
        b = [rng.gauss(0.0, 1.0) for _ in range(n)]
        k = int(round(q * n))
        if statistics.fmean(b + a[:k]) > statistics.fmean(b):
            hits += 1
    return hits / reps


def iterated_gains(gap=5.0, q=0.1, rounds=5):
    """Moving bottom q of remaining A `rounds` times equals moving the
    bottom f = 1-(1-q)^rounds of the original A in one shot."""
    f = 1 - (1 - q) ** rounds
    moved_sum = f * gap - phi(ND.inv_cdf(f))  # per unit original A size
    gain_a = (gap - moved_sum) / (1 - f) - gap
    gain_b = moved_sum / (1 + f)
    return f, gain_a, gain_b


def main():
    rng = random.Random(628)
    for q in (0.01, 0.05, 0.1, 0.2, 0.3, 0.5):
        print(f"boundary q={q}: gap*={boundary_gap(q):.4f}")
    for gap in (1.5, 2.0):
        ga, gb, m = gains(gap, 0.1)
        print(f"gap={gap} q=0.1: moved={m:.4f} gain_a={ga:.4f} "
              f"gain_b={gb:.4f}")
    for q in (0.1, 0.3):
        ga, gb, m = gains(1.2, q)
        print(f"gap=1.2 q={q}: moved={m:.4f} gain_a={ga:.4f} "
              f"gain_b={gb:.4f}")
    p = p_b_rises_mc(rng, 4000, 100, boundary_gap(0.1))
    print(f"mc n=100 boundary gap={boundary_gap(0.1):.4f}: "
          f"p_b_rises={p:.4f} (SE~{math.sqrt(p*(1-p)/4000):.4f})")
    p = p_b_rises_mc(rng, 4000, 100, 5.0)
    print(f"mc n=100 gap=5: p_b_rises={p:.4f}")
    # binary survival version, exact
    a_rate = (800 - 50) / (1000 - 100)
    b_rate = (200 + 50) / (1000 + 100)
    print(f"binary: A {800/1000:.4f}->{a_rate:.4f} "
          f"B {200/1000:.4f}->{b_rate:.4f}")
    # reverse migration: move top q of B into A (gap=5)
    q = 0.1
    moved = boundary_gap(q)  # mean of top decile of N(0,1)
    gain_a = (5.0 + q * moved) / (1 + q) - 5.0
    gain_b = (0.0 - q * moved) / (1 - q) - 0.0
    print(f"reverse: moved={moved:.4f} gain_a={gain_a:.4f} "
          f"gain_b={gain_b:.4f}")
    # MC check of reverse + iterated
    reps, n = 200, 20000
    ga_r = gb_r = ga_i = gb_i = 0.0
    for _ in range(reps):
        a = [rng.gauss(5.0, 1.0) for _ in range(n)]
        b = sorted(rng.gauss(0.0, 1.0) for _ in range(n))
        k = int(round(q * n))
        ga_r += statistics.fmean(a + b[-k:]) - statistics.fmean(a)
        gb_r += statistics.fmean(b[:-k]) - statistics.fmean(b)
        a_sorted = sorted(a)
        f, _, _ = iterated_gains()
        kf = int(round(f * n))
        ga_i += statistics.fmean(a_sorted[kf:]) - statistics.fmean(a)
        gb_i += (statistics.fmean(b + a_sorted[:kf])
                 - statistics.fmean(b))
    print(f"mc reverse gain_a={ga_r/reps:.4f} gain_b={gb_r/reps:.4f}")
    f, ga, gb = iterated_gains()
    print(f"analytic iterated f={f:.4f} gain_a={ga:.4f} gain_b={gb:.4f}")
    print(f"mc iterated gain_a={ga_i/reps:.4f} gain_b={gb_i/reps:.4f}")


if __name__ == "__main__":
    main()
