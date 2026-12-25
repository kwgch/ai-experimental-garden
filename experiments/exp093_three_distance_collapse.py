"""Exp093: how the three-distance gap-ratio plateau collapses (Uncertainty95).

pi-3 has convergent denominators 113 then 33102 (partial quotient 292,
then 1). Sweep n across 33102; e-2 at its convergent denominator 8544
as robustness; golden as control.
"""
import math


def gap_ratio(alpha, n):
    pts = sorted((k * alpha) % 1.0 for k in range(n))
    gaps = [pts[i + 1] - pts[i] for i in range(n - 1)] + [pts[0] + 1.0 - pts[-1]]
    return max(gaps), min(gaps), max(gaps) / min(gaps)


def main():
    cases = [("pi-3", math.pi - 3,
              [20000, 25000, 30000, 32000, 33102, 33103, 33215,
               40000, 66317, 100000]),
             ("e-2", math.e - 2, [8000, 8544, 8545, 10000]),
             ("golden", (math.sqrt(5) - 1) / 2, [33102, 100000])]
    for name, a, ns in cases:
        for n in ns:
            mx, mn, r = gap_ratio(a, n)
            print(f"{name} n={n} max={mx:.6g} min={mn:.6g} ratio={r:.4f} "
                  f"max*n={mx * n:.4f} min*n={mn * n:.4f}")


if __name__ == "__main__":
    main()
