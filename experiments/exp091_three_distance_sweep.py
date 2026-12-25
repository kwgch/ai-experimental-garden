"""Exp091: max/min gap ratio vs n for rotation points (Uncertainty94)."""
import math

def gap_ratio(alpha, n):
    pts = sorted((k * alpha) % 1.0 for k in range(n))
    gaps = [pts[i + 1] - pts[i] for i in range(n - 1)] + [pts[0] + 1.0 - pts[-1]]
    return max(gaps), min(gaps), max(gaps) / min(gaps)

def main():
    alphas = {"pi-3": math.pi - 3, "e-2": math.e - 2,
              "golden": (math.sqrt(5) - 1) / 2}
    for name, a in alphas.items():
        for n in [50, 100, 113, 114, 200, 1000, 10000, 20000]:
            mx, mn, r = gap_ratio(a, n)
            print(f"{name} n={n} max={mx:.6g} min={mn:.6g} ratio={r:.4f} "
                  f"max*n={mx*n:.4f} min*n={mn*n:.4f}")

if __name__ == "__main__":
    main()
