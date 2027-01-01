#!/usr/bin/env python3
"""exp730: apportionment bonus scaling in house size H, Dirichlet alpha,
party count, and a 5% threshold (follow-up to exp729, transfer K x L)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp729_apportionment import simulate  # noqa: E402


def sweep(reps=40000):
    rows = []
    for seats in (5, 10, 20, 50, 100):
        r = simulate(reps=reps, seats=seats, seed=730 + seats,
                     methods=("dhondt", "sainte_lague"))
        rows.append((f"H={seats}", r))
    for alpha in (0.5, 2.0):
        r = simulate(reps=reps, seats=10, alpha=alpha, seed=740 + int(alpha * 10),
                     methods=("dhondt", "sainte_lague"))
        rows.append((f"alpha={alpha}", r))
    r = simulate(reps=reps, parties=8, seats=20, seed=748,
                 methods=("dhondt", "sainte_lague"))
    rows.append(("parties=8 H=20", r))
    r = simulate(reps=reps, seats=20, seed=750, methods=("dhondt",),
                 threshold=0.05)
    rows.append(("threshold5% H=20", r))
    r = simulate(reps=reps, seats=20, seed=750, methods=("dhondt",))
    rows.append(("no-threshold H=20 (same seed)", r))
    return rows


if __name__ == "__main__":
    for label, r in sweep():
        for m, s in r["methods"].items():
            print(f"{label} {m}: largest_bonus mean={s['largest_bonus_mean']:+.4f} "
                  f"(SE {s['largest_bonus_se']:.4f}) median={s['largest_bonus_median']:+.4f} "
                  f"share_bonus={s['largest_bonus_mean'] / r['seats']:+.5f} "
                  f"P(smallest=0)={s['smallest_zero_rate']:.3f} "
                  f"gallagher mean={s['gallagher_mean']:.4f} median={s['gallagher_median']:.4f}")
