#!/usr/bin/env python3
"""exp634 (follow-up): Schelling tau sweep and low density.

Reuses the exp633 model: tau in 0..0.8 at density 0.9, plus density 0.5
at tau 0.3. Where does segregation rise, and where does satisfaction
become unreachable?
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp633_schelling import run_one  # noqa: E402


def condition(label, reps, **kw):
    rows = [run_one(seed=2000 + i, **kw) for i in range(reps)]
    ms = [r["mean_share"] for r in rows]
    un = [r["unhappy_frac"] for r in rows]
    mv = [r["moves"] for r in rows]
    sd = statistics.stdev(ms) if reps > 1 else 0.0
    print(f"{label}: mean_share={statistics.fmean(ms):.4f} sd={sd:.4f} "
          f"se={sd / reps ** 0.5:.4f} unhappy={statistics.fmean(un):.4f} "
          f"moves_med={statistics.median(mv):.0f}", flush=True)


def main():
    smoke = "--smoke" in sys.argv
    reps = 2 if smoke else 20
    n = 20 if smoke else 50
    for tau in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        condition(f"tau{tau:.1f}", reps, n=n, tau=tau)
    condition("tau0.3_density0.5", reps, n=n, tau=0.3, density=0.5)


if __name__ == "__main__":
    main()
