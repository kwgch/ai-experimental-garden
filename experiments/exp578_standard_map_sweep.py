"""exp578 follow-up: standard map near-threshold sweep, long time."""
import sys
from exp577_standard_map import run_ensemble, fmt


def main():
    smoke = "--smoke" in sys.argv
    n = 2000 if smoke else 20000
    t_max = 2000 if smoke else 50000
    cps = (500, 2000) if smoke else (1000, 5000, 10000, 50000)
    for K in (0.9, 0.97, 1.05, 1.5, 3.0):
        fmt(K, "uniform seed3", run_ensemble(K, n, t_max, seed=3, checkpoints=cps))


if __name__ == "__main__":
    main()
