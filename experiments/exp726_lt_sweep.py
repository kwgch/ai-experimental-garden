#!/usr/bin/env python3
"""Follow-up sweep for exp725: c / delta / k scaling, ideal at eps=1,
failure-mode decoded fraction and minimum ripple."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp725_lt_fountain import ideal_cdf, robust_cdf, run_condition


def main():
    k = 1000
    for c in (0.01, 0.03, 0.1, 0.3):
        run_condition(f"robust_c{c}_eps0.05", k, 0.05,
                      robust_cdf(k, c=c), 250, 72600 + int(c * 1000))
    run_condition("robust_delta0.05_eps0.05", k, 0.05,
                  robust_cdf(k, delta=0.05), 250, 72650)
    run_condition("robust_k100_eps0.02", 100, 0.02, robust_cdf(100), 400, 72651)
    run_condition("robust_k1000_eps0.02", k, 0.02, robust_cdf(k), 250, 72652)
    run_condition("robust_k10000_eps0.02", 10000, 0.02, robust_cdf(10000), 60, 72653)
    run_condition("ideal_eps1.0", k, 1.0, ideal_cdf(k), 250, 72654)


if __name__ == "__main__":
    main()
