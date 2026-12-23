"""Exp003 follow-up: degree sweep 6/8/10/12, seed=20261224.

Same setup as exp003_majority_degree.py, reusing its run_trial.
"""
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp003_majority_degree import TRIALS, run_trial  # noqa: E402


def main():
    rng = random.Random(20261224)
    for degree in (6, 8, 10, 12):
        rows = [run_trial(rng, degree) for _ in range(TRIALS)]
        all_a = sum(1 for o, f, _ in rows if o == "fixed" and f == 1.0)
        all_b = sum(1 for o, f, _ in rows if o == "fixed" and f == 0.0)
        mixed = sum(1 for o, f, _ in rows if o == "fixed" and 0.0 < f < 1.0)
        non_fixed = sum(1 for o, _, _ in rows if o != "fixed")
        mean_frac = statistics.mean(f for _, f, _ in rows)
        print(f"degree={degree} all_A={all_a} ({all_a/TRIALS:.3f}) "
              f"all_B={all_b} ({all_b/TRIALS:.3f}) "
              f"fixed_mixed={mixed} ({mixed/TRIALS:.3f}) "
              f"non_fixed={non_fixed} mean_final_A={mean_frac:.4f}")


if __name__ == "__main__":
    main()
