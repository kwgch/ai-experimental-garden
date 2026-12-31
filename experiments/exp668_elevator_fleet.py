"""Exp668: fleet size rescues arrival-direction asymmetry (follow-up 667).

m independent elevators (position U[1,N], direction +-1), observer k=9, N=10.
First arrival = min wait; record its direction and the wait.
"""
import random
import statistics
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp667_elevator_arrival import arrival


def simulate_fleet(n, k, m, reps, seed):
    rng = random.Random(seed)
    waits, down = [], 0
    for _ in range(reps):
        best_w, best_down = None, False
        for _ in range(m):
            x = 1 + (n - 1) * rng.random()
            d = 1 if rng.random() < 0.5 else -1
            w, is_down = arrival(x, d, n, k)
            if best_w is None or w < best_w:
                best_w, best_down = w, is_down
        waits.append(best_w)
        down += best_down
    return {
        "p_down": down / reps,
        "p_down_se": (down / reps * (1 - down / reps) / reps) ** 0.5,
        "wait_mean": statistics.fmean(waits),
        "wait_median": statistics.median(waits),
    }


def main():
    for m in [1, 2, 3, 5, 8, 10, 15, 20, 30]:
        s = simulate_fleet(10, 9, m, 100000, seed=668 + m)
        print(f"m={m} p_down={s['p_down']:.4f} (se {s['p_down_se']:.4f}) "
              f"wait_mean={s['wait_mean']:.3f} median={s['wait_median']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
