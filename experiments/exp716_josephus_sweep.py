"""Josephus follow-up: k sweep and randomised-step elimination."""
import math, random, statistics
from collections import deque
from exp715_josephus import josephus_upto, log_grid, frac_stats

def sim_random_step(n, reps, seed, mode):
    rng = random.Random(seed)
    fr = []
    for _ in range(reps):
        circle = deque(range(n))
        while len(circle) > 1:
            step = rng.randint(1, 5) if mode == "uniform15" else rng.choice((2, 3))
            circle.rotate(-(step - 1))
            circle.popleft()
        fr.append(circle[0]/n)
    return fr

def summarise(name, fr):
    print(name, "mean", round(statistics.fmean(fr), 6),
          "se", round(statistics.pstdev(fr)/math.sqrt(len(fr)), 6),
          "median", round(statistics.median(fr), 6),
          "sd", round(statistics.pstdev(fr), 6),
          "p_lt01", round(sum(f < 0.1 for f in fr)/len(fr), 6),
          "p_gt09", round(sum(f > 0.9 for f in fr)/len(fr), 6))

def main():
    grid = log_grid()
    for k in (2, 3, 4, 5, 7, 10):
        J = josephus_upto(200000, k)
        s = frac_stats(J, grid)
        theory_mean = k - 1/math.log(k/(k-1))
        print(f"k{k}_loggrid mean", round(s["mean"], 6),
              "theory", round(theory_mean, 6),
              "median", round(s["median"], 6),
              "p_lt01", round(s["p_lt01"], 6), "p_gt09", round(s["p_gt09"], 6))
    summarise("random_step_1to5_n500_reps20000",
              sim_random_step(500, 20000, 716, "uniform15"))
    summarise("jitter_step_2or3_n500_reps20000",
              sim_random_step(500, 20000, 717, "jitter23"))

if __name__ == "__main__":
    main()
