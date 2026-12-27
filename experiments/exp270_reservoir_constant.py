"""exp270 (follow-up, Uncertainty269): constant-probability reservoir.

Variant: each item after the first k replaces a uniformly random slot with
probability p = c*k/N (instead of k/i). Resident hazard per step is p/k = c/N,
so origin-position density is proportional to exp(-c*(1-x)), x = t/N, and the
expected number originating in the first fraction f is k*exp(-c*(1-f)).
exp267 measured first-half 60.73/100; theory k*exp(-1/2) = 60.65.
Exact simulation via geometric gaps between replacement events.
"""
import math
import sys
import numpy as np


def trial_constant(rng, n_items, k, c=1.0):
    """Slots hold origin positions (1-based). Returns final slot positions."""
    slots = list(range(1, k + 1))
    p = c * k / n_items
    t = k
    while True:
        gap = rng.geometric(p)  # steps until next triggering item
        t += int(gap)
        if t > n_items:
            break
        slots[rng.integers(k)] = t
    return slots


def trial_standard(rng, n_items, k):
    slots = list(range(1, k + 1))
    for t in range(k + 1, n_items + 1):
        if rng.random() < k / t:
            slots[rng.integers(k)] = t
    return slots


def summarize(all_slots, n_items, k):
    fracs = [np.array(s, dtype=float) / n_items for s in all_slots]
    first_half = [float(np.sum(f <= 0.5)) for f in fracs]
    first_quarter = [float(np.sum(f <= 0.25)) for f in fracs]
    first_3q = [float(np.sum(f <= 0.75)) for f in fracs]
    mean_pos = [float(np.mean(f)) for f in fracs]
    median_pos = [float(np.median(f)) for f in fracs]
    trials = len(all_slots)
    def ms(v):
        return float(np.mean(v)), float(np.std(v)), float(np.std(v) / np.sqrt(trials))
    fh, fq, f3, mp, md = ms(first_half), ms(first_quarter), ms(first_3q), ms(mean_pos), ms(median_pos)
    return {
        "trials": trials, "k": k,
        "first_half_mean": fh[0], "first_half_sd": fh[1], "first_half_se": fh[2],
        "first_half_ratio": fh[0] / k,
        "first_quarter_mean": fq[0], "first_3q_mean": f3[0],
        "mean_pos": mp[0], "mean_pos_se": mp[2], "median_pos_mean": md[0],
    }


def run_constant(n_items, k, trials, seed, c=1.0):
    rng = np.random.default_rng(seed)
    return summarize([trial_constant(rng, n_items, k, c) for _ in range(trials)], n_items, k)


def main():
    smoke = "--smoke" in sys.argv
    n_items = 100000
    if smoke:
        print("smoke const", run_constant(n_items, 100, 50, 1))
        print("theory first_half", 100 * math.exp(-0.5))
        return
    print("const k=100", run_constant(n_items, 100, 5000, 270), flush=True)
    print("const k=100 alt-seed", run_constant(n_items, 100, 5000, 1270), flush=True)
    print("const k=1000", run_constant(n_items, 1000, 1000, 270), flush=True)
    print("const k=100 c=2", run_constant(n_items, 100, 5000, 270, c=2.0), flush=True)
    rng = np.random.default_rng(270)
    # standard reservoir: 300 trials (python loop over N each)
    print("standard k=100", summarize(
        [trial_standard(rng, n_items, 100) for _ in range(300)], n_items, 100), flush=True)
    print("theory: exp(-1/2)=%.4f exp(-3/4)=%.4f exp(-1/4)=%.4f mean_pos=1/e=%.4f median=1-ln2=%.4f"
          % (math.exp(-0.5), math.exp(-0.75), math.exp(-0.25), 1 / math.e, 1 - math.log(2)))


if __name__ == "__main__":
    main()
