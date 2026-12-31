"""Transfer E x I: power-of-d-choices load balancing, n bins, m balls."""
import numpy as np


def run_choices(choices, n):
    """Greedy least-loaded among each row's candidates (ties: first)."""
    loads = [0] * n
    for row in choices:
        best = row[0]
        bl = loads[best]
        for c in row[1:]:
            if loads[c] < bl:
                best, bl = c, loads[c]
        loads[best] += 1
    return loads


def perfect_greedy(n, m):
    loads = [0] * n
    for i in range(m):
        loads[i % n] += 1  # round-robin = global least-loaded up to ties
    return loads


def simulate(n=10000, m=None, d=2, reps=300, seed=683):
    m = n if m is None else m
    rng = np.random.default_rng(seed)
    maxs, empties, sds, frac5 = [], [], [], []
    for _ in range(reps):
        if d == 1:
            picks = rng.integers(0, n, size=m)
            loads = np.bincount(picks, minlength=n)
        else:
            choices = rng.integers(0, n, size=(m, d)).tolist()
            loads = np.array(run_choices(choices, n))
        maxs.append(loads.max())
        empties.append((loads == 0).mean())
        sds.append(loads.std())
        frac5.append((loads >= 5).mean())
    maxs = np.array(maxs, dtype=float)
    return {
        "max_mean": float(maxs.mean()), "max_se": float(maxs.std() / np.sqrt(reps)),
        "max_median": float(np.median(maxs)),
        "p_max_ge7": float((maxs >= 7).mean()), "p_max_ge8": float((maxs >= 8).mean()),
        "empty": float(np.mean(empties)), "load_sd": float(np.mean(sds)),
        "frac_ge5": float(np.mean(frac5)),
    }


if __name__ == "__main__":
    for d in (1, 2, 3):
        print(f"d={d} m=n", simulate(d=d, seed=683 + d))
    pg = perfect_greedy(10000, 10000)
    print("perfect_greedy max", max(pg), "empty", sum(1 for x in pg if x == 0))
    for d in (1, 2):
        print(f"d={d} m=2n", simulate(m=20000, d=d, seed=690 + d))
