"""exp639: parking functions. n spots, m cars, uniform preferences, forward linear probing."""
import random, statistics

def park(prefs, n, circle=False):
    """Return (parked_count, total_displacement, max_displacement). Spots 0..n-1, prefs in range."""
    occ = [False]*n
    parked = total = mx = 0
    for p in prefs:
        s = p
        steps = 0
        while steps < n and occ[s]:
            steps += 1
            s = p + steps
            if circle:
                s %= n
            elif s >= n:
                break
        if steps < n and s < n and not occ[s]:
            occ[s] = True
            d = steps if circle else s - p
            parked += 1; total += d; mx = max(mx, d)
    return parked, total, mx

def success_sorted(prefs):
    """Parking-function criterion: sorted prefs a_i (0-indexed) <= i for all i."""
    return all(a <= i for i, a in enumerate(sorted(prefs)))

def run(n=100, m=100, reps=20000, seed=639, mode="uniform"):
    rng = random.Random(seed)
    succ = 0; cond_total = []; cond_max = []; parked_counts = []
    for _ in range(reps):
        if mode == "uniform":
            prefs = [rng.randrange(n) for _ in range(m)]
        elif mode == "distinct":
            prefs = list(range(n)); rng.shuffle(prefs); prefs = prefs[:m]
        elif mode == "concentrated":
            prefs = [rng.randrange(n//2) for _ in range(m)]
        elif mode == "circle":
            prefs = [rng.randrange(n) for _ in range(m)]
        parked, total, mx = park(prefs, n, circle=(mode == "circle"))
        parked_counts.append(parked)
        if parked == m:
            succ += 1; cond_total.append(total); cond_max.append(mx)
    out = dict(n=n, m=m, reps=reps, mode=mode, success_rate=succ/reps, successes=succ,
               parked_mean=statistics.mean(parked_counts), parked_median=statistics.median(parked_counts))
    if cond_total:
        out.update(cond_total_mean=statistics.mean(cond_total),
                   cond_total_median=statistics.median(cond_total),
                   cond_total_ratio=statistics.mean(cond_total)/n**1.5,
                   cond_total_median_ratio=statistics.median(cond_total)/n**1.5,
                   cond_max_mean=statistics.mean(cond_max),
                   cond_max_median=statistics.median(cond_max))
    return out

if __name__ == "__main__":
    for kw in [dict(), dict(m=90), dict(m=80), dict(mode="distinct"),
               dict(mode="circle"), dict(mode="concentrated")]:
        print(run(**kw), flush=True)
