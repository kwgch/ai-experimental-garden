"""exp360: exponential-model CDF transform under distribution misspecification.

Interpolation search on sorted keys transformed by:
  model      : 1-exp(-x/mean_hat) from sample mean only
  empirical  : piecewise-linear sample CDF (saturates outside sample range)
  emp+fb     : empirical, but binary search when query outside sample range
  selector   : KS distance sample vs fitted exp; >1.36/sqrt(m) -> emp+fb else model
Distributions: exp(1) control, mixture .9Exp(1)+.1Exp(10), Pareto a=2 xmin=1,
lognormal sigma=1. n=50000 keys, 5000 queries, 4 seeds, m=100/1000 (+10000 exp).
Scale via env EXP360_SCALE.
"""
import bisect, math, os, random, statistics

SCALE = float(os.environ.get("EXP360_SCALE", "1"))
N = max(5000, int(50000 * SCALE))
Q = max(500, int(5000 * SCALE))
SEEDS = 4 if SCALE >= 0.5 else 2

def draw(rng, dist):
    u = rng.random()
    if dist == "exp":
        return -math.log(1 - u)
    if dist == "mixture":
        return -math.log(1 - rng.random()) * (10.0 if rng.random() < 0.1 else 1.0)
    if dist == "pareto":
        return (1 - u) ** -0.5
    if dist == "lognormal":
        return math.exp(rng.gauss(0, 1))
    raise ValueError(dist)

def interp_probes(keys, tkeys, tq, q):
    """Interpolation search on original keys; position estimated from
    transformed values (mirrors exp356: saturated tq=0/1 crawls 1 by 1)."""
    lo, hi, probes = 0, len(keys) - 1, 0
    while lo <= hi:
        probes += 1
        if probes > 200000:
            break
        vlo, vhi = tkeys[lo], tkeys[hi]
        if vhi <= vlo:
            pos = lo
        else:
            frac = (tq - vlo) / (vhi - vlo)
            frac = min(1.0, max(0.0, frac))
            pos = lo + int(frac * (hi - lo))
        if keys[pos] < q:
            lo = pos + 1
        elif keys[pos] > q:
            hi = pos - 1
        else:
            return probes, pos
    return probes, lo

def binary_probes(keys, q):
    lo, hi, probes = 0, len(keys) - 1, 0
    while lo <= hi:
        probes += 1
        mid = (lo + hi) // 2
        if keys[mid] < q:
            lo = mid + 1
        elif keys[mid] > q:
            hi = mid - 1
        else:
            return probes
    return probes

def emp_transform(sample_sorted, x):
    """Piecewise-linear empirical CDF through (sample_i, (i+0.5)/m), saturated."""
    m = len(sample_sorted)
    if x <= sample_sorted[0]:
        return 0.0
    if x >= sample_sorted[-1]:
        return 1.0
    i = bisect.bisect_right(sample_sorted, x) - 1
    x0, x1 = sample_sorted[i], sample_sorted[i + 1]
    y0, y1 = (i + 0.5) / m, (i + 1.5) / m
    if x1 <= x0:
        return y0
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

def ks_distance(sample_sorted, mean_hat):
    m = len(sample_sorted)
    d = 0.0
    for i, x in enumerate(sample_sorted):
        f = 1 - math.exp(-x / mean_hat)
        d = max(d, abs((i + 1) / m - f), abs(i / m - f))
    return d

def run(dist, m):
    methods = ["model", "empirical", "emp+fb", "selector"]
    agg = {k: {"mean": [], "median": [], "max": []} for k in methods}
    ks_list, sel_model = [], 0
    for seed in range(SEEDS):
        rng = random.Random(360000 + sum(ord(c)*131 for c in dist) + m + seed * 7919)
        keys = sorted(draw(rng, dist) for _ in range(N))
        queries = [draw(rng, dist) for _ in range(Q)]
        sample = sorted(draw(rng, dist) for _ in range(m))
        mean_hat = statistics.mean(sample)
        ks = ks_distance(sample, mean_hat)
        ks_list.append(ks)
        use_model = ks <= 1.36 / math.sqrt(m)
        sel_model += use_model
        tmodel = [1 - math.exp(-x / mean_hat) for x in keys]
        temp = [emp_transform(sample, x) for x in keys]
        per = {k: [] for k in methods}
        for q in queries:
            p_model, _ = interp_probes(keys, tmodel, 1 - math.exp(-q / mean_hat), q)
            tq = emp_transform(sample, q)
            p_emp, _ = interp_probes(keys, temp, tq, q)
            if q < sample[0] or q > sample[-1]:
                p_fb = binary_probes(keys, q)
            else:
                p_fb = p_emp
            per["model"].append(p_model)
            per["empirical"].append(p_emp)
            per["emp+fb"].append(p_fb)
            per["selector"].append(p_model if use_model else p_fb)
        for k in methods:
            v = per[k]
            agg[k]["mean"].append(statistics.mean(v))
            agg[k]["median"].append(statistics.median(v))
            agg[k]["max"].append(max(v))
    print(f"{dist} m={m}: KS med={statistics.median(ks_list):.4f} "
          f"range[{min(ks_list):.4f},{max(ks_list):.4f}] selector_model={sel_model}/{SEEDS}")
    for k in methods:
        a = agg[k]
        print(f"  {k}: mean_of_means={statistics.mean(a['mean']):.3f} "
              f"seed_means={[round(x,2) for x in a['mean']]} "
              f"median_med={statistics.median(a['median']):.1f} max_max={max(a['max'])}",
              flush=True)
    return agg, ks_list

def main():
    for dist in ["exp", "mixture", "pareto", "lognormal"]:
        for m in [100, 1000]:
            run(dist, m)
    run("exp", 10000)

if __name__ == "__main__":
    main()
