"""exp282 (Uncertainty281): BF/FF waste ratio at n=80000 and FFD gain
boundary over item-size exponent beta (X=U^beta). FF segment tree and
BF sorted-remaining copied from exp279 (same algorithms)."""
import bisect, random, statistics, sys

def first_fit(items):
    cap = 1
    while cap < len(items):
        cap *= 2
    tree = [0.0] * (2 * cap)
    nbins = 0
    for x in items:
        if tree[1] < x:
            idx = nbins; nbins += 1; rem = 1.0 - x
        else:
            i = 1
            while i < cap:
                i = 2 * i if tree[2 * i] >= x else 2 * i + 1
            idx = i - cap; rem = tree[cap + idx] - x
        j = cap + idx; tree[j] = rem; j //= 2
        while j:
            tree[j] = max(tree[2 * j], tree[2 * j + 1]); j //= 2
    return nbins

def best_fit(items):
    rems = []
    for x in items:
        i = bisect.bisect_left(rems, x)
        if i == len(rems):
            bisect.insort(rems, 1.0 - x)
        else:
            r = rems.pop(i); bisect.insort(rems, r - x)
    return len(rems)

def ffd(items):
    return first_fit(sorted(items, reverse=True))

def run_uniform(n, trials, rng, label):
    ff_w, bf_w, ratios = [], [], []
    for _ in range(trials):
        items = [rng.random() for _ in range(n)]
        total = sum(items)
        fw = first_fit(items) - total
        bw = best_fit(items) - total
        ff_w.append(fw); bf_w.append(bw); ratios.append(bw / fw)
    print(f"{label} n={n} trials={trials}: FF waste mean={statistics.mean(ff_w):.1f} "
          f"sd={statistics.stdev(ff_w):.1f} se={statistics.stdev(ff_w)/trials**0.5:.1f} | "
          f"BF waste mean={statistics.mean(bw_list:=bf_w):.1f} sd={statistics.stdev(bf_w):.1f} | "
          f"BF/FF ratio mean={statistics.mean(ratios):.4f} median={statistics.median(ratios):.4f} "
          f"sd={statistics.stdev(ratios):.4f}", flush=True)

def run_beta(beta, n, trials, rng):
    ff_r, ffd_r, gains = [], [], []
    for _ in range(trials):
        items = [rng.random() ** beta for _ in range(n)]
        total = sum(items)
        fr = first_fit(items) / total
        dr = ffd(items) / total
        ff_r.append(fr); ffd_r.append(dr); gains.append(fr - dr)
    print(f"beta={beta} n={n} trials={trials}: mean_size={1/(beta+1):.3f} "
          f"P(>0.5)={1-0.5**(1/beta):.3f} FF ratio={statistics.mean(ff_r):.4f} "
          f"FFD ratio={statistics.mean(ffd_r):.4f} sd={statistics.stdev(ffd_r):.4f} "
          f"gain={statistics.mean(gains):.4f}", flush=True)

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    rng = random.Random(20261227)
    if smoke:
        run_uniform(2000, 3, rng, "smoke uniform")
        run_beta(0.5, 2000, 3, rng)
        sys.exit(0)
    run_uniform(80000, 10, rng, "uniform")
    rng2 = random.Random(777)
    run_uniform(80000, 5, rng2, "uniform alt-seed")
    for beta in [2.0, 1.0, 0.7, 0.5, 0.35, 0.25]:
        run_beta(beta, 20000, 20, rng)
    # ascending input robustness
    ratios = []
    for _ in range(20):
        items = sorted(rng.random() for _ in range(20000))
        ratios.append(first_fit(items) / sum(items))
    print(f"ascending U[0,1] n=20000: FF ratio mean={statistics.mean(ratios):.4f} "
          f"sd={statistics.stdev(ratios):.4f}", flush=True)
