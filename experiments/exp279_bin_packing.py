"""exp279: bin packing heuristics on uniform items.
NF / FF (segment tree) / BF (sorted remaining) / FFD.
Headline: bins vs total size (lower bound), waste scaling in n."""
import bisect, random, statistics, sys

def next_fit(items):
    bins = 1
    rem = 1.0
    for x in items:
        if x <= rem:
            rem -= x
        else:
            bins += 1
            rem = 1.0 - x
    return bins

def first_fit(items):
    # segment tree over bin remaining capacities (max), bins created in order
    cap = 1
    while cap < len(items):
        cap *= 2
    tree = [0.0] * (2 * cap)
    nbins = 0
    for x in items:
        if tree[1] < x:  # no open bin fits
            idx = nbins
            nbins += 1
            rem = 1.0 - x
        else:
            i = 1
            while i < cap:
                i = 2 * i if tree[2 * i] >= x else 2 * i + 1
            idx = i - cap
            rem = tree[cap + idx] - x
        j = cap + idx
        tree[j] = rem
        j //= 2
        while j:
            tree[j] = max(tree[2 * j], tree[2 * j + 1])
            j //= 2
    return nbins

def best_fit(items):
    rems = []  # sorted remaining capacities
    for x in items:
        i = bisect.bisect_left(rems, x)
        if i == len(rems):
            bisect.insort(rems, 1.0 - x)
        else:
            r = rems.pop(i)
            bisect.insort(rems, r - x)
    return len(rems)

def first_fit_decreasing(items):
    return first_fit(sorted(items, reverse=True))

def trial(n, hi, rng):
    items = [rng.random() * hi for _ in range(n)]
    total = sum(items)
    return {
        "total": total,
        "nf": next_fit(items),
        "ff": first_fit(items),
        "bf": best_fit(items),
        "ffd": first_fit_decreasing(items),
    }

def summarize(label, rows, n):
    def ms(key, f=lambda r: r):
        vals = [f(r[key]) if key else f(r) for r in rows]
        m = statistics.mean(vals)
        sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return m, sd, sd / len(vals) ** 0.5
    print(label, "n", n, "trials", len(rows), flush=True)
    for name in ["nf", "ff", "bf", "ffd"]:
        m, sd, se = ms(name)
        ratio = statistics.mean([r[name] / r["total"] for r in rows])
        waste = statistics.mean([r[name] - r["total"] for r in rows])
        print(f"  {name}: bins={m:.1f} sd={sd:.1f} se={se:.2f} bins/n={m/n:.4f} "
              f"bins/total={ratio:.4f} waste={waste:.1f}", flush=True)
    print("  bf_waste/ff_waste=",
          round(statistics.mean([(r["bf"] - r["total"]) / (r["ff"] - r["total"]) for r in rows]), 4),
          "nf_fill=", round(statistics.mean([r["total"] / r["nf"] for r in rows]), 4), flush=True)
    return {name: statistics.mean([r[name] - r["total"] for r in rows]) for name in ["nf", "ff", "bf", "ffd"]}

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    rng = random.Random(20261227)
    if smoke:
        summarize("smoke U[0,1]", [trial(2000, 1.0, rng) for _ in range(5)], 2000)
        sys.exit(0)
    w_small = summarize("U[0,1]", [trial(2000, 1.0, rng) for _ in range(100)], 2000)
    w_big = summarize("U[0,1]", [trial(20000, 1.0, rng) for _ in range(30)], 20000)
    print("ff waste ratio n20000/n2000 =", round(w_big["ff"] / w_small["ff"], 3), flush=True)
    # alternate seed check for headline NF/FF
    rng2 = random.Random(777)
    summarize("U[0,1] alt-seed", [trial(20000, 1.0, rng2) for _ in range(10)], 20000)
    summarize("U[0,0.1] small items", [trial(20000, 0.1, rng) for _ in range(20)], 20000)
    # adversarial blocks: 0.6 x n/2 then 0.35 x n/2
    n = 20000
    items = [0.6] * (n // 2) + [0.35] * (n // 2)
    print("blocks 0.6/0.35: total", sum(items), "nf", next_fit(items),
          "ff", first_fit(items), "bf", best_fit(items), "ffd", first_fit_decreasing(items), flush=True)
    # robustness: beta-ish skewed sizes via sqrt(U) (large items common)
    rows = []
    for _ in range(20):
        items = [rng.random() ** 0.5 for _ in range(20000)]
        total = sum(items)
        rows.append({"total": total, "nf": next_fit(items), "ff": first_fit(items),
                     "bf": best_fit(items), "ffd": first_fit_decreasing(items)})
    summarize("sqrt(U) skewed", rows, 20000)
