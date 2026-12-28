"""exp389: open addressing probes vs distinct cache lines (Uncertainty353 cache part).
exp351 already measured probe counts (linear/quadratic/Robin Hood); new axis here is
distinct cache lines (line=8 or 16 slots) and double hashing as alternative.
Theory: linear unsucc 0.5(1+1/(1-a)^2), succ 0.5(1+1/(1-a));
double (uniform) unsucc 1/(1-a), succ -ln(1-a)/a.
Linear lines = 1+((h mod L)+probes-1)//L, mean over offset = 1+(probes-1)/L.
Unsucc lines crossover: 1+(0.5x^2-0.5)/L = x, x=1/(1-a): L=8 -> a=14/15, L=16 -> a=30/31.
Centre check: m, a, reps explicit; mean/median separated (heavy tail: mean >> median);
rep-to-rep sd of headline means printed.
"""
import math, os, random
from statistics import mean, median, pstdev

SCALE = float(os.environ.get("SCALE", "1"))

def build(hashes, steps, m, mode):
    """Return (occupancy bytearray, insertion probes list, succ lines8 list, succ lines16 list)."""
    occ = bytearray(m)
    probes_all, lines8_all, lines16_all = [], [], []
    for h, st in zip(hashes, steps):
        pos, probes = h, 1
        seen8, seen16 = {pos // 8}, {pos // 16}
        i = 0
        while occ[pos]:
            i += 1
            if mode == "linear":
                pos = (h + i) % m
            elif mode == "double":
                pos = (h + i * st) % m
            else:  # quadratic triangular
                pos = (h + i * (i + 1) // 2) % m
            probes += 1
            if mode != "linear":
                seen8.add(pos // 8); seen16.add(pos // 16)
        occ[pos] = 1
        probes_all.append(probes)
        if mode == "linear":
            lines8_all.append(1 + ((h % 8) + probes - 1) // 8)
            lines16_all.append(1 + ((h % 16) + probes - 1) // 16)
        else:
            lines8_all.append(len(seen8)); lines16_all.append(len(seen16))
    return occ, probes_all, lines8_all, lines16_all

def unsuccessful(occ, m, mode, rng, trials):
    probes_all, lines8_all, lines16_all = [], [], []
    for _ in range(trials):
        h = rng.randrange(m); st = rng.randrange(m // 2) * 2 + 1
        pos, probes, i = h, 1, 0
        seen8, seen16 = {pos // 8}, {pos // 16}
        while occ[pos]:
            i += 1
            if mode == "linear":
                pos = (h + i) % m
            elif mode == "double":
                pos = (h + i * st) % m
            else:
                pos = (h + i * (i + 1) // 2) % m
            probes += 1
            if mode != "linear":
                seen8.add(pos // 8); seen16.add(pos // 16)
        probes_all.append(probes)
        if mode == "linear":
            lines8_all.append(1 + ((h % 8) + probes - 1) // 8)
            lines16_all.append(1 + ((h % 16) + probes - 1) // 16)
        else:
            lines8_all.append(len(seen8)); lines16_all.append(len(seen16))
    return probes_all, lines8_all, lines16_all

def max_cluster(occ, m):
    best = cur = 0
    for v in occ + occ:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return min(best, m)

def run(m, a, reps, trials, seed0=389):
    n = int(a * m)
    agg = {}
    clusters = []
    for rep in range(reps):
        rng = random.Random(seed0 * 1000 + rep)
        hashes = [rng.randrange(m) for _ in range(n)]
        steps = [rng.randrange(m // 2) * 2 + 1 for _ in range(n)]
        for mode in ("linear", "double", "quad"):
            occ, sp, sl8, sl16 = build(hashes, steps, m, mode)
            up, ul8, ul16 = unsuccessful(occ, m, mode, rng, trials)
            if mode == "linear":
                clusters.append(max_cluster(occ, m))
            d = agg.setdefault(mode, {k: [] for k in
                ("succ_p", "succ_p_med", "succ_l8", "unsucc_p", "unsucc_p_med",
                 "unsucc_l8", "unsucc_l16")})
            d["succ_p"].append(mean(sp)); d["succ_p_med"].append(median(sp))
            d["succ_l8"].append(mean(sl8))
            d["unsucc_p"].append(mean(up)); d["unsucc_p_med"].append(median(up))
            d["unsucc_l8"].append(mean(ul8)); d["unsucc_l16"].append(mean(ul16))
    for mode, d in agg.items():
        print(f"m={m} a={a} mode={mode} succ_p={mean(d['succ_p']):.3f}(sd{pstdev(d['succ_p']):.3f}) "
              f"succ_med={mean(d['succ_p_med']):.1f} succ_l8={mean(d['succ_l8']):.3f} "
              f"unsucc_p={mean(d['unsucc_p']):.3f}(sd{pstdev(d['unsucc_p']):.3f}) "
              f"unsucc_med={mean(d['unsucc_p_med']):.1f} unsucc_l8={mean(d['unsucc_l8']):.3f} "
              f"unsucc_l16={mean(d['unsucc_l16']):.3f}", flush=True)
    print(f"m={m} a={a} linear_max_cluster_mean={mean(clusters):.1f} max={max(clusters)}", flush=True)
    return agg

def main():
    reps = 6 if SCALE >= 0.5 else 2
    trials = 8000 if SCALE >= 0.5 else 2000
    for a in (0.5, 0.7, 0.9, 0.95):
        run(131072, a, reps, trials)
    run(8192, 0.9, reps, trials)  # robustness: finite m

if __name__ == "__main__":
    main()
