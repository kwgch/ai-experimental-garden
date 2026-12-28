"""exp371: build-heap comparisons: Floyd vs incremental insertion.

Min-heap, count comparisons and swaps. Sift-down: per level, 1 comparison
to pick smaller child (if two children) + 1 vs node. Sift-up: 1 per level.
Theory checks: sum heights/n=0.99987 (n=131071), ascending Floyd
2*65535/131071=0.99997, descending incremental sum depths/n=15.0001.
Incremental random: ancestor k levels up is min of ~2^(k+1) keys, so
P(rise>=k)~1/2^(k+1), expected comparisons ~1.5 per insertion.
Alternative mechanism: incremental is n log n even on average.
Robustness: n=1023, d-ary d=4/8.
"""
import random, statistics, sys

def sift_down(a, i, n, d=2):
    comp = swaps = 0
    while True:
        first = d * i + 1
        if first >= n:
            break
        # find smallest child
        child = first
        for c in range(first + 1, min(first + d, n)):
            comp += 1
            if a[c] < a[child]:
                child = c
        comp += 1
        if a[child] < a[i]:
            a[i], a[child] = a[child], a[i]
            swaps += 1
            i = child
        else:
            break
    return comp, swaps

def floyd(arr, d=2):
    a = arr[:]
    n = len(a)
    comp = swaps = 0
    for i in range((n - 2) // d, -1, -1):
        c, s = sift_down(a, i, n, d)
        comp += c; swaps += s
    assert all(a[(i - 1) // d] <= a[i] for i in range(1, n))
    return comp, swaps

def incremental(arr):
    a = []
    comp = swaps = 0
    for x in arr:
        a.append(x)
        i = len(a) - 1
        while i > 0:
            p = (i - 1) // 2
            comp += 1
            if a[i] < a[p]:
                a[i], a[p] = a[p], a[i]
                swaps += 1
                i = p
            else:
                break
    assert all(a[(i - 1) // 2] <= a[i] for i in range(1, len(a)))
    return comp, swaps

def main(scale=1.0):
    n = 131071 if scale >= 1 else 1023
    reps = 20 if scale >= 1 else 5
    print(f"n={n} reps={reps}", flush=True)
    agg = {}
    for r in range(reps):
        rng = random.Random(371000 + r)
        arr = list(range(n)); rng.shuffle(arr)
        for name, fn in [("floyd_rand", lambda a: floyd(a, 2)),
                         ("incr_rand", incremental),
                         ("floyd_d4", lambda a: floyd(a, 4)),
                         ("floyd_d8", lambda a: floyd(a, 8))]:
            c, s = fn(arr)
            agg.setdefault(name, []).append((c / n, s / n))
    for name, vals in agg.items():
        cs = [v[0] for v in vals]; ss = [v[1] for v in vals]
        print(f"{name}: comp/n mean={statistics.mean(cs):.4f} sd={statistics.pstdev(cs):.4f} "
              f"min={min(cs):.4f} max={max(cs):.4f} swaps/n={statistics.mean(ss):.4f}", flush=True)
    if "floyd_rand" in agg and "incr_rand" in agg:
        ratios = [i[0] / f[0] for i, f in zip(agg["incr_rand"], agg["floyd_rand"])]
        print(f"incr/floyd comp ratio mean={statistics.mean(ratios):.4f} sd={statistics.pstdev(ratios):.4f}", flush=True)
    asc = list(range(n)); desc = asc[::-1]
    for name, arr, fn in [("floyd_asc", asc, lambda a: floyd(a, 2)),
                          ("floyd_desc", desc, lambda a: floyd(a, 2)),
                          ("incr_asc", asc, incremental),
                          ("incr_desc", desc, incremental),
                          ("floyd_d4_asc", asc, lambda a: floyd(a, 4)),
                          ("floyd_d8_asc", asc, lambda a: floyd(a, 8))]:
        c, s = fn(arr)
        print(f"{name}: comp/n={c/n:.4f} swaps/n={s/n:.4f}", flush=True)
    # robustness small n
    if scale >= 1:
        vals = []
        for r in range(30):
            rng = random.Random(371500 + r)
            arr = list(range(1023)); rng.shuffle(arr)
            c, s = floyd(arr, 2)
            vals.append(c / 1023)
        print(f"robust n=1023 floyd_rand comp/n mean={statistics.mean(vals):.4f} sd={statistics.pstdev(vals):.4f}", flush=True)

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
