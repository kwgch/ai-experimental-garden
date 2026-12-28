"""exp374: heapsort total comparisons vs arity d (follow-up Uncertainty373).

Extraction dominates: per level d comparisons (d-1 to pick smallest child
+1 vs node), levels ~ (ln m)/ln d, average ln m over extractions ~ ln n-1.
Centre checks (script-verified): n=131071, ln n-1=10.783; d/ln d:
d2/d4=2.885 ->31.11/n, d3=2.731->29.45/n, d8=3.847->41.49/n,
d32=9.233->99.57/n. Build adds d2=1.88, d8=1.14 (exp371).
Alternative mechanism: bottom-up heapsort (descend to leaf picking child,
then bubble up) ~15.56/n descent + short bubble. Robustness: n=1023,
ascending input. Swaps scale as levels, i.e. 1/ln d.
"""
import os, random, statistics

SCALE = float(os.environ.get("SCALE", "1"))

def sift_down(a, i, m, d):
    comp = swaps = 0
    while True:
        first = d * i + 1
        if first >= m:
            break
        child = first
        for c in range(first + 1, min(first + d, m)):
            comp += 1
            if a[c] < a[child]:
                child = c
        comp += 1
        if a[child] < a[i]:
            a[i], a[child] = a[child], a[i]
            swaps += 1; i = child
        else:
            break
    return comp, swaps

def build(a, d):
    comp = swaps = 0
    for i in range((len(a) - 2) // d, -1, -1):
        c, s = sift_down(a, i, len(a), d)
        comp += c; swaps += s
    return comp, swaps

def heapsort(arr, d):
    a = list(arr); n = len(a)
    comp, swaps = build(a, d)
    bc, bs = comp, swaps
    out = []
    for m in range(n, 0, -1):
        out.append(a[0])
        if m > 1:
            a[0] = a[m - 1]
            c, s = sift_down(a, 0, m - 1, d)
            comp += c; swaps += s
    return out, comp, swaps, bc, bs

def bottom_up_heapsort(arr):
    a = list(arr); n = len(a)
    comp, swaps = build(a, 2)
    bc = comp; moves = 0
    out = []
    for m in range(n, 0, -1):
        out.append(a[0])
        if m == 1:
            break
        x = a[m - 1]; hole = 0; size = m - 1
        while True:
            first = 2 * hole + 1
            if first >= size:
                break
            child = first
            if first + 1 < size:
                comp += 1
                if a[first + 1] < a[first]:
                    child = first + 1
            a[hole] = a[child]; moves += 1; hole = child
        while hole > 0:
            parent = (hole - 1) // 2
            comp += 1
            if a[parent] > x:
                a[hole] = a[parent]; moves += 1; hole = parent
            else:
                break
        a[hole] = x
    return out, comp, moves, bc

def run(arr, label):
    n = len(arr); res = {}
    for d in (2, 3, 4, 8, 16, 32):
        out, comp, swaps, bc, bs = heapsort(arr, d)
        assert out == sorted(arr)
        res[d] = (comp / n, swaps / n)
        print(f"{label} d={d} comp/n={comp/n:.3f} swaps/n={swaps/n:.3f} "
              f"build_comp/n={bc/n:.3f}")
    out, comp, moves, bc = bottom_up_heapsort(arr)
    assert out == sorted(arr)
    print(f"{label} bottom-up d=2 comp/n={comp/n:.3f} moves/n={moves/n:.3f} "
          f"build_comp/n={bc/n:.3f}")
    return res

def main():
    n = int(131071 * SCALE) or 1023
    reps = 3
    print(f"n={n} reps={reps}")
    agg = {}
    for r in range(reps):
        rng = random.Random(2000 + r)
        arr = [rng.random() for _ in range(n)]
        res = run(arr, f"random rep{r}")
        for d, v in res.items():
            agg.setdefault(d, []).append(v)
    for d in sorted(agg):
        comps = [v[0] for v in agg[d]]; swaps = [v[1] for v in agg[d]]
        print(f"SUMMARY random d={d} comp/n mean={statistics.mean(comps):.3f} "
              f"sd={statistics.pstdev(comps):.3f} swaps/n mean={statistics.mean(swaps):.3f}")
    run(list(range(n)), "ascending")
    rng = random.Random(99)
    run([rng.random() for _ in range(1023)], "random n=1023")

if __name__ == "__main__":
    main()
