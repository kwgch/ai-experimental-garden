"""exp344: median-of-medians adversarial rank (Uncertainty343) + introselect.

MoM pivot: contiguous groups of g, group median (upper for even counts
of medians), pivot = median of medians. Adversarial arrangement makes
the 0.3 guarantee (g=5) tight; shuffling the same multiset restores 0.5.
Comparison counting: insertion sort inside groups + partition compares.
"""
import math, os, random, statistics

SCALE = float(os.environ.get("EXP344_SCALE", "1"))

def reps(n):
    return max(20, int(n * SCALE))

def insertion_sort_count(a):
    a = list(a); comp = 0
    for i in range(1, len(a)):
        x, j = a[i], i - 1
        while j >= 0:
            comp += 1
            if a[j] > x:
                a[j + 1] = a[j]; j -= 1
            else:
                break
        a[j + 1] = x
    return a, comp

def mom_pivot(a, g=5):
    """Standard MoM: exact median (upper) of group medians, selected
    recursively. Return (pivot value, comparisons)."""
    if len(a) <= g:
        s, c = insertion_sort_count(a)
        return s[len(s) // 2], c
    medians, comp = [], 0
    for i in range(0, len(a) - g + 1, g):
        s, c = insertion_sort_count(a[i:i + g])
        comp += c
        medians.append(s[g // 2])
    p, c = mom_select(medians, len(medians) // 2, g)
    return p, comp + c

def adversarial(n, g):
    """Half groups: (g//2+1) small + rest huge; half groups: all medium.
    Pivot = small; fraction <= pivot = ((g//2+1)/2)/g."""
    half = g // 2 + 1
    a = []
    groups = n // g
    small = medium = huge = 0
    for gi in range(groups):
        if gi % 2 == 0:  # type A: half distinct small, rest distinct huge
            grp = []
            for _ in range(half):
                grp.append(small); small += 1
            for _ in range(g - half):
                grp.append(2_000_000 + huge); huge += 1
            a += grp
        else:  # type B: g distinct mediums in a disjoint increasing block
            a += [1_000_000 + medium + j for j in range(g)]
            medium += g
    return a

def adversarial_mirror(n, g):
    return [-x for x in adversarial(n, g)]

def frac_le(a, p):
    return sum(1 for x in a if x <= p) / len(a)

def mom_select(a, k, g=5):
    """Select k-th smallest (0-indexed); return (value, comparisons)."""
    a = list(a); comp = 0
    while True:
        if len(a) <= g:
            s, c = insertion_sort_count(a)
            return s[k], comp + c
        p, c = mom_pivot(a, g)
        comp += c
        lo = [x for x in a if x < p]
        eq = [x for x in a if x == p]
        hi = [x for x in a if x > p]
        comp += len(a)  # partition comparisons (one per element, approx)
        if k < len(lo):
            a = lo
        elif k < len(lo) + len(eq):
            return p, comp
        else:
            k -= len(lo) + len(eq)
            a = hi

def quickselect(a, k, rng=None, intro=False):
    """Pivot: first element if rng None else random. intro: switch to
    MoM pivot after depth > 2*floor(log2 n0). Returns (value, comp, switched)."""
    a = list(a); comp = 0; depth = 0; switched = False
    limit = 2 * int(math.log2(max(2, len(a))))
    while True:
        if len(a) == 1:
            return a[0], comp, switched
        if intro and depth > limit:
            p, c = mom_pivot(a, 5)
            comp += c; switched = True
        elif rng is None:
            p = a[0]
        else:
            p = a[rng.randrange(len(a))]
        lo = [x for x in a if x < p]
        eq = [x for x in a if x == p]
        hi = [x for x in a if x > p]
        comp += len(a) - 1
        depth += 1
        if k < len(lo):
            a = lo
        elif k < len(lo) + len(eq):
            return p, comp, switched
        else:
            k -= len(lo) + len(eq)
            a = hi

def main():
    rng = random.Random(1344)
    n = 10000
    # Q1/Q3/Q4 adversarial ranks
    for g in (3, 5, 7, 9):
        a = adversarial(n - n % (2 * g), g)
        p, _ = mom_pivot(a, g)
        print(f"adversarial g={g} n={len(a)} pivot={p} frac_le={frac_le(a, p):.4f} "
              f"theory={(g//2+1)/(2*g):.4f}")
    a5 = adversarial(n, 5)
    pm, _ = mom_pivot(adversarial_mirror(n, 5), 5)
    print(f"adversarial_mirror g=5 pivot={pm} frac_le={frac_le(adversarial_mirror(n,5), pm):.4f}")
    # Q2 shuffled same multiset
    R = reps(200)
    fr = []
    for _ in range(R):
        b = list(a5); rng.shuffle(b)
        p, _ = mom_pivot(b, 5)
        fr.append(frac_le(b, p))
    print(f"shuffled_same_multiset reps={R} frac_le mean={statistics.mean(fr):.4f} "
          f"sd={statistics.stdev(fr):.4f} min={min(fr):.4f} max={max(fr):.4f}")
    # random distinct input pivot rank (exp341 replication)
    fr = []
    for _ in range(R):
        b = list(range(n)); rng.shuffle(b)
        p, _ = mom_pivot(b, 5)
        fr.append(frac_le(b, p))
    print(f"random_distinct reps={R} frac_le mean={statistics.mean(fr):.4f} "
          f"sd={statistics.stdev(fr):.4f} min={min(fr):.4f} max={max(fr):.4f}")
    # Q5 MoM select comparisons by group size, random input
    R = reps(100)
    for g in (3, 5, 7, 9):
        cs = []
        for _ in range(R):
            b = list(range(n)); rng.shuffle(b)
            _, c = mom_select(b, n // 2, g)
            cs.append(c / n)
        print(f"mom_select g={g} reps={R} comp/n mean={statistics.mean(cs):.3f} "
              f"se={statistics.stdev(cs)/math.sqrt(R):.3f} median={statistics.median(cs):.3f}")
    # Q6/Q7 sorted input
    ns = 5000
    _, c, _ = quickselect(list(range(ns)), ns // 2)
    print(f"sorted first_pivot n={ns} comp/n={c/ns:.1f} theory~{ns/2:.0f}")
    _, c, sw = quickselect(list(range(ns)), ns // 2, intro=True)
    print(f"sorted introselect n={ns} comp/n={c/ns:.2f} switched={sw}")
    # Q8 random input intro vs plain
    R = reps(200)
    ratios, switches = [], 0
    for _ in range(R):
        b = list(range(n)); rng.shuffle(b)
        seed = rng.randrange(10 ** 9)
        _, c1, _ = quickselect(b, n // 2, rng=random.Random(seed))
        _, c2, sw = quickselect(b, n // 2, rng=random.Random(seed), intro=True)
        ratios.append(c2 / c1); switches += sw
    print(f"random intro/plain reps={R} ratio_mean={statistics.mean(ratios):.3f} "
          f"ratio_median={statistics.median(ratios):.3f} switch_rate={switches/R:.3f}")

if __name__ == "__main__":
    main()
