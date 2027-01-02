#!/usr/bin/env python3
"""exp830: reverse-and-add scaling, merging into the 196 thread,
digit growth of 196, and base-2 variant. Follow-up to exp829."""
import statistics
from collections import Counter

CAP = 200


def steps_to_palindrome(n, cap=CAP, base=10):
    x = n
    for t in range(cap + 1):
        if base == 10:
            s = str(x)
            if s == s[::-1]:
                return t
            x = x + int(s[::-1])
        else:
            s = bin(x)[2:]
            if s == s[::-1]:
                return t
            x = x + int(s[::-1], 2)
    return None


def scale(N, cap=CAP, base=10):
    steps = {}
    unresolved = []
    for n in range(1, N + 1):
        t = steps_to_palindrome(n, cap, base)
        if t is None:
            unresolved.append(n)
        else:
            steps[n] = t
    vals = list(steps.values())
    max_steps = max(vals)
    return {
        "N": N, "base": base,
        "unresolved_rate": len(unresolved) / N,
        "unresolved": len(unresolved),
        "mean": statistics.mean(vals),
        "median": statistics.median(vals),
        "mean_over_median": statistics.mean(vals) / statistics.median(vals),
        "max_steps": max_steps,
        "argmax_first": min(n for n, t in steps.items() if t == max_steps),
        "unresolved_list": unresolved,
    }


def thread_values(seed, steps):
    vals = set()
    x = seed
    for _ in range(steps + 1):
        vals.add(x)
        s = str(x)
        x = x + int(s[::-1])
    return vals


def merges_into(n, thread, cap=CAP):
    x = n
    for _ in range(cap + 1):
        if x in thread:
            return True
        s = str(x)
        if s == s[::-1]:
            return False
        x = x + int(s[::-1])
    return x in thread


def digit_growth(seed=196, marks=(50, 100, 200, 500, 1000)):
    out = {}
    x = seed
    for t in range(max(marks) + 1):
        if t in marks:
            out[t] = len(str(x))
        s = str(x)
        x = x + int(s[::-1])
    return out


def main():
    for N in (100, 1000, 10000, 100000):
        s = scale(N)
        print(f"N={N} unresolved_rate={s['unresolved_rate']:.4f} "
              f"unresolved={s['unresolved']} mean={s['mean']:.3f} "
              f"median={s['median']} mean/median={s['mean_over_median']:.3f} "
              f"max={s['max_steps']} argmax={s['argmax_first']}")
    s10k = scale(10000)
    thread = thread_values(196, CAP)
    merged = [n for n in s10k["unresolved_list"] if merges_into(n, thread)]
    rest = [n for n in s10k["unresolved_list"] if n not in set(merged)]
    print(f"unresolved<=10000={len(s10k['unresolved_list'])} "
          f"merge_into_196={len(merged)} "
          f"frac={len(merged)/max(1,len(s10k['unresolved_list'])):.3f} "
          f"rest_first={rest[:20]}")
    thread879 = thread_values(879, CAP)
    merged879 = [n for n in s10k["unresolved_list"]
                 if merges_into(n, thread879)]
    either = set(merged) | set(merged879)
    print(f"merge_into_879={len(merged879)} "
          f"frac={len(merged879)/len(s10k['unresolved_list']):.3f} "
          f"either_196_or_879={len(either)} "
          f"frac={len(either)/len(s10k['unresolved_list']):.3f}")
    # cluster unresolved trajectories by overlap (union-find)
    unres = s10k["unresolved_list"]
    parent = {n: n for n in unres}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    owner = {}
    for n in unres:
        for v in thread_values(n, CAP):
            if v in owner:
                ra, rb = find(n), find(owner[v])
                if ra != rb:
                    parent[ra] = rb
            else:
                owner[v] = n
    clusters = Counter(find(n) for n in unres)
    sizes = sorted(clusters.values(), reverse=True)
    print(f"unresolved_threads={len(sizes)} sizes_top={sizes[:10]} "
          f"singletons={sum(1 for s in sizes if s == 1)}")
    g = digit_growth()
    print(f"196 digits by step: {g} "
          f"slope200-1000={(g[1000]-g[200])/800:.3f} digits/step")
    b2 = scale(10000, base=2)
    print(f"base2 N=10000 unresolved_rate={b2['unresolved_rate']:.4f} "
          f"unresolved={b2['unresolved']} mean={b2['mean']:.3f} "
          f"median={b2['median']} max={b2['max_steps']} "
          f"argmax={b2['argmax_first']} first_unresolved={b2['unresolved_list'][:10]}")
    # step distribution at 100k for the record
    dist = Counter()
    for n in range(1, 100001):
        t = steps_to_palindrome(n)
        dist[t if t is not None else -1] += 1
    print(f"dist100k={dict(sorted(dist.items()))}")


if __name__ == "__main__":
    main()
