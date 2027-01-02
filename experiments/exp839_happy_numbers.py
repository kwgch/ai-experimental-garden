#!/usr/bin/env python3
"""exp839: happy numbers n<=1e6 exact census.

f(n) = sum of squared decimal digits. Happy iff orbit reaches 1;
unhappy iff it enters the 8-cycle {4,16,37,58,89,145,42,20}.
Alternative mechanism: constant density 0.20 (the n<=100 rate) extrapolated.
Robustness: base 3 (density + attractor census) and base 4 (all happy?).
"""
import statistics

CYCLE = {4, 16, 37, 58, 89, 145, 42, 20}
F3 = [sum(int(c) ** 2 for c in f"{x:03d}") for x in range(1000)]


def f10(n):
    if n < 10**7:
        return F3[n // 1000 % 1000] + F3[n % 1000] + (n // 10**6) ** 2
    return sum(int(c) ** 2 for c in str(n))


def classify_small(limit=600):
    """happy[s], steps_to_1[s] (happy), steps_to_cycle[s] (unhappy) for s<=limit."""
    happy, s1, sc = {0: False}, {}, {0: 0}
    for s in range(1, limit + 1):
        path, x = [], s
        while x not in happy and x != 1 and x not in CYCLE:
            path.append(x)
            x = sum(int(c) ** 2 for c in str(x))
        if x == 1 or happy.get(x):
            base = 0 if x == 1 else s1[x]
            for i, v in enumerate(reversed(path)):
                happy[v] = True
                s1[v] = base + i + 1
            happy.setdefault(1, True); s1.setdefault(1, 0)
        else:
            base = 0 if x in CYCLE else sc[x]
            for i, v in enumerate(reversed(path)):
                happy[v] = False
                sc[v] = base + i + 1
            for c in CYCLE:
                happy.setdefault(c, False); sc.setdefault(c, 0)
    return happy, s1, sc


def census(n_max=10**6):
    happy, s1, sc = classify_small()
    n_happy = 0
    steps_h, steps_u = [], []
    first_digit = {d: [0, 0] for d in range(1, 10)}  # [happy, total]
    for n in range(1, n_max + 1):
        s = f10(n) if n > 1 else 1
        is_h = happy[s] if n > 1 else True
        d = int(str(n)[0])
        first_digit[d][1] += 1
        if is_h:
            n_happy += 1
            first_digit[d][0] += 1
            steps_h.append(0 if n == 1 else 1 + s1[s])
        else:
            steps_u.append(0 if n in CYCLE else 1 + sc[s])
    rates = {d: h / t for d, (h, t) in first_digit.items()}
    return {
        "n_max": n_max, "density": n_happy / n_max, "n_happy": n_happy,
        "steps_h_mean": statistics.mean(steps_h),
        "steps_h_median": statistics.median(steps_h),
        "steps_h_max": max(steps_h),
        "steps_h_argmax_count": steps_h.count(max(steps_h)),
        "steps_u_mean": statistics.mean(steps_u),
        "steps_u_median": statistics.median(steps_u),
        "steps_u_max": max(steps_u),
        "first_digit_rates": rates,
        "first_digit_ratio": max(rates.values()) / min(rates.values()),
    }


def base_census(base, n_max):
    def fb(n):
        t = 0
        while n:
            n, r = divmod(n, base)
            t += r * r
        return t
    terminal = {}   # value -> attractor id (frozenset cycle)
    attractors = set()
    def resolve(n):
        path, pos, x = [], {}, n
        while x not in terminal and x not in pos:
            pos[x] = len(path); path.append(x); x = fb(x)
        if x in pos:
            cyc = frozenset(path[pos[x]:])
        else:
            cyc = terminal[x]
        attractors.add(cyc)
        for v in path:
            terminal[v] = cyc
        return cyc
    n_happy = sum(1 for n in range(1, n_max + 1) if resolve(n) == frozenset({1}))
    return {"base": base, "n_max": n_max, "density": n_happy / n_max,
            "n_attractors": len(attractors),
            "attractors": sorted(sorted(a) for a in attractors)}


if __name__ == "__main__":
    r = census()
    print(f"n<=1e6 density={r['density']:.6f} n_happy={r['n_happy']} "
          f"(constant-density alt 0.20, diff={0.20 - r['density']:.4f})")
    print(f"happy steps mean={r['steps_h_mean']:.3f} median={r['steps_h_median']} "
          f"max={r['steps_h_max']} (count at max={r['steps_h_argmax_count']})")
    print(f"unhappy steps-to-cycle mean={r['steps_u_mean']:.3f} "
          f"median={r['steps_u_median']} max={r['steps_u_max']}")
    print("first-digit rates:", {d: round(v, 4) for d, v in r["first_digit_rates"].items()},
          f"ratio={r['first_digit_ratio']:.3f}")
    b3 = base_census(3, 3**10)
    print(f"base3 n<=3^10 density={b3['density']:.6f} attractors={b3['n_attractors']} {b3['attractors']}")
    b4 = base_census(4, 4**8)
    print(f"base4 n<=4^8 density={b4['density']:.6f} attractors={b4['n_attractors']} {b4['attractors']}")
