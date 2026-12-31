"""exp673: Kaprekar map full enumeration, d=2..6 digits, base 10."""
import math
from collections import Counter
from functools import lru_cache


@lru_cache(maxsize=None)
def _kaprekar_sorted(asc_tuple, base):
    hi = lo = 0
    for v in reversed(asc_tuple):
        hi = hi * base + v
    for v in asc_tuple:
        lo = lo * base + v
    return hi - lo


def kaprekar(n, d, base=10):
    digits = []
    x = n
    for _ in range(d):
        digits.append(x % base)
        x //= base
    digits.sort()
    return _kaprekar_sorted(tuple(digits), base)


def analyse(d, base=10):
    """Return attractors, basin sizes, steps-to-attractor stats (all states)."""
    N = base ** d
    nxt = [kaprekar(n, d, base) for n in range(N)]
    state = [0] * N          # 0 unvisited, 1 done
    attractor_of = [-1] * N  # index into attractors
    steps = [0] * N          # steps to enter attractor cycle
    attractors = []
    for s in range(N):
        if state[s]:
            continue
        path, pos, cur = [], {}, s
        while state[cur] == 0 and cur not in pos:
            pos[cur] = len(path)
            path.append(cur)
            cur = nxt[cur]
        if cur in pos:  # new cycle found within path
            cyc = path[pos[cur]:]
            aid = len(attractors)
            attractors.append(sorted(cyc))
            for i, node in enumerate(path):
                attractor_of[node] = aid
                steps[node] = max(0, pos[cur] - i)
                state[node] = 1
        else:  # ran into known territory
            aid = attractor_of[cur]
            for i, node in enumerate(path):
                attractor_of[node] = aid
                steps[node] = (len(path) - i) + steps[cur]
                state[node] = 1
    basins = Counter(attractor_of)
    return {"d": d, "base": base, "N": N, "next": nxt,
            "attractors": attractors, "basins": basins,
            "attractor_of": attractor_of, "steps": steps}


def quantile(sorted_vals, q):
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[i]


def summarise(d, base=10):
    a = analyse(d, base)
    steps = a["steps"]
    ss = sorted(steps)
    mean = sum(steps) / len(steps)
    # exclude the trivial zero attractor basin (repdigits -> 0) for step stats
    zero_aid = next((i for i, c in enumerate(a["attractors"]) if c == [0]), None)
    nz = [steps[i] for i in range(a["N"]) if a["attractor_of"][i] != zero_aid]
    nzs = sorted(nz)
    image = set(a["next"])
    # correlation between |initial - 6174| (d=4) and steps, nonzero basin
    corr = None
    if d == 4 and base == 10:
        xs = [abs(i - 6174) for i in range(a["N"]) if a["attractor_of"][i] != zero_aid]
        mx = sum(xs) / len(xs); my = sum(nz) / len(nz)
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, nz)) / len(xs)
        sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / len(xs))
        sy = math.sqrt(sum((y - my) ** 2 for y in nz) / len(nz))
        corr = cov / (sx * sy)
    return {
        "d": d, "base": base, "N": a["N"],
        "n_attractors": len(a["attractors"]),
        "attractors": a["attractors"],
        "basin_fracs": sorted((c / a["N"] for c in a["basins"].values()), reverse=True),
        "image_size": len(image),
        "steps_mean_all": mean,
        "steps_mean": sum(nz) / len(nz),
        "steps_median": quantile(nzs, 0.5),
        "steps_p90": quantile(nzs, 0.9),
        "steps_max": max(nz),
        "frac_le3": sum(1 for v in nz if v <= 3) / len(nz),
        "frac_at_max": sum(1 for v in nz if v == max(nz)) / len(nz),
        "step_hist": dict(sorted(Counter(nz).items())),
        "corr_dist_steps": corr,
    }


def summarise_weighted(d, base=10):
    """Exact summary via digit-multiset weighting (base 10).

    next(x) depends only on the multiset of digits, so 10**d states
    collapse to C(d+9,9) multisets with multinomial weights. Cycle
    members (steps=0) are handled individually.
    """
    from itertools import combinations_with_replacement
    from math import factorial
    groups = []  # (count, next_value)
    image = set()
    for asc in combinations_with_replacement(range(base), d):
        cnt_digits = Counter(asc)
        weight = factorial(d)
        for c in cnt_digits.values():
            weight //= factorial(c)
        nxt = _kaprekar_sorted(tuple(asc), base)
        groups.append((weight, nxt))
        image.add(nxt)
    # attractors by following the map on image values
    attractors, seen_global = [], {}
    steps_of = {}
    for v in image:
        if v in seen_global:
            continue
        path, pos, cur = [], {}, v
        while cur not in seen_global and cur not in pos:
            pos[cur] = len(path); path.append(cur)
            cur = kaprekar(cur, d, base)
        if cur in pos:
            cyc = path[pos[cur]:]
            aid = len(attractors); attractors.append(sorted(cyc))
            for i, node in enumerate(path):
                seen_global[node] = aid
                steps_of[node] = max(0, pos[cur] - i)
        else:
            aid = seen_global[cur]
            for i, node in enumerate(path):
                seen_global[node] = aid
                steps_of[node] = (len(path) - i) + steps_of[cur]
    cycle_members = {v: i for i, c in enumerate(attractors) for v in c}
    basins = Counter(); hist = Counter(); total = 0
    for weight, nxt in groups:
        aid = seen_global[nxt]
        basins[aid] += weight; total += weight
        hist[1 + steps_of[nxt]] += weight
    # cycle members were counted with steps=1+steps_of[next]=1; fix to 0
    for v in cycle_members:
        hist[1] -= 1; hist[0] += 1
    zero_aid = next((i for i, c in enumerate(attractors) if c == [0]), None)
    nz_hist = Counter()
    for weight, nxt in groups:
        if seen_global[nxt] != zero_aid:
            nz_hist[1 + steps_of[nxt]] += weight
    for v, aid in cycle_members.items():
        if aid != zero_aid:
            nz_hist[1] -= 1; nz_hist[0] += 1
    nz_total = sum(nz_hist.values())
    mean = sum(k * v for k, v in nz_hist.items()) / nz_total
    def wquantile(q):
        acc = 0
        for k in sorted(nz_hist):
            acc += nz_hist[k]
            if acc >= q * nz_total:
                return k
        return max(nz_hist)
    return {
        "d": d, "base": base, "N": total,
        "n_attractors": len(attractors), "attractors": attractors,
        "basin_fracs": sorted((c / total for c in basins.values()), reverse=True),
        "basin_by_attractor": [basins[i] / total for i in range(len(attractors))],
        "image_size": len(image),
        "steps_mean": mean, "steps_median": wquantile(0.5),
        "steps_p90": wquantile(0.9), "steps_max": max(nz_hist),
        "frac_le3": sum(v for k, v in nz_hist.items() if k <= 3) / nz_total,
        "frac_at_max": nz_hist[max(nz_hist)] / nz_total,
        "step_hist": dict(sorted(nz_hist.items())),
        "corr_dist_steps": None,
    }



if __name__ == "__main__":
    for d in range(2, 7):
        s = summarise_weighted(d)
        if d == 4:
            s["corr_dist_steps"] = summarise(4)["corr_dist_steps"]
        print(f"d={d} N={s['N']} attractors={s['n_attractors']} "
              f"basin_fracs={[round(f,4) for f in s['basin_fracs']]} "
              f"image={s['image_size']}")
        print(f"  steps(nonzero basin) mean={s['steps_mean']:.4f} "
              f"median={s['steps_median']} p90={s['steps_p90']} max={s['steps_max']} "
              f"frac<=3={s['frac_le3']:.4f} frac_at_max={s['frac_at_max']:.4f}")
        print(f"  hist={s['step_hist']}")
        if s["corr_dist_steps"] is not None:
            print(f"  corr(|x-6174|, steps)={s['corr_dist_steps']:.4f}")
        print(f"  attractor cycles={s['attractors']}")
