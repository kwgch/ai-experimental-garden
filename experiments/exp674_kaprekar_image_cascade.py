"""exp674: Kaprekar image-collapse cascade + indegree + other bases."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from exp673_kaprekar import kaprekar, analyse, quantile


def image_cascade(d=4, base=10):
    cur = set(range(base ** d))
    sizes = [len(cur)]
    for _ in range(30):
        cur = {kaprekar(n, d, base) for n in cur}
        sizes.append(len(cur))
        if sizes[-1] == sizes[-2]:
            break
    return sizes


def indegree_stats(d=4, base=10):
    N = base ** d
    indeg = Counter(kaprekar(n, d, base) for n in range(N))
    reachable = sorted(indeg.values())
    return {
        "N": N,
        "reachable": len(reachable),
        "frac_indeg0": 1 - len(reachable) / N,
        "indeg_mean_reachable": sum(reachable) / len(reachable),
        "indeg_median_reachable": quantile(reachable, 0.5),
        "indeg_p90_reachable": quantile(reachable, 0.9),
        "indeg_max": max(reachable),
        "argmax": max(indeg, key=indeg.get),
    }


def base_summary(base):
    a = analyse(4, base)
    N = a["N"]
    return {
        "base": base, "N": N,
        "n_attractors": len(a["attractors"]),
        "attractors": a["attractors"],
        "basin_fracs": sorted((c / N for c in a["basins"].values()), reverse=True),
        "image_size": len(set(a["next"])),
        "image_formula": (base - 1) * (base + 2) // 2,
        "steps_max": max(a["steps"]),
        "steps_mean": sum(a["steps"]) / N,
    }


if __name__ == "__main__":
    print("cascade d4 base10:", image_cascade(4, 10))
    print("indegree d4 base10:", indegree_stats(4, 10))
    for base in (8, 16, 2, 3, 4, 5, 6, 7, 9, 11, 12):
        s = base_summary(base)
        print(f"base={base} N={s['N']} attractors={s['n_attractors']} "
              f"basins={[round(f,4) for f in s['basin_fracs']]} "
              f"image={s['image_size']} formula={s['image_formula']} "
              f"steps_max={s['steps_max']} steps_mean={s['steps_mean']:.3f} "
              f"cycles={s['attractors']}")
