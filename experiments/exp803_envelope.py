"""exp803: upper envelope of n random lines y = a x + b on x in [-W, W].

Uniform a,b in [-1,1] vs Gaussian alternative; n=30 robustness.
Envelope built exactly by convex-hull trick (lines sorted by slope).
"""
import math
import random
import statistics
import sys


def envelope_segments(lines, W):
    """Return list of (x_start, x_end, a, b) segments of max envelope on [-W, W],
    keeping only positive-length segments."""
    # sort by slope; for equal slopes keep highest intercept
    best = {}
    for a, b in lines:
        if a not in best or b > best[a]:
            best[a] = b
    ls = sorted(best.items())  # (a, b) slope ascending

    def intersect(l1, l2):
        a1, b1 = l1
        a2, b2 = l2
        return (b1 - b2) / (a2 - a1)

    hull = []
    starts = []  # x where hull[i] becomes maximal
    for line in ls:
        while hull:
            x = intersect(hull[-1], line)
            if starts and x <= starts[-1]:
                hull.pop()
                starts.pop()
            else:
                break
        if hull:
            starts.append(intersect(hull[-1], line))
        else:
            starts.append(-math.inf)
        hull.append(line)
    segs = []
    for i, (a, b) in enumerate(hull):
        x0 = max(starts[i], -W)
        x1 = min(starts[i + 1] if i + 1 < len(hull) else math.inf, W)
        if x1 - x0 > 1e-12:
            segs.append((x0, x1, a, b))
    return segs


def envelope_value(lines, x):
    return max(a * x + b for a, b in lines)


def trial(rng, n, dist, W=1.0):
    if dist == "uniform":
        lines = [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
    else:
        lines = [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
    segs = envelope_segments(lines, W)
    a_center = max(lines, key=lambda ab: ab[1])[0]
    return {
        "k": len(segs),
        "env0": envelope_value(lines, 0.0),
        "env1": envelope_value(lines, W),
        "envm1": envelope_value(lines, -W),
        "abs_slope0": abs(a_center),
        "lengths": [x1 - x0 for x0, x1, _, _ in segs],
    }


def summarize(name, rows):
    def stats(key):
        vals = [r[key] for r in rows]
        m = statistics.fmean(vals)
        se = statistics.pstdev(vals) / math.sqrt(len(vals))
        return m, se, statistics.median(vals)

    out = {"name": name, "reps": len(rows)}
    for key in ("k", "env0", "env1", "envm1", "abs_slope0"):
        m, se, med = stats(key)
        out[key] = (m, se, med)
        print(f"{name} {key}: mean={m:.5f} se={se:.5f} median={med:.5f}")
    ks = [r["k"] for r in rows]
    out["p_k_ge10"] = sum(1 for k in ks if k >= 10) / len(ks)
    out["mean_seg_len_per_rep"] = statistics.fmean([2.0 / k for k in ks])
    lengths = [L for r in rows for L in r["lengths"]]
    out["len_median"] = statistics.median(lengths)
    out["len_mean"] = statistics.fmean(lengths)
    out["len_max"] = max(lengths)
    print(f"{name} p_k>=10={out['p_k_ge10']:.4f} E[2/k]={out['mean_seg_len_per_rep']:.4f} "
          f"pooled_len mean={out['len_mean']:.4f} median={out['len_median']:.4f} max={out['len_max']:.4f}")
    return out


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    reps = max(100, int(20000 * scale))
    rng = random.Random(803001)
    u100 = summarize("uniform_n100", [trial(rng, 100, "uniform") for _ in range(reps)])
    g100 = summarize("gauss_n100", [trial(rng, 100, "gauss") for _ in range(reps)])
    u30 = summarize("uniform_n30", [trial(rng, 30, "uniform") for _ in range(reps)])
    print(f"ratio seg100/seg30={u100['k'][0] / u30['k'][0]:.4f}")
    print(f"diff uniform-gauss seg={u100['k'][0] - g100['k'][0]:.4f}")
    print(f"gauss env1/env0 ratio of means={g100['env1'][0] / g100['env0'][0]:.4f}")
    print(f"uniform env1-env0 mean diff={u100['env1'][0] - u100['env0'][0]:.4f}")


if __name__ == "__main__":
    main()
