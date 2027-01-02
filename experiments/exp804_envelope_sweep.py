"""exp804 follow-up: envelope segment count scaling in n, interval half-width W,
uniform vs Gaussian; correlation with center height; segment-length spread."""
import math
import random
import statistics
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp803_envelope import envelope_segments, envelope_value  # noqa: E402


def gen_lines(rng, n, dist):
    if dist == "uniform":
        return [(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
    return [(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]


def seg_count(lines, W):
    return len(envelope_segments(lines, W))


def sweep_n(rng, dist, scale):
    plan = [(10, 20000), (30, 20000), (100, 20000), (300, 8000), (1000, 3000)]
    pts = []
    for n, reps in plan:
        reps = max(100, int(reps * scale))
        ks = [seg_count(gen_lines(rng, n, dist), 1.0) for _ in range(reps)]
        m = statistics.fmean(ks)
        se = statistics.pstdev(ks) / math.sqrt(reps)
        med = statistics.median(ks)
        pts.append((n, m))
        print(f"{dist} n={n} reps={reps} k mean={m:.4f} se={se:.4f} median={med}")
    # least squares slope of k vs ln n
    xs = [math.log(n) for n, _ in pts]
    ys = [m for _, m in pts]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    print(f"{dist} slope k vs ln n = {slope:.4f} per e-fold, intercept={my - slope * mx:.4f}")
    return pts, slope


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    rng = random.Random(804001)
    sweep_n(rng, "uniform", scale)
    sweep_n(rng, "gauss", scale)

    # W sweep, paired line sets
    reps = max(100, int(20000 * scale))
    widths = [0.25, 0.5, 1.0, 2.0, 4.0, 10.0]
    counts = {W: [] for W in widths}
    ks, env0s, lengths = [], [], []
    for _ in range(reps):
        lines = gen_lines(rng, 100, "uniform")
        for W in widths:
            counts[W].append(seg_count(lines, W))
        segs = envelope_segments(lines, 1.0)
        ks.append(len(segs))
        env0s.append(envelope_value(lines, 0.0))
        lengths.extend(x1 - x0 for x0, x1, _, _ in segs)
    for W in widths:
        vals = counts[W]
        print(f"W={W} k mean={statistics.fmean(vals):.4f} "
              f"se={statistics.pstdev(vals) / math.sqrt(reps):.4f} median={statistics.median(vals)}")
    mk, me = statistics.fmean(ks), statistics.fmean(env0s)
    cov = statistics.fmean([(k - mk) * (e - me) for k, e in zip(ks, env0s)])
    corr = cov / (statistics.pstdev(ks) * statistics.pstdev(env0s))
    print(f"corr(k, env0) uniform n100 = {corr:.4f}")
    print(f"pooled lengths median={statistics.median(lengths):.4f} max={max(lengths):.4f} "
          f"max/median={max(lengths) / statistics.median(lengths):.2f}")


if __name__ == "__main__":
    main()
