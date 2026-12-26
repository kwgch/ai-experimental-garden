"""exp134 (follow-up, Uncertainty135): hull vertex shape factor.

For a smooth convex domain of area A, E[V] ~ C * (int kappa^{1/3} ds)
* A^{-1/3} * n^{1/3}.  All domains here have area pi.
- disk r=1: int = 2 pi.
- superellipse |x|^4+|y|^4<=1 scaled to area pi: int = 5.473 (numeric
  quadrature), ratio 0.871 vs disk, although its perimeter is longer.
- ellipse a=2, b=0.5: affine image of the disk, so V and missing area
  have exactly the disk distribution (robustness / perimeter control).
"""
import math
import random
import statistics

SUPER_SCALE = math.sqrt(math.pi / (4 * math.gamma(1.25) ** 2 / math.gamma(1.5)))


def hull(points):
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(h):
    return abs(sum(h[i][0] * h[(i + 1) % len(h)][1]
                   - h[(i + 1) % len(h)][0] * h[i][1]
                   for i in range(len(h)))) / 2.0


def sample_disk(n, rng):
    out = []
    for _ in range(n):
        r = math.sqrt(rng.random())
        t = 2 * math.pi * rng.random()
        out.append((r * math.cos(t), r * math.sin(t)))
    return out


def sample_ellipse(n, rng):
    return [(2.0 * x, 0.5 * y) for x, y in sample_disk(n, rng)]


def sample_superellipse(n, rng):
    s = SUPER_SCALE
    out = []
    while len(out) < n:
        x = rng.uniform(-s, s)
        y = rng.uniform(-s, s)
        if (x / s) ** 4 + (y / s) ** 4 <= 1.0:
            out.append((x, y))
    return out


SAMPLERS = {"disk": sample_disk, "ellipse": sample_ellipse,
            "superellipse": sample_superellipse}


def run(shape, n, trials, seed):
    rng = random.Random(seed)
    vs, miss = [], []
    for _ in range(trials):
        h = hull(SAMPLERS[shape](n, rng))
        vs.append(len(h))
        miss.append(math.pi - polygon_area(h))
    return {
        "v_mean": statistics.mean(vs),
        "v_se": statistics.pstdev(vs) / math.sqrt(trials),
        "v_median": statistics.median(vs),
        "miss_mean": statistics.mean(miss),
        "miss_se": statistics.pstdev(miss) / math.sqrt(trials),
    }


def main():
    results = {}
    for shape in ["disk", "ellipse", "superellipse"]:
        r = run(shape, 10000, 400, 134)
        results[shape] = r
        print(f"{shape} n=10000 trials=400 {r}", flush=True)
    r = run("superellipse", 1000, 400, 135)
    print(f"superellipse n=1000 trials=400 {r}", flush=True)
    print(f"superellipse v ratio 10000/1000="
          f"{results['superellipse']['v_mean'] / r['v_mean']}", flush=True)
    for shape in ["disk", "superellipse"]:
        r2 = run(shape, 10000, 200, 9134)
        print(f"{shape} n=10000 trials=200 altseed {r2}", flush=True)
    d = results["disk"]
    for shape in ["ellipse", "superellipse"]:
        print(f"{shape}/disk v_ratio={results[shape]['v_mean'] / d['v_mean']} "
              f"miss_ratio={results[shape]['miss_mean'] / d['miss_mean']}",
              flush=True)


if __name__ == "__main__":
    main()
