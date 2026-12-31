"""exp647: Bertrand chord paradox - three 'random chord' methods disagree,
and mean/median/probability orderings disagree with each other."""
import math
import random
import statistics

SQRT3 = math.sqrt(3.0)


def chord_from_distance(d):
    """Chord length in unit circle at centre distance d."""
    return 2.0 * math.sqrt(max(0.0, 1.0 - d * d))


def sample(method, rng, radius=1.0):
    if method == "endpoint":
        delta = rng.uniform(0.0, 2.0 * math.pi)
        return 2.0 * radius * abs(math.sin(delta / 2.0))
    if method == "radius":
        return radius * chord_from_distance(rng.random())
    if method == "midpoint":
        # uniform in disk: distance density 2d
        return radius * chord_from_distance(math.sqrt(rng.random()))
    if method == "line":
        # invariant-measure random line conditioned to hit: signed distance uniform
        return radius * chord_from_distance(abs(rng.uniform(-1.0, 1.0)))
    raise ValueError(method)


def summarize(values, threshold):
    mean = statistics.fmean(values)
    return {
        "p_gt": sum(1 for v in values if v > threshold) / len(values),
        "mean": mean,
        "median": statistics.median(values),
        "sd": statistics.pstdev(values),
        "p_gt_mean": sum(1 for v in values if v > mean) / len(values),
    }


def run(reps=400000, seed=647, radius=1.0):
    rng = random.Random(seed)
    out = {}
    for method in ("endpoint", "radius", "midpoint", "line"):
        vals = [sample(method, rng, radius) for _ in range(reps)]
        out[method] = summarize(vals, SQRT3 * radius)
    return out


def main():
    for radius, reps in ((1.0, 400000), (3.0, 200000)):
        print(f"radius={radius} reps={reps} threshold={SQRT3*radius:.4f}")
        for method, r in run(reps=reps, radius=radius).items():
            print(f"  {method:9s} P(>thr)={r['p_gt']:.4f} mean={r['mean']:.4f} "
                  f"median={r['median']:.4f} sd={r['sd']:.4f} P(>mean)={r['p_gt_mean']:.4f}")
    print("theory P: endpoint 1/3, radius 1/2, midpoint 1/4, line 1/2")
    print(f"theory mean: endpoint {4/math.pi:.4f}, radius {math.pi/2:.4f}, midpoint {4/3:.4f}")
    print(f"theory median: endpoint {math.sqrt(2):.4f}, radius {SQRT3:.4f}, midpoint {math.sqrt(2):.4f}")


if __name__ == "__main__":
    main()
