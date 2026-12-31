"""exp646: German tank sweeps: k scaling, offset sweep, capture-bias gamma."""
import math
import random

from exp645_german_tank import estimators, run, summarize


def slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def weighted_sample_max(N, k, gamma, rng):
    # Efraimidis-Spirakis: key = ln(u)/w, take k largest; w = s**gamma
    keys = []
    for s in range(1, N + 1):
        w = s ** gamma
        keys.append((math.log(rng.random()) / w, s))
    keys.sort(reverse=True)
    return [s for _, s in keys[:k]]


def main():
    ks = [2, 5, 10, 20, 50]
    sd_max, sd_mean = [], []
    for k in ks:
        r = run(k=k, reps=100000, seed=646 + k)
        sd_max.append(r["unbiased_max"]["sd"])
        sd_mean.append(r["mean_est"]["sd"])
        print(f"k={k}: sd_max={sd_max[-1]:.2f} sd_mean={sd_mean[-1]:.2f} "
              f"mean_max={r['unbiased_max']['mean']:.1f} median_max={r['unbiased_max']['median']:.1f}")
    print(f"slope sd_max={slope(ks, sd_max):.3f} slope sd_mean={slope(ks, sd_mean):.3f}")

    for a in [0, 100, 500, 1000]:
        r = run(offset=a, reps=100000, seed=700 + a)
        print(f"offset={a}: mean_unbiased_max={r['unbiased_max']['mean']:.1f} "
              f"mean_range={r['range_est']['mean']:.1f} sd_range={r['range_est']['sd']:.1f}")

    for gamma in [-1, 0, 1]:
        rng = random.Random(800 + gamma)
        vals = [estimators(weighted_sample_max(1000, 10, gamma, rng))["unbiased_max"]
                for _ in range(5000)]
        s = summarize(vals)
        print(f"gamma={gamma}: mean_unbiased_max={s['mean']:.1f} median={s['median']:.1f} sd={s['sd']:.1f}")


if __name__ == "__main__":
    main()
