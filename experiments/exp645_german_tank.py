"""exp645: German tank estimators: max vs mean vs min+max vs range, offset fragility."""
import math
import random
import statistics


def estimators(sample):
    k = len(sample)
    mn, mx = min(sample), max(sample)
    return {
        "mle_max": float(mx),
        "unbiased_max": mx * (k + 1) / k - 1,
        "mean_est": 2 * sum(sample) / k - 1,
        "minmax_est": float(mn + mx - 1),
        "range_est": (mx - mn) * (k + 1) / (k - 1) - 1 if k > 1 else float(mx),
    }


def summarize(values):
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "sd": statistics.pstdev(values),
    }


def run(N=1000, k=10, reps=200000, seed=645, offset=0, replace=False):
    rng = random.Random(seed)
    acc = {name: [] for name in estimators(list(range(1, k + 1)))}
    for _ in range(reps):
        if replace:
            sample = [rng.randint(1 + offset, N + offset) for _ in range(k)]
        else:
            sample = [s + offset for s in rng.sample(range(1, N + 1), k)]
        for name, v in estimators(sample).items():
            acc[name].append(v)
    return {name: summarize(v) for name, v in acc.items()}


def main():
    for label, kw in [
        ("base N1000 k10", {}),
        ("offset500", {"offset": 500}),
        ("with_replacement", {"replace": True}),
        ("N100 k10", {"N": 100}),
    ]:
        r = run(**kw)
        print(label)
        for name, s in r.items():
            print(f"  {name}: mean={s['mean']:.2f} median={s['median']:.2f} sd={s['sd']:.2f}")
        print(f"  sd_ratio mean_est/unbiased_max={r['mean_est']['sd']/r['unbiased_max']['sd']:.3f}")


if __name__ == "__main__":
    main()
