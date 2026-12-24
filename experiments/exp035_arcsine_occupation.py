"""Exp035: arcsine law for random-walk occupation time.

Simple symmetric walk, n=10000, occupation fraction of steps k=1..n with
S_k>0 (S_k==0 counts 1/2), last zero position/n. Robustness: Gaussian
increments; contrast: drift p=0.55.
"""
import math
import random
import statistics


def arcsine_cdf(x):
    return 2.0 / math.pi * math.asin(math.sqrt(x))


def walk_stats(n, rng, kind="simple", p=0.5):
    s = 0.0
    occ = 0.0
    last_zero = 0
    for k in range(1, n + 1):
        if kind == "gauss":
            s += rng.gauss(0.0, 1.0)
        else:
            s += 1 if rng.random() < p else -1
        if s > 0:
            occ += 1.0
        elif s == 0:
            occ += 0.5
            last_zero = k
    return occ / n, last_zero / n


def run(n, trials, seed, kind="simple", p=0.5):
    # Vectorized with numpy: pure-Python loops over trials*n steps were
    # far too slow (first attempt killed). Chunked to bound memory.
    import numpy as np
    rng = np.random.default_rng(seed)
    occs, zeros = [], []
    done = 0
    while done < trials:
        m = min(1000, trials - done)
        if kind == "gauss":
            steps = rng.standard_normal((m, n))
        else:
            steps = np.where(rng.random((m, n)) < p, 1.0, -1.0)
        s = np.cumsum(steps, axis=1)
        occs.extend(((s > 0).sum(axis=1) + 0.5 * (s == 0).sum(axis=1)) / n)
        zero_mask = s == 0
        last = np.where(zero_mask.any(axis=1),
                        n - np.argmax(zero_mask[:, ::-1], axis=1), 0)
        zeros.extend(last / n)
        done += m
    occs = [float(o) for o in occs]
    zeros = [float(z) for z in zeros]
    mid = sum(0.4 <= o <= 0.6 for o in occs) / trials
    hi = sum(o > 0.9 for o in occs) / trials
    lo = sum(o < 0.1 for o in occs) / trials
    zhi = sum(z > 0.9 for z in zeros) / trials
    return {
        "mid": mid, "hi": hi, "lo": lo, "zero_hi": zhi,
        "mean": statistics.mean(occs), "median": statistics.median(occs),
        "sd": statistics.pstdev(occs),
        "se_mid": math.sqrt(mid * (1 - mid) / trials),
    }


def main():
    print("theory arcsine: mid", arcsine_cdf(0.6) - arcsine_cdf(0.4),
          "hi", 1 - arcsine_cdf(0.9), "sd", math.sqrt(1 / 8))
    for label, kw in [("simple", {}), ("gauss", {"kind": "gauss"}),
                      ("drift0.55", {"p": 0.55})]:
        r = run(10000, 20000, 3501, **kw)
        print(label, {k: round(v, 4) for k, v in r.items()})
    r = run(10000, 8000, 3502)
    print("simple seed2", {k: round(v, 4) for k, v in r.items()})


if __name__ == "__main__":
    main()
