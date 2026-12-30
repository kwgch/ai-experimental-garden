"""exp606: collapse-time scaling with precision, initial scale, slope, noise.

Follow-up to exp605. Collapse time should equal the position of the least
significant 1 bit: mean = b for b-bit initial values, max = b+1. Tiny
(log-uniform) initial values live longer by their exponent. Slope < 2 or
tiny noise regenerates bits through inexact arithmetic and removes collapse.
"""
import random
import statistics
from fractions import Fraction


def tent_step(x, slope=2.0):
    return slope * x if x <= 0.5 else slope * (1.0 - x)


def collapse_time_fraction(k, b):
    x = Fraction(k, 2**b)
    t = 0
    while x != 0:
        x = 2 * x if x <= Fraction(1, 2) else 2 * (1 - x)
        t += 1
    return t


def collapse_time_float(x, max_steps=100000):
    t = 0
    while x != 0.0 and t < max_steps:
        x = tent_step(x)
        t += 1
    return t


def endpoint_time(k):
    return collapse_time_float(1.0 - 2.0**-k)


def long_run(slope=None, noise=0.0, n_traj=2000, steps=10000, seed=606):
    rng = random.Random(seed)
    xs = [rng.random() or 0.5 for _ in range(n_traj)]
    samples = []
    for t in range(1, steps + 1):
        new = []
        for x in xs:
            x = tent_step(x, slope if slope is not None else 2.0)
            if noise:
                x += rng.uniform(-noise, noise)
                if x < 0.0:
                    x = -x
                elif x > 1.0:
                    x = 2.0 - x
            new.append(x)
        xs = new
        if t > steps - 1000 and t % 10 == 0:
            samples.extend(xs)
    return {
        "frac_zero_end": sum(x == 0.0 for x in xs) / n_traj,
        "mean": statistics.fmean(samples),
        "sd": statistics.pstdev(samples),
        "median": statistics.median(samples),
    }


def main():
    rng = random.Random(606)
    bs, means = [], []
    for b in (8, 16, 24, 32, 53):
        ts = [collapse_time_fraction(rng.randrange(2**b), b) for _ in range(20000)]
        bs.append(b)
        means.append(statistics.fmean(ts))
        print(f"b={b} meanT={means[-1]:.4f} medianT={statistics.median(ts)} "
              f"maxT={max(ts)} frac_max={sum(t == b + 1 for t in ts)/len(ts):.4f}")
    n = len(bs)
    mx, my = statistics.fmean(bs), statistics.fmean(means)
    slope = sum((x - mx) * (y - my) for x, y in zip(bs, means)) / \
        sum((x - mx) ** 2 for x in bs)
    print(f"regression meanT~b slope={slope:.4f} intercept={my - slope * mx:.4f}")

    rng = random.Random(606)
    ts = [collapse_time_float(2.0 ** (-100.0 * rng.random())) for _ in range(20000)]
    print(f"log-uniform meanT={statistics.fmean(ts):.4f} "
          f"medianT={statistics.median(ts)} maxT={max(ts)} "
          f"frac_T<=54={sum(t <= 54 for t in ts)/len(ts):.4f} "
          f"sdT={statistics.pstdev(ts):.4f}")

    print("slope 2-1e-6:", long_run(slope=2.0 - 1e-6))
    print("noise 1e-9:", long_run(noise=1e-9))
    for k in (10, 20, 40):
        print(f"endpoint k={k} T={endpoint_time(k)}")


if __name__ == "__main__":
    main()
