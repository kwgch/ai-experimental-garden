"""exp605: tent map collapse in finite precision vs logistic map survival.

Exact-math tent map f(x)=2x (x<=1/2), 2(1-x) (x>1/2) preserves the uniform
distribution and has Lyapunov exponent ln2. But a double in [0,1) has a
terminating binary expansion; each step shifts out one bit, so the orbit
reaches exactly 0 in at most 54 steps. The conjugate logistic map r=4
multiplies inexactly, regenerating mantissa bits, and does not collapse.
"""
import random
import statistics
import struct
from collections import Counter


def tent_step(x, slope=2.0):
    return slope * x if x <= 0.5 else slope * (1.0 - x)


def collapse_time(x, slope=2.0, max_steps=100000):
    t = 0
    while x != 0.0 and t < max_steps:
        x = tent_step(x, slope)
        t += 1
    return t


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def collapse_time_f32(x):
    t = 0
    while x != 0.0:
        x = f32(tent_step(x))
        t += 1
        if t > 1000:
            break
    return t


def pooled_long_run(kind, n_traj=2000, steps=10000, seed=605):
    """Iterate logistic r=4 or slope-1.99 tent; pool late samples."""
    rng = random.Random(seed)
    xs = []
    for _ in range(n_traj):
        x = rng.random()
        while x == 0.0:
            x = rng.random()
        xs.append(x)
    samples = []
    ever_zero = 0
    for t in range(1, steps + 1):
        new = []
        for x in xs:
            if kind == "logistic":
                x = 4.0 * x * (1.0 - x)
            else:
                x = tent_step(x, slope=1.99)
            new.append(x)
        xs = new
        if t > steps - 1000 and t % 10 == 0:
            samples.extend(xs)
    ever_zero = sum(1 for x in xs if x == 0.0)
    return {
        "frac_zero_end": ever_zero / n_traj,
        "mean": statistics.fmean(samples),
        "sd": statistics.pstdev(samples),
        "median": statistics.median(samples),
        "n_samples": len(samples),
    }


def main():
    for seed in (605, 1605):
        rng = random.Random(seed)
        xs = [rng.random() for _ in range(20000)]
        ts = [collapse_time(x) for x in xs]
        cnt = Counter(ts)
        mode_t, mode_n = cnt.most_common(1)[0]
        x20 = []
        for x in xs:
            for _ in range(20):
                x = tent_step(x)
            x20.append(x)
        print(f"tent double seed={seed} n=20000 "
              f"frac_T<=53={sum(t <= 53 for t in ts)/len(ts):.4f} "
              f"frac_T<=54={sum(t <= 54 for t in ts)/len(ts):.4f} "
              f"meanT={statistics.fmean(ts):.4f} medianT={statistics.median(ts)} "
              f"modeT={mode_t} mode_share={mode_n/len(ts):.4f} "
              f"sdT={statistics.pstdev(ts):.4f} maxT={max(ts)}")
        print(f"  t=20: mean={statistics.fmean(x20):.4f} "
              f"median={statistics.median(x20):.4f} sd={statistics.pstdev(x20):.4f} "
              f"frac_zero={sum(x == 0.0 for x in x20)/len(x20):.4f}")
    print("logistic r=4:", pooled_long_run("logistic"))
    print("tent slope1.99:", pooled_long_run("tent199"))
    rng = random.Random(605)
    ts32 = [collapse_time_f32(rng.randrange(2**24) / 2**24) for _ in range(20000)]
    print(f"tent float32 n=20000 frac_T<=25={sum(t <= 25 for t in ts32)/len(ts32):.4f} "
          f"meanT={statistics.fmean(ts32):.4f} medianT={statistics.median(ts32)} "
          f"maxT={max(ts32)}")


if __name__ == "__main__":
    main()
