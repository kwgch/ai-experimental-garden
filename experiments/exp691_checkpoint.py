#!/usr/bin/env python3
"""exp691 transfer I x D: checkpoint interval flat optimum + finite job.

Job of W work units, checkpoint every T work units costing C time,
failures send progress back to last completed checkpoint.
Poisson failures rate lam; periodic failures MTBF=1/lam (random or
aligned phase) as alternative mechanism.
"""
import math
import random
import statistics

C0, LAM0 = 1.0, 0.001
TSTAR = math.sqrt(2 * C0 / LAM0)  # 44.72


def makespan(W, T, C, lam, rng, kind="poisson", phase=None):
    """Event-driven makespan. T=inf means no checkpoints."""
    saved = 0.0
    progress = 0.0
    t = 0.0
    mtbf = 1.0 / lam
    if kind == "poisson":
        next_fail = rng.expovariate(lam)
    elif kind == "weibull2":  # shape 2, mean mtbf, clock resets on failure
        scale = mtbf / math.gamma(1.5)
        next_fail = scale * math.sqrt(-math.log(1.0 - rng.random()))
    elif kind == "periodic":
        ph = rng.uniform(0, mtbf) if phase is None else phase
        next_fail = ph if ph > 0 else mtbf
    else:
        raise ValueError(kind)

    def draw_next_fail(now):
        if kind == "poisson":
            return now + rng.expovariate(lam)
        if kind == "weibull2":
            scale = mtbf / math.gamma(1.5)
            return now + scale * math.sqrt(-math.log(1.0 - rng.random()))
        return now + mtbf  # periodic: fixed spacing

    while progress < W:
        target = min(W, saved + T) if math.isfinite(T) else W
        dt = target - progress
        if t + dt < next_fail:
            t += dt
            progress = target
            if progress >= W:
                break
            # checkpoint takes C; failure during it invalidates it
            if t + C < next_fail:
                t += C
                saved = progress
            else:
                t = next_fail
                progress = saved
                next_fail = draw_next_fail(t)
        else:
            t = next_fail
            progress = saved
            next_fail = draw_next_fail(t)
    return t


def run(W, T, C=C0, lam=LAM0, reps=2000, seed=691, kind="poisson", phase=None):
    rng = random.Random(seed)
    xs = [makespan(W, T, C, lam, rng, kind, phase) for _ in range(reps)]
    over = [(x - W) / W for x in xs]
    mean = statistics.mean(over)
    se = statistics.stdev(over) / math.sqrt(reps) if reps > 1 else 0.0
    return {
        "mean_over": mean, "se": se,
        "median_over": statistics.median(over),
        "sd_over": statistics.stdev(over) if reps > 1 else 0.0,
        "mean_excess": statistics.mean(xs) - W,
        "median_excess": statistics.median(xs) - W,
        "xs": xs,
    }


def main():
    W = 20000.0
    print(f"T*={TSTAR:.2f} Young overhead={math.sqrt(2*C0*LAM0):.4f}")
    base = None
    for r in (0.25, 0.5, 1.0, 2.0, 4.0):
        res = run(W, r * TSTAR, reps=2000, seed=691 + int(r * 100))
        if r == 1.0:
            base = res
        print(f"poisson r={r} T={r*TSTAR:.1f} mean_over={res['mean_over']:.4f} "
              f"SE={res['se']:.4f} median_over={res['median_over']:.4f} "
              f"ratio_to_Tstar={(res['mean_over']/base['mean_over']) if base else float('nan'):.3f}")
    # alternative mechanism: periodic failures, random phase, at T*
    per = run(W, TSTAR, reps=2000, seed=700, kind="periodic")
    print(f"periodic random-phase T* mean_over={per['mean_over']:.4f} SE={per['se']:.4f} "
          f"sd={per['sd_over']:.4f} ratio_vs_poisson={per['mean_over']/base['mean_over']:.3f}")
    # boundary phase: cycle T+C=50 divides MTBF=1000, failure at ckpt completion
    ali = run(W, 49.0, reps=200, seed=701, kind="periodic", phase=1000.0)
    poi49 = run(W, 49.0, reps=2000, seed=702)
    print(f"periodic boundary-lock T=49 mean_over={ali['mean_over']:.4f} sd={ali['sd_over']:.4f} "
          f"poisson T=49 mean_over={poi49['mean_over']:.4f} "
          f"ratio={ali['mean_over']/poi49['mean_over']:.3f}")
    # robustness / scaling: C=4, lam=0.004 (T* unchanged, overhead x4)
    for r in (0.5, 1.0, 2.0):
        res = run(W, r * TSTAR, C=4.0, lam=0.004, reps=1000, seed=710 + int(r * 10))
        print(f"scaling C4 lam.004 r={r} mean_over={res['mean_over']:.4f} SE={res['se']:.4f}")
    # finite job W=50: no checkpoint vs T=25
    for T in (math.inf, 25.0, 44.72):
        res = run(50.0, T, reps=40000, seed=720)
        print(f"W50 T={T} mean_excess={res['mean_excess']:.3f} "
              f"median_excess={res['median_excess']:.3f} mean_over={res['mean_over']:.4f}")


if __name__ == "__main__":
    main()
