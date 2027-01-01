#!/usr/bin/env python3
"""exp764: Kac ring follow-up -- N scaling of the correlation floor,
mu sweep, random initial condition, fixed flipper count, revival width,
and single-ring time fluctuations vs ensemble fluctuations.
"""
import math
import random
import statistics

from exp763_kac_ring import analytic_sd, magnetizations, simulate, summarize


def main():
    reps = 2000
    print("N scaling, mu=0.1, t=20 (analytic prefactor sd*sqrt(N)=2.133):")
    sds = {}
    for n in (100, 200, 400, 800):
        acc, _ = simulate(n, 0.1, reps, [20], seed=800 + n)
        _, sd, _ = summarize(f"  N={n}", acc[20])
        sds[n] = sd
        print(f"    sd*sqrt(N)={sd * math.sqrt(n):.3f}")
    print(f"  sd100/sd800={sds[100] / sds[800]:.3f} (sqrt8={math.sqrt(8):.3f})")

    print("mu sweep:")
    acc, _ = simulate(400, 0.02, reps, [60], seed=820)
    summarize("  mu=0.02 N=400 t=60 (mean pred 0.0864, sd pred 0.242)", acc[60])
    acc, _ = simulate(400, 0.5, reps, [20], seed=821)
    summarize("  mu=0.5 N=400 t=20 (sd pred 0.05)", acc[20])

    print("random initial condition, mu=0.1 N=200 t=20 (sd pred 0.0707):")
    rng = random.Random(822)
    vals = []
    for _ in range(reps):
        flippers = [rng.random() < 0.1 for _ in range(200)]
        init = [1 if rng.random() < 0.5 else -1 for _ in range(200)]
        vals.append(magnetizations(flippers, [20], init=init)[20])
    summarize("  random init", vals)

    print("fixed M=20 flippers, N=200:")
    rng = random.Random(823)
    vals, m200 = [], []
    for _ in range(reps):
        pos = set(rng.sample(range(200), 20))
        flippers = [i in pos for i in range(200)]
        ms = magnetizations(flippers, [20, 200])
        vals.append(ms[20])
        m200.append(ms[200])
    _, sd_fixed, _ = summarize("  t=20 fixed M", vals)
    acc_iid, _ = simulate(200, 0.1, reps, [20], seed=824)
    sd_iid = statistics.pstdev(acc_iid[20])
    print(f"  sd ratio fixed/iid={sd_fixed / sd_iid:.3f} "
          f"m(200)=+1 all: {all(v == 1.0 for v in m200)}")

    print("revival width, N=200 mu=0.1:")
    acc, _ = simulate(200, 0.1, reps, [198, 199], seed=825)
    summarize("  t=198", acc[198])
    summarize("  t=199", acc[199])

    print("single-ring time sd, t=20..180 step2, 300 rings:")
    rng = random.Random(826)
    ts = list(range(20, 181, 2))
    time_sds = []
    for _ in range(300):
        flippers = [rng.random() < 0.1 for _ in range(200)]
        ms = magnetizations(flippers, ts)
        time_sds.append(statistics.pstdev([ms[t] for t in ts]))
    med = statistics.median(time_sds)
    print(f"  median time sd={med:.4f} ratio to ensemble sd 0.1508: "
          f"{med / 0.1508:.3f}")


if __name__ == "__main__":
    main()
