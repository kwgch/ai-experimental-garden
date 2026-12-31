#!/usr/bin/env python3
"""exp636: Kleinberg scaling sweep (follow-up to exp635).

Mean greedy delivery steps vs grid side L for alpha in {0, 1, 2}:
does uniform contact (alpha=0, polynomial L^(2/3)) still beat the
asymptotically optimal alpha=2 (log^2 L) at L=512, and does the
finite-size optimal alpha drift upward with L?
"""
import math
import sys

sys.path.insert(0, "/home/hatch/workspace/experimental-garden/experiments")
from exp635_kleinberg import condition  # noqa: E402


def slope(xs, ys):
    lx = [math.log(x) for x in xs]
    ly = [math.log(y) for y in ys]
    mx = sum(lx) / len(lx)
    my = sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def main():
    smoke = len(sys.argv) > 1 and sys.argv[1] == "smoke"
    Ls = [32, 64] if smoke else [32, 64, 128, 256, 512]
    reps = {32: 3000, 64: 3000, 128: 2000, 256: 1200, 512: 800}
    if smoke:
        reps = {32: 200, 64: 200}
    print("exp636 Kleinberg L sweep alpha in {0,1,2}")
    means = {}
    for alpha in [0, 1, 2]:
        means[alpha] = []
        for L in Ls:
            r = condition(L, float(alpha), reps[L], seed0=3000 + alpha * 100 + L)
            means[alpha].append(r["mean"])
            print(f"alpha={alpha} L={L}: mean={r['mean']:.2f} se={r['se']:.2f} "
                  f"median={r['median']:.1f} reps={reps[L]}", flush=True)
    for alpha in [0, 1, 2]:
        print(f"alpha={alpha} slope={slope(Ls, means[alpha]):.3f} "
              f"ratio_last_first={means[alpha][-1] / means[alpha][0]:.3f}")
    print(f"ratio alpha0/alpha2 at L={Ls[-1]}: {means[0][-1] / means[2][-1]:.3f}")
    print(f"alpha1-alpha0 at L={Ls[0]}: {means[1][0] - means[0][0]:+.2f}, "
          f"at L={Ls[-1]}: {means[1][-1] - means[0][-1]:+.2f}")


if __name__ == "__main__":
    main()
