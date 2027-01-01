#!/usr/bin/env python3
"""exp714 follow-up: R-scaling and beta sweep of square-root staffing."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp713_square_root_staffing import erlang_b, erlang_c, hw_alpha


def row(R, beta):
    c = int(round(R + beta * math.sqrt(R)))
    pw = erlang_c(c, R)
    b = erlang_b(c, R)
    return dict(R=R, beta_eff=(c - R) / math.sqrt(R), c=c, p_wait=pw,
                hw=hw_alpha((c - R) / math.sqrt(R)), blocking=b,
                sqrtR_B=math.sqrt(R) * b, util=R / c,
                mean_wait=pw / (c - R), cond_wait=1.0 / (c - R),
                C_over_B=pw / b, mean_idle=c - R)


def main():
    print("beta=1 R sweep")
    for R in (10.0, 100.0, 1000.0, 10000.0):
        r = row(R, 1.0)
        print(f"R={R:g} c={r['c']} beta_eff={r['beta_eff']:.3f} Pwait={r['p_wait']:.5f} "
              f"HW={r['hw']:.5f} diff={r['p_wait']-r['hw']:+.5f} B={r['blocking']:.6f} "
              f"sqrtR_B={r['sqrtR_B']:.4f} util={r['util']:.4f} mean_wait={r['mean_wait']:.6f} "
              f"cond_wait={r['cond_wait']:.5f} C/B={r['C_over_B']:.2f} mean_idle={r['mean_idle']}")
    print("R=1000 beta sweep")
    for beta in (0.5, 1.0, 1.5):
        r = row(1000.0, beta)
        print(f"beta={beta} c={r['c']} Pwait={r['p_wait']:.5f} HW={r['hw']:.5f} "
              f"B={r['blocking']:.6f} sqrtR_B={r['sqrtR_B']:.4f} C/B={r['C_over_B']:.2f}")


if __name__ == "__main__":
    main()
