"""exp626 follow-up to exp625: sigma sweep toward sigma_c (jump target
shrinks continuously), tipping sharpness at mu=0.6, finite-N scaling
of final-fraction sd (sigma=0.5) and of cliff-top bimodality
(sigma=0.1, r0=0.5)."""
import math

import numpy as np

from exp625_granovetter import agent_finals, iterate, normal_cdf


def main():
    print("== sigma sweep mu=0.5 r0=0.51 / 0.49 ==")
    for sigma in (0.2, 0.3, 0.35, 0.38, 0.39, 0.395, 0.45, 0.5):
        cdf = normal_cdf(0.5, sigma)
        hi = iterate(0.51, cdf, steps=20000)
        lo = iterate(0.49, cdf, steps=20000)
        print(f"sigma={sigma}: low={lo:.6f} high={hi:.6f} jump={hi-lo:.6f}")
    print("== mu=0.6 sigma=0.1 sharpness ==")
    cdf = normal_cdf(0.6, 0.1)
    for r0 in (0.62, 0.63, 0.634, 0.635, 0.64, 0.65):
        print(f"r0={r0} -> {iterate(r0, cdf):.6f}")
    print("== finite N sd scaling sigma=0.5 r0=0.01 ==")
    for n, reps, seed in ((500, 1000, 627), (5000, 1000, 628), (50000, 500, 629)):
        rng = np.random.default_rng(seed)
        fin = agent_finals(n, reps, 0.5, 0.5, 0.01, rng)
        theory = math.sqrt(0.25 / n) / (1 - 2 / math.sqrt(2 * math.pi))
        print(f"N={n} reps={reps}: mean={fin.mean():.4f} sd={fin.std():.4f} "
              f"theory_sd={theory:.4f}")
    print("== cliff-top bimodality vs N sigma=0.1 r0=0.5 ==")
    for n, reps, seed in ((500, 1000, 630), (5000, 1000, 631), (50000, 500, 632)):
        rng = np.random.default_rng(seed)
        fin = agent_finals(n, reps, 0.5, 0.1, 0.5, rng)
        print(f"N={n} reps={reps}: mean={fin.mean():.4f} "
              f"P(>0.9)={np.mean(fin>0.9):.4f} P(<0.1)={np.mean(fin<0.1):.4f} "
              f"P(0.4-0.6)={np.mean((fin>0.4)&(fin<0.6)):.4f}")


if __name__ == "__main__":
    main()
