"""exp204 (Uncertainty204): WF strong-selection fixation vs diffusion.
Diffusion u=(1-exp(-2s))/(1-exp(-4Ns)) for single copy p0=1/(2N).
Centre check: copies 2N, mean/median conditional times separated.
"""
import sys, math, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp202_wf_single_copy import wf

def diffusion(N, s):
    return (1 - math.exp(-2 * s)) / (1 - math.exp(-4 * N * s))

def report(label, rng, N, trials, s):
    fixed, t = wf(rng, N, trials, s=s)
    fr = fixed.mean(); se = math.sqrt(fr * (1 - fr) / trials)
    d = diffusion(N, s)
    tf, tl = t[fixed], t[~fixed]
    print(f"{label}: N={N} s={s} trials={trials} fix={fr:.5f} se={se:.5f} "
          f"diffusion={d:.5f} ratio={fr/d:.4f} z={(fr-d)/se:.1f}", flush=True)
    print(f"  cond_fix mean={tf.mean():.1f} se={tf.std(ddof=1)/np.sqrt(len(tf)):.1f} "
          f"median={np.median(tf):.0f} sd={tf.std(ddof=1):.1f} | "
          f"cond_loss mean={tl.mean():.2f} median={np.median(tl):.0f}")
    return fr / d

def run(seed=204, scale=1):
    rng = np.random.default_rng(seed)
    t = lambda x: max(200, int(x * scale))
    r01 = report("s01", rng, 100, t(80000), 0.1)
    report("s01_seed2", np.random.default_rng(seed + 999), 100, t(40000), 0.1)
    report("s03", rng, 100, t(80000), 0.3)
    r05 = report("s05", rng, 100, t(80000), 0.5)
    print(f"ratio_diff_s05_minus_s01={r05 - r01:.4f}")
    report("robust_N25_s02", rng, 25, t(80000), 0.2)

if __name__ == "__main__":
    run(scale=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
