#!/usr/bin/env python3
"""exp180: Rademacher log|det| left tail - near-singular or artifact?
(Uncertainty180, follow-up of exp178)

Predictions 1101-1106 recorded before running.
det of a +-1 matrix is divisible by 2^{n-1}, so a nonzero det has
log|det| >= (n-1)ln2. Any slogdet value below that is an exactly
singular matrix misclassified by floating point, with log|det| set
by rounding noise. exp178 n=16 raw mean offset -0.67 / sd 6.82
vs median +0.52 suggests exactly this artifact.
Alternative: true near-singular matrices pile up just above the
bound and the left tail survives cleaning.
Centre check: n x n entries, min nonzero |det| bound explicit;
mean/median/sd separated, raw vs cleaned.
"""
import math, sys
import numpy as np

def min_logdet(n):
    return (n - 1) * math.log(2)

def summarise(vals):
    return float(vals.mean()), float(np.median(vals)), float(vals.std())

def run(n, trials, seed):
    rng = np.random.default_rng(seed)
    rad = rng.choice([-1.0, 1.0], size=(trials, n, n))
    sign, logdet = np.linalg.slogdet(rad)
    bound = min_logdet(n)
    impossible = logdet < bound - 0.01  # includes sign==0 -> -inf
    clean = logdet[~impossible]
    gsign, glogdet = np.linalg.slogdet(rng.standard_normal((trials, n, n)))
    gm, gmed, gsd = summarise(glogdet)
    raw = logdet[np.isfinite(logdet)]
    rm, rmed, rsd = summarise(raw)
    cm, cmed, csd = summarise(clean)
    imp = logdet[impossible & np.isfinite(logdet)]
    print(f"n={n} trials={trials} bound={bound:.3f} "
          f"impossible_frac={impossible.mean():.5f} sign0_frac={(sign == 0).mean():.5f} "
          f"imp_median={np.median(imp) if len(imp) else float('nan'):.2f} "
          f"imp_min={imp.min() if len(imp) else float('nan'):.2f}", flush=True)
    print(f"n={n} rad raw mean={rm:.4f} median={rmed:.4f} sd={rsd:.4f} "
          f"offset_raw={rm-gm:+.4f} | clean mean={cm:.4f} median={cmed:.4f} "
          f"sd={csd:.4f} offset_clean={cm-gm:+.4f} "
          f"(SE {math.sqrt(csd**2/len(clean)+gsd**2/trials):.4f}) "
          f"median_offset={cmed-gmed:+.4f} gauss mean={gm:.4f} sd={gsd:.4f}",
          flush=True)
    # just-above-bound pileup check (true near-singular alternative)
    near = ((logdet >= bound - 0.01) & (logdet < bound + 0.7)).mean()
    print(f"n={n} near_bound_frac[bound,bound+0.7)={near:.5f} "
          f"clean_q01={np.quantile(clean, 0.01):.3f} gauss_q01={np.quantile(glogdet, 0.01):.3f}",
          flush=True)

def main():
    if "--smoke" in sys.argv:
        run(16, 500, 1)
        return
    run(8, 20000, 20261226)
    run(12, 20000, 20261227)
    run(16, 20000, 20261228)
    run(16, 10000, 999)  # alt seed
    run(24, 10000, 20261229)
    run(32, 8000, 20261230)
    run(48, 4000, 20261231)

if __name__ == "__main__":
    main()
