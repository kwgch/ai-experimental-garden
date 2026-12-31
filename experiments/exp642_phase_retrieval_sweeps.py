"""exp642: phase retrieval sweeps - alpha50, n scaling, noise floor, step size."""
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp641_phase_retrieval import make, relerr, summarize, trial, wirtinger


def alpha50(alphas, rates):
    """Linear interpolation of success=0.5 crossing; None if not bracketed."""
    for (a0, r0), (a1, r1) in zip(zip(alphas, rates), zip(alphas[1:], rates[1:])):
        if r0 <= 0.5 <= r1 and r1 > r0:
            return a0 + (0.5 - r0) * (a1 - a0) / (r1 - r0)
    return None


def success_at(n, alpha, reps, seed, **kw):
    rng = np.random.default_rng(seed)
    res = [trial(n=n, alpha=alpha, rng=rng, **kw) for _ in range(reps)]
    return res


def run(reps=40):
    alphas = [2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0, 4.5]
    rates = []
    for alpha in alphas:
        res = success_at(64, alpha, reps, 642100 + int(alpha * 100))
        rates.append(summarize(f"fine n64 alpha={alpha}", [r["err"] for r in res],
                               f"init_corr_mean={statistics.mean(r['init_corr'] for r in res):.3f}"))
    print(f"alpha50_n64={alpha50(alphas, rates)}", flush=True)

    for n in [32, 64, 128]:
        gaps = {}
        for alpha in [3.0, 4.0]:
            res = success_at(n, alpha, reps, 642200 + n * 10 + int(alpha))
            gaps[alpha] = summarize(f"nscale n={n} alpha={alpha}", [r["err"] for r in res])
        print(f"gap_alpha4_minus_alpha3 n={n}: {gaps[4.0] - gaps[3.0]:.3f}", flush=True)

    for sigma in [0.0, 0.05, 0.1, 0.2]:
        res = success_at(64, 6.0, reps, 642300 + int(sigma * 1000), noise=sigma)
        summarize(f"noise alpha6 sigma={sigma}", [r["err"] for r in res])

    for mu in [0.05, 0.1, 0.25, 0.4]:
        res = success_at(64, 6.0, reps, 642400 + int(mu * 1000), mu=mu)
        summarize(f"step alpha6 mu={mu}", [r["err"] for r in res])

    # Exploratory (no pre-registered prediction): truncated spectral init.
    for alpha in [2.0, 3.0, 4.0]:
        res = success_at(64, alpha, reps, 642600 + int(alpha * 100), init="truncated")
        summarize(f"truncated-init alpha={alpha}", [r["err"] for r in res],
                  f"init_corr_mean={statistics.mean(r['init_corr'] for r in res):.3f}")

    # Final-phase contraction slope: per-trajectory fit on err in [1e-10,1e-3],
    # median slope across trajectories (mixing trajectories smears the phase).
    rng = np.random.default_rng(642500)
    slopes = []
    final_errs = []
    for _ in range(20):
        A, x, y, _ = make(64, 6.0, rng)
        _, hist = wirtinger(A, y, mu=0.25, iters=300, track_x=x)
        final_errs.append(hist[-1])
        pts = [(t, np.log10(e)) for t, e in enumerate(hist) if 1e-10 < e < 1e-3]
        if len(pts) >= 3:
            ts = np.array([p[0] for p in pts], dtype=float)
            ls = np.array([p[1] for p in pts])
            slopes.append(float(np.polyfit(ts, ls, 1)[0]))
    if slopes:
        print(f"contraction slope log10err/iter median={statistics.median(slopes):.4f} "
              f"mean={statistics.mean(slopes):.4f} ntraj={len(slopes)}/20 "
              f"median_final_err={statistics.median(final_errs):.4g}", flush=True)
    else:
        print(f"contraction slope undefined median_final_err={statistics.median(final_errs):.4g}",
              flush=True)


if __name__ == "__main__":
    run()
