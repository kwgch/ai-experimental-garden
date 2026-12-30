#!/usr/bin/env python3
"""exp532: shock-position diffusion on the alpha=beta line of open TASEP.

Position estimator from particle number M: if a step sits at s with
left density rho- = alpha and right density rho+ = 1-beta, then
M = rho- s + rho+ (N-s), so s = (rho+ N - M)/(rho+ - rho-).
Sample M and midpoint occupancy every 20 sweeps; report sd(s),
corr(s, mid occupancy), and autocorrelation at lags 1000/5000 sweeps.
Same byte-masked random sequential update as exp531 (N=127).
"""
import random
import statistics


def run_shock(alpha, n=127, burn=30000, measure=300000, seed=532,
              sample_every=20):
    beta = alpha
    assert (n + 1) & n == 0
    rng = random.Random(seed)
    occ = bytearray(n)
    for i in range(n):
        rho = alpha + (1 - 2 * alpha) * (i + 0.5) / n
        occ[i] = 1 if rng.random() < rho else 0
    mask = n
    series_s = []
    series_mid = []

    def sweep_block(sweeps):
        data = rng.randbytes(sweeps * (n + 1))
        rnd = rng.random
        for b in data:
            i = b & mask
            if i == 0:
                if not occ[0] and rnd() < alpha:
                    occ[0] = 1
            elif i == n:
                if occ[n - 1] and rnd() < beta:
                    occ[n - 1] = 0
            elif occ[i - 1] and not occ[i]:
                occ[i - 1] = 0
                occ[i] = 1

    done = 0
    while done < burn:
        step = min(1000, burn - done)
        sweep_block(step)
        done += step
    rho_plus = 1 - beta
    jump = rho_plus - alpha
    done = 0
    while done < measure:
        sweep_block(sample_every)
        done += sample_every
        m = sum(occ)
        series_s.append((rho_plus * n - m) / jump)
        series_mid.append(occ[n // 2])
    return series_s, series_mid


def corr(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    return num / den


def acf(xs, lag):
    return corr(xs[:-lag], xs[lag:])


def summarize(alpha, series_s, series_mid, sample_every=20):
    return {
        "mean_s": statistics.fmean(series_s),
        "sd_s": statistics.pstdev(series_s),
        "corr_mid": corr(series_s, series_mid),
        "acf1000": acf(series_s, 1000 // sample_every),
        "acf5000": acf(series_s, 5000 // sample_every),
        "frac_s_outside": sum(1 for s in series_s if s < 0 or s > 127) / len(series_s),
        "n_samples": len(series_s),
    }


def main():
    for alpha, kw in [(0.2, dict(burn=30000, measure=300000, seed=5321)),
                      (0.3, dict(burn=20000, measure=200000, seed=5322))]:
        s, mid = run_shock(alpha, **kw)
        r = summarize(alpha, s, mid)
        print(f"alpha=beta={alpha}: mean_s={r['mean_s']:.2f} sd_s={r['sd_s']:.2f} "
              f"corr_mid={r['corr_mid']:.3f} acf1000={r['acf1000']:.3f} "
              f"acf5000={r['acf5000']:.3f} frac_outside={r['frac_s_outside']:.3f} "
              f"samples={r['n_samples']}", flush=True)


if __name__ == "__main__":
    main()
