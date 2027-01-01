"""exp790: conformal conditional-coverage sweeps (exp789 follow-up).

Analytic mixture quantiles for alpha / sigma-ratio / group-proportion
sweeps, distribution shift, and normalized scores with (a) shrunk
sigma_hat (bias) vs (b) multiplicative-noise sigma_hat (no bias).
Sim confirmation for the noisy case.
"""
import math, random, statistics
from exp789_conformal import Phi, cov, mix_quantile, conformal_q

def sweep_alpha():
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        q = mix_quantile(alpha)
        print(f"alpha={alpha}: q={q:.4f} easy={cov(q,1):.4f} "
              f"hard={cov(q,3):.4f} gap={cov(q,1)-cov(q,3):.4f}")

def sweep_ratio():
    for r in (1.0, 1.5, 2.0, 3.0, 5.0):
        q = mix_quantile(0.1, sh=r)
        print(f"ratio={r}: q={q:.4f} easy={cov(q,1):.4f} hard={cov(q,r):.4f}")

def sweep_prop():
    for pe in (0.95, 0.8, 0.5, 0.2):
        q = mix_quantile(0.1, pe=pe)
        print(f"pe={pe}: q={q:.4f} easy={cov(q,1):.4f} hard={cov(q,3):.4f}")

def shift():
    q = mix_quantile(0.1)  # calibrated at pe=0.8
    for pe_test in (0.95, 0.8, 0.5, 0.2):
        m = pe_test * cov(q, 1) + (1 - pe_test) * cov(q, 3)
        print(f"shift pe_test={pe_test}: marginal={m:.4f}")

def shrunk(she=1.3, shh=2.2, alpha=0.1):
    lo, hi = 0.0, 20.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if 0.8 * cov(mid * she, 1) + 0.2 * cov(mid * shh, 3) < 1 - alpha:
            lo = mid
        else:
            hi = mid
    qs = (lo + hi) / 2
    print(f"shrunk sigma_hat=({she},{shh}): qs={qs:.4f} "
          f"easy={cov(qs*she,1):.4f} hard={cov(qs*shh,3):.4f} "
          f"meanwidth={2*qs*(0.8*she+0.2*shh):.4f}")
    return qs

def noisy(tau=0.5, n=2000, reps=300, seed=790):
    """sigma_hat = sigma*exp(tau*W), W independent per point, same law
    in both groups. Score |resid|/sigma_hat; interval halfwidth
    qs*sigma_hat. Coverage per group analytic given qs; width mean
    over test points simulated."""
    rng = random.Random(seed)
    ce, ch, widths = [], [], []
    for _ in range(reps):
        scores = []
        for _ in range(n):
            sigma = 1.0 if rng.random() < 0.8 else 3.0
            shat = sigma * math.exp(tau * rng.gauss(0, 1))
            scores.append(abs(rng.gauss(0, sigma)) / shat)
        qs = conformal_q(scores, 0.1)
        # P(|Z| <= qs*exp(tau*W)) is group-independent; estimate by
        # numeric integration over W for exactness
        tot, m = 0.0, 400
        for i in range(m + 1):
            w = -5 + 10 * i / m
            wt = 1 if i in (0, m) else (4 if i % 2 else 2)
            tot += wt * (2 * Phi(qs * math.exp(tau * w)) - 1) \
                * math.exp(-w * w / 2) / math.sqrt(2 * math.pi)
        c = tot * 10 / m / 3
        ce.append(c); ch.append(c)
        ws = []
        for _ in range(2000):
            sigma = 1.0 if rng.random() < 0.8 else 3.0
            ws.append(2 * qs * sigma * math.exp(tau * rng.gauss(0, 1)))
        widths.append(statistics.mean(ws))
    print(f"noisy tau={tau}: cov easy={statistics.mean(ce):.4f} "
          f"hard={statistics.mean(ch):.4f} (identical by construction) "
          f"meanwidth={statistics.mean(widths):.4f} "
          f"sd={statistics.pstdev(widths):.4f}")
    return statistics.mean(ce), statistics.mean(widths)

if __name__ == "__main__":
    sweep_alpha(); sweep_ratio(); sweep_prop(); shift()
    shrunk(); shrunk(1.15, 2.6)
    noisy(0.5); noisy(0.3)
