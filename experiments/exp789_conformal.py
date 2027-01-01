"""exp789: split conformal - marginal 90% coverage hides easy/hard split.

Calibration residuals: easy (80%, sigma=1) / hard (20%, sigma=3), mean 0.
Score |resid|, qhat = ceil((n+1)(1-alpha))-th order statistic.
Coverage given qhat is analytic: cov(q,sigma)=2*Phi(q/sigma)-1.
Alternative mechanism: Mondrian (group-wise) calibration.
Robustness: calibration n=100.
"""
import math, random, statistics

def Phi(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))

def cov(q, sigma):
    return 2 * Phi(q / sigma) - 1

def mix_cdf(q, pe=0.8, se=1.0, sh=3.0):
    return pe * cov(q, se) + (1 - pe) * cov(q, sh)

def mix_quantile(alpha, pe=0.8, se=1.0, sh=3.0):
    lo, hi = 0.0, 40.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if mix_cdf(mid, pe, se, sh) < 1 - alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2

def conformal_q(scores, alpha):
    s = sorted(scores)
    k = math.ceil((len(s) + 1) * (1 - alpha))
    if k > len(s):
        return math.inf
    return s[k - 1]

def draw_cal(rng, n, pe=0.8, se=1.0, sh=3.0):
    easy, hard = [], []
    for _ in range(n):
        if rng.random() < pe:
            easy.append(abs(rng.gauss(0, se)))
        else:
            hard.append(abs(rng.gauss(0, sh)))
    return easy, hard

def summarize(xs):
    xs = [x for x in xs if math.isfinite(x)]  # drop inf-q reps (tiny subset)
    return (statistics.mean(xs), statistics.median(xs),
            statistics.pstdev(xs))

def run(n=1000, reps=4000, alpha=0.1, seed=789):
    rng = random.Random(seed)
    qs, marg, ce, ch = [], [], [], []
    m_ce, m_ch, m_width_mean, m_width_med, p_width = [], [], [], [], []
    for _ in range(reps):
        easy, hard = draw_cal(rng, n)
        q = conformal_q(easy + hard, alpha)
        qs.append(q)
        ce.append(cov(q, 1.0)); ch.append(cov(q, 3.0))
        marg.append(0.8 * ce[-1] + 0.2 * ch[-1])
        p_width.append(2 * q)
        qe = conformal_q(easy, alpha); qh = conformal_q(hard, alpha)
        m_ce.append(cov(qe, 1.0)); m_ch.append(cov(qh, 3.0))
        m_width_mean.append(0.8 * 2 * qe + 0.2 * 2 * qh)
        m_width_med.append(2 * qe)  # median test point is easy (80%)
    out = dict(n=n, reps=reps,
               q=summarize(qs), marg=summarize(marg),
               easy=summarize(ce), hard=summarize(ch),
               mond_easy=summarize(m_ce), mond_hard=summarize(m_ch),
               mond_width_mean=summarize(m_width_mean),
               mond_width_med=summarize(m_width_med),
               pooled_width=summarize(p_width))
    return out

def fmt(name, t):
    return f"{name}: mean={t[0]:.4f} median={t[1]:.4f} sd={t[2]:.4f}"

if __name__ == "__main__":
    print("analytic mixture q(alpha=0.1) =", round(mix_quantile(0.1), 4))
    for n, reps in ((1000, 4000), (100, 20000)):
        r = run(n=n, reps=reps)
        print(f"--- calibration n={n} reps={reps}")
        for k in ("q", "marg", "easy", "hard", "pooled_width",
                  "mond_easy", "mond_hard", "mond_width_mean",
                  "mond_width_med"):
            print(fmt(k, r[k]))
        print(f"hard/easy cov sd ratio = {r['hard'][2]/r['easy'][2]:.2f}")
        print(f"width mean diff pooled-mondrian = "
              f"{r['pooled_width'][0]-r['mond_width_mean'][0]:.4f}, "
              f"median diff = {r['pooled_width'][1]-r['mond_width_med'][1]:.4f}")
