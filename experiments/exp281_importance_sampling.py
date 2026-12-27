"""exp281: importance sampling weight collapse in dimension.
p=N(0,I_d), proposals: mean shift, defensive mixture, scale mismatch.
Weights are sampled via exact sufficient statistics (log w distributions);
brute-force d-dimensional version kept for test cross-check.
Headline: ESS/N, mean vs median weight, estimator sd/median."""
import math, random, statistics, sys

def ess_frac(ws):
    s = sum(ws); s2 = sum(w * w for w in ws)
    return (s * s) / (len(ws) * s2)

def shift_weights(d, a, n, rng):
    v = d * a * a
    mu, sd = -v / 2, math.sqrt(v)
    return [math.exp(rng.gauss(mu, sd)) for _ in range(n)]

def brute_shift_weights(d, a, n, rng):
    out = []
    for _ in range(n):
        logw = d * a * a / 2
        for _ in range(d):
            logw -= a * rng.gauss(a, 1.0)
        out.append(math.exp(logw))
    return out

def mixture_weights(d, a, n, rng, eps=0.1):
    v = d * a * a
    sd = math.sqrt(v)
    out = []
    for _ in range(n):
        if rng.random() < eps:  # x from p: log(p/q) ~ N(+v/2, v)
            logw = rng.gauss(v / 2, sd)
        else:                   # x from q: log(p/q) ~ N(-v/2, v)
            logw = rng.gauss(-v / 2, sd)
        t = -logw
        out.append(0.0 if t > 60 else 1.0 / ((1 - eps) * math.exp(t) + eps))
    return out

def scale_weights(d, sigma, n, rng):
    # log w = d log sigma + ((1-sigma^2)/2) * Chi2_d
    c = (1 - sigma * sigma) / 2
    base = d * math.log(sigma)
    if d == 1:  # Chi2_1 = z^2, much faster than gammavariate
        return [math.exp(base + c * rng.gauss(0, 1) ** 2) for _ in range(n)]
    return [math.exp(base + c * rng.gammavariate(d / 2, 2.0)) for _ in range(n)]

def ew2_scale_1d(sigma):
    if sigma <= 1 / math.sqrt(2):
        return math.inf
    return sigma / math.sqrt(2 - 1 / sigma ** 2)

def summarize(label, gen, reps):
    ess, means, medw, maxw = [], [], [], []
    for _ in range(reps):
        ws = gen()
        ess.append(ess_frac(ws))
        means.append(statistics.mean(ws))
        medw.append(statistics.median(ws))
        maxw.append(max(ws))
    def q(vals, p):
        s = sorted(vals); return s[min(len(s) - 1, int(p * len(s)))]
    print(f"{label}: ESS/N median={statistics.median(ess):.5f} mean={statistics.mean(ess):.5f} "
          f"q10={q(ess,0.1):.5f} q90={q(ess,0.9):.5f} | est mean={statistics.mean(means):.4f} "
          f"median={statistics.median(means):.4f} sd={statistics.stdev(means):.4f} | "
          f"median_w={statistics.median(medw):.4f} mean/med_w={statistics.mean(means)/statistics.median(medw):.2f} "
          f"max_w_median={statistics.median(maxw):.1f}", flush=True)
    return ess, means

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    rng = random.Random(20261227)
    N, reps = (2000, 30) if smoke else (20000, 400)
    for d in [1, 5, 10, 20, 40]:
        summarize(f"shift a=0.5 d={d} N={N} reps={reps}",
                  lambda d=d: shift_weights(d, 0.5, N, rng), reps)
    rng2 = random.Random(777)
    summarize("shift a=0.5 d=20 alt-seed", lambda: shift_weights(20, 0.5, N, rng2), reps)
    summarize("mixture 0.9q+0.1p d=20", lambda: mixture_weights(20, 0.5, N, rng), reps)
    summarize("mixture 0.9q+0.1p d=40", lambda: mixture_weights(40, 0.5, N, rng), reps)
    for sigma in [0.8, 1.25]:
        summarize(f"scale sigma={sigma} d=10", lambda s=sigma: scale_weights(10, s, N, rng), reps)
    # infinite-variance sigma=0.6, d=1: IQR of estimator vs N
    for n in ([2000, 20000] if smoke else [2000, 200000]):
        ests = [statistics.mean(scale_weights(1, 0.6, n, rng)) for _ in range(400 if not smoke else 40)]
        s = sorted(ests)
        iqr = s[int(0.75 * len(s))] - s[int(0.25 * len(s))]
        print(f"sigma=0.6 d=1 N={n}: est median={statistics.median(ests):.4f} "
              f"IQR={iqr:.4f} sd={statistics.stdev(ests):.4f} max={max(ests):.2f}", flush=True)
    # rare event P(X1>2)
    p_true = 0.0227501
    rreps = 40 if smoke else 500
    for label, gen in [
        ("rare plain MC", lambda: [1.0 if rng.gauss(0, 1) > 2 else 0.0 for _ in range(N)]),
        ("rare shift x1 by 2", lambda: [(math.exp(-2 * x + 2) if x > 2 else 0.0)
                                        for x in (rng.gauss(2, 1) for _ in range(N))]),
        ("rare shift all20 by 0.5", lambda: [
            (math.exp(-0.5 * x + 0.125 + rng.gauss(-19 * 0.125, math.sqrt(19 * 0.25))) if x > 2 else 0.0)
            for x in (rng.gauss(0.5, 1) for _ in range(N))]),
    ]:
        ests = [statistics.mean(gen()) for _ in range(rreps)]
        print(f"{label}: est mean={statistics.mean(ests):.5f} median={statistics.median(ests):.5f} "
              f"sd={statistics.stdev(ests):.5f} rel_sd={statistics.stdev(ests)/p_true:.4f}", flush=True)
