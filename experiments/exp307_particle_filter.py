"""exp307: particle filter ESS collapse in dimension.

Prior x~N(0,I_d), observation y, likelihood N(y, sigma^2 I).
Bootstrap proposal = prior. ESS/N theory (y=0):
  (E w)^2/E w^2 = [sqrt(1+2/s^2)/(1+1/s^2)]^d
Alternatives: optimal (posterior) proposal, tempering without move,
systematic vs multinomial resampling, Student-t likelihood.
Only x1 and ||x||^2 are needed: x1~N(0,1), rest ~ chi2_{d-1}.
"""
import math, random, statistics, sys

SCALE = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0

def ess_of(logw):
    m = max(logw)
    ws = [math.exp(v - m) for v in logw]
    s = sum(ws); s2 = sum(w * w for w in ws)
    return s * s / s2, max(ws) / s

def draw(rng, d, yval, sigma, n, lik="gauss"):
    """return ess/n, maxshare, weighted mean of x1"""
    logw = []
    x1s = []
    for _ in range(n):
        x1 = rng.gauss(0, 1)
        rest = rng.gammavariate((d - 1) / 2, 2) if d > 1 else 0.0
        # sum (xi-y)^2 = (x1-y)^2 + rest -2y*sum_{i>1} xi + (d-1) y^2
        # sum_{i>1} xi given rest: need joint; instead draw sum separately:
        # Use representation only valid for y=0 or via extra gaussian:
        if yval == 0.0:
            ss = x1 * x1 + rest
        else:
            # sum_{i>1} xi ~ N(0,d-1), and rest = S^2/(d-1) + chi2_{d-2}
            ssum = rng.gauss(0, math.sqrt(d - 1)) if d > 1 else 0.0
            rest2 = rng.gammavariate((d - 2) / 2, 2) if d > 2 else 0.0
            ss = (x1 - yval) ** 2 + rest2 + ssum * ssum / (d - 1) \
                 - 2 * yval * ssum + (d - 1) * yval * yval
        if lik == "gauss":
            lw = -ss / (2 * sigma * sigma)
        else:  # student t nu=3, scale=sigma, per-coordinate product:
            # need per-coordinate ss; approximate with ss/d per coord is wrong.
            raise ValueError("t handled separately")
        logw.append(lw); x1s.append(x1)
    ess, mx = ess_of(logw)
    m = max(logw); ws = [math.exp(v - m) for v in logw]; s = sum(ws)
    mean = sum(w * x for w, x in zip(ws, x1s)) / s
    return ess / n, mx, mean

def draw_t(rng, d, scale, n, nu=3.0):
    logw = []
    for _ in range(n):
        lw = 0.0
        for _i in range(d):
            x = rng.gauss(0, 1)
            lw += -(nu + 1) / 2 * math.log1p((x / scale) ** 2 / nu)
        logw.append(lw)
    ess, mx = ess_of(logw)
    return ess / n

def theory(d, sigma):
    return (math.sqrt(1 + 2 / sigma**2) / (1 + 1 / sigma**2)) ** d

def main():
    rng = random.Random(307)
    n = int(50000 * SCALE); reps = max(4, int(20 * SCALE))
    print(f"N={n} reps={reps}")
    for d, sigma in [(1,1),(5,1),(10,1),(20,1),(50,1),(10,0.5),(50,2.0)]:
        vals = [draw(rng, d, 0.0, sigma, n)[0] for _ in range(reps)]
        print(f"ESS sigma={sigma} d={d} median={statistics.median(vals):.6g} "
              f"mean={statistics.mean(vals):.6g} theory={theory(d,sigma):.6g}")
    # max share d=50
    nbig = int(200000 * SCALE)
    for seed in (1, 2):
        r = random.Random(seed)
        essn, mx, mean = draw(r, 50, 0.0, 1.0, nbig)
        print(f"maxshare d=50 seed={seed} ess/n={essn:.6g} max={mx:.6g}")
    # RMSE of posterior mean x1, bootstrap vs optimal proposal
    for d in (10, 50):
        errs = [draw(rng, d, 0.0, 1.0, n)[2] for _ in range(reps)]
        rmse = math.sqrt(statistics.mean([e*e for e in errs]))
        # optimal proposal: x1 ~ posterior N(0, 0.5), plain mean
        oerrs = []
        for _ in range(reps):
            oerrs.append(statistics.mean([rng.gauss(0, math.sqrt(0.5))
                                          for _ in range(n)]))
        ormse = math.sqrt(statistics.mean([e*e for e in oerrs]))
        print(f"RMSE d={d} bootstrap={rmse:.6g} optimal={ormse:.6g} "
              f"ratio={rmse/ormse:.4g} medianerr={statistics.median([abs(e) for e in errs]):.6g}")
    # tempering d=20, 10 steps, resample, no move; track unique ancestors
    d, steps = 20, 10
    for label in ("plain", "tempered"):
        errs = []; uniq = []
        for _ in range(reps):
            x1s = [rng.gauss(0, 1) for _ in range(n)]
            ss = [x*x + rng.gammavariate((d-1)/2, 2) for x in x1s]
            anc = list(range(n))
            if label == "plain":
                logw = [-v/2 for v in ss]
                m = max(logw); ws = [math.exp(v-m) for v in logw]; s = sum(ws)
                errs.append(sum(w*x for w, x in zip(ws, x1s))/s)
                uniq.append(1.0)
            else:
                for k in range(steps):
                    logw = [-(1/steps)*v/2 for v in ss]
                    m = max(logw); ws = [math.exp(v-m) for v in logw]; s = sum(ws)
                    cum = []; a = 0.0
                    for w in ws:
                        a += w/s; cum.append(a)
                    import bisect
                    idx = [bisect.bisect_left(cum, rng.random()) for _ in range(n)]
                    x1s = [x1s[i] for i in idx]; ss = [ss[i] for i in idx]
                    anc = [anc[i] for i in idx]
                errs.append(statistics.mean(x1s))
                uniq.append(len(set(anc))/n)
        rmse = math.sqrt(statistics.mean([e*e for e in errs]))
        print(f"temper {label} rmse={rmse:.6g} unique={statistics.median(uniq):.4g}")
    # resampling scheme variance, fixed weights
    d = 10
    x1s = [rng.gauss(0, 1) for _ in range(n)]
    ss = [x*x + rng.gammavariate((d-1)/2, 2) for x in x1s]
    logw = [-v/2 for v in ss]; m = max(logw)
    ws = [math.exp(v-m) for v in logw]; s = sum(ws); ws = [w/s for w in ws]
    cum = []; a = 0.0
    for w in ws:
        a += w; cum.append(a)
    import bisect
    R = max(50, int(500*SCALE))
    multi = []; syst = []
    for _ in range(R):
        idx = [bisect.bisect_left(cum, rng.random()) for _ in range(n)]
        multi.append(statistics.mean([x1s[i] for i in idx]))
        u0 = rng.random()/n
        idx = [bisect.bisect_left(cum, u0 + k/n) for k in range(n)]
        syst.append(statistics.mean([x1s[i] for i in idx]))
    vm, vs = statistics.variance(multi), statistics.variance(syst)
    print(f"resample var multinomial={vm:.6g} systematic={vs:.6g} ratio={vs/vm:.4g}")
    # robustness: y=1 all coords; student-t
    vals = [draw(rng, 10, 1.0, 1.0, n)[0] for _ in range(reps)]
    print(f"ESS y=1 d=10 median={statistics.median(vals):.6g} theory~0.045")
    vals = [draw_t(rng, 10, 0.5, n) for _ in range(reps)]
    print(f"ESS student-t nu3 scale0.5 d=10 median={statistics.median(vals):.6g} "
          f"mean={statistics.mean(vals):.6g}")

if __name__ == "__main__":
    main()
