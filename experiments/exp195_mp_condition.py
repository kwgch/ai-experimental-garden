"""exp195: Marchenko-Pastur edges and condition number.

X is n x m, entries iid mean 0 var 1. Singular values of X lie near
sqrt(m)(1 +- sqrt(n/m)). Square case: s_min ~ 1/sqrt(n), so cond ~ n
in median but the left tail of s_min inflates the mean.
"""
import sys
import numpy as np


def stats(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                sd=float(x.std(ddof=1)), se=float(x.std(ddof=1) / np.sqrt(len(x))))


def edges(rng, n, m, trials, kind="gauss"):
    smax, smin, cond, in_support, mean_eig = [], [], [], [], []
    y = n / m
    lo, hi = (1 - np.sqrt(y)) ** 2, (1 + np.sqrt(y)) ** 2
    for _ in range(trials):
        if kind == "gauss":
            X = rng.standard_normal((n, m))
        else:
            X = rng.choice([-1.0, 1.0], size=(n, m))
        ev = np.linalg.eigvalsh(X @ X.T) / m  # eigenvalues of (1/m)XX^T
        ev = np.maximum(ev, 0.0)
        s = np.sqrt(ev * m)
        smax.append(s[-1]); smin.append(s[0]); cond.append(s[-1] / s[0])
        in_support.append(np.mean((ev >= lo) & (ev <= hi)))
        mean_eig.append(ev.mean())
    return dict(smax=np.array(smax), smin=np.array(smin), cond=np.array(cond),
                in_support=np.array(in_support), mean_eig=np.array(mean_eig))


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(195001)
    t_rect = 40 if smoke else 400
    t_sq = 200 if smoke else 4000
    r = edges(rng, 200, 800, t_rect)
    print("rect gauss n200 m800 trials", t_rect)
    print(" smax/sqrt(m)", stats(r["smax"] / np.sqrt(800)))
    print(" smin/sqrt(m)", stats(r["smin"] / np.sqrt(800)))
    print(" cond", stats(r["cond"]))
    print(" in_support[0.25,2.25]", stats(r["in_support"]))
    print(" mean_eig", stats(r["mean_eig"]))
    r2 = edges(np.random.default_rng(195002), 200, 800, t_rect)
    print("rect gauss altseed cond", stats(r2["cond"]),
          "smax/sqrt(m)", stats(r2["smax"] / np.sqrt(800)))
    rr = edges(rng, 200, 800, t_rect, kind="rademacher")
    print("rect rademacher cond", stats(rr["cond"]),
          "smin/sqrt(m)", stats(rr["smin"] / np.sqrt(800)))
    sq = edges(rng, 200, 200, t_sq)
    c = sq["cond"]
    print("square gauss n200 trials", t_sq)
    print(" smax/sqrt(n)", stats(sq["smax"] / np.sqrt(200)))
    print(" sqrt(n)*smin", stats(np.sqrt(200) * sq["smin"]))
    print(" cond/n", stats(c / 200))
    print(" cond mean/median", float(c.mean() / np.median(c)),
          "P(cond>10n)", float(np.mean(c > 2000)),
          "P(cond>5n)", float(np.mean(c > 1000)))
    # mean cond growth with sample size (tail check): first 500 vs all
    if t_sq >= 1000:
        print(" cond/n mean first500", float((c[:500] / 200).mean()),
              "median first500", float(np.median(c[:500] / 200)))
    sq4 = edges(rng, 400, 400, 100 if smoke else 1000)
    print("square gauss n400 cond/n", stats(sq4["cond"] / 400),
          "mean/median", float(sq4["cond"].mean() / np.median(sq4["cond"])))


if __name__ == "__main__":
    main()
