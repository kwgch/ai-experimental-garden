"""Exp147: broken stick / Dirichlet spacings.
n pieces from n-1 uniform cuts. Theory: E[max]=H_n/n, E[min]=1/n^2,
P(piece>x)=(1-x)^(n-1). Alternative (equal pieces+noise): max<0.025.
Robustness: Dirichlet alpha=0.5 (sparse) raises max share.
Independent implementations: sorted cuts vs normalized Exp(1)."""
import math, random, statistics, sys, time

def pieces_cuts(n, rng):
    cuts = sorted(rng.random() for _ in range(n - 1))
    return [b - a for a, b in zip([0.0] + cuts, cuts + [1.0])]

def pieces_exp(n, rng, alpha=1.0):
    xs = [rng.gammavariate(alpha, 1.0) for _ in range(n)]
    s = sum(xs)
    return [x / s for x in xs]

def run(n=100, reps=20000, seed=147001, alpha=1.0, method="cuts"):
    rng = random.Random(seed)
    maxs, mins, counts = [], [], []
    for _ in range(reps):
        p = pieces_cuts(n, rng) if method == "cuts" else pieces_exp(n, rng, alpha)
        maxs.append(max(p)); mins.append(min(p))
        counts.append(sum(x > 0.02 for x in p))
    se = lambda v: statistics.pstdev(v) / math.sqrt(len(v))
    return dict(max_mean=statistics.fmean(maxs), max_se=se(maxs),
                max_med=statistics.median(maxs),
                min_mean=statistics.fmean(mins), min_se=se(mins),
                p_max_gt_01=sum(m > 0.1 for m in maxs) / reps,
                count_gt_002=statistics.fmean(counts), count_se=se(counts))

if __name__ == "__main__":
    t0 = time.time(); smoke = "--smoke" in sys.argv
    reps = 2000 if smoke else 20000
    for label, kw in [("cuts alpha=1", dict(method="cuts")),
                      ("exp alpha=1 altseed", dict(method="exp", seed=999147)),
                      ("exp alpha=0.5", dict(method="exp", alpha=0.5)),
                      ("exp alpha=2", dict(method="exp", alpha=2.0))]:
        r = run(reps=reps, **kw)
        print(label, " ".join(f"{k}={v:.6g}" for k, v in r.items()), flush=True)
    print(f"H_100/100={sum(1/k for k in range(1,101))/100:.6f} "
          f"gumbel_med={(math.log(100)+0.36651)/100:.6f} "
          f"count_theory={100*0.98**99:.4f} elapsed={time.time()-t0:.1f}s")
