"""exp200: NN-TSP macroscopic jump -- remaining count k at the max edge,
and whether the residual point set at k=20 already shows the jump
(Uncertainty198). Open path (no closing edge), unit square.
"""
import sys
import numpy as np


def tour_record(pts, start):
    n = len(pts)
    visited = np.zeros(n, bool)
    visited[start] = True
    cur = start
    edges = []
    snap20_maxdist = None
    for j in range(n - 1):
        remaining = n - j - 1  # unvisited count before this edge, incl. target
        d = np.hypot(pts[:, 0] - pts[cur, 0], pts[:, 1] - pts[cur, 1])
        if remaining == 20:
            snap20_maxdist = float(d[~visited].max())
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        edges.append(float(d[nxt]))
        visited[nxt] = True
        cur = nxt
    edges = np.array(edges)
    i = int(np.argmax(edges))
    k = n - i - 1  # remaining incl. target when max edge traversed
    return dict(max_edge=float(edges[i]), k=k, pos_frac=(i + 1) / n,
                snap20=snap20_maxdist)


def collect(n, trials, rng):
    recs = []
    for _ in range(trials):
        pts = rng.random((n, 2))
        recs.append(tour_record(pts, int(rng.integers(n))))
    return recs


def stats(x):
    x = np.asarray(x, float)
    return (f"mean={x.mean():.4f} se={x.std(ddof=1)/np.sqrt(len(x)):.4f} "
            f"median={np.median(x):.4f} sd={x.std(ddof=1):.4f}")


def report(n, trials, rng, label):
    recs = collect(n, trials, rng)
    k = np.array([r["k"] for r in recs], float)
    me = np.array([r["max_edge"] for r in recs])
    print(f"{label} n={n} trials={trials}")
    print("k", stats(k), "q25", np.quantile(k, .25), "q75", np.quantile(k, .75),
          "q90", np.quantile(k, .9))
    print("P(k<=5)", f"{(k<=5).mean():.4f}", "P(k=1)", f"{(k==1).mean():.4f}",
          "P(k<=20)", f"{(k<=20).mean():.4f}")
    print("max_edge", stats(me))
    print("pos_frac", stats([r["pos_frac"] for r in recs]))
    print("corr(max_edge,log k)", f"{np.corrcoef(me, np.log(k))[0,1]:.4f}")
    if n >= 20:
        snap = np.array([r["snap20"] for r in recs])
        print("snap20_maxdist", stats(snap))
        print("snap20/max_edge", stats(snap / me))
        print("corr(snap20,max_edge)", f"{np.corrcoef(snap, me)[0,1]:.4f}")


def main():
    smoke = "--smoke" in sys.argv
    rng = np.random.default_rng(200001)
    report(800, 10 if smoke else 240, rng, "main")
    report(200, 10 if smoke else 240, rng, "robust-n200")
    rng2 = np.random.default_rng(200002)
    report(800, 5 if smoke else 120, rng2, "altseed")


if __name__ == "__main__":
    main()
