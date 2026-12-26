"""exp197: high-dimensional concentration: sphere dot products and cube distances.

Pair count M=n(n-1)/2 is the position count for dot extremes; per-coordinate
variance drives distance concentration. Report mean/median/sd separately.
"""
import numpy as np

def sphere_stats(d, n, trials, rng, rademacher=False):
    maxs, sds, means = [], [], []
    for _ in range(trials):
        if rademacher:
            x = rng.choice([-1.0, 1.0], size=(n, d)) / np.sqrt(d)
        else:
            x = rng.standard_normal((n, d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        g = x @ x.T
        iu = np.triu_indices(n, 1)
        dots = g[iu]
        maxs.append(dots.max()); sds.append(dots.std()); means.append(dots.mean())
    return np.array(maxs), np.array(sds), np.array(means)

def cube_stats(d, n, trials, rng):
    means, relsds, ratios, meds = [], [], [], []
    for _ in range(trials):
        x = rng.random((n, d))
        # pairwise squared distances via gram
        sq = (x * x).sum(1)
        d2 = sq[:, None] + sq[None, :] - 2 * (x @ x.T)
        np.fill_diagonal(d2, np.inf)
        dist = np.sqrt(np.maximum(d2, 0))
        iu = np.triu_indices(n, 1)
        pair = dist[iu]
        means.append(pair.mean()); meds.append(np.median(pair))
        relsds.append(pair.std() / pair.mean())
        nn = dist.min(1)
        np.fill_diagonal(dist, 0.0)
        ratios.append((nn / dist.max(1)).mean())
    return np.array(means), np.array(meds), np.array(relsds), np.array(ratios)

def summ(name, a):
    print(f"{name}: mean={a.mean():.5f} se={a.std(ddof=1)/np.sqrt(len(a)):.5f} "
          f"median={np.median(a):.5f} sd={a.std(ddof=1):.5f} trials={len(a)}")

def main():
    rng = np.random.default_rng(197001)
    for d, trials in [(10, 30), (100, 30), (1000, 12)]:
        mx, sd, mn = sphere_stats(d, 2000, trials, rng)
        summ(f"sphere d={d} maxdot", mx); summ(f"sphere d={d} dotsd", sd)
        summ(f"sphere d={d} dotmean", mn)
    # second seed for headline d=100
    rng2 = np.random.default_rng(197002)
    mx, sd, _ = sphere_stats(100, 2000, 30, rng2)
    summ("sphere d=100 seed2 maxdot", mx); summ("sphere d=100 seed2 dotsd", sd)
    # robustness: Rademacher vertices
    mx, sd, _ = sphere_stats(100, 2000, 30, rng, rademacher=True)
    summ("rademacher d=100 maxdot", mx); summ("rademacher d=100 dotsd", sd)
    # cube distances
    for d, trials in [(2, 20), (10, 20), (100, 20)]:
        means, meds, relsds, ratios = cube_stats(d, 2000, trials, rng)
        summ(f"cube d={d} pairdist_mean", means); summ(f"cube d={d} pairdist_median", meds)
        summ(f"cube d={d} pairdist_relsd", relsds); summ(f"cube d={d} nn_far_ratio", ratios)

if __name__ == "__main__":
    main()
