"""exp203: gambler's ruin duration distribution.
Exact DP over positions 0..N (absorbing), tracking win/lose absorption
mass per time step; MC cross-check for fair x=50.
Centre check: positions N+1, mean/median/sd/conditional means separated.
"""
import sys
import numpy as np

def dp(p, x, N, t_max=60000, tol=1e-13):
    """Return dict of exact (truncated) duration stats."""
    v = np.zeros(N + 1); v[x] = 1.0
    win_t, lose_t = [], []  # mass absorbed at each t (index t-1)
    for t in range(1, t_max + 1):
        nv = np.zeros(N + 1)
        nv[1:N] = p * v[0:N-1] + (1 - p) * v[2:N+1]
        # mass moving into boundaries this step:
        lose_t.append((1 - p) * v[1]); win_t.append(p * v[N-1])
        v = nv
        if v.sum() < tol:
            break
    win = np.array(win_t); lose = np.array(lose_t)
    ts = np.arange(1, len(win) + 1, dtype=float)
    tot = win + lose
    cdf = np.cumsum(tot)
    def quant(q): return float(ts[np.searchsorted(cdf, q)])
    pw, pl = win.sum(), lose.sum()
    mean = float((ts * tot).sum())
    var = float((ts**2 * tot).sum() - mean**2)
    return dict(p_win=float(pw), mean=mean, median=quant(0.5),
                q90=quant(0.9), sd=float(np.sqrt(var)),
                tail7500=float(1 - cdf[min(7499, len(cdf)-1)]),
                cond_win=float((ts * win).sum() / pw),
                cond_lose=float((ts * lose).sum() / pl),
                residual=float(v.sum()))

def mc(rng, p, x, N, trials):
    pos = np.full(trials, x); t_abs = np.zeros(trials, dtype=int)
    alive = np.ones(trials, bool); t = 0
    while alive.any():
        t += 1
        idx = np.where(alive)[0]
        pos[idx] += np.where(rng.random(len(idx)) < p, 1, -1)
        done = (pos[idx] == 0) | (pos[idx] == N)
        t_abs[idx[done]] = t; alive[idx[done]] = False
    return pos == N, t_abs

def show(label, d):
    print(f"{label}: p_win={d['p_win']:.4f} mean={d['mean']:.1f} median={d['median']:.0f} "
          f"q90={d['q90']:.0f} sd={d['sd']:.1f} P(T>7500)={d['tail7500']:.4f} "
          f"E[T|win]={d['cond_win']:.1f} E[T|lose]={d['cond_lose']:.1f} "
          f"ratio={d['cond_win']/d['cond_lose']:.3f} resid={d['residual']:.2e}", flush=True)

def run(seed=203, scale=1):
    show("fair_x50", dp(0.5, 50, 100))
    show("drift051_x50", dp(0.51, 50, 100))
    show("fair_x10", dp(0.5, 10, 100))
    show("robust_drift049_x50", dp(0.49, 50, 100))
    rng = np.random.default_rng(seed)
    trials = max(200, int(4000 * scale))
    w, t = mc(rng, 0.5, 50, 100, trials)
    print(f"mc_fair_x50: trials={trials} p_win={w.mean():.4f} "
          f"se={np.sqrt(w.mean()*(1-w.mean())/trials):.4f} mean={t.mean():.1f} "
          f"se_mean={t.std(ddof=1)/np.sqrt(trials):.1f} median={np.median(t):.0f}")

if __name__ == "__main__":
    run(scale=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
