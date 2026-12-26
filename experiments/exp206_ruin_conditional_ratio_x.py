"""exp206: gambler's ruin conditional-duration ratio vs starting x.
Follow-up of Uncertainty205. Exact DP over positions 0..N (absorbing),
tracking win/lose absorption mass per time step (as exp203, extended with
conditional quantiles).
Centre check: N+1=101 positions; conditional mean/median/q90 separated
(heavy right tail, mean > median).
"""
import sys
import numpy as np

def dp(p, x, N, t_max=80000, tol=1e-13):
    v = np.zeros(N + 1); v[x] = 1.0
    win_t, lose_t = [], []
    for _ in range(1, t_max + 1):
        nv = np.zeros(N + 1)
        nv[1:N] = p * v[0:N-1] + (1 - p) * v[2:N+1]
        lose_t.append((1 - p) * v[1]); win_t.append(p * v[N-1])
        v = nv
        if v.sum() < tol:
            break
    win = np.array(win_t); lose = np.array(lose_t)
    ts = np.arange(1, len(win) + 1, dtype=float)
    pw, pl = win.sum(), lose.sum()
    def cond_quant(mass, total, q):
        cdf = np.cumsum(mass) / total
        return float(ts[np.searchsorted(cdf, q)])
    cw = float((ts * win).sum() / pw)
    cl = float((ts * lose).sum() / pl)
    return dict(p_win=float(pw), cond_win=cw, cond_lose=cl, ratio=cw / cl,
                med_win=cond_quant(win, pw, 0.5), med_lose=cond_quant(lose, pl, 0.5),
                q90_win=cond_quant(win, pw, 0.9), q90_lose=cond_quant(lose, pl, 0.9),
                residual=float(v.sum()))

def show(label, d):
    print(f"{label}: p_win={d['p_win']:.4f} E[T|win]={d['cond_win']:.1f} "
          f"E[T|lose]={d['cond_lose']:.1f} ratio={d['ratio']:.4f} "
          f"med_win={d['med_win']:.0f} med_lose={d['med_lose']:.0f} "
          f"med_ratio={d['med_win']/d['med_lose']:.4f} "
          f"q90_win={d['q90_win']:.0f} q90_lose={d['q90_lose']:.0f} "
          f"q90_ratio={d['q90_win']/d['q90_lose']:.4f} resid={d['residual']:.2e}",
          flush=True)
    return d

def run(scale=1.0):
    # scale<1 smoke: smaller N keeps the same code path
    N = 100 if scale >= 1 else 40
    xs = [10, 25, 50, 75, 90] if N == 100 else [4, 10, 20, 30, 36]
    show(f"fair_x{xs[1]}", dp(0.5, xs[1], N))
    res = {}
    for x in xs:
        res[x] = show(f"drift051_x{x}", dp(0.51, x, N))
    rob = show(f"robust_drift049_x{xs[1]}", dp(0.49, xs[1], N))
    print(f"ratio_x{xs[1]}_times_ratio_x{xs[3]}={res[xs[1]]['ratio'] * res[xs[3]]['ratio']:.4f}")
    print(f"mirror_reciprocal_rel_err={abs(rob['ratio'] * res[xs[3]]['ratio'] - 1):.2e}")

if __name__ == "__main__":
    run(scale=float(sys.argv[1]) if len(sys.argv) > 1 else 1.0)
