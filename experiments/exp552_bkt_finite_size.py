"""exp552 (follow-up of 551): finite-size drift of the BKT crossing.

For L = 8, 16, 32, 64 scan T and find Tc_app(L) where the helicity
modulus crosses the universal-jump line 2T/pi (linear interpolation).
Fit Weber-Minnhagen form Tc(L) = Tc_inf + a/(ln L + c)^2 over a c grid.
Also eta_eff from m(L64)/m(L32) at T = 0.893 and Upsilon(L, 0.893).
"""
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp551_xy_bkt import run_mc  # noqa: E402


def crossing(ts, ups):
    """First T where ups - 2T/pi changes sign + to -, linear interp."""
    g = [u - 2 * t / math.pi for t, u in zip(ts, ups)]
    for i in range(len(ts) - 1):
        if g[i] >= 0 >= g[i + 1] and g[i] != g[i + 1]:
            frac = g[i] / (g[i] - g[i + 1])
            return ts[i] + frac * (ts[i + 1] - ts[i])
    return float("nan")


def wm_fit(ls, tcs):
    """Grid c >= 0, linear fit Tc vs 1/(lnL+c)^2, return best (sse, Tc_inf, a, c)."""
    best = None
    for ci in range(0, 401):
        c = ci * 0.05
        x = [1.0 / (math.log(L) + c) ** 2 for L in ls]
        mx, my = sum(x) / len(x), sum(tcs) / len(tcs)
        sxx = sum((v - mx) ** 2 for v in x)
        a = sum((x[i] - mx) * (tcs[i] - my) for i in range(len(x))) / sxx
        tc_inf = my - a * mx
        sse = sum((tcs[i] - (tc_inf + a * x[i])) ** 2 for i in range(len(x)))
        if best is None or sse < best[0]:
            best = (sse, tc_inf, a, c)
    return best


def main():
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    # T grids bracket the expected crossing per L (smoke-calibrated range)
    grid_by_l = {8: [0.86, 0.90, 0.94, 0.98, 1.02, 1.06],
                 16: [0.84, 0.88, 0.92, 0.96, 1.00],
                 32: [0.84, 0.88, 0.92, 0.96, 1.00],
                 64: [0.84, 0.88, 0.92, 0.96, 1.00]}
    prod_by_l = {8: 18000, 16: 14000, 32: 10000, 64: 5000}
    tc_app = {}
    for L in (8, 16, 32, 64):
        ts = grid_by_l[L]
        ups = []
        for T in ts:
            r = run_mc(L, round(T, 2), burn=200 if smoke else 2000,
                       prod=800 if smoke else prod_by_l[L],
                       seed=552000 + 100 * L + int(T * 1000))
            ups.append(r["upsilon"])
            print(f"L={L} T={T:.2f}: Upsilon={r['upsilon']:.4f} (SE {r['upsilon_se']:.4f}) "
                  f"gap={r['upsilon']-2*T/math.pi:+.4f} m={r['m_mean']:.4f} "
                  f"vortex={r['vortex']:.5f} accept={r['accept']:.3f}", flush=True)
        tc_app[L] = crossing(ts, ups)
        print(f"Tc_app L={L}: {tc_app[L]:.4f}", flush=True)
    ls = [8, 16, 32, 64]
    sse, tc_inf, a, c = wm_fit(ls, [tc_app[L] for L in ls])
    print(f"WM fit: Tc_inf={tc_inf:.4f} a={a:.4f} c={c:.2f} sse={sse:.3e} "
          f"resid_rms={math.sqrt(sse/4):.4f}")
    at_tc = {}
    for L in (8, 32, 64):
        r = run_mc(L, 0.893, burn=200 if smoke else 2000,
                   prod=800 if smoke else prod_by_l[L],
                   seed=552900 + L)
        at_tc[L] = r
        print(f"at T0.893 L={L}: Upsilon={r['upsilon']:.4f} (SE {r['upsilon_se']:.4f}) "
              f"line=0.5685 m_mean={r['m_mean']:.4f} m_median={r['m_median']:.4f}")
    ratio = at_tc[64]["m_mean"] / at_tc[32]["m_mean"]
    print(f"m ratio L64/L32 at Tc: {ratio:.4f} eta_eff={-2*math.log2(ratio):.4f} (theory 0.25)")
    print(f"elapsed {time.time()-t0:.1f}s smoke={smoke}")


if __name__ == "__main__":
    main()
