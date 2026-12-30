"""exp551: 2D XY model, helicity modulus and BKT vortex unbinding.

Checkerboard Metropolis (vectorised). Observables per (L, T):
helicity modulus Upsilon = ( <sum_x cos dtheta> - beta <(sum_x sin dtheta)^2> ) / N
with block standard error, vortex plaquette density, magnetisation
mean/median. Spin-wave-only alternative: Upsilon_sw = 1 - T/4 (no jump).
"""
import math
import sys
import time

import numpy as np


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def vortex_charges(theta):
    """Plaquette winding numbers (periodic), values in {-1, 0, 1}."""
    dx = wrap(np.roll(theta, -1, axis=1) - theta)          # right bond
    dy = wrap(np.roll(theta, -1, axis=0) - theta)          # up bond
    # plaquette (i,j): right along bottom, up right side, left along top, down left side
    loop = (dx + np.roll(dy, -1, axis=1)
            - np.roll(dx, -1, axis=0) - dy)
    return np.rint(loop / (2 * math.pi)).astype(int)


def helicity(sum_cos, sum_sin, beta, n):
    return (np.mean(sum_cos) - beta * np.mean(np.asarray(sum_sin) ** 2)) / n


def run_mc(L, T, burn=3000, prod=24000, every=4, seed=551):
    rng = np.random.default_rng(seed)
    theta = np.zeros((L, L))  # ordered start: zero-winding sector, melts at high T during burn
    ii, jj = np.indices((L, L))
    masks = [((ii + jj) % 2 == 0), ((ii + jj) % 2 == 1)]
    beta = 1.0 / T
    width = min(2.8, 2.0 * math.sqrt(T))
    n = L * L
    sc, ss, ms, vs = [], [], [], []
    accept = 0
    proposals = 0
    for sweep in range(burn + prod):
        for mask in masks:
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            c_nb = (np.roll(cos_t, 1, 0) + np.roll(cos_t, -1, 0)
                    + np.roll(cos_t, 1, 1) + np.roll(cos_t, -1, 1))
            s_nb = (np.roll(sin_t, 1, 0) + np.roll(sin_t, -1, 0)
                    + np.roll(sin_t, 1, 1) + np.roll(sin_t, -1, 1))
            prop = theta + rng.uniform(-width, width, size=(L, L))
            d_e = -((np.cos(prop) - cos_t) * c_nb + (np.sin(prop) - sin_t) * s_nb)
            ok = mask & (rng.uniform(size=(L, L)) < np.exp(-beta * np.maximum(d_e, 0.0)))
            theta = np.where(ok, prop, theta)
            accept += int(ok.sum())
            proposals += int(mask.sum())
        if sweep >= burn and (sweep - burn) % every == 0:
            dx = theta - np.roll(theta, -1, axis=1)
            sc.append(float(np.cos(dx).sum()))
            ss.append(float(np.sin(dx).sum()))
            ms.append(float(abs(np.exp(1j * theta).mean())))
            vs.append(float(np.abs(vortex_charges(theta)).mean()))
    sc, ss, ms, vs = map(np.array, (sc, ss, ms, vs))
    ups = helicity(sc, ss, beta, n)
    blocks = np.array_split(np.arange(len(sc)), 20)
    block_ups = np.array([helicity(sc[b], ss[b], beta, n) for b in blocks])
    return {
        "L": L, "T": T, "upsilon": float(ups),
        "upsilon_se": float(block_ups.std(ddof=1) / math.sqrt(len(blocks))),
        "m_mean": float(ms.mean()), "m_median": float(np.median(ms)),
        "m_se": float(ms.std(ddof=1) / math.sqrt(len(ms))),
        "vortex": float(vs.mean()), "vortex_median": float(np.median(vs)),
        "accept": accept / proposals, "nsamp": len(sc),
    }


def main():
    smoke = "--smoke" in sys.argv
    t0 = time.time()
    results = {}
    for L in (16, 32):
        for T in (0.5, 0.893, 1.2, 1.5):
            r = run_mc(L, T, burn=200 if smoke else 5000,
                       prod=800 if smoke else 16000,
                       seed=551000 + 100 * L + int(T * 1000))
            results[(L, T)] = r
            print(f"L={L} T={T}: Upsilon={r['upsilon']:.4f} (blockSE {r['upsilon_se']:.4f}) "
                  f"2T/pi={2*T/math.pi:.4f} spinwave={1-T/4:.4f} "
                  f"m_mean={r['m_mean']:.4f} m_median={r['m_median']:.4f} "
                  f"vortex={r['vortex']:.5f} (median {r['vortex_median']:.5f}) "
                  f"accept={r['accept']:.3f} nsamp={r['nsamp']}", flush=True)
    for T in (0.5, 0.893, 1.2, 1.5):
        ratio = results[(32, T)]["m_mean"] / results[(16, T)]["m_mean"]
        print(f"m_ratio L32/L16 T={T}: {ratio:.4f} eta_eff={-2*math.log2(ratio):.4f}")
    r = results[(32, 1.2)]
    print(f"m mean/median T1.2 L32: {r['m_mean']/r['m_median']:.4f} (Rayleigh 1.0645)")
    print(f"elapsed {time.time()-t0:.1f}s smoke={smoke}")


if __name__ == "__main__":
    main()
