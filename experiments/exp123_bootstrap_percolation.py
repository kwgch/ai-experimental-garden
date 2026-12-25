#!/usr/bin/env python3
"""Exp123: 2-neighbor bootstrap percolation threshold scaling.

Square [L]^2, each cell initially infected iid with prob p; a healthy cell
becomes infected when >=2 von Neumann neighbours are infected.  Closure is
monotone, so synchronous batch updates give the same final set as the
asynchronous rule.  Measure P(full infection) over a p grid for
L=32/64/128/256, interpolate p50 and width w=p75-p25, final-fraction
bimodality at L=128, and a torus variant at L=64 (robustness).
"""
import math
import numpy as np


def closure_batch(init, torus=False, max_sweeps=None):
    """init: bool array (B,L,L). Returns (final bool array, sweeps)."""
    cur = init.copy()
    L = cur.shape[1]
    if max_sweeps is None:
        max_sweeps = 20 * L + 50
    for sweep in range(1, max_sweeps + 1):
        if torus:
            cnt = (np.roll(cur, 1, 1).astype(np.int8)
                   + np.roll(cur, -1, 1)
                   + np.roll(cur, 1, 2)
                   + np.roll(cur, -1, 2))
        else:
            pad = np.zeros((cur.shape[0], L + 2, L + 2), dtype=bool)
            pad[:, 1:-1, 1:-1] = cur
            cnt = (pad[:, :-2, 1:-1].astype(np.int8)
                   + pad[:, 2:, 1:-1]
                   + pad[:, 1:-1, :-2]
                   + pad[:, 1:-1, 2:])
        new = cur | (cnt >= 2)
        if np.array_equal(new, cur):
            return cur, sweep
        cur = new
    raise RuntimeError("closure did not converge")


def run_grid(L, ps, trials, seed, torus=False):
    rng = np.random.default_rng(seed)
    batch = 250 if L <= 64 else 100 if L == 128 else 50
    rows = []
    for p in ps:
        full = 0
        fracs = []
        done = 0
        max_sweeps = 0
        while done < trials:
            b = min(batch, trials - done)
            init = rng.random((b, L, L)) < p
            final, sweeps = closure_batch(init, torus=torus)
            max_sweeps = max(max_sweeps, sweeps)
            f = final.mean(axis=(1, 2))
            fracs.extend(f.tolist())
            full += int(np.sum(f >= 1.0))
            done += b
        fracs = np.array(fracs)
        rows.append(dict(p=p, p_full=full / trials,
                         se=math.sqrt(max(full / trials, 1e-9)
                                      * (1 - full / trials) / trials),
                         mean_frac=float(fracs.mean()),
                         frac_mid=float(np.mean((fracs > 0.2)
                                                & (fracs < 0.9))),
                         max_sweeps=max_sweeps, fracs=fracs))
    return rows


def crossing(ps, probs, target):
    """First linear-interpolated crossing of target (probs increasing)."""
    for i in range(len(ps)):
        if probs[i] >= target:
            if i == 0:
                return ps[0]
            p0, p1, y0, y1 = ps[i - 1], ps[i], probs[i - 1], probs[i]
            if y1 == y0:
                return p1
            return p0 + (p1 - p0) * (target - y0) / (y1 - y0)
    return float("nan")


def summarise(L, rows, label=""):
    ps = [r["p"] for r in rows]
    probs = [r["p_full"] for r in rows]
    p25 = crossing(ps, probs, 0.25)
    p50 = crossing(ps, probs, 0.50)
    p75 = crossing(ps, probs, 0.75)
    w = p75 - p25
    # slope near p50 ~ 0.5/w; SE(p50) ~ SE(P at p50)/slope, SE(P)~0.5/sqrt(n)
    print(f"L={L}{label} p50={p50:.4f} p25={p25:.4f} p75={p75:.4f} "
          f"w={w:.4f} lambda/logL={math.pi**2/18/math.log(L):.4f}")
    for r in rows:
        print(f"  p={r['p']:.3f} P(full)={r['p_full']:.3f} "
              f"(SE {r['se']:.3f}) mean_frac={r['mean_frac']:.3f} "
              f"mid(0.2,0.9)={r['frac_mid']:.3f} sweeps<={r['max_sweeps']}")
    return p50, w


def main():
    # First grid (p>=0.07) lay entirely above the threshold at every L
    # (P(full)=1 at L>=64 even at the lowest p); grid extended downward
    # for measurement only -- predictions 714-720 were already recorded
    # against the original centres and are judged as recorded.
    grids = {
        32: ([0.05, 0.06, 0.07, 0.08, 0.09, 0.10], 600),
        64: ([0.04, 0.05, 0.055, 0.06, 0.065, 0.07, 0.08], 600),
        128: ([0.035, 0.045, 0.05, 0.055, 0.06, 0.065, 0.07], 400),
        256: ([0.03, 0.04, 0.045, 0.05, 0.055, 0.06], 250),
    }
    p50s = {}
    for L, (ps, trials) in grids.items():
        rows = run_grid(L, ps, trials, seed=123000 + L)
        p50s[L], _ = summarise(L, rows)
        if L == 128:
            for r in rows:
                if abs(r["p"] - 0.13) < 0.006 or r["p"] in (0.125, 0.14):
                    pass
            # bimodality at the grid point nearest p=0.13 is p=0.125/0.14;
            # also run p=0.13 exactly for the recorded prediction
            rows13 = run_grid(128, [0.13], 400, seed=123999)
            r = rows13[0]
            print(f"L=128 p=0.130 P(full)={r['p_full']:.3f} "
                  f"mean_frac={r['mean_frac']:.3f} "
                  f"mid(0.2,0.9)={r['frac_mid']:.3f}")
            rows_bracket = run_grid(128, [0.08, 0.17], 400, seed=123080)
            for r in rows_bracket:
                print(f"L=128 p={r['p']:.3f} P(full)={r['p_full']:.3f} "
                      f"mean_frac={r['mean_frac']:.3f}")
            rows_alt = run_grid(128, ps, 200, seed=456128)
            summarise(128, rows_alt, label=" altseed")
    ps64, trials64 = grids[64]
    rows_t = run_grid(64, ps64, trials64, seed=123064, torus=True)
    p50_t, _ = summarise(64, rows_t, label=" torus")
    print(f"p50 ratio 256/32 = {p50s[256]/p50s[32]:.4f} "
          f"(asymptotic {math.log(32)/math.log(256):.4f})")
    print(f"p50 ratio 128/64 = {p50s[128]/p50s[64]:.4f}")
    print(f"torus/square p50 ratio L64 = {p50_t/p50s[64]:.4f}")


if __name__ == "__main__":
    main()
