"""Exp094: Polya recurrence - 2D vs 3D simple random walk.

Return probability by N and distinct-site fraction S_N/N at N=10000
(prefix) and N=100000. Robustness variant: diagonal steps (+-1,+-1),
whose covariance is I instead of (1/2)I, doubling the range coefficient
2*pi*sqrt(det Sigma) in S_N ~ coef * N / log N.
"""
import math
import sys

import numpy as np

N = 100000
CHECK = 10000


def walk_stats(kind, trials, seed, n=N, check=CHECK):
    """Return dict of per-trial arrays: returned_by_check/full, distinct."""
    rng = np.random.default_rng(seed)
    ret_c, ret_f, dist_c, dist_f = [], [], [], []
    done = 0
    while done < trials:
        t = min(20, trials - done)
        if kind == "2d":
            steps = rng.integers(0, 4, size=(t, n))
            dx = np.where(steps == 0, 1, np.where(steps == 1, -1, 0))
            dy = np.where(steps == 2, 1, np.where(steps == 3, -1, 0))
            coords = [np.cumsum(dx, axis=1), np.cumsum(dy, axis=1)]
        elif kind == "diag":
            coords = [np.cumsum(rng.choice([-1, 1], size=(t, n)), axis=1),
                      np.cumsum(rng.choice([-1, 1], size=(t, n)), axis=1)]
        elif kind == "3d":
            steps = rng.integers(0, 6, size=(t, n))
            coords = []
            for axis in range(3):
                d = np.where(steps == 2 * axis, 1,
                             np.where(steps == 2 * axis + 1, -1, 0))
                coords.append(np.cumsum(d, axis=1))
        else:
            raise ValueError(kind)
        # Encode positions (offset so values are positive, base > range).
        base = 2 * n + 3
        code = np.zeros((t, n), dtype=np.int64)
        for c in coords:
            code = code * base + (c + n + 1)
        origin = 0
        for _ in coords:
            origin = origin * base + (n + 1)
        for i in range(t):
            row = code[i]
            ret_c.append(bool(np.any(row[:check] == origin)))
            ret_f.append(bool(np.any(row == origin)))
            # Distinct sites visited including the origin at time 0.
            dist_c.append(len(np.unique(row[:check])) +
                          (0 if origin in row[:check] else 1))
            dist_f.append(len(np.unique(row)) +
                          (0 if origin in row else 1))
        done += t
    return {"ret_check": np.array(ret_c, dtype=float),
            "ret_full": np.array(ret_f, dtype=float),
            "dist_check": np.array(dist_c, dtype=float),
            "dist_full": np.array(dist_f, dtype=float)}


def report(label, s, n=N, check=CHECK):
    t = len(s["ret_full"])
    def ms(a):
        return a.mean(), a.std(ddof=1) / math.sqrt(len(a))
    rc, rcs = ms(s["ret_check"]); rf, rfs = ms(s["ret_full"])
    dc, dcs = ms(s["dist_check"] / check); df, dfs = ms(s["dist_full"] / n)
    print(f"{label} trials={t} ret@{check}={rc:.4f}(se{rcs:.4f}) "
          f"ret@{n}={rf:.4f}(se{rfs:.4f}) incr={rf-rc:.4f} "
          f"distfrac@{check}={dc:.4f}(se{dcs:.4f}) "
          f"distfrac@{n}={df:.4f}(se{dfs:.4f}) ratio={df/dc:.4f}")
    return {"ret_check": rc, "ret_full": rf, "dist_check": dc,
            "dist_full": df}


def main():
    quick = "--quick" in sys.argv
    scale = 20 if quick else 1
    r2 = report("2d", walk_stats("2d", 600 // scale, 20261225))
    r2b = report("2d_seed2", walk_stats("2d", 300 // scale, 777))
    r3 = report("3d", walk_stats("3d", 600 // scale, 20261226))
    rd = report("diag", walk_stats("diag", 300 // scale, 20261227))
    print(f"theory pi/lnN={math.pi/math.log(N):.4f} "
          f"1-pi/lnN={1-math.pi/math.log(N):.4f} "
          f"ln(1e4)/ln(1e5)={math.log(CHECK)/math.log(N):.4f}")
    print(f"diag/2d distfrac ratio={rd['dist_full']/r2['dist_full']:.4f}")
    print(f"2d pooled ret={(r2['ret_full']*600+r2b['ret_full']*300)/900:.4f} "
          f"distfrac={(r2['dist_full']*600+r2b['dist_full']*300)/900:.4f}")


if __name__ == "__main__":
    main()
