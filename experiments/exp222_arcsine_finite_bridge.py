"""exp222 (Uncertainty221): arcsine occupation finite-n, zero handling,
bridge uniformity, 2D quadrant occupation.

Bridge built exactly by permuting n/2 up + n/2 down steps.
Alternative: arcsine U-shape persists for the bridge (P(A>0.9)=0.205).
Centre check: n steps; mean/median/sd/tail split; A_half counts zeros half.
"""
import math
import sys

import numpy as np


def stats(label, a):
    se = a.std(ddof=1) / math.sqrt(len(a))
    print(f"{label}: mean={a.mean():.4f} SE={se:.4f} median={np.median(a):.4f} "
          f"sd={a.std(ddof=1):.4f} P(>0.9)={(a > 0.9).mean():.4f} "
          f"P(<0.1)={(a < 0.1).mean():.4f} P(0.4-0.6)={((a > 0.4) & (a < 0.6)).mean():.4f} "
          f"q10={np.quantile(a, 0.1):.4f} q90={np.quantile(a, 0.9):.4f}")
    return a


def free_rw(n, trials, rng, chunk=2000):
    a_pos, a_half, zero_frac = [], [], []
    done = 0
    while done < trials:
        c = min(chunk, trials - done)
        steps = np.where(rng.random((c, n)) < 0.5, 1, -1)
        s = np.cumsum(steps, axis=1)
        a_pos.append((s > 0).mean(axis=1))
        a_half.append(((s > 0).sum(axis=1) + 0.5 * (s == 0).sum(axis=1)) / n)
        zero_frac.append((s == 0).mean(axis=1))
        done += c
    return (np.concatenate(a_pos), np.concatenate(a_half),
            np.concatenate(zero_frac))


def bridge(n, trials, rng, chunk=1000):
    base = np.concatenate([np.ones(n // 2, dtype=int),
                           -np.ones(n // 2, dtype=int)])
    out = []
    done = 0
    while done < trials:
        c = min(chunk, trials - done)
        steps = np.array([rng.permutation(base) for _ in range(c)])
        s = np.cumsum(steps, axis=1)
        assert (s[:, -1] == 0).all()
        out.append((s > 0).mean(axis=1))
        done += c
    return np.concatenate(out)


def gaussian_bridge(n, trials, rng, chunk=2000):
    """Robustness: Gaussian increments conditioned on sum 0 (demeaned)."""
    out = []
    done = 0
    while done < trials:
        c = min(chunk, trials - done)
        steps = rng.standard_normal((c, n))
        steps -= steps.mean(axis=1, keepdims=True)
        s = np.cumsum(steps, axis=1)
        out.append((s > 0).mean(axis=1))
        done += c
    return np.concatenate(out)


def quadrant(n, trials, rng, chunk=1000):
    out = []
    done = 0
    while done < trials:
        c = min(chunk, trials - done)
        sx = np.cumsum(np.where(rng.random((c, n)) < 0.5, 1, -1), axis=1)
        sy = np.cumsum(np.where(rng.random((c, n)) < 0.5, 1, -1), axis=1)
        out.append(((sx > 0) & (sy > 0)).mean(axis=1))
        done += c
    return np.concatenate(out)


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda x: max(200, int(x * scale))
    rng = np.random.default_rng(222001)
    a100, ah100, z100 = free_rw(100, t(40000), rng)
    stats("free n=100 A_pos", a100)
    print(f"free n=100 zero_frac mean={z100.mean():.4f} "
          f"pred sqrt(2/(pi n))={math.sqrt(2/(math.pi*100)):.4f}")
    a10k, ah10k, z10k = free_rw(10000, t(20000), np.random.default_rng(222002))
    stats("free n=10000 A_pos", a10k)
    stats("free n=10000 A_half", ah10k)
    print(f"free n=10000 zero_frac mean={z10k.mean():.5f} "
          f"pred={math.sqrt(2/(math.pi*10000)):.5f} "
          f"A_nonneg-A_pos={z10k.mean():.5f}")
    a100k, _, _ = free_rw(100000, t(4000), np.random.default_rng(222003), chunk=200)
    stats("free n=100000 A_pos", a100k)
    print(f"sd ratio n100000/n100 = {a100k.std(ddof=1)/a100.std(ddof=1):.4f}")
    b = bridge(10000, t(20000), np.random.default_rng(222004))
    stats("bridge n=10000 A_pos", b)
    b2 = bridge(10000, t(10000), np.random.default_rng(222104))
    print(f"bridge seed2 median={np.median(b2):.4f} sd={b2.std(ddof=1):.4f}")
    gb = gaussian_bridge(10000, t(20000), np.random.default_rng(222005))
    stats("gaussian bridge n=10000 A_pos", gb)
    q = quadrant(10000, t(10000), np.random.default_rng(222006))
    stats("2D quadrant n=10000", q)


if __name__ == "__main__":
    main()
