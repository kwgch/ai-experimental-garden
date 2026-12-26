"""exp163: random-walk range (distinct sites visited) by dimension.

1D: range+1 ~ sqrt(8n/pi).  2D: ~ pi n/(log n + O(1)) (recurrent but
barely).  3D: ~ (1-F) n with F=0.340537 the return probability
(transient).  Alternative mechanism: mean-field occupancy (sites chosen
nearly uniformly) would give a constant fraction of n in every
dimension.  Robustness: lazy 3D walk (stay w.p. 1/2; embedded walk has
~n/2 steps, same visited set) and biased 1D walk p=0.6 (drift range).
Position count: sites are lattice points; 1D visited set is a contiguous
interval so range+1 is exact.  Summaries: mean/median/sd separated.
"""
import math
import sys

import numpy as np

N = 100000
CHECK = 25000


def range_1d(rng, walks, n=N, p=0.5):
    out, out_check = [], []
    done = 0
    while done < walks:
        w = min(250, walks - done)
        steps = np.where(rng.random((w, n)) < p, 1, -1).astype(np.int32)
        pos = np.cumsum(steps, axis=1)
        out.append(pos.max(axis=1) - pos.min(axis=1) + 1)
        pc = pos[:, :CHECK]
        out_check.append(pc.max(axis=1) - pc.min(axis=1) + 1)
        done += w
    return np.concatenate(out), np.concatenate(out_check)


def encode(coords):
    # coords: (w, n, d) int32 with |coord| < 2^17; pack into int64 keys.
    key = (coords[:, :, 0].astype(np.int64) + (1 << 17)) << 36
    key |= (coords[:, :, 1].astype(np.int64) + (1 << 17)) << 18
    if coords.shape[2] == 3:
        key |= coords[:, :, 2].astype(np.int64) + (1 << 17)
    return key


def range_nd(rng, walks, d, n=N, lazy=False):
    out, out_check, returned = [], [], []
    done = 0
    while done < walks:
        w = min(100, walks - done)
        axis = rng.integers(0, d, size=(w, n))
        sign = np.where(rng.random((w, n)) < 0.5, 1, -1)
        if lazy:
            sign = np.where(rng.random((w, n)) < 0.5, 0, sign)
        steps = np.zeros((w, n, d), dtype=np.int32)
        for a in range(d):
            steps[:, :, a] = np.where(axis == a, sign, 0)
        pos = np.cumsum(steps, axis=1)
        key = encode(pos)
        zero_key = encode(np.zeros((1, 1, d), dtype=np.int32))[0, 0]
        for i in range(w):
            out.append(np.unique(key[i]).size + (0 if zero_key in key[i] else 1))
            kc = key[i, :CHECK]
            out_check.append(np.unique(kc).size + (0 if zero_key in kc else 1))
            returned.append(bool(np.any(key[i] == zero_key)))
        done += w
    return (np.array(out, dtype=float), np.array(out_check, dtype=float),
            np.array(returned))


def summ(name, x, scale=1.0):
    x = np.asarray(x, dtype=float) / scale
    se = x.std(ddof=1) / math.sqrt(len(x))
    print(f"{name}: mean={x.mean():.4f} se={se:.4f} median={np.median(x):.4f} "
          f"sd={x.std(ddof=1):.4f} walks={len(x)}")
    return x.mean(), se


def main():
    smoke = "--smoke" in sys.argv
    scale = 20 if smoke else 1
    rng = np.random.default_rng(20261226)
    r1, r1c = range_1d(rng, 2000 // scale)
    summ("d1 range", r1)
    print(f"d1 theory sqrt(8n/pi)={math.sqrt(8 * N / math.pi):.2f} "
          f"ratio_check={r1.mean() / r1c.mean():.4f}")
    r2, r2c, ret2 = range_nd(rng, 600 // scale, 2)
    m2, _ = summ("d2 range", r2)
    print(f"d2 pi*n/log(n)={math.pi * N / math.log(N):.1f} "
          f"ratio_to_that={m2 / (math.pi * N / math.log(N)):.4f} "
          f"ratio_check={r2.mean() / r2c.mean():.4f} returned={ret2.mean():.4f}")
    r3, r3c, ret3 = range_nd(rng, 600 // scale, 3)
    summ("d3 range/n", r3, scale=N)
    print(f"d3 ratio_check={r3.mean() / r3c.mean():.4f} "
          f"returned={ret3.mean():.4f} se_ret={ret3.std(ddof=1) / math.sqrt(len(ret3)):.4f}")
    rl, _, _ = range_nd(rng, 400 // scale, 3, lazy=True)
    summ("d3 lazy range/n", rl, scale=N)
    rb, _, = range_1d(rng, 1000 // scale, p=0.6)
    summ("d1 biased p=0.6 range/n", rb, scale=N)
    # second seed, smaller
    rng2 = np.random.default_rng(777)
    r2b, _, _ = range_nd(rng2, 200 // scale, 2)
    summ("d2 range seed2", r2b)
    r3b, _, ret3b = range_nd(rng2, 200 // scale, 3)
    summ("d3 range/n seed2", r3b, scale=N)
    print(f"d3 returned seed2={ret3b.mean():.4f}")


if __name__ == "__main__":
    main()
