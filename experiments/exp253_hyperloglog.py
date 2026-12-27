"""Exp253: HyperLogLog cardinality estimation.

Registers M_j = max rho over items hashed to bucket j, rho = position of
first 1-bit (geometric, P(rho>k)=2^-k).  Estimators on the same trials:
harmonic-mean HLL alpha_m m^2 / sum 2^-M_j, arithmetic m*mean(2^M_j)
(heavy right tail: mean vs median split), linear counting m ln(m/V),
and the max register alone.  Robustness: duplicate streams (idempotent
max update) and biased hash bits (P(bit=1)=0.25).
"""
import math
import statistics
import sys

import numpy as np


def alpha(m):
    if m == 16:
        return 0.673
    if m == 32:
        return 0.697
    if m == 64:
        return 0.709
    return 0.7213 / (1.0 + 1.079 / m)


def registers_from_hashes(idx, rho, m):
    """Pure-python reference: max rho per bucket."""
    reg = [0] * m
    for i, r in zip(idx, rho):
        if r > reg[i]:
            reg[i] = r
    return reg


def estimators(reg, m):
    s_inv = sum(2.0 ** -x for x in reg)
    raw = alpha(m) * m * m / s_inv
    arith = m * statistics.mean(2.0 ** x for x in reg)
    empty = sum(1 for x in reg if x == 0)
    linear = m * math.log(m / empty) if empty else float("nan")
    return raw, arith, linear, max(reg)


def simulate(rng, trials, n, m, bit_p=0.5):
    """Vectorized trials; returns arrays raw/n, arith/n, linear/n, maxreg."""
    raws, ariths, linears, maxs = [], [], [], []
    batch = max(1, min(trials, 2_000_000 // max(n, 1)))
    done = 0
    while done < trials:
        t = min(batch, trials - done)
        idx = rng.integers(0, m, size=(t, n))
        u = rng.random((t, n))
        # rho: P(rho>k) = (1-bit_p)^k
        rho = np.floor(np.log1p(-u) / math.log1p(-bit_p)).astype(np.int64) + 1
        key = (np.arange(t)[:, None] * m + idx).ravel()
        order = np.lexsort((rho.ravel(), key))
        key_s, rho_s = key[order], rho.ravel()[order]
        last = np.ones(len(key_s), dtype=bool)
        last[:-1] = key_s[1:] != key_s[:-1]
        reg = np.zeros(t * m, dtype=np.int64)
        reg[key_s[last]] = rho_s[last]
        reg = reg.reshape(t, m)
        s_inv = np.sum(2.0 ** -reg, axis=1)
        raws.extend((alpha(m) * m * m / s_inv / n).tolist())
        ariths.extend((m * np.mean(2.0 ** reg, axis=1) / n).tolist())
        empty = np.sum(reg == 0, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            lin = np.where(empty > 0, m * np.log(m / np.maximum(empty, 1)), np.nan)
        linears.extend((lin / n).tolist())
        maxs.extend(np.max(reg, axis=1).tolist())
        done += t
    return raws, ariths, linears, maxs


def fmt(vals):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return "nan(no-empty-registers)"
    mean = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    se = sd / len(vals) ** 0.5
    return (f"mean{mean:.4f}(SE{se:.4f},sd{sd:.4f},"
            f"med{statistics.median(vals):.4f})")


def run(label, seed, trials, n, m, bit_p=0.5):
    rng = np.random.default_rng(seed)
    raw, arith, linear, maxs = simulate(rng, trials, n, m, bit_p)
    print(f"{label} n={n} m={m} trials={trials}: raw/n={fmt(raw)} "
          f"arith/n={fmt(arith)} linear/n={fmt(linear)} "
          f"maxreg={fmt([float(x) for x in maxs])}", flush=True)
    return raw


def duplicate_check():
    """Same item set, plain vs x10 repeats vs Zipf-frequency repeats."""
    rng = np.random.default_rng(253900)
    n, m = 20000, 1024
    idx = rng.integers(0, m, size=n)
    u = rng.random(n)
    rho = (np.floor(np.log1p(-u) / math.log(0.5)).astype(int) + 1)
    base = registers_from_hashes(idx.tolist(), rho.tolist(), m)
    idx10 = np.repeat(idx, 10)
    rho10 = np.repeat(rho, 10)
    rep = registers_from_hashes(idx10.tolist(), rho10.tolist(), m)
    weights = 1.0 / (np.arange(n) + 1) ** 0.8
    counts = np.maximum(1, np.round(weights / weights.min() * 0.01).astype(int))
    idxz = np.repeat(idx, counts)
    rhoz = np.repeat(rho, counts)
    zipf = registers_from_hashes(idxz.tolist(), rhoz.tolist(), m)
    print(f"duplicate-check: base==x10 {base == rep} base==zipf {base == zipf} "
          f"raw/n={estimators(base, m)[0] / n:.4f}", flush=True)


def main():
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    t = lambda base: max(4, int(base * scale))
    run("main-m1024", 253001, t(300), 100000, 1024)
    run("main-m1024-altseed", 253101, t(300), 100000, 1024)
    run("m64", 253002, t(300), 100000, 64)
    run("small-n100", 253003, t(2000), 100, 1024)
    run("mid-n1000", 253004, t(1000), 1000, 1024)
    run("biased-bit0.25", 253005, t(200), 100000, 1024, bit_p=0.25)
    duplicate_check()


if __name__ == "__main__":
    main()
