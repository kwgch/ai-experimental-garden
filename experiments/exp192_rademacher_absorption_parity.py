#!/usr/bin/env python3
"""exp192 (follow-up, Uncertainty191): does Rademacher matrix-product
absorption survive in dimension 3, and for {0,1} entries?

exp189: 2x2 Rademacher products are absorbed at the zero matrix
(median 5 steps).  Parity says dimension parity decides: mod 2 every
Rademacher matrix is the all-ones matrix J, and J^k = d^(k-1) J.
For odd d this is J mod 2 -- every entry of the product is odd, so the
zero matrix is unreachable.  For even d the entries become even and
absorption is possible again.
Single-matrix counts (exact enumeration): Rademacher 3x3 singular
5/8 (row2 = +-row1 with prob 1/4; else row3 lands in the spanned plane
with prob 1/2), rank1 (1/4)^2 = 1/16.  {0,1} 2x2 singular 10/16.
{0,1} entries: the product is nonnegative, so absorption is tracked
exactly by the support set S = {l : row l of M is nonzero};
S' = {i : row i of A meets S}, absorbed iff S is empty.  Each step
absorbs with prob >= 2^(-d^2) (A = 0), so absorption is certain.
Alternative mechanism: absorption is a generic discrete-entry effect
independent of dimension parity -- then d=3 Rademacher would absorb
like d=2.  Robustness: d=4 Rademacher (even, absorption returns) and
{0,1} in d=2,3.
Method: products mod two large primes (zero mod both = absorbed;
false positives need every entry divisible by both primes), rank mod p
at checkpoints (exact rank unless a minor is divisible by p), float
normalised product for the growth rate, integer product for parity.
Centre check: dimension d is the position count; absorption fraction,
median absorption time, rank fractions and growth-rate mean/median are
reported separately.
"""
import argparse
import itertools
import math
from fractions import Fraction

import numpy as np

P1, P2 = 1000000007, 998244353


def rank_exact(mat):
    a = [[Fraction(v) for v in row] for row in mat]
    d = len(a)
    rank = 0
    for col in range(d):
        piv = next((r for r in range(rank, d) if a[r][col] != 0), None)
        if piv is None:
            continue
        a[rank], a[piv] = a[piv], a[rank]
        pv = a[rank][col]
        a[rank] = [v / pv for v in a[rank]]
        for r in range(d):
            if r != rank and a[r][col] != 0:
                f = a[r][col]
                a[r] = [v - f * w for v, w in zip(a[r], a[rank])]
        rank += 1
    return rank


def enumerate_ranks(d, values):
    counts = {}
    for entries in itertools.product(values, repeat=d * d):
        mat = [entries[i * d:(i + 1) * d] for i in range(d)]
        r = rank_exact(mat)
        counts[r] = counts.get(r, 0) + 1
    total = len(values) ** (d * d)
    return {r: c / total for r, c in sorted(counts.items())}


def rank_modp(mat, p):
    a = [[int(v) % p for v in row] for row in mat]
    d = len(a)
    rank = 0
    for col in range(d):
        piv = next((r for r in range(rank, d) if a[r][col] % p), None)
        if piv is None:
            continue
        a[rank], a[piv] = a[piv], a[rank]
        inv = pow(a[rank][col], p - 2, p)
        a[rank] = [v * inv % p for v in a[rank]]
        for r in range(d):
            if r != rank and a[r][col]:
                f = a[r][col]
                a[r] = [(v - f * w) % p for v, w in zip(a[r], a[rank])]
        rank += 1
    return rank


def modp_product(d, trials, steps, rng, checkpoints=()):
    """Rademacher product mod two primes; absorption time + rank fractions."""
    mats = [np.tile(np.eye(d, dtype=np.int64), (trials, 1, 1))
            for _ in (P1, P2)]
    absorb_t = np.full(trials, -1)
    ranks = {}
    for t in range(1, steps + 1):
        a = rng.choice(np.array([-1, 1], dtype=np.int64),
                       size=(trials, d, d))
        for i, p in enumerate((P1, P2)):
            mats[i] = np.matmul(a, mats[i]) % p
        zero = np.all(mats[0] == 0, axis=(1, 2)) & \
            np.all(mats[1] == 0, axis=(1, 2))
        newly = zero & (absorb_t < 0)
        absorb_t[newly] = t
        if t in checkpoints:
            rs = [rank_modp(mats[0][c], P1) for c in range(trials)]
            ranks[t] = {r: float(np.mean([x == r for x in rs]))
                        for r in range(d + 1)}
    return absorb_t, ranks


def support_chain(d, trials, steps, rng):
    """{0,1} product absorption via the exact support Markov chain."""
    support = np.full(trials, (1 << d) - 1, dtype=np.int64)
    absorb_t = np.full(trials, -1)
    cols = np.arange(d)
    for t in range(1, steps + 1):
        a = rng.integers(0, 2, size=(trials, d, d))
        bits = ((support[:, None] >> cols) & 1).astype(bool)
        hit = (a.astype(bool) & bits[:, None, :]).any(axis=2)
        support = (hit.astype(np.int64) << cols).sum(axis=1)
        newly = (support == 0) & (absorb_t < 0)
        absorb_t[newly] = t
        if (absorb_t >= 0).all():
            break
    return absorb_t


def growth_rate(d, trials, steps, rng):
    m = np.tile(np.eye(d), (trials, 1, 1))
    log_norm = np.zeros(trials)
    for _ in range(steps):
        a = rng.choice(np.array([-1.0, 1.0]), size=(trials, d, d))
        m = np.matmul(a, m)
        nrm = np.linalg.norm(m.reshape(trials, -1), axis=1)
        log_norm += np.log(nrm)
        m = m / nrm[:, None, None]
    return log_norm / steps


def parity_check(d, trials, steps, rng):
    m = np.tile(np.eye(d, dtype=np.int64), (trials, 1, 1))
    for _ in range(steps):
        a = rng.choice(np.array([-1, 1], dtype=np.int64),
                       size=(trials, d, d))
        m = np.matmul(a, m)
    return bool(np.all(m % 2 == 1)), int(np.abs(m).max())


def summarise_absorb(name, absorb_t, horizon):
    done = absorb_t[absorb_t >= 0]
    frac = len(done) / len(absorb_t)
    median = float(np.median(done)) if frac > 0.5 else math.inf
    print(f"{name} trials={len(absorb_t)} horizon={horizon} "
          f"absorbed_frac={frac:.6f} median_t={median:.6g} "
          f"mean_t_done={done.mean() if len(done) else float('nan'):.6g}",
          flush=True)
    return frac, median


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    s = 0.05 if args.smoke else 1.0
    rng = np.random.default_rng(192)

    print("enum_rademacher_d3", enumerate_ranks(3, (-1, 1)), flush=True)
    print("enum_binary_d2", enumerate_ranks(2, (0, 1)), flush=True)
    print("enum_binary_d3", enumerate_ranks(3, (0, 1)), flush=True)

    trials = int(2000 * s) + 20
    absorb_t, ranks = modp_product(3, trials, 200, rng,
                                   checkpoints=(10, 50, 200))
    summarise_absorb("rademacher_d3", absorb_t, 200)
    for t, dist in ranks.items():
        print(f"rademacher_d3 rank_frac t={t} {dist}", flush=True)

    odd, maxabs = parity_check(3, 200, 30, rng)
    print(f"rademacher_d3 parity_all_odd_t30={odd} max_abs={maxabs}",
          flush=True)

    g = growth_rate(3, trials, 200, rng)
    print(f"rademacher_d3 growth mean={g.mean():.6f} "
          f"median={np.median(g):.6f} sd={g.std(ddof=1):.6f} "
          f"se={g.std(ddof=1)/math.sqrt(len(g)):.6f}", flush=True)
    rng2 = np.random.default_rng(192192)
    g2 = growth_rate(3, trials // 2, 200, rng2)
    print(f"rademacher_d3 growth altseed mean={g2.mean():.6f}",
          flush=True)

    summarise_absorb("binary_d2",
                     support_chain(2, int(20000 * s) + 100, 200, rng), 200)
    summarise_absorb("binary_d3",
                     support_chain(3, int(20000 * s) + 100, 2000, rng),
                     2000)

    absorb4, ranks4 = modp_product(4, trials, 200, rng,
                                   checkpoints=(200,))
    summarise_absorb("rademacher_d4", absorb4, 200)
    print(f"rademacher_d4 rank_frac t=200 {ranks4[200]}", flush=True)


if __name__ == "__main__":
    main()
