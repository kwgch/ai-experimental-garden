#!/usr/bin/env python3
"""exp186 (follow-up, Uncertainty173): systematic [I|P] vs iid generator.

Expected number of codewords of weight <=d is almost identical for the
two ensembles (n=40,k=16: d=6 -> 0.263 vs 0.274; d=7 -> 1.353 vs 1.385),
so min distance should match despite low-weight-u structure. Also:
best-of-8 selection gain, and sparse parity (P entries 1 w.p. 0.25).
Min weight by meet-in-the-middle subset XORs (numpy popcount).
"""
import math
import random
import statistics as st

import numpy as np


def subset_xors(rows):
    arr = np.zeros(1, dtype=np.uint64)
    for r in rows:
        arr = np.concatenate([arr, arr ^ np.uint64(r)])
    return arr


def min_weight_rows(rows):
    k = len(rows)
    a = subset_xors(rows[: k // 2])
    b = subset_xors(rows[k // 2:])
    # min over a^b, excluding a=b=0 (the zero codeword)
    x = a[:, None] ^ b[None, :]
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)
    w = table[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=2)
    w[0, 0] = 10 ** 9
    return int(w.min())


def iid_rows(n, k, rng):
    return [rng.getrandbits(n) for _ in range(k)]


def systematic_rows(n, k, rng, sparse=False):
    rows = []
    for i in range(k):
        p = rng.getrandbits(n - k)
        if sparse:  # AND of two uniform bitstrings -> P(bit=1)=0.25
            p &= rng.getrandbits(n - k)
        rows.append((1 << i) | (p << k))
    return rows


def run(kind, n, k, trials, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        if kind == "iid":
            rows = iid_rows(n, k, rng)
        elif kind == "syst":
            rows = systematic_rows(n, k, rng)
        elif kind == "sparse":
            rows = systematic_rows(n, k, rng, sparse=True)
        out.append(min_weight_rows(rows))
    return out


def report(label, vals):
    mu = st.mean(vals)
    sd = st.pstdev(vals)
    se = sd / math.sqrt(len(vals))
    print(f"{label}: mean={mu:.4f} (SE {se:.4f}) median={st.median(vals)} "
          f"sd={sd:.4f} P(<=5)={sum(1 for v in vals if v <= 5)/len(vals):.4f} "
          f"min={min(vals)} max={max(vals)} trials={len(vals)}", flush=True)
    return mu


def main():
    iid16 = run("iid", 40, 16, 400, 18601)
    syst16 = run("syst", 40, 16, 400, 18602)
    m_iid = report("iid k=16", iid16)
    m_syst = report("syst k=16", syst16)
    print(f"diff syst-iid = {m_syst - m_iid:+.4f}", flush=True)
    report("syst k=16 alt-seed", run("syst", 40, 16, 200, 18699))
    report("syst k=10", run("syst", 40, 10, 400, 18603))
    report("syst k=20", run("syst", 40, 20, 100, 18604))
    groups = [max(iid16[i:i + 8]) for i in range(0, 400, 8)]
    report("best-of-8 iid k=16", groups)
    report("sparse-P syst k=16", run("sparse", 40, 16, 400, 18605))
    print("theory first-moment counts k=16 d=5/6/7: syst 0.042/0.263/1.353 "
          "iid 0.045/0.274/1.385; exp171 iid means k10=9.875 k16=6.970 k20=5.425")


if __name__ == "__main__":
    main()
