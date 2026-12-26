"""exp209: record values in an iid sequence.
Centre check: n positions; record count summarised by mean/median/sd
(light tail), last-record position by mean/quantiles, waiting time T2 by
median/tail (heavy tail, mean misleading).
Alternative mechanism: records clump / count is O(1) / last record biased
late -- tested via indicator joint rates and last-position distribution.
"""
import sys
import numpy as np


def records_from(x):
    """x: (trials, n) -> record indicator bool array (strict records)."""
    cm = np.maximum.accumulate(x, axis=1)
    rec = np.empty_like(cm, dtype=bool)
    rec[:, 0] = True
    rec[:, 1:] = x[:, 1:] > cm[:, :-1]
    return rec


def summarise(rec, label):
    trials, n = rec.shape
    counts = rec.sum(axis=1)
    pos = np.arange(1, n + 1)
    last = np.where(rec, pos, 0).max(axis=1)
    # position of 2nd record (n+1 sentinel if none, essentially impossible)
    csum = np.cumsum(rec, axis=1)
    t2 = np.where(csum >= 2, pos, n + 1).min(axis=1)
    se = counts.std(ddof=1) / np.sqrt(trials)
    print(f"{label}: trials={trials} n={n} R_mean={counts.mean():.4f}(se{se:.4f}) "
          f"R_med={np.median(counts):.0f} R_sd={counts.std(ddof=1):.4f} "
          f"P(R<=5)={np.mean(counts<=5):.4f} P(R>=15)={np.mean(counts>=15):.4f} "
          f"last_frac_mean={np.mean(last/n):.4f} last_frac_med={np.median(last/n):.4f} "
          f"P(last>0.9n)={np.mean(last>0.9*n):.4f} "
          f"P(no_rec_2nd_half)={np.mean(last<=n//2):.4f} "
          f"T2_med={np.median(t2):.0f} P(T2>100)={np.mean(t2>100):.4f} "
          f"P(I2&I10)={np.mean(rec[:,1]&rec[:,9]):.4f}", flush=True)
    return counts


def main():
    scale = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    n, trials = 10000 // scale, max(200, 4000 // scale)
    rng = np.random.default_rng(209001)
    recs = []
    done = 0
    while done < trials:
        c = min(500, trials - done)
        recs.append(records_from(rng.random((c, n))))
        done += c
    rec = np.vstack(recs)
    summarise(rec, "CONT uniform")
    # second seed, smaller, for noise scale
    rng2 = np.random.default_rng(209002)
    summarise(records_from(rng2.random((max(200, 2000 // scale), n))), "CONT seed2")
    # indicator joint I10 & I100 on short sequences
    rng3 = np.random.default_rng(209003)
    short = records_from(rng3.random((max(2000, 200000 // scale), 100)))
    print(f"JOINT: P(I10&I100)={np.mean(short[:,9]&short[:,99]):.5f} "
          f"P(I10)={np.mean(short[:,9]):.4f} P(I100)={np.mean(short[:,99]):.4f}",
          flush=True)
    # robustness: Pareto(alpha=1), order-only should match
    rng4 = np.random.default_rng(209004)
    pareto = 1.0 / rng4.random((max(200, 2000 // scale), n))
    summarise(records_from(pareto), "PARETO a=1")
    # discrete ties {1..100}
    rng5 = np.random.default_rng(209005)
    disc = rng5.integers(1, 101, size=(max(200, 2000 // scale), n))
    summarise(records_from(disc), "DISCRETE m=100")
    # exact theory
    k = np.arange(1, n + 1)
    h = np.sum(1.0 / k); h2 = np.sum(1.0 / k**2)
    print(f"THEORY: H_n={h:.4f} sd={np.sqrt(h-h2):.4f}", flush=True)


if __name__ == "__main__":
    main()
