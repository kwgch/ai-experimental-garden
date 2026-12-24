#!/usr/bin/env python3
"""Records in iid sequences: count, last-record position, invariance, ties."""
import numpy as np

def record_stats(values):
    """values: 2D array trials x n. Return counts, last position (1-indexed)."""
    cm = np.maximum.accumulate(values, axis=1)
    is_rec = np.empty_like(cm, dtype=bool)
    is_rec[:, 0] = True
    is_rec[:, 1:] = values[:, 1:] > cm[:, :-1]
    counts = is_rec.sum(axis=1)
    n = values.shape[1]
    # last True index per row
    last = n - np.argmax(is_rec[:, ::-1], axis=1)
    return counts, last

def run(kind="uniform", n=10000, trials=20000, seed=4601, chunk=2000):
    rng = np.random.default_rng(seed)
    counts_all, last_all = [], []
    done = 0
    while done < trials:
        t = min(chunk, trials - done)
        if kind == "uniform":
            v = rng.random((t, n))
        elif kind == "exponential":
            v = rng.exponential(size=(t, n))
        elif kind == "discrete100":
            v = rng.integers(1, 101, size=(t, n))
        else:
            raise ValueError(kind)
        c, last = record_stats(v)
        counts_all.append(c); last_all.append(last)
        done += t
    counts = np.concatenate(counts_all); last = np.concatenate(last_all)
    frac = last / n
    return {
        "kind": kind, "n": n, "trials": trials,
        "mean_count": float(counts.mean()),
        "sd_count": float(counts.std(ddof=1)),
        "se_count": float(counts.std(ddof=1) / np.sqrt(trials)),
        "p_count_ge15": float((counts >= 15).mean()),
        "mean_last_frac": float(frac.mean()),
        "median_last_frac": float(np.median(frac)),
        "p_no_record_second_half": float((last <= n // 2).mean()),
        "p_last_gt_09": float((frac > 0.9).mean()),
        "p_last_lt_01": float((frac < 0.1).mean()),
    }

if __name__ == "__main__":
    import json
    for kind, seed in [("uniform", 4601), ("exponential", 4602), ("discrete100", 4603)]:
        print(json.dumps(run(kind, seed=seed)))
    print(json.dumps(run("uniform", seed=4699)))  # second seed
